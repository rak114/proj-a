"""MLIR lit 测试套件入口（让 `make test` / `pytest` 自动驱动 `mlir/tests/` 里的所有 .mlir 用例）。

真正的测试用例全部在 `mlir/tests/*.mlir` 里，采用 LLVM/Triton 标准的
`lit` + `FileCheck` + `--verify-diagnostics` 写法：
  - 单独跑 MLIR 测试：   `make -C mlir check`  或  `lit -v mlir/tests`
  - 单独跑某一个文件：   `lit -v mlir/tests/invalid_ttir.mlir`
  - 全仓回归一起跑：     `make test`

没有 mlir-opt 或 lit 的环境（如纯 Python 容器）会自动 skip。
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MLIR = ROOT / "mlir"


def _require_mlir_opt() -> str:
    for cand in ("mlir-opt", "/opt/homebrew/opt/llvm@20/bin/mlir-opt"):
        p = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if p:
            return p
    raise unittest.SkipTest("找不到 mlir-opt（brew install llvm@20 后可用）")


def _lit_cmd() -> list[str]:
    sibling = Path(sys.executable).parent / "lit"
    for cand in (str(sibling), "lit", str(Path.home() / "miniconda3" / "bin" / "lit")):
        p = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if p:
            return [p]
    if importlib.util.find_spec("lit") is not None:
        return [sys.executable, "-c", "import lit.main; lit.main.main()"]
    raise unittest.SkipTest("找不到 lit（pip install lit 后可用）")


def test_mlir_lit_suite():
    _require_mlir_opt()
    if not (MLIR / "Makefile").exists():
        raise unittest.SkipTest("mlir/ 目录不存在")

    build = subprocess.run(["make", "-s", "all"], cwd=MLIR, capture_output=True, text=True)
    assert build.returncode == 0, f"MLIR 插件构建失败:\n{build.stderr[-2000:]}"

    lit = _lit_cmd()
    run = subprocess.run(
        lit + ["-v", str(MLIR / "tests")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, f"lit 失败:\n{run.stdout}\n{run.stderr}"
