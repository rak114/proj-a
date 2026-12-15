# -*- Python -*-
# MLIR lit 测试套件配置（对照上游 refs/triton/test/lit.cfg.py 精简而来）。
#
# 用法：
#   make -C mlir check                  # 推荐：先确保插件已构建，再跑 lit
#   lit -v mlir/tests                   # 直接跑全套
#   lit -v mlir/tests/invalid_ttir.mlir # 单独跑某个文件

import os
import shutil
import sys

import lit.formats

mlir_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
llvm_root = os.environ.get("LLVM", "/opt/homebrew/opt/llvm@20")
llvm_bin = os.path.join(llvm_root, "bin")

mlir_opt = os.path.join(llvm_bin, "mlir-opt")
if not os.path.exists(mlir_opt):
    mlir_opt = shutil.which("mlir-opt") or "mlir-opt"

shlib_ext = ".dylib" if sys.platform == "darwin" else ".so"
plugin = os.path.join(mlir_dir, "build", f"libminittir{shlib_ext}")

config.name = "minittir"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]
config.excludes = ["Inputs", "lit.cfg.py"]

config.test_source_root = os.path.dirname(os.path.abspath(__file__))
# 临时输出放到 mlir/build/lit（已在 .gitignore 里），不污染 mlir/tests/
config.test_exec_root = os.path.join(mlir_dir, "build", "lit")

# 把 LLVM bin 放到 PATH 最前，让 RUN 行可直接写 FileCheck / not / mlir-translate
path_entries = [p for p in [llvm_bin, os.environ.get("PATH", "")] if p]
config.environment["PATH"] = os.pathsep.join(path_entries)

# 与上游 MLIR/Triton 保持一致：防止 CHECK-LABEL 之间误复用捕获变量
config.environment["FILECHECK_OPTS"] = "--enable-var-scope"

# %minittir-opt：等价于官方的 triton-opt（用 stock mlir-opt + 插件代替独立驱动）
config.substitutions.append(
    (
        "%minittir-opt",
        f"{mlir_opt} --load-dialect-plugin={plugin} --load-pass-plugin={plugin}",
    )
)
