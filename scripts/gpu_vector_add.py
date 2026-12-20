#!/usr/bin/env python3
"""R3-S4 端到端验证：自研编译链产出的 `vector_add` 上卡执行并对拍。

完整链路：
  vector_add.ttir.mlir
    --mlir-opt(ttir-to-ttgir, ttgir-to-llvm, scf/cf->llvm)--> LLVM dialect
    --mlir-translate--> build/vector_add.ll
    --llc--> build/<arch>/vector_add.ptx
    --ptxas--> build/<arch>/vector_add.cubin
    --libcuda--> GPU 执行 -> 逐元素对拍 c[i] == a[i] + b[i]

使用方式：
  # 1) 在 Mac 上产出 .ll（不需要 GPU / ptxas）
  python scripts/gpu_vector_add.py --emit-only

  # 2) 在 GPU 机上跑（若本机有 MLIR 插件会自动现编；否则直接吃 --ll）
  python scripts/gpu_vector_add.py --n 4099
  python scripts/gpu_vector_add.py --ll build/vector_add.ll --n 4099
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.hardware import arch_from_cc, resolve  # noqa: E402
from minitriton.runtime import launch, toolchain  # noqa: E402

DEFAULT_MLIR = ROOT / "mlir" / "tests" / "vector_add.ttir.mlir"
DEFAULT_LL = ROOT / "build" / "vector_add.ll"

# 与 vector_add.ttir.mlir 及 #ttgir.blocked<[8], [32], [4], [0]> 严格对应：
#   每 CTA 4 warps × 32 threads = 128 线程；每线程处理 8 个元素 => 每 CTA 覆盖 1024 元素。
BLOCK_SIZE = 1024
THREADS_PER_CTA = 128
KERNEL_NAME = "add_kernel"


def ensure_ll(mlir_path: Path, ll_path: Path, explicit_ll: bool) -> Path:
    """获取 .ll：优先用本机 MLIR 插件现编；无 MLIR 环境时回落到已有 .ll。"""
    if explicit_ll:
        if not ll_path.exists():
            raise toolchain.ToolchainError(f"指定的 .ll 不存在：{ll_path}")
        return ll_path
    try:
        return toolchain.mlir_to_ll(mlir_path, ll_path)
    except toolchain.ToolchainError as err:
        if ll_path.exists():
            print(f"[vecadd] 本机无 MLIR 插件，复用已有 {ll_path}")
            return ll_path
        raise toolchain.ToolchainError(
            f"{err}\n"
            "  - 若在未装 MLIR 20 的 GPU 机上：先在 Mac 跑 `python scripts/gpu_vector_add.py --emit-only`，\n"
            f"    再把 {DEFAULT_LL.relative_to(ROOT)} 拷过来配合 `--ll` 运行"
        ) from err


def ensure_artifacts(ll_path: Path, arch: str, ptx_only: bool) -> tuple[Path, Path | None]:
    """按架构编出 .ptx（以及可选 .cubin）；若 .ll 更新则自动重编，避免用到过期缓存。"""
    outdir = toolchain.default_outdir(arch, ROOT / "build")
    ptx = outdir / f"{ll_path.stem}.ptx"
    cubin = outdir / f"{ll_path.stem}.cubin"
    ll_mtime = ll_path.stat().st_mtime

    if ptx_only:
        if not ptx.exists() or ptx.stat().st_mtime < ll_mtime:
            print(f"[vecadd] 按 {arch} 构建 {ptx}（跳过 ptxas，走驱动 JIT）…")
            toolchain.ll_to_ptx(ll_path, ptx, arch=arch)
        return ptx, None

    if not cubin.exists() or cubin.stat().st_mtime < ll_mtime or not ptx.exists():
        print(f"[vecadd] 按 {arch} 构建 {cubin}…")
        res = toolchain.build(ll_path, outdir, arch=arch)
        return res.ptx, res.cubin
    return ptx, cubin


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="vector_add 端到端编译与 GPU 对拍")
    ap.add_argument("--mlir", type=Path, default=DEFAULT_MLIR, help="输入 TTIR 文件")
    ap.add_argument("--ll", type=Path, default=None, help="直接使用已生成的 .ll（跳过 MLIR 阶段）")
    ap.add_argument("--emit-only", action="store_true", help="只编译产出 .ll，不上卡")
    ap.add_argument("--ptx", action="store_true", help="直接让驱动 JIT 加载 PTX（跳过 ptxas；容器 CUDA 高于驱动时有用）")
    ap.add_argument("--arch", default=None, help="sm_90(H100) / sm_80(A100)；默认按设备推断")
    ap.add_argument("--n", type=int, default=4099, help="向量长度（默认 4099：非 1024 整数倍，顺带测 mask 边界）")
    args = ap.parse_args(argv)

    ll_target = args.ll if args.ll is not None else DEFAULT_LL
    if args.emit_only:
        try:
            out = toolchain.mlir_to_ll(args.mlir, ll_target)
        except toolchain.ToolchainError as e:
            print(f"[vecadd] FAIL: {e}", file=sys.stderr)
            return 2
        print(f"[vecadd] 已产出 {out} ({out.stat().st_size}B)")
        return 0

    if args.n <= 0:
        print("[vecadd] FAIL: --n 必须 > 0", file=sys.stderr)
        return 2

    try:
        ll_path = ensure_ll(args.mlir, ll_target, explicit_ll=args.ll is not None)
    except toolchain.ToolchainError as e:
        print(f"[vecadd] FAIL: {e}", file=sys.stderr)
        return 2

    try:
        drv = launch.Driver()
        drv.init()
        info = drv.device_info()
    except launch.CudaError as e:
        print(f"[vecadd] FAIL: {e}", file=sys.stderr)
        return 2

    detected = arch_from_cc(info.cc_major, info.cc_minor)
    arch = args.arch or detected
    print(f"[vecadd] 设备：{info}")
    print(f"[vecadd] arch={arch}（检测={detected}，档案={resolve(detected).name if detected in ('sm_80', 'sm_90') else '未知'}）")

    try:
        ptx, cubin = ensure_artifacts(ll_path, arch, ptx_only=args.ptx)
    except toolchain.ToolchainError as e:
        print(f"[vecadd] FAIL: {e}", file=sys.stderr)
        return 2

    n = args.n
    nbytes = n * 4
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1)
    block = (THREADS_PER_CTA, 1, 1)

    # 非平凡浮点输入，防止全 0 或错位下标碰巧通过
    host_a = (ctypes.c_float * n)(*(((i % 97) * 0.25 + 1.0) for i in range(n)))
    host_b = (ctypes.c_float * n)(*((((i * 7) % 89) * -0.5 + 2.0) for i in range(n)))
    host_c = (ctypes.c_float * n)()

    ctx = drv.create_context()
    try:
        if cubin is not None:
            try:
                mod = drv.load_module(cubin.read_bytes())
                loaded_kind = f"cubin ({cubin.name})"
            except launch.CudaError as e:
                if "INVALID_IMAGE" not in str(e):
                    raise
                print(
                    f"[vecadd] 注意：{e}\n"
                    "         常见原因：容器内 ptxas 版本高于宿主机驱动（如 CUDA 13.0 vs driver 12.2）。\n"
                    f"         改用驱动 JIT 直接加载 {ptx.name}…",
                    file=sys.stderr,
                )
                mod = drv.load_module(ptx.read_bytes())
                loaded_kind = f"PTX JIT ({ptx.name})"
        else:
            mod = drv.load_module(ptx.read_bytes())
            loaded_kind = f"PTX JIT ({ptx.name})"
        fn = drv.get_function(mod, KERNEL_NAME)

        d_a = d_b = d_c = None
        try:
            d_a = drv.malloc(nbytes)
            d_b = drv.malloc(nbytes)
            d_c = drv.malloc(nbytes)
            drv.memcpy_htod(d_a, host_a, nbytes)
            drv.memcpy_htod(d_b, host_b, nbytes)

            params = [
                (ctypes.c_uint64(d_a.value), ctypes.c_uint64),
                (ctypes.c_uint64(d_b.value), ctypes.c_uint64),
                (ctypes.c_uint64(d_c.value), ctypes.c_uint64),
                (ctypes.c_int(n), ctypes.c_int),
            ]
            t0 = time.perf_counter()
            drv.launch(fn, grid, block, params)
            drv.sync()
            elapsed_us = (time.perf_counter() - t0) * 1e6

            drv.memcpy_dtoh(host_c, d_c, nbytes)
        finally:
            for ptr in (d_c, d_b, d_a):
                if ptr is not None:
                    drv.free(ptr)
    finally:
        drv.destroy_context(ctx)

    bad = [
        (i, host_c[i], host_a[i] + host_b[i])
        for i in range(n)
        if abs(host_c[i] - (host_a[i] + host_b[i])) > 1e-5
    ]
    print(f"[vecadd] 镜像={loaded_kind} grid={grid} block={block} n={n}")
    print(f"[vecadd] 前 6 个输出: {[round(host_c[i], 3) for i in range(min(6, n))]}")
    print(f"[vecadd] 尾 3 个输出: {[round(host_c[i], 3) for i in range(max(0, n - 3), n)]}")
    if bad:
        print(f"[vecadd] FAIL: {len(bad)} 个元素不匹配，例如 {bad[:3]}", file=sys.stderr)
        return 1
    print(f"[vecadd] PASS  耗时 {elapsed_us:.1f} µs（含 tail mask 边界验证）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
