# 上游 vs 我：逐 pass 差异笔记

> **这是"理解"的正式交付物**（见 `TARGET.md`）。每个 pass 收尾必须补一节，否则该 pass 不算完成。
> 目的不是评判优劣，而是能回答一句话：**「上游在这里怎么做的？为什么和我不一样？」**

## 模板（复制这一节）

```markdown
### P?_<pass 名>（对应 Triton: <上游文件/IR 名>）

- **我做了什么**：
- **上游做了什么**：
- **差异归类**：□ 上游更好  □ 我有疑点  □ 只是不同
- **为什么不同（我的取舍）**：
- **我学到的一句话**：
- **证据**：<IR dump / 代码行号 / 实测数字>
```

---

## P1 tiling（L1 tiling）｜对应上游 `tritongpu` 的 block 划分与 `num_warps` 选择

- **我做了什么**：
- **上游做了什么**：
- **差异归类**：
- **为什么不同**：
- **我学到的一句话**：
- **证据**：

## P2 layout（bank conflict）｜对应上游 `#ttg.swizzled_shared` 与 `convert_layout`

- **我做了什么**：
- **上游做了什么**：
- **差异归类**：
- **为什么不同**：
- **我学到的一句话**：
- **证据**：

## P3 内存规划 / 流水｜对应上游 `tritongpu-pipeline`

- **我做了什么**：
- **上游做了什么**：
- **差异归类**：
- **为什么不同**：
- **我学到的一句话**：
- **证据**：

## P4 TTGIR → LLVM｜对应上游 `TritonGPUToLLVM`（地址空间 / 打包 / 标量化 / mask 访存）

- **我做了什么**：
  - 用 MLIR Dialect Conversion 三件套（`TtgirTypeConverter` + `ConversionTarget` + 12 个 `OpConversionPattern`）在 [mlir/lib/TtgirToLLVM.cpp](../../mlir/lib/TtgirToLLVM.cpp) 把 1-D `#ttgir.blocked` TTGIR 降到 `LLVM` + `NVVM` + `SCF` dialect，再串官方 `--convert-scf-to-cf --convert-cf-to-llvm --reconcile-unrealized-casts` 和 `mlir-translate --mlir-to-llvmir` 出 `.ll`：
    1. `!ttir.ptr<T>` → `!llvm.ptr<1>`（global memory）；`tensor<N×T, #ttgir.blocked<[spt],...>>` → `!llvm.struct<(elemTy × spt)>`（`packElements` / `unpackElements`）。
    2. `func.func` → `llvm.func ptx_kernelcc`；`program_id` → `nvvm.read.ptx.sreg.ctaid.{x,y,z}`。
    3. `arange` 硬编码 1-D 映射 `start + tid.x * spt + i`；`cmpi` / `addf` / `addptr` 拆包逐元素循环 `spt` 次再打包。
    4. 带 `mask` 的 `load` / `store` 用 `scf.if %mask { llvm.load/store } else { other }` 保护，避免越界访存。
- **上游做了什么**（实查 `refs/triton/` 源码）：
  1. **打包表示**（`lib/Conversion/TritonGPUToLLVM/TypeConverter.cpp:61-68`、`Utility.cpp:1084-1165`）：同样把每线程元素打包进 `LLVM::LLVMStructType::getLiteral`，但通过 `LinearLayout` 做 `getUniqueElemsPerThread` / `actionRemoveBroadcastedRegs`，消除广播造成的冗余寄存器槽位。
  2. **线程下标映射**（`lib/Conversion/TritonGPUToLLVM/MakeRangeOpToLLVM.cpp:32-43`）：不针对某种 layout 写死公式，而是把任意布局统一转为 `LinearLayout`，再由通用 `emitIndices()` 生成多维坐标。
  3. **Mask 访存与向量化**（`third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp:226-415`）：先用 `ModuleAxisInfoAnalysis` 计算指针连续性与 mask 对齐度（`vec = min(getVectorSize(ptr), getMaskAlignment(mask))`，如 4×`f32` = 128-bit）；**无 mask 时**走原生 `LLVM::LoadOp` + `vector<4xf32>`（`lowerWithLLVM`, L236-268）；**有 mask 时**改用 `PTXBuilder` 直接发内联 PTX `@%p ld.global.v4.b32`（L404-415），用硬件谓词实现**免分支 + 向量化合并访存**。
  4. **Kernel 元数据**（`lib/Conversion/TritonGPUToLLVM/FuncOpToLLVM.cpp:69-105`）：除了挂 `nvvm.kernel`，还把 `nvvm.reqntid = 32 * numWarps`（L103-104）和可选 `nvvm.maxnreg` 写进 IR，把 CTA 线程数上限透传给 `ptxas` 指导寄存器分配。
- **差异归类**：☑ 上游更好（向量化 + 免分支谓词访存 + `reqntid` + 统一 `LinearLayout`）  ☑ 只是不同（我们在 R3 优先可维护性与零手写内联汇编，借 `scf.if` + 官方 pass 快速打通闭环）
- **为什么不同（我的取舍）**：
  - **为什么用 `scf.if` 而不是内联 PTX**：R3 的目标是先用最少代码验证语义正确并打通 `.mlir → .ll → .ptx → .cubin → GPU`；`scf.if` 只需 ~15 行且完全跨架构、无需维护 PTX 字符串与寄存器约束。代价在 PTX 里肉眼可见：`vector_add` 的 16 次 load + 8 次 store 生成了 24 段 `@%p bra` 分支和标量 `ld.global.f32`，无法合并为 128-bit `ld.global.v4.f32`。
  - **为什么先写死 1-D `tid * spt + i`**：目前只有 1-D `vector_add`；等后续引入归约 / 2-D GEMM 和 shared swizzle 时，再把下标计算抽成统一的布局映射函数。
  - **缺 `nvvm.reqntid`**：当前 `vector_add` 寄存器压力极低不受影响，但到 GEMM 时必须补上 `reqntid`，否则 `ptxas` 无法按 CTA 实际线程数（如 128）规划寄存器预算，会直接打折 occupancy。
- **我学到的一句话**：
  - **LLVM IR 没有原生的「带 mask 谓词的全局访存指令」**——这正是 Triton 不得不维护 `AxisInfoAnalysis`（算对齐/连续性）+ `PTXBuilder`（手发 `@%p ld.global.v4`）的根本原因；也是为什么我们的 `scf.if` 路线虽然正确，但在 PTX 里会裂成 24 个分支块。
- **证据**：
  - 我方代码：[mlir/lib/TtgirToLLVM.cpp](../../mlir/lib/TtgirToLLVM.cpp)（470 行，含 `packElements`/`AddPtrOpLowering`/`LoadOpLowering`/`StoreOpLowering`）
  - 我方实测 PTX（`make -C mlir ptx`）：`shl.b32 %r13, %r12, 3`（`tid * 8`）、`or.b32`（`+1..+7` 强度削减）、24 处 `@%p bra` + 16 条标量 `ld.global.f32` + 8 条 `add.rn.f32` + 8 条 `st.global.f32`，所有 `insertvalue`/`extractvalue` 已被 `llc -O3` 100% 消除
  - 上游源码：`refs/triton/lib/Conversion/TritonGPUToLLVM/{TypeConverter.cpp:61-68, Utility.cpp:1084-1165, MakeRangeOpToLLVM.cpp:32-43, FuncOpToLLVM.cpp:69-105}`、`refs/triton/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp:226-415`
