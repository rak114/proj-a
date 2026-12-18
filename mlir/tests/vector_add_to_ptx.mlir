// RUN: %minittir-opt %S/vector_add.ttir.mlir --pass-pipeline='builtin.module(func.func(ttir-to-ttgir), ttgir-to-llvm)' | FileCheck %s --check-prefix=MLIR
// RUN: %minittir-opt %S/vector_add.ttir.mlir --pass-pipeline='builtin.module(func.func(ttir-to-ttgir), ttgir-to-llvm, convert-scf-to-cf, convert-cf-to-llvm, reconcile-unrealized-casts)' | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=LLVMIR
// RUN: %minittir-opt %S/vector_add.ttir.mlir --pass-pipeline='builtin.module(func.func(ttir-to-ttgir), ttgir-to-llvm, convert-scf-to-cf, convert-cf-to-llvm, reconcile-unrealized-casts)' | mlir-translate --mlir-to-llvmir | llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_90 -O3 -o - | FileCheck %s --check-prefix=PTX
//
// R3-S3 端到端验收：把完整的 vector_add.ttir.mlir 一路编译到 LLVM dialect / .ll / sm_90 PTX。
// 1024 元素、#ttgir.blocked<[8], [32], [4], [0]> => 每线程 8 个元素：
//   - 3 个 addptr × 8 = 24 次 GEP（步长类型 f32）
//   - 2 个 load × 8   = 16 次带 scf.if mask 保护的 llvm.load
//   - 1 个 addf × 8   =  8 次 llvm.fadd
//   - 1 个 store × 8  =  8 次带 scf.if mask 保护的 llvm.store

// MLIR-LABEL: llvm.func ptx_kernelcc @add_kernel(
// MLIR-SAME:    !llvm.ptr<1>,
// MLIR-SAME:    !llvm.ptr<1>,
// MLIR-SAME:    !llvm.ptr<1>,
// MLIR-SAME:    i32)
// MLIR:         nvvm.read.ptx.sreg.ctaid.x : i32
// MLIR:         nvvm.read.ptx.sreg.tid.x : i32
// MLIR-COUNT-24: llvm.getelementptr {{.*}} : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
// MLIR-COUNT-16: llvm.load {{.*}} : !llvm.ptr<1> -> f32
// MLIR-COUNT-8:  llvm.fadd {{.*}} : f32
// MLIR-COUNT-8:  llvm.store {{.*}} : f32, !llvm.ptr<1>
// MLIR:         llvm.return

// LLVMIR-LABEL: define ptx_kernel void @add_kernel(ptr addrspace(1) %{{.*}}, ptr addrspace(1) %{{.*}}, ptr addrspace(1) %{{.*}}, i32 %{{.*}})
// LLVMIR:         call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
// LLVMIR:         call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
// LLVMIR:         getelementptr float, ptr addrspace(1)
// LLVMIR:         load float, ptr addrspace(1)
// LLVMIR:         fadd float
// LLVMIR:         store float {{.*}}, ptr addrspace(1)
// LLVMIR:         ret void

// PTX:       .target sm_90
// PTX-LABEL: .visible .entry add_kernel(
// PTX:         .param .u64 .ptr .global
// PTX:         .param .u64 .ptr .global
// PTX:         .param .u64 .ptr .global
// PTX:         .param .u32
// PTX:         %ctaid.x
// PTX:         %tid.x
// PTX:         ld.global.f32
// PTX:         add.rn.f32
// PTX:         st.global.f32
// PTX:         ret;
