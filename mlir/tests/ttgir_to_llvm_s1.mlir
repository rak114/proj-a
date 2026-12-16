// RUN: %minittir-opt %s --pass-pipeline='builtin.module(ttgir-to-llvm)' | FileCheck %s
// RUN: %minittir-opt %s --pass-pipeline='builtin.module(ttgir-to-llvm)' | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=LLVMIR
// RUN: %minittir-opt %s --pass-pipeline='builtin.module(ttgir-to-llvm)' | mlir-translate --mlir-to-llvmir | llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_90 -o - | FileCheck %s --check-prefix=PTX
//
// R3-S1 验收（同时检验三层产物：LLVM dialect / .ll / PTX）：
//   1. func.func -> llvm.func ptx_kernelcc，!ttir.ptr<f32> -> !llvm.ptr<1>；
//   2. ttir.program_id axis = 0/1/2 -> nvvm.read.ptx.sreg.ctaid.{x,y,z}；
//   3. 标量 arith.constant / arith.muli -> llvm.mlir.constant / llvm.mul；
//   4. 经 mlir-translate 出 .ll，再经 llc 出合法的 sm_90 `.entry` PTX。

// CHECK-LABEL: llvm.func ptx_kernelcc @skeleton(
// CHECK-SAME:    %{{[^:]+}}: !llvm.ptr<1>,
// CHECK-SAME:    %{{[^:]+}}: i32)
// CHECK:         %[[BLK:.*]] = llvm.mlir.constant(1024 : i32) : i32
// CHECK:         %[[PX:.*]] = nvvm.read.ptx.sreg.ctaid.x : i32
// CHECK:         %[[PY:.*]] = nvvm.read.ptx.sreg.ctaid.y : i32
// CHECK:         %[[PZ:.*]] = nvvm.read.ptx.sreg.ctaid.z : i32
// CHECK:         %{{.*}} = llvm.mul %[[PX]], %[[BLK]] : i32
// CHECK:         llvm.return

// LLVMIR-LABEL: define ptx_kernel void @skeleton(ptr addrspace(1) %{{.*}}, i32 %{{.*}})
// LLVMIR:         %[[PX:.*]] = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
// LLVMIR:         call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
// LLVMIR:         call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
// LLVMIR:         mul i32 %[[PX]], 1024
// LLVMIR:         ret void

// PTX:       .target sm_90
// PTX-LABEL: .visible .entry skeleton(
// PTX:         .param .u64 .ptr .global
// PTX:         .param .u32
// PTX:         ret;

func.func @skeleton(%a: !ttir.ptr<f32>, %n: i32) {
  %blk = arith.constant 1024 : i32
  %px = ttir.program_id axis = 0 : i32
  %py = ttir.program_id axis = 1 : i32
  %pz = ttir.program_id axis = 2 : i32
  %base = arith.muli %px, %blk : i32
  return
}
