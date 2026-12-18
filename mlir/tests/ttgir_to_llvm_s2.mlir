// RUN: %minittir-opt %s --split-input-file --pass-pipeline='builtin.module(func.func(ttir-to-ttgir), ttgir-to-llvm)' | FileCheck %s
// RUN: %minittir-opt %s --split-input-file --pass-pipeline='builtin.module(func.func(ttir-to-ttgir), ttgir-to-llvm)' | mlir-translate --mlir-to-llvmir --split-input-file | FileCheck %s --check-prefix=LLVMIR
//
// R3-S2 验收：把 ttir-to-ttgir 与 ttgir-to-llvm 串成流水线，验证 blocked 布局兑现：
//   1. tensor<512xi32>（spt=4）-> !llvm.struct<(i32, i32, i32, i32)>，展开 tid*4 + 0..3；
//   2. ttir.splat + arith.cmpi slt -> 4 次 llvm.icmp "slt"，打包进 !llvm.struct<(i1 × 4)>；
//   3. arith.addf -> 4 次 llvm.fadd，打包进 !llvm.struct<(f32 × 4)>；
//   4. tensor<100xi32>（spt=1）-> 不生成多余的 *1，直接 base + tid。

// CHECK-LABEL: llvm.func ptx_kernelcc @index_and_mask_512(
// CHECK-SAME:    %[[N:[^:]+]]: i32)
// CHECK:         %[[BLK:.*]] = llvm.mlir.constant(512 : i32) : i32
// CHECK:         %[[PID:.*]] = nvvm.read.ptx.sreg.ctaid.x : i32
// CHECK:         %[[BASE:.*]] = llvm.mul %[[PID]], %[[BLK]] : i32
// CHECK:         %[[TID:.*]] = nvvm.read.ptx.sreg.tid.x : i32
// CHECK:         %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
// CHECK:         %[[TOFF:.*]] = llvm.mul %[[TID]], %[[C4]] : i32
// CHECK:         %[[E0:.*]] = llvm.add %[[BASE]], %[[TOFF]] : i32
// CHECK:         %[[C1:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK:         %[[E1:.*]] = llvm.add %[[E0]], %[[C1]] : i32
// CHECK:         %[[C2:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK:         %[[E2:.*]] = llvm.add %[[E0]], %[[C2]] : i32
// CHECK:         %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
// CHECK:         %[[E3:.*]] = llvm.add %[[E0]], %[[C3]] : i32
// CHECK:         llvm.mlir.undef : !llvm.struct<(i32, i32, i32, i32)>
// CHECK:         llvm.insertvalue %[[E0]], %{{.*}}[0]
// CHECK:         llvm.insertvalue %[[E1]], %{{.*}}[1]
// CHECK:         llvm.insertvalue %[[E2]], %{{.*}}[2]
// CHECK:         llvm.insertvalue %[[E3]], %{{.*}}[3]
// CHECK:         llvm.insertvalue %[[N]], %{{.*}}[0]
// CHECK:         llvm.insertvalue %[[N]], %{{.*}}[3]
// CHECK-COUNT-4: llvm.icmp "slt"
// CHECK:         llvm.mlir.undef : !llvm.struct<(i1, i1, i1, i1)>
// CHECK:         llvm.return

// LLVMIR-LABEL: define ptx_kernel void @index_and_mask_512(i32 %{{.*}})
// LLVMIR:         call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
// LLVMIR:         call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
// LLVMIR-COUNT-4: icmp slt i32
// LLVMIR:         ret void

func.func @index_and_mask_512(%n: i32) {
  %blk = arith.constant 512 : i32
  %pid = ttir.program_id axis = 0 : i32
  %base = arith.muli %pid, %blk : i32
  %offs = ttir.arange %base, 512 : i32 -> tensor<512xi32>
  %nvec = ttir.splat %n : i32 -> tensor<512xi32>
  %mask = arith.cmpi slt, %offs, %nvec : tensor<512xi32>
  return
}

// -----

// CHECK-LABEL: llvm.func ptx_kernelcc @addf_512(
// CHECK-SAME:    %[[A:[^:]+]]: f32, %[[B:[^:]+]]: f32)
// CHECK:         llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
// CHECK-COUNT-4: llvm.fadd
// CHECK:         llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
// CHECK:         llvm.insertvalue %{{.*}}, %{{.*}}[3] : !llvm.struct<(f32, f32, f32, f32)>
// CHECK:         llvm.return

// LLVMIR-LABEL: define ptx_kernel void @addf_512(float %{{.*}}, float %{{.*}})
// LLVMIR-COUNT-4: fadd float
// LLVMIR:         ret void

func.func @addf_512(%a: f32, %b: f32) {
  %va = ttir.splat %a : f32 -> tensor<512xf32>
  %vb = ttir.splat %b : f32 -> tensor<512xf32>
  %sum = arith.addf %va, %vb : tensor<512xf32>
  return
}

// -----

// CHECK-LABEL: llvm.func ptx_kernelcc @arange_100_spt1()
// CHECK:         %[[C0:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK:         %[[TID:.*]] = nvvm.read.ptx.sreg.tid.x : i32
// CHECK-NOT:     llvm.mul
// CHECK:         %[[E0:.*]] = llvm.add %[[C0]], %[[TID]] : i32
// CHECK:         %[[U:.*]] = llvm.mlir.undef : !llvm.struct<(i32)>
// CHECK:         llvm.insertvalue %[[E0]], %[[U]][0] : !llvm.struct<(i32)>
// CHECK:         llvm.return

// LLVMIR-LABEL: define ptx_kernel void @arange_100_spt1()
// LLVMIR:         call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
// LLVMIR:         ret void

func.func @arange_100_spt1() {
  %c0 = arith.constant 0 : i32
  %offs = ttir.arange %c0, 100 : i32 -> tensor<100xi32>
  return
}
