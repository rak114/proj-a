// RUN: %minittir-opt %s | FileCheck %s
// RUN: %minittir-opt %s > %t.1 && %minittir-opt %t.1 > %t.2 && diff -u %t.1 %t.2
//
// R1 目标：用 TTIR 表达一个完整的 vector-add kernel（并验证往返稳定）。
//
// 对应 Triton:
//   pid  = tl.program_id(0)
//   offs = pid * BLOCK + tl.arange(0, BLOCK)
//   mask = offs < n
//   x = tl.load(a + offs, mask=mask, other=0.0)
//   y = tl.load(b + offs, mask=mask)
//   tl.store(c + offs, x + y, mask=mask)

// CHECK-LABEL: func.func @add_kernel(
// CHECK-SAME:    %[[A:[^:]+]]: !ttir.ptr<f32>,
// CHECK-SAME:    %[[B:[^:]+]]: !ttir.ptr<f32>,
// CHECK-SAME:    %[[C:[^:]+]]: !ttir.ptr<f32>,
// CHECK-SAME:    %[[N:[^:]+]]: i32)
func.func @add_kernel(%a: !ttir.ptr<f32>, %b: !ttir.ptr<f32>, %c: !ttir.ptr<f32>, %n: i32) {
  // CHECK: %[[BLK:.*]] = arith.constant 1024 : i32
  %blk = arith.constant 1024 : i32
  // CHECK: %[[PID:.*]] = ttir.program_id axis = 0 : i32
  %pid = ttir.program_id axis = 0 : i32
  // CHECK: %[[BASE:.*]] = arith.muli %[[PID]], %[[BLK]] : i32
  %base = arith.muli %pid, %blk : i32
  // CHECK: %[[OFFS:.*]] = ttir.arange %[[BASE]], 1024 : i32 -> tensor<1024xi32>
  %offs = ttir.arange %base, 1024 : i32 -> tensor<1024xi32>
  // CHECK: %[[NVEC:.*]] = ttir.splat %[[N]] : i32 -> tensor<1024xi32>
  %nvec = ttir.splat %n : i32 -> tensor<1024xi32>
  // CHECK: %[[MASK:.*]] = arith.cmpi slt, %[[OFFS]], %[[NVEC]] : tensor<1024xi32>
  %mask = arith.cmpi slt, %offs, %nvec : tensor<1024xi32>

  // CHECK: %[[PA:.*]] = ttir.addptr %[[A]], %[[OFFS]] : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  // CHECK: %[[PB:.*]] = ttir.addptr %[[B]], %[[OFFS]] : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %pb = ttir.addptr %b, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  // CHECK: %[[PC:.*]] = ttir.addptr %[[C]], %[[OFFS]] : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %pc = ttir.addptr %c, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>

  // CHECK: %[[X:.*]] = ttir.load %[[PA]], %[[MASK]] {other = 0.000000e+00 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  %x = ttir.load %pa, %mask {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  // CHECK: %[[Y:.*]] = ttir.load %[[PB]], %[[MASK]] {other = 0.000000e+00 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  %y = ttir.load %pb, %mask {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  // CHECK: %[[SUM:.*]] = arith.addf %[[X]], %[[Y]] : tensor<1024xf32>
  %sum = arith.addf %x, %y : tensor<1024xf32>
  // CHECK: ttir.store %[[SUM]], %[[PC]], %[[MASK]] : tensor<1024xf32>, tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1>
  ttir.store %sum, %pc, %mask : tensor<1024xf32>, tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1>
  // CHECK: return
  return
}
