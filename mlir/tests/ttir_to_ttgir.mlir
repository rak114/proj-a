// RUN: %minittir-opt %s --split-input-file --pass-pipeline='builtin.module(func.func(ttir-to-ttgir))' | FileCheck %s
// RUN: not %minittir-opt %S/vector_add.ttir.mlir --pass-pipeline='builtin.module(func.func(ttir-to-ttgir,ttir-to-ttgir))' 2>&1 | FileCheck %s --check-prefix=DOUBLE
//
// TTIR -> TTGIR 转换 Pass 回归（S3）：
//   1. 每个 shaped 类型都挂上 #ttgir.blocked 编码；
//   2. op 一个不多、一个不少（layout 是类型属性，不是新 op）；
//   3. 同一份 IR 连续跑两次转换会被入口断言拒绝。

// DOUBLE: already carries encodings

// CHECK-LABEL: func.func @add_kernel(
// CHECK-SAME:    %[[A:[^:]+]]: !ttir.ptr<f32>,
// CHECK-SAME:    %[[B:[^:]+]]: !ttir.ptr<f32>,
// CHECK-SAME:    %[[C:[^:]+]]: !ttir.ptr<f32>,
// CHECK-SAME:    %[[N:[^:]+]]: i32)
func.func @add_kernel(%a: !ttir.ptr<f32>, %b: !ttir.ptr<f32>, %c: !ttir.ptr<f32>, %n: i32) {
  %blk = arith.constant 1024 : i32
  // CHECK: %[[PID:.*]] = ttir.program_id axis = 0 : i32
  %pid = ttir.program_id axis = 0 : i32
  %base = arith.muli %pid, %blk : i32
  // CHECK: %[[OFFS:.*]] = ttir.arange %{{.*}}, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>>
  %offs = ttir.arange %base, 1024 : i32 -> tensor<1024xi32>
  // CHECK: %[[NVEC:.*]] = ttir.splat %[[N]] : i32 -> tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>>
  %nvec = ttir.splat %n : i32 -> tensor<1024xi32>
  // CHECK: %[[MASK:.*]] = arith.cmpi slt, %[[OFFS]], %[[NVEC]] : tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>>
  %mask = arith.cmpi slt, %offs, %nvec : tensor<1024xi32>

  // CHECK: %[[PA:.*]] = ttir.addptr %[[A]], %[[OFFS]] : !ttir.ptr<f32>, tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>> -> tensor<1024x!ttir.ptr<f32>, #ttgir.blocked<[8], [32], [4], [0]>>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  // CHECK: %[[PB:.*]] = ttir.addptr %[[B]], %[[OFFS]] : !ttir.ptr<f32>, tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>> -> tensor<1024x!ttir.ptr<f32>, #ttgir.blocked<[8], [32], [4], [0]>>
  %pb = ttir.addptr %b, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  // CHECK: %[[PC:.*]] = ttir.addptr %[[C]], %[[OFFS]] : !ttir.ptr<f32>, tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>> -> tensor<1024x!ttir.ptr<f32>, #ttgir.blocked<[8], [32], [4], [0]>>
  %pc = ttir.addptr %c, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>

  // CHECK: %[[X:.*]] = ttir.load %[[PA]], %[[MASK]] {other = 0.000000e+00 : f64} : tensor<1024x!ttir.ptr<f32>, #ttgir.blocked<[8], [32], [4], [0]>>, tensor<1024xi1, #ttgir.blocked<[8], [32], [4], [0]>> -> tensor<1024xf32, #ttgir.blocked<[8], [32], [4], [0]>>
  %x = ttir.load %pa, %mask {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  // CHECK: %[[Y:.*]] = ttir.load %[[PB]], %[[MASK]] {other = 0.000000e+00 : f64} : tensor<1024x!ttir.ptr<f32>, #ttgir.blocked<[8], [32], [4], [0]>>, tensor<1024xi1, #ttgir.blocked<[8], [32], [4], [0]>> -> tensor<1024xf32, #ttgir.blocked<[8], [32], [4], [0]>>
  %y = ttir.load %pb, %mask {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  // CHECK: %[[SUM:.*]] = arith.addf %[[X]], %[[Y]] : tensor<1024xf32, #ttgir.blocked<[8], [32], [4], [0]>>
  %sum = arith.addf %x, %y : tensor<1024xf32>
  // CHECK: ttir.store %[[SUM]], %[[PC]], %[[MASK]] : tensor<1024xf32, #ttgir.blocked<[8], [32], [4], [0]>>, tensor<1024x!ttir.ptr<f32>, #ttgir.blocked<[8], [32], [4], [0]>>, tensor<1024xi1, #ttgir.blocked<[8], [32], [4], [0]>>
  ttir.store %sum, %pc, %mask : tensor<1024xf32>, tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1>
  return
}

// -----

// 512 / (32 * 4) = 4 -> sizePerThread = [4]
// CHECK-LABEL: func.func @size_512
func.func @size_512() {
  %i0 = arith.constant 0 : i32
  // CHECK: ttir.arange %{{.*}}, 512 : i32 -> tensor<512xi32, #ttgir.blocked<[4], [32], [4], [0]>>
  %o = ttir.arange %i0, 512 : i32 -> tensor<512xi32>
  return
}

// -----

// 100 不能被 128 整除 -> 退化为 sizePerThread = [1]
// CHECK-LABEL: func.func @size_100_fallback
func.func @size_100_fallback() {
  %i0 = arith.constant 0 : i32
  // CHECK: ttir.arange %{{.*}}, 100 : i32 -> tensor<100xi32, #ttgir.blocked<[1], [32], [4], [0]>>
  %o = ttir.arange %i0, 100 : i32 -> tensor<100xi32>
  return
}
