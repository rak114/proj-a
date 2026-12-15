// RUN: %minittir-opt %s --split-input-file --verify-diagnostics
//
// TTIR 语义校验（L2）回归：故意写错的 IR 必须在精确行号上被拒。

func.func @program_id_negative_axis() {
  // expected-error@+1 {{'ttir.program_id' op axis must be >= 0, got -1}}
  %pid = ttir.program_id axis = -1 : i32
  return
}

// -----

func.func @arange_size_mismatch() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{'ttir.arange' op result length 1024 != size attribute 512}}
  %o = ttir.arange %i0, 512 : i32 -> tensor<1024xi32>
  return
}

// -----

func.func @splat_value_must_be_scalar() {
  %mask = arith.constant dense<true> : tensor<1024xi1>
  // expected-error@+1 {{'ttir.splat' op value must be a scalar}}
  %v = ttir.splat %mask : tensor<1024xi1> -> tensor<1024xi1>
  return
}

// -----

func.func @addptr_offsets_must_be_integer(%a: !ttir.ptr<f32>) {
  %offs = arith.constant dense<0.0> : tensor<1024xf32>
  // expected-error@+1 {{'ttir.addptr' op offsets element type must be integer}}
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xf32> -> tensor<1024x!ttir.ptr<f32>>
  return
}

// -----

func.func @load_mask_shape_mismatch(%a: !ttir.ptr<f32>) {
  %i0 = arith.constant 0 : i32
  %offs = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %m2 = arith.constant dense<true> : tensor<512xi1>
  // expected-error@+1 {{'ttir.load' op mask shape mismatch}}
  %x = ttir.load %pa, %m2 {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<512xi1> -> tensor<1024xf32>
  return
}

// -----

func.func @load_mask_must_be_i1(%a: !ttir.ptr<f32>) {
  %i0 = arith.constant 0 : i32
  %offs = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %mr = arith.constant dense<0> : tensor<1024xi32>
  // expected-error@+1 {{'ttir.load' op mask element type must be i1}}
  %x = ttir.load %pa, %mr {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi32> -> tensor<1024xf32>
  return
}

// -----

func.func @load_result_dtype_must_equal_pointee(%a: !ttir.ptr<f32>) {
  %i0 = arith.constant 0 : i32
  %offs = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %mask = arith.constant dense<true> : tensor<1024xi1>
  // expected-error@+1 {{'ttir.load' op result dtype 'i32' must equal pointee type 'f32'}}
  %x = ttir.load %pa, %mask {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xi32>
  return
}

// -----

func.func @store_value_dtype_must_equal_pointee(%a: !ttir.ptr<f32>) {
  %i0 = arith.constant 0 : i32
  %offs = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %mask = arith.constant dense<true> : tensor<1024xi1>
  %v = arith.constant dense<1> : tensor<1024xi32>
  // expected-error@+1 {{'ttir.store' op value dtype 'i32' must equal pointee type 'f32'}}
  ttir.store %v, %pa, %mask : tensor<1024xi32>, tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1>
  return
}
