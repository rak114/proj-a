// RUN: %minittir-opt %s --split-input-file --verify-diagnostics
//
// TTGIR #ttgir.blocked 布局属性的解析与合法性校验（S2）。

func.func @blocked_negative_integer() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{expected non-negative integer}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[-8], [32], [4], [0]>>
  return
}

// -----

func.func @blocked_empty_rank() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{layout rank must be >= 1}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[], [], [], []>>
  return
}

// -----

func.func @blocked_rank_mismatch() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{sizePerThread/threadsPerWarp/warpsPerCTA/order must have the same rank, but got 2, 1, 1, 1}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8, 1], [32], [4], [0]>>
  return
}

// -----

func.func @blocked_zero_size_per_thread() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{sizePerThread must be > 0}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[0], [32], [4], [0]>>
  return
}

// -----

func.func @blocked_zero_threads_per_warp() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{threadsPerWarp must be > 0}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8], [0], [4], [0]>>
  return
}

// -----

func.func @blocked_zero_warps_per_cta() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{warpsPerCTA must be > 0}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8], [32], [0], [0]>>
  return
}

// -----

func.func @blocked_order_out_of_range() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{order element 1 out of range}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [1]>>
  return
}

// -----

func.func @blocked_order_duplicate() {
  %i0 = arith.constant 0 : i32
  // expected-error@+1 {{order must be a permutation, duplicate 0}}
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8, 1], [32, 1], [4, 1], [0, 0]>>
  return
}
