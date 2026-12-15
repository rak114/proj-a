// RUN: %minittir-opt %s --split-input-file --pass-pipeline='builtin.module(func.func(ttir-to-ttgir))' --verify-diagnostics
//
// ttir-to-ttgir Pass 的入口 / 出口不变量断言。

// expected-error@+1 {{input already carries encodings}}
func.func @already_encoded() {
  %i0 = arith.constant 0 : i32
  %o = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>>
  return
}

// -----

// 2-D 张量目前不自动挂编码，应触发出口断言（fail-fast，绝不静默漏改）
// expected-error@+1 {{some shaped types still have no encoding}}
func.func @rank2_rejected(%x: f32) {
  %t = ttir.splat %x : f32 -> tensor<16x16xf32>
  return
}
