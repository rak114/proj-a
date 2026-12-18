// RUN: %minittir-opt %s --split-input-file --pass-pipeline='builtin.module(ttgir-to-llvm)' --verify-diagnostics
//
// ttgir-to-llvm 边界拒绝用例。

// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @non_void_kernel(%n: i32) -> i32 {
  return %n : i32
}

// -----

func.func @invalid_axis() {
  // expected-error@+1 {{failed to legalize operation 'ttir.program_id'}}
  %p = ttir.program_id axis = 3 : i32
  return
}

// -----

// 跳过 ttir-to-ttgir、直接喂无编码的纯 TTIR 张量必须被拒绝
func.func @unencoded_tensor(%x: f32) {
  // expected-error@+1 {{failed to legalize operation 'ttir.splat'}}
  %v = ttir.splat %x : f32 -> tensor<1024xf32>
  return
}

// -----

// 线程总数 × 每线程元素数（1 × 32 × 4 = 128）盖不住 256 元素，必须拒绝
func.func @undercovered_blocked_layout(%x: f32) {
  // expected-error@+1 {{failed to legalize operation 'ttir.splat'}}
  %v = ttir.splat %x : f32 -> tensor<256xf32, #ttgir.blocked<[1], [32], [4], [0]>>
  return
}
