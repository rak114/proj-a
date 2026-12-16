// RUN: %minittir-opt %s --split-input-file --pass-pipeline='builtin.module(ttgir-to-llvm)' --verify-diagnostics
//
// ttgir-to-llvm（R3-S1）边界拒绝用例。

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
