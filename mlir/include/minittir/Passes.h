// 所有自定义 MLIR Pass 的注册声明（供 Plugin.cpp 统一导出）。
#pragma once

namespace minittir {

void registerTtirToTtgirPass();
void registerTtgirToLLVMPass();

} // namespace minittir
