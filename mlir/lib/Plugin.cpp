// 插件入口：让 stock `mlir-opt` 认识我们的方言和全部 pass。
//
// 这是 out-of-tree 方案的关键：不构建自己的 driver，把 libminittir.dylib
// 通过 --load-dialect-plugin / --load-pass-plugin 注入宿主 mlir-opt。
#include "minittir/Passes.h"
#include "minittir/TtgirDialect.h"
#include "minittir/TtirDialect.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/Plugins/DialectPlugin.h"
#include "mlir/Tools/Plugins/PassPlugin.h"

extern "C" ::mlir::DialectPluginLibraryInfo mlirGetDialectPluginInfo() {
  return ::mlir::DialectPluginLibraryInfo{
      /*apiVersion=*/MLIR_PLUGIN_API_VERSION,
      /*pluginName=*/"minittir",
      /*pluginVersion=*/"0.1.0",
      /*registerDialectRegistryCallbacks=*/
      [](::mlir::DialectRegistry *registry) {
        registry->insert<::minittir::TtirDialect, ::minittir::ttgir::TtgirDialect>();
      },
  };
}

extern "C" ::mlir::PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return ::mlir::PassPluginLibraryInfo{
      /*apiVersion=*/MLIR_PLUGIN_API_VERSION,
      /*pluginName=*/"minittir-passes",
      /*pluginVersion=*/"0.1.0",
      /*registerPassRegistryCallbacks=*/
      []() {
        ::minittir::registerTtirToTtgirPass();
        ::minittir::registerTtgirToLLVMPass();
      },
  };
}
