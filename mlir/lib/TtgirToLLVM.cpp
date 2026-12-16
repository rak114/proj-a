// TTGIR -> LLVM/NVVM dialect（R3）。
//
// 采用 MLIR 标准 Dialect Conversion 三件套：
//   1. TypeConverter   ：类型翻译表（!ttir.ptr<T> -> !llvm.ptr<1>；S2 再加 blocked tensor -> struct）
//   2. ConversionTarget：合法性裁判（只放行 llvm / nvvm，强制消掉 ttir / func / arith）
//   3. ConversionPattern：逐条算子的改写规则
//
// 当前范围（R3-S1）：函数壳（ptx_kernelcc）+ global 指针 + program_id + 标量 constant/muli。
#include "minittir/Passes.h"
#include "minittir/TtirDialect.h"
#include "minittir/TtirOps.h"
#include "minittir/TtirTypes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace minittir {

namespace {

// GPU global memory 地址空间号（PTX / NVPTX 约定：1 = global，3 = shared）。
constexpr unsigned kGlobalAddrSpace = 1;

// ---- 零件 1：TypeConverter（类型翻译表）----
// 注意：MLIR 按「后注册优先」匹配规则，所以兜底的恒等规则必须最先注册。
struct TtgirTypeConverter : public TypeConverter {
  TtgirTypeConverter() {
    addConversion([](Type t) { return t; });
    addConversion(
      [](PtrType ptr) -> Type {
        return LLVM::LLVMPointerType::get(ptr.getContext(), kGlobalAddrSpace);
      }
    );
  }
};

// ---- 零件 3：OpConversionPattern（R3-S1 的 5 条小规则）----

// func.func @k(%a: !ttir.ptr<f32>, ...) -> llvm.func ptx_kernelcc @k(%a: !llvm.ptr<1>, ...)
struct FuncOpLowering : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp op, OpAdaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (op.getNumResults() != 0)
      return rewriter.notifyMatchFailure(op, "GPU kernels must return void");

    TypeConverter::SignatureConversion sigConv(op.getNumArguments());
    if (failed(typeConverter->convertSignatureArgs(op.getArgumentTypes(), sigConv)))
      return failure();

    auto voidTy = LLVM::LLVMVoidType::get(getContext());
    auto llvmFnTy = LLVM::LLVMFunctionType::get(voidTy, sigConv.getConvertedTypes());

    // 关键：PTX_Kernel（CC 71）决定 llc 生成 `.entry` 而不是 `.func`，少了它无法 launch。
    auto newFunc = rewriter.create<LLVM::LLVMFuncOp>(
        op.getLoc(), op.getName(), llvmFnTy, LLVM::Linkage::External,
        /*dsoLocal=*/false, LLVM::CConv::PTX_Kernel);

    // 整体搬运函数体，再按 sigConv 把 entry block 参数类型同步转成 !llvm.ptr<1> 等
    rewriter.inlineRegionBefore(op.getBody(), newFunc.getBody(), newFunc.end());
    if (!newFunc.getBody().empty()) {
      if (failed(rewriter.convertRegionTypes(&newFunc.getBody(), *typeConverter, &sigConv)))
        return failure();
    }

    rewriter.eraseOp(op);
    return success();
  }
};

// func.return -> llvm.return
struct ReturnOpLowering : public OpConversionPattern<func::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

// ttir.program_id axis = 0/1/2 -> nvvm.read.ptx.sreg.ctaid.{x,y,z}
struct ProgramIdOpLowering : public OpConversionPattern<ProgramIdOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(ProgramIdOp op, OpAdaptor,
                                ConversionPatternRewriter &rewriter) const override {
    switch (op.getAxis()) {
    case 0:
      rewriter.replaceOpWithNewOp<NVVM::BlockIdXOp>(op, op.getType());
      return success();
    case 1:
      rewriter.replaceOpWithNewOp<NVVM::BlockIdYOp>(op, op.getType());
      return success();
    case 2:
      rewriter.replaceOpWithNewOp<NVVM::BlockIdZOp>(op, op.getType());
      return success();
    default:
      return rewriter.notifyMatchFailure(op, "program_id axis must be 0, 1, or 2");
    }
  }
};

// 标量 arith.constant -> llvm.mlir.constant
struct ScalarConstantLowering : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (isa<ShapedType>(op.getType()))
      return rewriter.notifyMatchFailure(op, "tensor constant handled separately");
    rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(op, op.getType(), op.getValue());
    return success();
  }
};

// 标量 arith.muli -> llvm.mul
struct ScalarMulILowering : public OpConversionPattern<arith::MulIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::MulIOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (isa<ShapedType>(op.getType()))
      return rewriter.notifyMatchFailure(op, "tensor muli handled separately");
    rewriter.replaceOpWithNewOp<LLVM::MulOp>(op, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

// ---- Pass 壳（挂在 ModuleOp 上，因为要改写 func.func 本身）----
struct TtgirToLLVMPass
    : public PassWrapper<TtgirToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TtgirToLLVMPass)

  StringRef getArgument() const final { return "ttgir-to-llvm"; }
  StringRef getDescription() const final {
    return "lower TTGIR to LLVM/NVVM dialect (R3)";
  }

  // 声明依赖方言：MLIR 会在 runOnOperation 之前自动加载它们，
  // 比在 pass 里手动 getOrLoadDialect 更规范。
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, NVVM::NVVMDialect>();
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    TtgirTypeConverter typeConverter;

    // ---- 零件 2：ConversionTarget（合法性裁判）----
    ConversionTarget target(*ctx);
    target.addLegalDialect<LLVM::LLVMDialect, NVVM::NVVMDialect>();
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<TtirDialect, func::FuncDialect, arith::ArithDialect>();

    RewritePatternSet patterns(ctx);
    patterns.add<FuncOpLowering, ReturnOpLowering, ProgramIdOpLowering,
                 ScalarConstantLowering, ScalarMulILowering>(typeConverter, ctx);

    if (failed(applyFullConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

void registerTtgirToLLVMPass() {
  ::mlir::PassRegistration<TtgirToLLVMPass>();
}

} // namespace minittir
