// TTGIR -> LLVM/NVVM dialect（R3）。
//
// 采用 MLIR 标准 Dialect Conversion 三件套：
//   1. TypeConverter   ：类型翻译表
//        !ttir.ptr<T>                                        -> !llvm.ptr<1>
//        tensor<N x T, #ttgir.blocked<[spt], [tpw], [wpc], [0]>> -> !llvm.struct<(elemTy × spt)>
//   2. ConversionTarget：合法性裁判（只放行 llvm / nvvm，强制消掉 ttir / func / arith）
//   3. ConversionPattern：逐条算子的改写规则
//
// 当前进度：
//   - R3-S1：函数壳（ptx_kernelcc）+ global 指针 + program_id + 标量 constant/muli
//   - R3-S2：blocked 布局兑现（pack/unpack）+ arange/splat + 张量 cmpi/addf
//   - R3-S3：访存（addptr -> GEP，load/store -> scf.if + llvm.load/store），整份 vector_add 打通
#include "minittir/Passes.h"
#include "minittir/TtgirAttrs.h"
#include "minittir/TtirDialect.h"
#include "minittir/TtirOps.h"
#include "minittir/TtirTypes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace minittir {

namespace {

// GPU global memory 地址空间号（PTX / NVPTX 约定：1 = global，3 = shared）。
constexpr unsigned kGlobalAddrSpace = 1;

// ---- 布局工具：把每线程 spt 个标量打包进 / 拆出 !llvm.struct<...> ----
// 与上游 Triton 的 packLLElements / unpackLLElements 同源：
// struct 是纯 SSA 寄存器值，llc 会拆回独立寄存器，零内存开销。

static Value packElements(OpBuilder &b, Location loc, Type structTy,
                          ArrayRef<Value> elems) {
  Value s = b.create<LLVM::UndefOp>(loc, structTy);
  for (auto [i, v] : llvm::enumerate(elems))
    s = b.create<LLVM::InsertValueOp>(loc, s, v,
                                      ArrayRef<int64_t>{static_cast<int64_t>(i)});
  return s;
}

static SmallVector<Value> unpackElements(OpBuilder &b, Location loc,
                                         Value structVal) {
  auto structTy = cast<LLVM::LLVMStructType>(structVal.getType());
  unsigned n = structTy.getBody().size();
  SmallVector<Value> out;
  out.reserve(n);
  for (unsigned i = 0; i < n; ++i)
    out.push_back(b.create<LLVM::ExtractValueOp>(
        loc, structVal, ArrayRef<int64_t>{static_cast<int64_t>(i)}));
  return out;
}

static LLVM::ICmpPredicate convertCmpIPredicate(arith::CmpIPredicate p) {
  switch (p) {
  case arith::CmpIPredicate::eq:  return LLVM::ICmpPredicate::eq;
  case arith::CmpIPredicate::ne:  return LLVM::ICmpPredicate::ne;
  case arith::CmpIPredicate::slt: return LLVM::ICmpPredicate::slt;
  case arith::CmpIPredicate::sle: return LLVM::ICmpPredicate::sle;
  case arith::CmpIPredicate::sgt: return LLVM::ICmpPredicate::sgt;
  case arith::CmpIPredicate::sge: return LLVM::ICmpPredicate::sge;
  case arith::CmpIPredicate::ult: return LLVM::ICmpPredicate::ult;
  case arith::CmpIPredicate::ule: return LLVM::ICmpPredicate::ule;
  case arith::CmpIPredicate::ugt: return LLVM::ICmpPredicate::ugt;
  case arith::CmpIPredicate::uge: return LLVM::ICmpPredicate::uge;
  }
  llvm_unreachable("unhandled arith::CmpIPredicate");
}

// ---- 零件 1：TypeConverter（类型翻译表）----
// 不注册盲目兜底的 Type -> Type，确保无编码张量等非法类型一定被拦截。
struct TtgirTypeConverter : public TypeConverter {
  TtgirTypeConverter() {
    addConversion([](IntegerType t) { return t; });
    addConversion([](FloatType t) { return t; });
    addConversion([](LLVM::LLVMPointerType t) { return t; });
    addConversion([](LLVM::LLVMStructType t) { return t; });
    addConversion([](PtrType ptr) -> Type {
      return LLVM::LLVMPointerType::get(ptr.getContext(), kGlobalAddrSpace);
    });
    addConversion([this](RankedTensorType rt) -> Type {
      auto blocked = dyn_cast_or_null<ttgir::BlockedAttr>(rt.getEncoding());
      if (!blocked || rt.getRank() != 1 || !rt.hasStaticShape())
        return {};
      unsigned spt = blocked.getSizePerThread()[0];
      unsigned tpw = blocked.getThreadsPerWarp()[0];
      unsigned wpc = blocked.getWarpsPerCTA()[0];
      // 单 tile 覆盖检查：避免线程总数 × 每线程元素数覆盖不了整个张量而静默丢元素
      if (static_cast<int64_t>(spt) * tpw * wpc < rt.getDimSize(0))
        return {};
      Type elemTy = convertType(rt.getElementType());
      if (!elemTy)
        return {};
      SmallVector<Type> fields(spt, elemTy);
      return LLVM::LLVMStructType::getLiteral(rt.getContext(), fields);
    });
  }
};

// ---- 零件 3：OpConversionPattern ----
//
// ==== R3-S1：函数壳与标量 ====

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

// ==== R3-S2：blocked 布局兑现（每线程 spt 个标量打包成 struct）====

// ttir.arange %start, N -> 当前线程的 spt 个连续偏移：start + tid.x * spt + i
struct ArangeOpLowering : public OpConversionPattern<ArangeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(ArangeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto resTy = dyn_cast_or_null<LLVM::LLVMStructType>(
        typeConverter->convertType(op.getType()));
    if (!resTy)
      return rewriter.notifyMatchFailure(op, "result must have 1-D #ttgir.blocked encoding");

    Location loc = op.getLoc();
    Type i32Ty = rewriter.getI32Type();
    unsigned spt = resTy.getBody().size();

    Value tid = rewriter.create<NVVM::ThreadIdXOp>(loc, i32Ty);
    Value tidOffset = tid;
    if (spt != 1) {
      Value cSpt = rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                                     rewriter.getI32IntegerAttr(spt));
      tidOffset = rewriter.create<LLVM::MulOp>(loc, tid, cSpt);
    }
    Value threadBase = rewriter.create<LLVM::AddOp>(loc, adaptor.getStart(), tidOffset);

    SmallVector<Value> elems;
    elems.reserve(spt);
    for (unsigned i = 0; i < spt; ++i) {
      if (i == 0) {
        elems.push_back(threadBase);
      } else {
        Value ci = rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                                     rewriter.getI32IntegerAttr(i));
        elems.push_back(rewriter.create<LLVM::AddOp>(loc, threadBase, ci));
      }
    }

    rewriter.replaceOp(op, packElements(rewriter, loc, resTy, elems));
    return success();
  }
};

// ttir.splat %val -> 把标量复制 spt 份打包进 struct
struct SplatOpLowering : public OpConversionPattern<SplatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(SplatOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto resTy = dyn_cast_or_null<LLVM::LLVMStructType>(
        typeConverter->convertType(op.getType()));
    if (!resTy)
      return rewriter.notifyMatchFailure(op, "result must have 1-D #ttgir.blocked encoding");

    unsigned spt = resTy.getBody().size();
    SmallVector<Value> elems(spt, adaptor.getValue());
    rewriter.replaceOp(op, packElements(rewriter, op.getLoc(), resTy, elems));
    return success();
  }
};

// 张量 arith.cmpi -> 拆包 -> 逐元素做 spt 次 llvm.icmp -> 打包
struct TensorCmpILowering : public OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::CmpIOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getType()))
      return rewriter.notifyMatchFailure(op, "not a tensor cmpi");
    auto resTy = dyn_cast_or_null<LLVM::LLVMStructType>(
        typeConverter->convertType(op.getType()));
    if (!resTy)
      return rewriter.notifyMatchFailure(op, "result must have 1-D #ttgir.blocked encoding");

    Location loc = op.getLoc();
    auto lhs = unpackElements(rewriter, loc, adaptor.getLhs());
    auto rhs = unpackElements(rewriter, loc, adaptor.getRhs());
    if (lhs.size() != rhs.size() || lhs.size() != resTy.getBody().size())
      return rewriter.notifyMatchFailure(op, "layout element count mismatch");

    LLVM::ICmpPredicate pred = convertCmpIPredicate(op.getPredicate());
    SmallVector<Value> elems;
    elems.reserve(lhs.size());
    for (auto [l, r] : llvm::zip(lhs, rhs))
      elems.push_back(rewriter.create<LLVM::ICmpOp>(loc, pred, l, r));

    rewriter.replaceOp(op, packElements(rewriter, loc, resTy, elems));
    return success();
  }
};

// 张量 arith.addf -> 拆包 -> 逐元素做 spt 次 llvm.fadd -> 打包
struct TensorAddFLowering : public OpConversionPattern<arith::AddFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::AddFOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getType()))
      return rewriter.notifyMatchFailure(op, "not a tensor addf");
    auto resTy = dyn_cast_or_null<LLVM::LLVMStructType>(
        typeConverter->convertType(op.getType()));
    if (!resTy)
      return rewriter.notifyMatchFailure(op, "result must have 1-D #ttgir.blocked encoding");

    Location loc = op.getLoc();
    auto lhs = unpackElements(rewriter, loc, adaptor.getLhs());
    auto rhs = unpackElements(rewriter, loc, adaptor.getRhs());
    if (lhs.size() != rhs.size() || lhs.size() != resTy.getBody().size())
      return rewriter.notifyMatchFailure(op, "layout element count mismatch");

    SmallVector<Value> elems;
    elems.reserve(lhs.size());
    for (auto [l, r] : llvm::zip(lhs, rhs))
      elems.push_back(
          rewriter.create<LLVM::FAddOp>(loc, l, r, LLVM::FastmathFlags::none));

    rewriter.replaceOp(op, packElements(rewriter, loc, resTy, elems));
    return success();
  }
};

// ==== R3-S3：访存算子（指针算术 + mask 保护的安全读写）====

// ttir.addptr %base, %offs -> 拆包偏移 -> spt 次 llvm.getelementptr -> 打包指针 struct
// 关键配合：adaptor.getBase() 已是不透明指针 !llvm.ptr<1>，
//          而步长元素类型（如 f32）必须从原始 op.getBase().getType() 的 PtrType 里取！
struct AddPtrOpLowering : public OpConversionPattern<AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(AddPtrOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto resTy = dyn_cast_or_null<LLVM::LLVMStructType>(
        typeConverter->convertType(op.getType()));
    if (!resTy)
      return rewriter.notifyMatchFailure(op, "result must have 1-D #ttgir.blocked encoding");

    auto origBasePtrTy = dyn_cast<PtrType>(op.getBase().getType());
    if (!origBasePtrTy)
      return rewriter.notifyMatchFailure(op, "base must be !ttir.ptr");
    Type pointeeTy = typeConverter->convertType(origBasePtrTy.getPointee());
    if (!pointeeTy)
      return rewriter.notifyMatchFailure(op, "unsupported pointee type");

    Location loc = op.getLoc();
    Value basePtr = adaptor.getBase();
    Type ptrTy = basePtr.getType();
    auto offs = unpackElements(rewriter, loc, adaptor.getOffsets());
    if (offs.size() != resTy.getBody().size())
      return rewriter.notifyMatchFailure(op, "layout element count mismatch");

    SmallVector<Value> ptrs;
    ptrs.reserve(offs.size());
    for (Value off : offs)
      ptrs.push_back(
          rewriter.create<LLVM::GEPOp>(loc, ptrTy, pointeeTy, basePtr, ValueRange{off}));

    rewriter.replaceOp(op, packElements(rewriter, loc, resTy, ptrs));
    return success();
  }
};

// ttir.load %ptrs, %mask {other} -> spt 次 `scf.if %m { llvm.load } else { other }` -> 打包
// 为什么不能先 load 再 select：越界地址在 GPU 上会直接触发 illegal memory access。
// 用 scf.if 表达条件访存，后续交给官方 --convert-scf-to-cf --convert-cf-to-llvm 降成条件跳转。
struct LoadOpLowering : public OpConversionPattern<LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(LoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto resTy = dyn_cast_or_null<LLVM::LLVMStructType>(
        typeConverter->convertType(op.getType()));
    if (!resTy)
      return rewriter.notifyMatchFailure(op, "result must have 1-D #ttgir.blocked encoding");

    Location loc = op.getLoc();
    auto ptrs = unpackElements(rewriter, loc, adaptor.getPtrs());
    auto masks = unpackElements(rewriter, loc, adaptor.getMask());
    if (ptrs.size() != masks.size() || ptrs.size() != resTy.getBody().size())
      return rewriter.notifyMatchFailure(op, "layout element count mismatch");

    Type elemTy = resTy.getBody().front();
    double otherValNum = op.getOther().convertToDouble();
    TypedAttr otherAttr;
    if (isa<FloatType>(elemTy))
      otherAttr = rewriter.getFloatAttr(elemTy, otherValNum);
    else if (isa<IntegerType>(elemTy))
      otherAttr = rewriter.getIntegerAttr(elemTy, static_cast<int64_t>(otherValNum));
    else
      return rewriter.notifyMatchFailure(op, "unsupported load element type for 'other'");
    Value otherVal = rewriter.create<LLVM::ConstantOp>(loc, elemTy, otherAttr);

    SmallVector<Value> loaded;
    loaded.reserve(ptrs.size());
    for (size_t i = 0; i < ptrs.size(); ++i) {
      Value ptr = ptrs[i];
      Value mask = masks[i];
      auto ifOp = rewriter.create<scf::IfOp>(
          loc, mask,
          [&](OpBuilder &b, Location l) {
            Value v = b.create<LLVM::LoadOp>(l, elemTy, ptr);
            b.create<scf::YieldOp>(l, v);
          },
          [&](OpBuilder &b, Location l) {
            b.create<scf::YieldOp>(l, otherVal);
          });
      loaded.push_back(ifOp.getResult(0));
    }

    rewriter.replaceOp(op, packElements(rewriter, loc, resTy, loaded));
    return success();
  }
};

// ttir.store %val, %ptrs, %mask -> spt 次 `scf.if %m { llvm.store }`
struct StoreOpLowering : public OpConversionPattern<StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(StoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto vals = unpackElements(rewriter, loc, adaptor.getValue());
    auto ptrs = unpackElements(rewriter, loc, adaptor.getPtrs());
    auto masks = unpackElements(rewriter, loc, adaptor.getMask());
    if (vals.size() != ptrs.size() || vals.size() != masks.size())
      return rewriter.notifyMatchFailure(op, "layout element count mismatch");

    for (size_t i = 0; i < vals.size(); ++i) {
      Value val = vals[i];
      Value ptr = ptrs[i];
      Value mask = masks[i];
      rewriter.create<scf::IfOp>(
          loc, mask, [&](OpBuilder &b, Location l) {
            b.create<LLVM::StoreOp>(l, val, ptr);
            b.create<scf::YieldOp>(l);
          });
    }

    rewriter.eraseOp(op);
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
    registry.insert<LLVM::LLVMDialect, NVVM::NVVMDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    TtgirTypeConverter typeConverter;

    // ---- 零件 2：ConversionTarget（合法性裁判）----
    ConversionTarget target(*ctx);
    target.addLegalDialect<LLVM::LLVMDialect, NVVM::NVVMDialect, scf::SCFDialect>();
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<TtirDialect, func::FuncDialect, arith::ArithDialect>();

    RewritePatternSet patterns(ctx);
    patterns.add<FuncOpLowering, ReturnOpLowering, ProgramIdOpLowering,
                 ScalarConstantLowering, ScalarMulILowering,
                 ArangeOpLowering, SplatOpLowering,
                 TensorCmpILowering, TensorAddFLowering,
                 AddPtrOpLowering, LoadOpLowering, StoreOpLowering>(typeConverter, ctx);

    if (failed(applyFullConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

void registerTtgirToLLVMPass() {
  ::mlir::PassRegistration<TtgirToLLVMPass>();
}

} // namespace minittir
