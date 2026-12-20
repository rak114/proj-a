# minitriton 的 MLIR 部分（C++ 方言 + pass），以插件形式注入 stock mlir-opt。
# 支持 macOS（Homebrew llvm@20 -> .dylib）与 Linux（/usr/lib/llvm-{20,19,18} 或 PATH -> .so）。
#
# 为什么不用 CMake：Homebrew 的 llvm@20 不带任何 .cmake 配置，find_package(MLIR) 不可用；
# 只需要 tblgen + clang++/c++ 两条命令，手动覆盖前缀：make -C mlir LLVM=/path/to/llvm。

UNAME_S := $(shell uname -s)

LLVM ?= $(shell for d in \
	/opt/homebrew/opt/llvm@20 /opt/homebrew/opt/llvm \
	/usr/lib/llvm-20 /usr/lib/llvm-19 /usr/lib/llvm-18; do \
	if [ -x "$$d/bin/mlir-tblgen" ]; then echo "$$d"; exit 0; fi; \
done; \
for c in llvm-config llvm-config-20 llvm-config-19 llvm-config-18; do \
	if command -v $$c >/dev/null 2>&1; then $$c --prefix; exit 0; fi; \
done; \
echo /usr)

TBLGEN := $(LLVM)/bin/mlir-tblgen
MLIROP := $(LLVM)/bin/mlir-opt
MLIRTR := $(LLVM)/bin/mlir-translate
LLC    := $(LLVM)/bin/llc
CXX    := $(shell if [ -x "$(LLVM)/bin/clang++" ]; then echo "$(LLVM)/bin/clang++"; \
	elif command -v clang++ >/dev/null 2>&1; then command -v clang++; \
	else echo c++; fi)

ARCH ?= sm_90
LIT  ?= $(shell for c in lit $(HOME)/miniconda3/bin/lit; do \
	if command -v $$c >/dev/null 2>&1; then echo $$c; exit 0; fi; done; echo lit)

ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT     := .dylib
  SHLIB_LDFLAGS := -shared -undefined dynamic_lookup
else
  SHLIB_EXT     := .so
  SHLIB_LDFLAGS := -shared
endif

TDINC    := -I$(LLVM)/include -Iinclude/minittir
CXXFLAGS := $(shell $(LLVM)/bin/llvm-config --cxxflags) -fPIC -fvisibility-inlines-hidden -Wall -Wextra -Wno-unused-parameter
INC      := -I$(LLVM)/include -Iinclude -Ibuild/inc

GEN := build/inc/minittir
LIB := build/libminittir$(SHLIB_EXT)
SRCS := lib/TtirDialect.cpp lib/TtirVerifiers.cpp lib/TtgirDialect.cpp \
        lib/TtirToTtgir.cpp lib/TtgirToLLVM.cpp lib/Plugin.cpp
OBJS := $(patsubst lib/%.cpp,build/%.o,$(SRCS))

TD_DIALECT := include/minittir/TtirDialect.td
TD_OPS     := include/minittir/TtirOps.td
TD_TTGIR   := include/minittir/TtgirDialect.td
INCS := $(GEN)/TtirDialect.h.inc $(GEN)/TtirDialect.cpp.inc \
        $(GEN)/TtirOps.h.inc $(GEN)/TtirOps.cpp.inc \
        $(GEN)/TtirTypes.h.inc $(GEN)/TtirTypes.cpp.inc \
        $(GEN)/TtgirDialect.h.inc $(GEN)/TtgirDialect.cpp.inc \
        $(GEN)/TtgirAttrs.h.inc $(GEN)/TtgirAttrs.cpp.inc

.PHONY: all doctor check spike convert llvm ptx print-ir clean

all: $(LIB)

doctor:
	@echo "OS      = $(UNAME_S)"
	@echo "LLVM    = $(LLVM)"
	@echo "CXX     = $(CXX)"
	@echo "LIB     = $(LIB)"
	@echo "TBLGEN  = $(TBLGEN) ($$( [ -x "$(TBLGEN)" ] && echo OK || echo MISSING ))"
	@echo "MLIROP  = $(MLIROP) ($$( [ -x "$(MLIROP)" ] && echo OK || echo MISSING ))"
	@echo "MLIRTR  = $(MLIRTR) ($$( [ -x "$(MLIRTR)" ] && echo OK || echo MISSING ))"
	@echo "LLC     = $(LLC) ($$( [ -x "$(LLC)" ] && echo OK || echo MISSING ))"

# ---- TableGen：10 个产物（TTIR dialect/op/type + TTGIR dialect/attr）----
$(GEN)/TtirDialect.h.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-decls $< $(TDINC) -o $@

$(GEN)/TtirDialect.cpp.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-defs $< $(TDINC) -o $@

$(GEN)/TtirOps.h.inc: $(TD_OPS) $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-op-decls $< $(TDINC) -o $@

$(GEN)/TtirOps.cpp.inc: $(TD_OPS) $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-op-defs $< $(TDINC) -o $@

$(GEN)/TtirTypes.h.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-typedef-decls $(TD_DIALECT) $(TDINC) -o $@

$(GEN)/TtirTypes.cpp.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-typedef-defs $(TD_DIALECT) $(TDINC) -o $@

$(GEN)/TtgirDialect.h.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-decls $< $(TDINC) -o $@

$(GEN)/TtgirDialect.cpp.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-defs $< $(TDINC) -o $@

$(GEN)/TtgirAttrs.h.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-attrdef-decls $< $(TDINC) -o $@

$(GEN)/TtgirAttrs.cpp.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-attrdef-defs $< $(TDINC) -o $@

# ---- 编译与链接 ----
build/%.o: lib/%.cpp $(INCS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(LIB): $(OBJS)
	$(CXX) $(SHLIB_LDFLAGS) -o $@ $(OBJS)

# ---- 验收 ----
check: $(LIB)
	LLVM=$(LLVM) $(LIT) -v tests

spike: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) tests/vector_add.ttir.mlir
	@echo "--- TTGIR（布局属性）---"
	$(MLIROP) --load-dialect-plugin=$(LIB) tests/vector_add.ttgir.mlir

convert: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) --load-pass-plugin=$(LIB) \
	  --pass-pipeline='builtin.module(func.func(ttir-to-ttgir))' tests/vector_add.ttir.mlir

PIPELINE := builtin.module(func.func(ttir-to-ttgir),ttgir-to-llvm,convert-scf-to-cf,convert-cf-to-llvm,reconcile-unrealized-casts)

llvm: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) --load-pass-plugin=$(LIB) \
	  --pass-pipeline='$(PIPELINE)' tests/vector_add.ttir.mlir \
	  | $(MLIRTR) --mlir-to-llvmir

ptx: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) --load-pass-plugin=$(LIB) \
	  --pass-pipeline='$(PIPELINE)' tests/vector_add.ttir.mlir \
	  | $(MLIRTR) --mlir-to-llvmir \
	  | $(LLC) -mtriple=nvptx64-nvidia-cuda -mcpu=$(ARCH) -O3 -o -

print-ir: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) tests/vector_add.ttir.mlir --mlir-print-op-generic

clean:
	rm -rf build
