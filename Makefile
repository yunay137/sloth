CC      ?= gcc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -fPIC -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE
LDFLAGS ?= -lm -lpthread

# Compiler target triple from --target= on CC, otherwise $(CC) -dumpmachine.
CC_TARGET := $(shell $(CC) -dumpmachine 2>/dev/null)
ifneq ($(filter --target=%,$(CC)),)
  CC_TARGET := $(patsubst --target=%,%,$(lastword $(filter --target=%,$(CC))))
endif

# ARCH defaults to that target so SIMD flags match the binary being built.
ARCH ?= $(CC_TARGET)

TV_ARCH_X86_64  := $(findstring x86_64,$(ARCH))$(findstring amd64,$(ARCH))
TV_ARCH_AARCH64 := $(findstring aarch64,$(ARCH))$(findstring arm64,$(ARCH))
TV_OS_WINDOWS   := $(findstring mingw,$(ARCH))$(findstring mingw,$(CC_TARGET))$(findstring windows,$(ARCH))$(findstring windows,$(CC_TARGET))

ifeq ($(SCALAR),1)
  ARCH_FLAGS := -DTV_FORCE_SCALAR
  ifneq ($(TV_ARCH_X86_64),)
    ARCH_FLAGS += -march=x86-64 -mno-avx -mno-avx2 -mno-fma
  endif
else ifeq ($(ARCH_FLAGS),)
  ifneq ($(TV_ARCH_X86_64),)
    ARCH_FLAGS := -mavx2 -mfma -mf16c
  else ifneq ($(TV_ARCH_AARCH64),)
    ARCH_FLAGS := -march=armv8-a
  endif
endif
ifeq ($(DOTPROD_FLAGS),)
  ifneq ($(TV_ARCH_AARCH64),)
    DOTPROD_FLAGS := -march=armv8.2-a+dotprod
  endif
endif

EXEEXT :=
EXE_LDFLAGS := $(LDFLAGS)
ifneq ($(TV_OS_WINDOWS),)
  EXEEXT := .exe
  LDFLAGS += -lpsapi
  EXE_LDFLAGS := $(LDFLAGS) -static
endif

INCLUDES := -Iinclude -Isrc
SRCS     := src/tv_cpu.c src/tv_pool.c src/tv_kernels.c src/tv_kernels_dotprod.c \
            src/tv_fbank.c src/tv_vad.c src/tv_tzf.c src/tv_zipformer.c \
            src/tv_decoder.c src/tv_api.c src/tv_wav.c src/tv_sha256.c \
            src/tv_pack.c src/tv_lid.c src/tv_itn.c
OBJS     := $(SRCS:.c=.o)

LIB_A    := libtinyvoice.a
LIB_SO   := libtinyvoice.so
CLI      := tinyvoice$(EXEEXT)
TEST_BIN := test_kernels$(EXEEXT)
TEST_DEV := test_device_power$(EXEEXT)

.PHONY: all clean test lint format budget asan fuzz

all: $(LIB_A) $(LIB_SO) $(CLI)

src/tv_kernels_dotprod.o: src/tv_kernels_dotprod.c include/tinyasr.h src/tv_internal.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(DOTPROD_FLAGS) $(INCLUDES) -c $< -o $@

%.o: %.c include/tinyasr.h src/tv_internal.h src/tv_sha256.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) -c $< -o $@

$(LIB_A): $(OBJS)
	ar rcs $@ $(OBJS)

$(LIB_SO): $(OBJS)
	$(CC) -shared -o $@ $(OBJS) $(LDFLAGS)

$(CLI): cli/tinyvoice_cli.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) cli/tinyvoice_cli.c $(LIB_A) $(EXE_LDFLAGS) -o $@

$(TEST_BIN): tests/test_kernels.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) tests/test_kernels.c $(LIB_A) $(EXE_LDFLAGS) -o $@

$(TEST_DEV): tests/test_device_power.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) tests/test_device_power.c $(LIB_A) $(EXE_LDFLAGS) -o $@

test: $(TEST_BIN) $(TEST_DEV)
	./$(TEST_BIN)
	./$(TEST_DEV)

lint:
	python3 scripts/lint_src.py
	clang-format --dry-run --Werror src/*.c src/*.h include/*.h cli/*.c tests/*.c
	cppcheck --std=c11 --enable=warning,performance,portability --inline-suppr \
		-Iinclude -Isrc --error-exitcode=1 --suppress=invalidPointerCast \
		src cli tests
	clang-tidy src/*.c cli/*.c tests/*.c --quiet --warnings-as-errors='*' -- -std=c11 \
		-Iinclude -Isrc -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE $(ARCH_FLAGS)

format:
	clang-format -i src/*.c src/*.h include/*.h cli/*.c tests/*.c

budget: $(LIB_SO) $(CLI)
	./scripts/check_budget.sh

asan:
	$(MAKE) clean
	$(MAKE) test CC=gcc CFLAGS="-O1 -g -std=c11 -Wall -Wextra -Wpedantic -fPIC -fno-omit-frame-pointer -fsanitize=address,undefined -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE" \
		LDFLAGS="-lm -lpthread -fsanitize=address,undefined"

clean:
	rm -f $(OBJS) $(LIB_A) $(LIB_SO) tinyvoice tinyvoice.exe test_kernels test_kernels.exe test_device_power test_device_power.exe
