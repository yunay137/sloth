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

ifeq ($(ARCH_FLAGS),)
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
            src/tv_decoder.c src/tv_api.c src/tv_wav.c src/tv_itn.c
OBJS     := $(SRCS:.c=.o)

LIB_A    := libtinyvoice.a
LIB_SO   := libtinyvoice.so
CLI      := tinyvoice$(EXEEXT)
TEST_BIN := test_kernels$(EXEEXT)
TEST_DEV := test_device_power$(EXEEXT)

.PHONY: all clean test

all: $(LIB_A) $(LIB_SO) $(CLI)

src/tv_kernels_dotprod.o: src/tv_kernels_dotprod.c include/tinyasr.h src/tv_internal.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(DOTPROD_FLAGS) $(INCLUDES) -c $< -o $@

%.o: %.c include/tinyasr.h src/tv_internal.h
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

clean:
	rm -f $(OBJS) $(LIB_A) $(LIB_SO) tinyvoice tinyvoice.exe test_kernels test_kernels.exe test_device_power test_device_power.exe
