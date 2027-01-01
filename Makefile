CC      ?= gcc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -fPIC -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE
LDFLAGS ?= -lm -lpthread

UNAME_M := $(shell uname -m)
ifeq ($(SCALAR),1)
  ARCH_FLAGS := -DTV_FORCE_SCALAR
  ifeq ($(UNAME_M),x86_64)
    ARCH_FLAGS += -march=x86-64 -mno-avx -mno-avx2 -mno-fma
  endif
else ifeq ($(ARCH_FLAGS),)
  ifeq ($(UNAME_M),x86_64)
    ARCH_FLAGS := -mavx2 -mfma -mf16c
  else ifeq ($(UNAME_M),aarch64)
    ARCH_FLAGS := -march=armv8.2-a+dotprod
  endif
endif

INCLUDES := -Iinclude -Isrc
SRCS     := src/tv_pool.c src/tv_kernels.c src/tv_fbank.c src/tv_vad.c \
            src/tv_tzf.c src/tv_zipformer.c src/tv_decoder.c src/tv_api.c \
            src/tv_wav.c src/tv_sha256.c src/tv_pack.c src/tv_lid.c
OBJS     := $(SRCS:.c=.o)

LIB_A    := libtinyvoice.a
LIB_SO   := libtinyvoice.so
CLI      := tinyvoice
TEST_BIN := test_kernels

.PHONY: all clean test lint format budget asan

all: $(LIB_A) $(LIB_SO) $(CLI)

%.o: %.c include/tinyasr.h src/tv_internal.h src/tv_sha256.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) -c $< -o $@

$(LIB_A): $(OBJS)
	ar rcs $@ $(OBJS)

$(LIB_SO): $(OBJS)
	$(CC) -shared -o $@ $(OBJS) $(LDFLAGS)

$(CLI): cli/tinyvoice_cli.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) cli/tinyvoice_cli.c $(LIB_A) $(LDFLAGS) -o $@

$(TEST_BIN): tests/test_kernels.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) tests/test_kernels.c $(LIB_A) $(LDFLAGS) -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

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
	rm -f $(OBJS) $(LIB_A) $(LIB_SO) $(CLI) $(TEST_BIN)
