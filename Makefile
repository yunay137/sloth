CC      ?= gcc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -fPIC -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE
LDFLAGS ?= -lm -lpthread

UNAME_M := $(shell uname -m)
ifeq ($(ARCH_FLAGS),)
  ifeq ($(UNAME_M),x86_64)
    ARCH_FLAGS := -mavx2 -mfma -mf16c
  else ifeq ($(UNAME_M),aarch64)
    ARCH_FLAGS := -march=armv8.2-a+dotprod
  endif
endif

INCLUDES := -Iinclude -Isrc
SRCS     := src/tv_pool.c src/tv_kernels.c src/tv_fbank.c src/tv_vad.c \
            src/tv_tzf.c src/tv_zipformer.c src/tv_decoder.c src/tv_api.c \
            src/tv_sha256.c src/tv_pack.c src/tv_lid.c
OBJS     := $(SRCS:.c=.o)

LIB_A    := libtinyvoice.a
LIB_SO   := libtinyvoice.so
CLI      := tinyvoice
TEST_BIN := test_kernels

.PHONY: all clean test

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

clean:
	rm -f $(OBJS) $(LIB_A) $(LIB_SO) $(CLI) $(TEST_BIN)
