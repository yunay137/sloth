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
            src/tv_tzf.c src/tv_zipformer.c src/tv_zapformer.c src/tv_decoder.c \
            src/tv_context.c src/tv_punct.c src/tv_vocab.c src/tv_api.c
OBJS     := $(SRCS:.c=.o)

LIB_A    := libtinyvoice.a
LIB_SO   := libtinyvoice.so
CLI      := tinyvoice
TEST_BIN := test_kernels
TEST_ENGINE := test_engine
TEST_VOCAB := test_vocab

.PHONY: all clean test bench-ci bench-nightly asan fuzz

all: $(LIB_A) $(LIB_SO) $(CLI)

%.o: %.c include/tinyasr.h src/tv_internal.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) -c $< -o $@

$(LIB_A): $(OBJS)
	ar rcs $@ $(OBJS)

$(LIB_SO): $(OBJS)
	$(CC) -shared -o $@ $(OBJS) $(LDFLAGS)

$(CLI): cli/tinyvoice_cli.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) cli/tinyvoice_cli.c $(LIB_A) $(LDFLAGS) -o $@

$(TEST_BIN): tests/test_kernels.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) tests/test_kernels.c $(LIB_A) $(LDFLAGS) -o $@

$(TEST_ENGINE): tests/test_engine.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) tests/test_engine.c $(LIB_A) $(LDFLAGS) -o $@

$(TEST_VOCAB): tests/test_vocab.c $(LIB_A)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(INCLUDES) tests/test_vocab.c $(LIB_A) $(LDFLAGS) -o $@

test: $(TEST_BIN) $(TEST_ENGINE) $(TEST_VOCAB)
	./$(TEST_BIN)
	python3 bench/test_normalize.py
	python3 tests/check_guardrails.py
	./$(TEST_VOCAB)
	./$(TEST_ENGINE)

asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-O1 -g -std=c11 -Wall -Wextra -Wpedantic -fPIC -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -fsanitize=address,undefined -fno-omit-frame-pointer" LDFLAGS="-lm -lpthread -fsanitize=address,undefined" test

fuzz:
	clang -O1 -g -std=c11 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -fsanitize=fuzzer,address,undefined -Iinclude -Isrc \
		tests/fuzz_load.c src/tv_pool.c src/tv_kernels.c src/tv_fbank.c src/tv_vad.c src/tv_tzf.c \
		src/tv_zipformer.c src/tv_zapformer.c src/tv_decoder.c src/tv_context.c src/tv_punct.c src/tv_vocab.c src/tv_api.c \
		-lm -lpthread -o fuzz_load
	clang -O1 -g -std=c11 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -fsanitize=fuzzer,address,undefined -Iinclude -Isrc \
		tests/fuzz_audio.c src/tv_pool.c src/tv_kernels.c src/tv_fbank.c src/tv_vad.c src/tv_tzf.c \
		src/tv_zipformer.c src/tv_zapformer.c src/tv_decoder.c src/tv_context.c src/tv_punct.c src/tv_vocab.c src/tv_api.c \
		-lm -lpthread -o fuzz_audio
	./fuzz_load -max_total_time=20 -timeout=5
	./fuzz_audio -max_total_time=30 -timeout=10

bench-ci: $(CLI)
	python3 bench/run_wer.py --mode ci --cli ./$(CLI) --models ./models --out bench/results-ci.json

bench-nightly: $(CLI)
	python3 bench/run_wer.py --mode nightly --cli ./$(CLI) --models ./models --out bench/results-nightly.json

clean:
	rm -f $(OBJS) $(LIB_A) $(LIB_SO) $(CLI) $(TEST_BIN) $(TEST_ENGINE) $(TEST_VOCAB) fuzz_load fuzz_audio
