CC ?= cc
UNAME_M := $(shell uname -m)

BASE_CFLAGS := -O3 -Wall -Wextra
LIBS := -lm -lpthread

ifeq ($(ARCH),avx2)
  ARCH_CFLAGS := -mavx2 -mfma -mf16c
else ifeq ($(ARCH),portable)
  ARCH_CFLAGS :=
else ifeq ($(ARCH),scalar)
  ARCH_CFLAGS := -DGLN_FORCE_SCALAR
else ifneq (,$(filter x86_64 amd64,$(UNAME_M)))
  ARCH_CFLAGS := -march=native
else
  # ARM64 (NEON enabled by default on aarch64/arm64), RISC-V, ARMv7, PowerPC, etc.
  ARCH_CFLAGS :=
endif

CFLAGS ?= $(BASE_CFLAGS) $(ARCH_CFLAGS)

.PHONY: all avx2 portable scalar clean

all: gln_whisper

gln_whisper: gln_whisper.c
	$(CC) $(CFLAGS) gln_whisper.c $(LIBS) -o gln_whisper

avx2:
	$(CC) $(BASE_CFLAGS) -mavx2 -mfma -mf16c gln_whisper.c $(LIBS) -o gln_whisper

portable:
	$(CC) $(BASE_CFLAGS) gln_whisper.c $(LIBS) -o gln_whisper

scalar:
	$(CC) $(BASE_CFLAGS) -DGLN_FORCE_SCALAR gln_whisper.c $(LIBS) -o gln_whisper

clean:
	rm -f gln_whisper gln_whisper.exe gln_whisper-portable.exe gln_whisper.obj
