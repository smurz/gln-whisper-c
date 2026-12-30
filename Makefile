CC ?= gcc
CFLAGS ?= -O3 -march=native -mavx2 -mfma -mf16c -Wall -Wextra

all: gln_whisper

gln_whisper: gln_whisper.c
	$(CC) $(CFLAGS) gln_whisper.c -lm -lpthread -o gln_whisper

clean:
	rm -f gln_whisper gln_whisper.exe gln_whisper.obj
