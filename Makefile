# macOS uses its built-in Accelerate library. Linux needs OpenBLAS and zlib:
#   sudo apt install libopenblas-dev zlib1g-dev
CFLAGS = -O3 -march=native -std=gnu11 -Wall -Wextra
ifeq ($(shell uname), Darwin)
  CFLAGS += -DACCELERATE_NEW_LAPACK
  LIBS = -framework Accelerate -lz
else
  LIBS = -lopenblas -lz -lm
endif

sprite: src/*.c src/*.h
	$(CC) $(CFLAGS) src/*.c $(LIBS) -o $@

test: sprite
	python3 tests/test_sprite.py

clean:
	rm -f sprite

.PHONY: test clean
