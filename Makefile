csrc/liblgq.so: csrc/lgq.c
	$(CC) -O3 -march=native -shared -fPIC -o $@ $<
