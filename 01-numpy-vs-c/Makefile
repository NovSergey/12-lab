VARIANTS := o0 o3
include ../common/task.mk

.PHONY: vectorization
build/libkernel_o3_novec.so: kernel.c
	@mkdir -p build
	$(CC) $(STRICT_FLAGS) $(ARCH_FLAGS) -O3 -fno-tree-loop-vectorize -fno-tree-slp-vectorize -shared $< -o $@
	$(CC) --version > build/compiler.txt
	@printf '%s\n' '$(CC) $(STRICT_FLAGS) $(ARCH_FLAGS) -O3 -fno-tree-loop-vectorize -fno-tree-slp-vectorize' > build/flags_o3_novec.txt
vectorization: build build/libkernel_o3_novec.asm
	LAB_NO_VECTOR=1 $(PYTHON) run.py --output results/vectorization.json $(ARGS)
