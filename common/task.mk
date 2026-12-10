ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
PYTHON ?= $(ROOT)/.venv/bin/python
CC = gcc
# Portable x86-64 baseline. Override explicitly to investigate another target.
ARCH_FLAGS ?= -march=x86-64 -mtune=generic
STRICT_FLAGS := -std=c11 -Wall -Wextra -Werror -fPIC -fno-fast-math -ffp-contract=off
C_SOURCE ?= kernel.c
VARIANTS ?= o3
LIBS := $(if $(wildcard $(C_SOURCE)),$(addprefix build/libkernel_,$(addsuffix .so,$(VARIANTS))))
ASM_FILES := $(LIBS:.so=.asm)
.PHONY: build check smoke run asm profile clean
build: $(LIBS)
build:
	@test -x "$(PYTHON)" || { echo 'Run make setup at the seminar root, or set PYTHON.'; exit 1; }
build/libkernel_o0.so: $(C_SOURCE)
	@mkdir -p build
	$(CC) $(STRICT_FLAGS) $(ARCH_FLAGS) -O0 -shared $< -o $@
	$(CC) --version > build/compiler.txt
	@printf '%s\n' '$(CC) $(STRICT_FLAGS) $(ARCH_FLAGS) -O0' > build/flags_o0.txt
build/libkernel_o3.so: $(C_SOURCE)
	@mkdir -p build
	$(CC) $(STRICT_FLAGS) $(ARCH_FLAGS) -O3 -fopt-info-vec-all=build/vectorization_o3.txt -shared $< -o $@
	$(CC) --version > build/compiler.txt
	@printf '%s\n' '$(CC) $(STRICT_FLAGS) $(ARCH_FLAGS) -O3' > build/flags_o3.txt
build/%.asm: build/%.so
	objdump -d -M intel $< > $@
asm: build $(ASM_FILES)
check: build
	$(PYTHON) run.py --check --output results/check.json $(ARGS)
smoke: build
	$(PYTHON) run.py --smoke --output results/smoke.json $(ARGS)
run: build
	$(PYTHON) run.py --output results/run.json $(ARGS)
profile: build
	@test -n "$(METHOD)" || { echo 'Specify METHOD (see this task README).'; exit 1; }
	bash ../common/perf.sh "$(METHOD)" $(ARGS)
clean:
	rm -rf build
