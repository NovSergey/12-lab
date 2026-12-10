TASKS := $(sort $(wildcard [0-9][0-9]-*))
PYTHON ?= $(CURDIR)/.venv/bin/python
export PYTHON
.PHONY: setup build check smoke run asm clean image
setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt
build check smoke run asm clean:
	@set -e; for task in $(TASKS); do $(MAKE) -C $$task $@; done
image:
	docker build --platform linux/amd64 -t numpy-architecture-lab .
