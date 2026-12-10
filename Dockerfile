FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential binutils python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/lab-venv
COPY requirements.txt /tmp/lab-requirements.txt
RUN /opt/lab-venv/bin/python -m pip install --no-cache-dir -r /tmp/lab-requirements.txt
ENV PATH="/opt/lab-venv/bin:${PATH}"
ENV PYTHON=/opt/lab-venv/bin/python
ENV MPLCONFIGDIR=/tmp/matplotlib
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /work
COPY . /work
RUN test "$(dpkg --print-architecture)" = amd64 && make build
CMD ["make", "check"]
