# The official python:3.12.1-slim, not from Docker Hub (SKaiNET-developers/SKaiNET#1680).
FROM mirror.gcr.io/library/python@sha256:a64ac5be6928c6a94f00b16e09cdf3ba3edd44452d10ffa4516a58004873573e

WORKDIR /app

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY requirements.txt overrides.txt ./

# PyTorch first and from its CPU index: the build on PyPI brings several GB of CUDA libraries.
RUN uv venv && \
    uv pip install --no-cache --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 && \
    uv pip install --no-cache --override overrides.txt -r requirements.txt

COPY . .

CMD [".venv/bin/gt", "src", "results"]
