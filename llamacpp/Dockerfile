# The official python:3.12.1-slim, not from Docker Hub (SKaiNET-developers/SKaiNET#1680).
FROM public.ecr.aws/docker/library/python@sha256:a64ac5be6928c6a94f00b16e09cdf3ba3edd44452d10ffa4516a58004873573e

# The reference: this commit of llama.cpp. Changing it changes every result; consumers
# record it (reference.llama_cpp_commit in every result file).
ARG LLAMA_CPP_COMMIT=8e23278c7c36f4429fb237467d50e2935a91e655

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# One commit, without history.
RUN git init -q /opt/llama.cpp \
    && git -C /opt/llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_COMMIT" \
    && git -C /opt/llama.cpp checkout -q FETCH_HEAD

# gguf-py of the checkout writes the results and is the second implementation the
# dequantization cases are compared with.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV LLAMA_CPP_DIR=/opt/llama.cpp
CMD ["python", "-m", "llamaref", "src", "results"]
