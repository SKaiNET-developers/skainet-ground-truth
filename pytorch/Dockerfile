# Use Python 3.12.1 as base image
# The official python:3.12.1-slim, not from Docker Hub (SKaiNET-developers/SKaiNET#1680).
FROM public.ecr.aws/docker/library/python@sha256:a64ac5be6928c6a94f00b16e09cdf3ba3edd44452d10ffa4516a58004873573e

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

# Copy project files
COPY pyproject.toml requirements.txt ./

# Create venv and install dependencies using uv
RUN uv venv && \
    . .venv/bin/activate && \
    uv pip install -r requirements.txt

# Copy the rest of the application
COPY . .

# Set the default command
CMD [".venv/bin/gt", "src", "results"]
