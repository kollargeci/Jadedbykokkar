FROM ubuntu:22.04

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    llvm-14 \
    clang-14 \
    && rm -rf /var/lib/apt/lists/*

# Install Pony compiler
RUN curl -L https://github.com/ponylang/ponyc/releases/download/0.58.6/ponyc-x86_64-unknown-linux-ubuntu22.04.tar.gz | tar -xz -C /usr/local --strip-components=1

# Set work directory
WORKDIR /app

# Copy bundle.json and install dependencies
COPY bundle.json ./
RUN stable fetch

# Copy application files
COPY . .

# Compile the application
RUN stable env ponyc --debug=false --optimise src

# Create data directories
RUN mkdir -p /data/federated /data/models /data/cache

# Expose the service port
EXPOSE 8004

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8004/health || exit 1

# Start the federated learning service
CMD ["./src"]