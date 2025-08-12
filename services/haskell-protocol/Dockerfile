FROM haskell:9.2

# Install system dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    zlib1g-dev \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Copy cabal configuration
COPY *.cabal ./
COPY cabal.project ./

# Install GHC and cabal dependencies
RUN cabal update
RUN cabal build --dependencies-only

# Copy source files
COPY . .

# Build the application
RUN cabal build

# Create protocol directories
RUN mkdir -p /data/protocols /data/compilers /data/specifications

# Expose the service port
EXPOSE 8009

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8009/health || exit 1

# Start the protocol service
CMD ["cabal", "run", "protocol-service"]