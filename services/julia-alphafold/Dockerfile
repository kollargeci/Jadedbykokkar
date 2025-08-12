FROM julia:1.10

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    hdf5-tools \
    libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

# Install CUDA if available (for GPU acceleration)
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.0-1_all.deb && \
    dpkg -i cuda-keyring_1.0-1_all.deb && \
    apt-get update && \
    apt-get -y install cuda-toolkit-12-2 || true

# Set work directory
WORKDIR /app

# Pre-compile Julia packages for faster startup
COPY Project.toml Manifest.toml ./
RUN julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# Copy application files
COPY . .

# Precompile the application
RUN julia --project=. -e 'using Pkg; Pkg.precompile()'

# Create data directories
RUN mkdir -p /data/models /data/databases /data/cache

# Expose the service port
EXPOSE 8001

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8001/health || exit 1

# Start the AlphaFold service
CMD ["julia", "--project=.", "-t", "auto", "src/alphafold_service.jl"]