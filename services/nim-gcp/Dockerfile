FROM nimlang/nim:latest

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    wget \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install Google Cloud SDK
RUN curl https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz | tar -xz -C /opt && \
    /opt/google-cloud-sdk/install.sh --quiet && \
    ln -s /opt/google-cloud-sdk/bin/* /usr/local/bin/

# Set work directory
WORKDIR /app

# Copy nimble file and install dependencies
COPY gcp_client.nimble ./
RUN nimble install -d -y

# Copy application files
COPY . .

# Compile the application
RUN nim c -d:release --opt:speed --threads:on src/gcp_service.nim

# Create data directories
RUN mkdir -p /data/cloud /data/cache

# Expose the service port
EXPOSE 8003

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8003/health || exit 1

# Start the GCP client service
CMD ["./src/gcp_service"]