FROM clojure:temurin-21-tools-deps

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Google Cloud SDK for BigQuery integration
RUN curl https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz | tar -xz -C /opt && \
    /opt/google-cloud-sdk/install.sh --quiet && \
    ln -s /opt/google-cloud-sdk/bin/* /usr/local/bin/

# Set work directory
WORKDIR /app

# Copy deps file and install dependencies
COPY deps.edn ./
RUN clojure -P -M:dev -M:test

# Copy application files
COPY . .

# Create data directories
RUN mkdir -p /data/genomics /data/cache /data/models

# Expose the service port
EXPOSE 8002

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8002/health || exit 1

# Start the AlphaGenome service
CMD ["clojure", "-M:run"]