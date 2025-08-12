FROM ubuntu:22.04

# Install system dependencies and J language
RUN apt-get update && apt-get install -y \
    wget \
    curl \
    unzip \
    build-essential \
    nodejs \
    npm \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install J language
RUN wget -O /tmp/j902-linux64.tar.gz https://www.jsoftware.com/download/j902/install/j902-linux64.tar.gz && \
    cd /tmp && tar xzf j902-linux64.tar.gz && \
    mv j902 /opt/j902 && \
    ln -s /opt/j902/bin/jconsole /usr/local/bin/jconsole && \
    rm /tmp/j902-linux64.tar.gz

# Set work directory
WORKDIR /app

# Install Node.js dependencies for HTTP server
COPY package.json ./
RUN npm install

# Copy application files
COPY . .

# Create data directories
RUN mkdir -p /data/statistics /data/models /data/analysis

# Expose the service port
EXPOSE 8007

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8007/health || exit 1

# Start the J statistics service
CMD ["node", "src/stats_service.js"]