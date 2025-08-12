FROM swipl:stable

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Copy Prolog files
COPY . .

# Create data directories for knowledge base
RUN mkdir -p /data/knowledge-base /data/rules /data/facts

# Expose the service port
EXPOSE 8006

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8006/health || exit 1

# Start the logic engine service
CMD ["swipl", "-g", "start_server", "-t", "halt", "src/logic_service.pl"]