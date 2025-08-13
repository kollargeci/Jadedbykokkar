# JADED Platform Production Dockerfile
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY coordinator.py .
COPY main.py .
COPY alphafold3_service.py .
COPY alphafold3_next_gen.py .
COPY index.html .
COPY deep_search.html .
COPY services_navigation.html .
COPY gcp_service_account.json .

# Create necessary directories
RUN mkdir -p /app/logs /app/data

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:5000/api/health || exit 1

# Run the application
CMD ["python", "coordinator.py"]
