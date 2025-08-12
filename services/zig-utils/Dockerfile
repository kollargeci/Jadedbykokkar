FROM ubuntu:22.04

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Install Zig compiler
RUN wget https://ziglang.org/download/0.13.0/zig-linux-x86_64-0.13.0.tar.xz && \
    tar -xf zig-linux-x86_64-0.13.0.tar.xz && \
    mv zig-linux-x86_64-0.13.0 /opt/zig && \
    ln -s /opt/zig/zig /usr/local/bin/zig && \
    rm zig-linux-x86_64-0.13.0.tar.xz

# Set work directory
WORKDIR /app

# Copy build configuration
COPY build.zig build.zig.zon ./

# Copy application files
COPY . .

# Build the application in ReleaseFast mode for maximum performance
RUN zig build -Doptimize=ReleaseFast

# Create data directories
RUN mkdir -p /data/system /data/cache /data/temp

# Expose the service port
EXPOSE 8005

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD curl -f http://localhost:8005/health || exit 1

# Start the system utilities service
CMD ["./zig-out/bin/system-utils"]