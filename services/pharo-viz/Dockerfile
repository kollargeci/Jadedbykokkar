FROM pharobot/pharo:10.0

# Install system dependencies
USER root
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    nodejs \
    npm \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

# Switch back to pharo user
USER pharo
WORKDIR /opt/pharo

# Copy Pharo files
COPY . .

# Install Node.js dependencies for HTTP bridge
USER root
COPY package.json /tmp/
RUN cd /tmp && npm install && cp -r node_modules /opt/pharo/

# Create visualization directories
RUN mkdir -p /data/visualizations /data/plots /data/interactive

USER pharo

# Expose the service port
EXPOSE 8008

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8008/health || exit 1

# Start the visualization service
CMD ["node", "src/viz_bridge.js"]