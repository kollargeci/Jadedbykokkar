FROM elixir:1.17-alpine

# Install system dependencies
RUN apk add --no-cache \
    build-base \
    git \
    nodejs \
    npm \
    postgresql-client

# Set work directory
WORKDIR /app

# Install Hex and Rebar
RUN mix local.hex --force && \
    mix local.rebar --force

# Copy mix files
COPY mix.exs mix.lock ./

# Install dependencies
ENV MIX_ENV=prod
RUN mix deps.get && mix deps.compile

# Copy application files
COPY . .

# Compile application
RUN mix compile

# Install npm dependencies for Phoenix assets
RUN cd assets && npm ci

# Build assets
RUN mix assets.deploy

# Generate release
RUN mix release

# Runtime stage
FROM elixir:1.17-alpine

RUN apk add --no-cache postgresql-client

WORKDIR /app

# Copy the release from build stage
COPY --from=0 /app/_build/prod/rel/jaded_gateway ./

EXPOSE 4000

CMD ["./bin/jaded_gateway", "start"]