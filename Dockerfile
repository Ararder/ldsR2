# syntax=docker/dockerfile:1
#
# Standalone image(s) for ldsR2 (no dependency on tidyGWAS or any other project).
#
#   docker build -t ldsr2 .                       # CLI image (default target: `cli`)
#   docker build --target r -t ldsr2:r .          # R image with the ldsR2 package installed
#
#   docker run --rm -v "$PWD:/data" ldsr2 h2 --sumstats /data/trait.sspack
#   docker run --rm -v "$PWD:/data" ldsr2 l2 --bfile /data/1000G.21 --ld-wind-cm 1 --out /data/out
#
# Bundled reference weights live in /usr/local/share/ldsr2/extdata ($LDSR_EXTDATA).

# ---------------------------------------------------------------- build the Rust workspace
FROM rust:1-slim-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates crates
COPY src/rust src/rust
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p ldsr-cli \
    && install -D target/release/ldsr2 /out/ldsr2

# ---------------------------------------------------------------- R image with ldsR2
FROM rocker/r-ver:4.4.2 AS r
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"
RUN Rscript -e 'install.packages(c("cli", "dplyr", "purrr", "rlang", "tibble", "arrow"), repos = "https://packagemanager.posit.co/cran/__linux__/jammy/latest")'
WORKDIR /src/ldsR2
COPY . .
RUN R CMD INSTALL --no-multiarch . \
    && rm -rf /src/ldsR2/src/rust/target /src/ldsR2/target /root/.cargo/registry
ENV LDSR_EXTDATA=/usr/local/lib/R/site-library/ldsR2/extdata
COPY --from=builder /out/ldsr2 /usr/local/bin/ldsr2
CMD ["R"]

# ---------------------------------------------------------------- slim CLI image (default)
FROM debian:bookworm-slim AS cli
COPY --from=builder /out/ldsr2 /usr/local/bin/ldsr2
# inst/extdata ships pre-packed (.wpack zero-copy weights, .bitmask common-SNP mask)
COPY inst/extdata /usr/local/share/ldsr2/extdata
ENV LDSR_EXTDATA=/usr/local/share/ldsr2/extdata
WORKDIR /data
ENTRYPOINT ["ldsr2"]
CMD ["--help"]
