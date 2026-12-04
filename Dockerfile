# syntax=docker/dockerfile:1
#
# Standalone image(s) for ldsR-rs (no dependency on tidyGWAS or any other project).
#
#   docker build -t ldsr-rs .                       # CLI image (default target: `cli`)
#   docker build --target r -t ldsr-rs:r .          # R image with the ldsRrs package installed
#
#   docker run --rm -v "$PWD:/data" ldsr-rs h2 --sumstats /data/trait.sspack
#   docker run --rm -v "$PWD:/data" ldsr-rs l2 --bfile /data/1000G.21 --ld-wind-cm 1 --out /data/out
#
# Bundled reference weights live in /usr/local/share/ldsr-rs/extdata ($LDSR_EXTDATA).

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
    && install -D target/release/ldsr-rs /out/ldsr-rs

# ---------------------------------------------------------------- R image with ldsRrs
FROM rocker/r-ver:4.4.2 AS r
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"
RUN Rscript -e 'install.packages(c("cli", "dplyr", "purrr", "rlang", "tibble", "arrow"), repos = "https://packagemanager.posit.co/cran/__linux__/jammy/latest")'
WORKDIR /src/ldsRrs
COPY . .
RUN R CMD INSTALL --no-multiarch . \
    && rm -rf /src/ldsRrs/src/rust/target /src/ldsRrs/target /root/.cargo/registry
ENV LDSR_EXTDATA=/usr/local/lib/R/site-library/ldsRrs/extdata
COPY --from=builder /out/ldsr-rs /usr/local/bin/ldsr-rs
CMD ["R"]

# ---------------------------------------------------------------- slim CLI image (default)
FROM debian:bookworm-slim AS cli
COPY --from=builder /out/ldsr-rs /usr/local/bin/ldsr-rs
# inst/extdata ships pre-packed (.wpack zero-copy weights, .bitmask common-SNP mask)
COPY inst/extdata /usr/local/share/ldsr-rs/extdata
ENV LDSR_EXTDATA=/usr/local/share/ldsr-rs/extdata
WORKDIR /data
ENTRYPOINT ["ldsr-rs"]
CMD ["--help"]
