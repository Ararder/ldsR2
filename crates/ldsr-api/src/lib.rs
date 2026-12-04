//! Shared high-level API for the `ldsr-rs` CLI and the `ldsRrs` R bridge.
//!
//! * [`refs`]   – reference-file discovery (`inst/extdata`, `LDSR_EXTDATA`, ...)
//! * [`cache`]  – process-lifetime caches for weights / common-SNP masks / LD dirs
//! * [`handle`] – [`handle::SsHandle`]: an `Arc`-shareable `Sumstats` + per-weights slot cache
//! * [`munge`]  – exact port of `ldsR::munge()` on in-memory arrays
//! * [`run`]    – `ldsc_h2` / `ldsc_rg` / `partition_h2` / `celltype_analysis` drivers
//! * [`table`]  – tiny tabular output model (TSV / CSV / JSON)

pub mod cache;
pub mod handle;
pub mod munge;
pub mod refs;
pub mod run;
pub mod sumout;
pub mod table;

pub use ldsr_core;
