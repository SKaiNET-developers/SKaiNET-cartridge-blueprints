//! Picks the descriptor the library embeds for `ctg_descriptor_json`.
//!
//! A blueprint build sets `CTG_DESCRIPTOR` to the descriptor the materializer resolved, so the
//! embedded bytes equal the pack's `descriptor.json`. Without it the crate's own sample is used.

use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=CTG_DESCRIPTOR");
    let src = env::var_os("CTG_DESCRIPTOR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("descriptor.json"));
    println!("cargo:rerun-if-changed={}", src.display());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("descriptor.json");
    fs::copy(&src, &out).unwrap_or_else(|e| panic!("descriptor {}: {e}", src.display()));
}
