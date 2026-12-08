//! The blueprint's `quantize` step: raw embeddings in, frozen index artifact out.
//!
//! `build_index <vectors.f32> <dim> <bit_width> <out.tvim>`
//! Input is row-major little-endian f32; row `i` gets id `i`.

use std::process::ExitCode;

use turbovec::IdMapIndex;

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: build_index <vectors.f32> <dim> <bit_width> <out.tvim>".into());
    }
    let dim: usize = args[2].parse().map_err(|_| "dim must be an integer")?;
    let bits: usize = args[3].parse().map_err(|_| "bit_width must be an integer")?;
    let bytes = std::fs::read(&args[1]).map_err(|e| format!("{}: {e}", args[1]))?;
    if dim == 0 || bytes.is_empty() || bytes.len() % (dim * 4) != 0 {
        return Err(format!("{} is not a whole number of {dim}-d f32 rows", args[1]));
    }
    let vectors: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let n = vectors.len() / dim;
    let ids: Vec<u64> = (0..n as u64).collect();

    let mut index = IdMapIndex::new(dim, bits).map_err(|e| format!("{e:?}"))?;
    index.add_with_ids(&vectors, &ids).map_err(|e| format!("{e:?}"))?;
    index.write(&args[4]).map_err(|e| format!("{}: {e}", args[4]))?;
    println!("wrote {} ({n} vectors, dim {dim}, {bits}-bit)", args[4]);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("build_index: {msg}");
            ExitCode::FAILURE
        }
    }
}
