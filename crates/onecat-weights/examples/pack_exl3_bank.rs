// SPDX-License-Identifier: Apache-2.0
//! CPU pack/inspection of one real routed bank using the production streaming path.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_weights::{OnecwFile, pack_exl3_1214_bank};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        args.len() == 4 || (args.len() == 5 && args[4] == "--ep"),
        "usage: pack_exl3_bank <bank.safetensors|model-dir> <out-dir> <global-layer> <tp> [--ep]"
    );
    let layer: usize = args[2].to_str().context("invalid layer")?.parse()?;
    let tp: usize = args[3].to_str().context("invalid TP")?.parse()?;
    let stats = pack_exl3_1214_bank(
        Path::new(&args[0]),
        Path::new(&args[1]),
        layer,
        tp,
        args.len() == 5,
    )?;
    for rank in stats {
        let f = OnecwFile::open(&rank.path)?;
        for t in &f.manifest().tensors {
            println!(
                "{} {} {} {:?} file_offset={} bytes={}",
                rank.path.display(),
                t.name,
                t.dtype,
                t.shape,
                f.header().data_offset + t.offset - f.manifest().file_data_offset_in_arena,
                t.nbytes
            );
        }
    }
    Ok(())
}
