// SPDX-License-Identifier: Apache-2.0

use std::fs;

use onecat_weights::OnecwWriter;

use super::*;

#[test]
fn resident_sizes_include_replicas_on_all_ranks_even_when_omitted_on_disk() -> Result<()> {
    // Exercise the container/prefix contract with real, small files, not the
    // specialized single-bank reader. These are not runnable EXL3 stages.
    let dir = std::env::temp_dir().join(format!("onecat-plan-prefix-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let mut arenas = [0; 4];
    for (rank, arena) in arenas.iter_mut().enumerate() {
        let path = WeightArena::rank_file_path(&dir, rank);
        let mut writer = OnecwWriter::create(&path, rank as u32, 4, 4, 2, "test", true, false)?;
        let prefix = [0u8; 4096];
        writer.add_tensor(
            "replica",
            (rank == 0).then_some(prefix.as_slice()),
            "fp16",
            "row_major",
            vec![2048],
            4096,
            true,
            1.0,
            true,
        )?;
        let data = vec![0; 256 * (rank + 1)];
        writer.add_tensor(
            "shard",
            Some(&data),
            "fp16",
            "row_major",
            vec![data.len() as i64 / 2],
            data.len() as u64,
            false,
            1.0,
            true,
        )?;
        writer.finish()?;
        let file = open_rank(&path, None)?;
        let header = file.header();
        let mut m = file.manifest().clone();
        check_arena(header, &m, true)?;
        *arena = m.arena_bytes;
        assert_eq!(
            m.data_bytes,
            if rank == 0 { 4352 } else { data.len() as u64 }
        );
        assert_eq!(
            m.file_data_offset_in_arena,
            if rank == 0 { 0 } else { 4096 }
        );
        m.arena_bytes += 256;
        assert!(check_arena(header, &m, true).is_err());
        m.arena_bytes -= 256;
        m.file_data_offset_in_arena ^= 4096;
        assert!(check_arena(header, &m, true).is_err());
    }
    assert_eq!(arenas, [4352, 4608, 4864, 5120]);
    fs::remove_dir_all(dir)?;
    Ok(())
}
