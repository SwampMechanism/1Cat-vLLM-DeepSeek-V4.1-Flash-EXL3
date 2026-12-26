// SPDX-License-Identifier: Apache-2.0
//! Validate the descriptors used by the reuse path against the loaded DSO before TP admission.

use std::ffi::CStr;
use std::mem::{align_of, offset_of, size_of};

use crate::{OnecatAbiLayoutEntry, OnecatError, OnecatStream, Result, ffi};

const _: () = {
    assert!(ffi::ONECAT_ABI_VERSION == 20401 && ffi::ONECAT_MLA_ROPE_STEP == -1);
    assert!(size_of::<OnecatStream>() == 8 && size_of::<OnecatAbiLayoutEntry>() == 24);
    assert!(offset_of!(OnecatAbiLayoutEntry, struct_name) == 0);
    assert!(offset_of!(OnecatAbiLayoutEntry, field_name) == 8);
    assert!(offset_of!(OnecatAbiLayoutEntry, size_or_offset) == 16);
};

type Entry = (&'static str, Option<&'static str>, usize);

// Keep the order of the corresponding sections in runtime/abi_layout.cpp.
macro_rules! layout {
    ($($ty:ident { $($field:ident),+ $(,)? }),+ $(,)?) => {{
        $(assert!(align_of::<ffi::$ty>() == 8);)+
        &[$(
            (stringify!($ty), None, size_of::<ffi::$ty>()),
            $((stringify!($ty), Some(stringify!($field)), offset_of!(ffi::$ty, $field)),)+
        )+]
    }};
}

const LAYOUT: &[Entry] = layout! {
    OnecatMlaHistory { peers, shards, rank, packed, blocks },
    OnecatMlaWindow { state_slots, stride, slots },
    OnecatMlaAttnDesc {
        q_fp16, win_cache_fp16, comp_cache_fp16, block_table, token_to_seq, positions,
        topk_indices, attn_sink_fp32, cos_sin_cache, max_position, out_fp16, workspace,
        workspace_bytes, num_tokens, num_q_heads, head_dim, max_blocks_per_seq, block_size,
        ratio, window_size, topk, softmax_scale, history, window,
    },
    OnecatGemmFp8Desc {
        input, weight_codes, weight_scales, bias, output, workspace, workspace_bytes,
        m, n, k, block_n, block_k, layout,
    },
};

fn check_layout(expected: &[Entry]) -> Result<()> {
    crate::verify_abi_version()?;
    let mut count = 0;
    // SAFETY: the backend owns a static table and NUL-terminated names for this ABI.
    let ptr = unsafe { ffi::onecat_abi_layout_table(&mut count) };
    let mismatch = || OnecatError::InvalidArg("MLA reuse ABI layout mismatch".into());
    if ptr.is_null() || !(expected.len()..=65_536).contains(&count) {
        return Err(mismatch());
    }
    let mut want = expected.iter();
    for entry in unsafe { std::slice::from_raw_parts(ptr, count) } {
        if entry.struct_name.is_null() {
            return Err(mismatch());
        }
        let ty = unsafe { CStr::from_ptr(entry.struct_name) }.to_bytes();
        if !matches!(
            ty,
            b"OnecatMlaHistory" | b"OnecatMlaWindow" | b"OnecatMlaAttnDesc" | b"OnecatGemmFp8Desc"
        ) {
            continue;
        }
        let field = (!entry.field_name.is_null())
            .then(|| unsafe { CStr::from_ptr(entry.field_name) }.to_bytes());
        let &(name, key, value) = want.next().ok_or_else(mismatch)?;
        if (ty, field, entry.size_or_offset) != (name.as_bytes(), key.map(str::as_bytes), value) {
            return Err(mismatch());
        }
    }
    if want.next().is_some() {
        return Err(mismatch());
    }
    Ok(())
}

pub fn verify_mla_reuse_abi() -> Result<()> {
    check_layout(LAYOUT)
}

#[test]
fn reuse11_descriptor_layout() -> Result<()> {
    verify_mla_reuse_abi()?;
    for i in 0..LAYOUT.len() {
        let mut wrong = LAYOUT.to_vec();
        wrong[i].2 ^= 1;
        assert!(check_layout(&wrong).is_err());
    }
    assert!(check_layout(&LAYOUT[1..]).is_err());
    Ok(())
}
