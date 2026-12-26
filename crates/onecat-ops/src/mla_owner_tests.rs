// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::owner_extents;

#[test]
fn owner_workspace_is_disjoint_and_checked() {
    for rows in [1, 5, 6] {
        for ratio in [1, 2] {
            for h in [
                8192, 32_768, 65_536, 67_584, 98_304, 131_072, 163_840, 196_608, 229_376, 262_144,
            ] {
                let n = rows * (h / ratio);
                let (off, end) = owner_extents(rows, h / ratio).unwrap();
                assert_eq!(off, 4 * n);
                assert_eq!(off % 16, 0);
                assert_eq!(end - off, 65_536 + 4 * n + n);
                assert!(end <= 64 << 20);
            }
        }
    }
    assert!(owner_extents(6, usize::MAX).is_none());
    assert!(owner_extents(1, usize::MAX / 8).is_none());
}
