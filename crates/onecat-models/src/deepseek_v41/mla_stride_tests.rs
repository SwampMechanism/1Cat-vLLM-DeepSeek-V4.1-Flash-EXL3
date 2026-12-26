// SPDX-License-Identifier: Apache-2.0
use super::sampled_score_stride;

#[cfg(feature = "pp-near-verify")]
#[test]
fn local_verify_stripe_keeps_scalar_score_and_vector_reduction() {
    for rows in [5, 6] {
        for n in [5120 / 2, 8192 / 2] {
            let stride = sampled_score_stride(n, rows);
            assert_eq!(stride, n);
            assert!(stride < 8192);
            assert_eq!((rows * stride) % 16, 0);
            assert!(rows * stride <= 4 * 6 * 80 * 256);
        }
    }
}

#[test]
fn short_graph_stride_preserves_reduction_and_fits_pages() {
    for rows in [1, 5, 6] {
        for horizon in [
            512, 1024, 8_192, 32_768, 65_536, 67_584, 98_304, 131_072, 163_840, 196_608, 229_376,
            262_144,
        ] {
            for ratio in [1, 2] {
                let n = horizon / ratio;
                let stride = sampled_score_stride(n, rows);
                assert!(stride >= n && stride <= 262_144 / ratio);
                if n <= 512 {
                    assert_eq!(n, stride);
                } else {
                    assert_eq!((rows * stride) % 16, 0);
                    if cfg!(feature = "pp-near-verify") && rows > 1 && horizon == 8192 {
                        assert_eq!(stride, n);
                        assert!(rows * stride <= rows * (32_768 / ratio));
                        assert!(rows * (32_768 / ratio) <= 4 * 6 * 80 * 256);
                    }
                }
                if rows > 1 && horizon >= 32_768 {
                    assert_eq!(stride, n);
                }
            }
        }
    }
}
