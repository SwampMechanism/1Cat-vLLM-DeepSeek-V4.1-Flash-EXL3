// SPDX-License-Identifier: Apache-2.0
//! Never use a socket address or a client-supplied value. Axum creates the
//! handle once per accepted TCP connection; clones survive across keep-alive.
//! A retained slot holds the allocation, so address recycling cannot match it.
use std::sync::Arc;

#[derive(Clone)]
pub struct Peer(Arc<()>);

impl PartialEq for Peer {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(feature = "warm-token-direct")]
impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_>> for Peer {
    fn connect_info(_: axum::serve::IncomingStream<'_>) -> Self {
        Self(Arc::new(()))
    }
}

#[cfg(feature = "warm-token-direct")]
impl Peer {
    pub(crate) fn direct(
        peer: Option<Self>,
        headers: &axum::http::HeaderMap,
        version: axum::http::Version,
    ) -> Option<Self> {
        // These are additional vetoes, NOT proof that a proxy is absent. The
        // operator must explicitly select a dedicated direct-client profile.
        if version != axum::http::Version::HTTP_11
            || headers.keys().any(|h| {
                let k = h.as_str();
                k.starts_with("x-forwarded-")
                    || matches!(
                        k,
                        "forwarded"
                            | "x-real-ip"
                            | "via"
                            | "proxy-authorization"
                            | "proxy-connection"
                            | "upgrade"
                    )
            })
        {
            return None;
        }
        peer
    }
}

#[cfg(test)]
impl Peer {
    pub(super) fn fixture() -> Self {
        Self(Arc::new(()))
    }
}

#[cfg(test)]
#[cfg(feature = "warm-token-direct")]
mod tests {
    use super::*;
    use crate::warm_token_cache::{Encode, Outcome, Slot, pin::Markers};
    use axum::http::{HeaderMap, HeaderValue, Version};
    #[test]
    fn address_reuse_headers_and_missing_context_never_authenticate() -> anyhow::Result<()> {
        let a = Peer(Arc::new(()));
        let headers = HeaderMap::new();
        assert!(Peer::direct(None, &headers, Version::HTTP_11).is_none());
        assert!(Peer::direct(Some(a.clone()), &headers, Version::HTTP_2).is_none());
        assert!(Peer::direct(Some(a.clone()), &headers, Version::HTTP_11) == Some(a.clone()));
        for h in [
            "x-forwarded-for",
            "x-forwarded-host",
            "x-real-ip",
            "forwarded",
            "via",
            "proxy-connection",
            "upgrade",
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(h, HeaderValue::from_static("synthetic"));
            assert!(Peer::direct(Some(a.clone()), &headers, Version::HTTP_11).is_none());
        }
        let b = Peer(Arc::new(()));
        let slot = Slot::new(Markers {
            bos: 1,
            assistant: 2,
            think: [3, 4],
        });
        let text = "<｜begin▁of▁sentence｜>x<｜Assistant｜><think>";
        for (peer, want) in [
            (a.clone(), Outcome::Miss),
            (a.clone(), Outcome::Hit),
            (b.clone(), Outcome::Miss),
            (b, Outcome::Hit),
            (a, Outcome::Miss),
        ] {
            let mut calls = 0;
            let (ids, out) = slot.encode_in(Some(peer), text, str::to_owned, false, |k, s| {
                calls += 1;
                assert_eq!(k, Encode::Full);
                assert_eq!(s, text);
                Ok(vec![1, 2, 3])
            })?;
            assert_eq!(out, want);
            assert_eq!(ids, [1, 2, 3]);
            assert_eq!(calls, i32::from(out == Outcome::Miss));
        }
        Ok(())
    }
}
