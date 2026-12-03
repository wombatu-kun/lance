// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static NANOS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn observe(start: Instant, bytes: usize) {
    NANOS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(bytes as u64, Relaxed);
}
pub fn take() -> (u64, u64, u64) {
    (
        CALLS.swap(0, Relaxed),
        BYTES.swap(0, Relaxed),
        NANOS.swap(0, Relaxed),
    )
}
