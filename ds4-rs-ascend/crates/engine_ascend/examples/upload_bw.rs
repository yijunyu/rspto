//! Measure the H2D path for one weight plane: device allocation, the uploader's memset, a sync copy
//! from pageable and from page-locked host memory, and an async copy plus one stream sync.
//!
//! SIZE_MB=88 DS4_DEVICE_ELF=/data0/k3_all3.elf cargo run --release --example upload_bw

#[cfg(feature = "ascend")]
fn main() -> anyhow::Result<()> {
    let mb: usize = std::env::var("SIZE_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(88);
    engine_ascend::device::bench_upload(mb * 1024 * 1024, 0)
}

#[cfg(not(feature = "ascend"))]
fn main() {}
