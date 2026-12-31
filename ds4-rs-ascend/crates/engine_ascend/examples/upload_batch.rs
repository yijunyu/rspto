//! Merged-upload measurement: five 88 MB planes separately vs one 440 MB packed copy.
//! SIZE_MB=88 N=5 DS4_DEVICE_ELF=/data0/k3_all3.elf cargo run --release --example upload_batch

#[cfg(feature = "ascend")]
fn main() -> anyhow::Result<()> {
    let mb: usize = std::env::var("SIZE_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(88);
    let n: usize = std::env::var("N").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    engine_ascend::device::bench_upload_batch(mb * 1024 * 1024, n, 0)
}

#[cfg(not(feature = "ascend"))]
fn main() {}
