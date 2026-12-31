//! One REAL K3 routed expert's IQ1_S projection, device vs the crate's own decoder, on the
//! checkpoint's own bytes.
//!
//! The kernel under test (`k3_iq1s_matvec.cpp`) reads GGUF IQ1_S blocks inline -- 50 B per 256
//! weights -- so nothing is dequantised before the launch. The CPU side decodes the same bytes
//! through `dequant_iq1_s` and computes the dot in f64, so the test measures the kernel's
//! dequantisation AND its reduction against the reference the engine itself trusts.
//!
//! usage: k3_iq1s_expert <shard1.gguf> <layer> <gate|up|down> <expert> <elf> [device]

use engine_ascend::device::{DeviceLaunch, Partitioning};
use engine_ascend::launch::KernelLaunch;
use engine_core::gguf::GgmlType;
use engine_core::glm5_ref::DefaultsGlm5;
use engine_core::glm5_stream::{dequant_iq1_s, gguf_name, iq1s_grid, ShardedGguf};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        anyhow::bail!("usage: k3_iq1s_expert <shard1.gguf> <layer> <gate|up|down> <expert> <elf> [device]");
    }
    let (path, layer, which, expert) = (&a[1], a[2].parse::<usize>()?, a[3].as_str(), a[4].parse::<usize>()?);
    let elf = &a[5];
    let dev_id: i32 = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(0);

    let sg = ShardedGguf::open(Path::new(path))?;
    let mut cfg = DefaultsGlm5::from_gguf(sg.meta_gguf())?;
    sg.fixup_config(&mut cfg);
    let n_expert = cfg.n_routed_experts;
    anyhow::ensure!(expert < n_expert, "expert {expert} of {n_expert}");

    let latent = cfg.expert_latent_dim; // 3584 for K3
    let inter = cfg.moe_intermediate_size; // 3072 for K3
    anyhow::ensure!(latent > 0, "expert_latent_dim is 0: this is not the latent-MoE layout this test assumes");
    if which == "batched" {
        // Batched FFN: gate+up+SiTU+down for a handful of experts in two launches.
        let n_exp_batch: usize = std::env::var("K3_BATCH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let (gname, uname, dname) = (
            gguf_name(layer, "moe_gate_exps"),
            gguf_name(layer, "moe_up_exps"),
            gguf_name(layer, "moe_down_exps"),
        );
        let mut planes = Vec::with_capacity(n_exp_batch);
        for e in 0..n_exp_batch {
            let (gb, gt, _) = sg.raw_expert(&gname, e, n_expert)?;
            let (ub, ut, _) = sg.raw_expert(&uname, e, n_expert)?;
            let (db, dt, _) = sg.raw_expert(&dname, e, n_expert)?;
            anyhow::ensure!(
                gt == GgmlType::IQ1_S && ut == GgmlType::IQ1_S && dt == GgmlType::IQ1_S,
                "batched check needs IQ1_S on all three projections"
            );
            planes.push((gb, ub, db));
        }
        let x: Vec<f32> = (0..latent).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let dev = DeviceLaunch::open(Path::new(elf), dev_id)?;
        let got = dev
            .expert_ffn_iq1s(&planes, &x, latent, inter)
            .ok_or_else(|| anyhow::anyhow!("expert_ffn_iq1s refused"))?;
        anyhow::ensure!(got.len() == n_exp_batch, "batched returned {} experts", got.len());
        let (mut abs_sum, mut ref_sum, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
        for e in 0..n_exp_batch {
            let g = dequant_iq1_s(planes[e].0);
            let u = dequant_iq1_s(planes[e].1);
            let d = dequant_iq1_s(planes[e].2);
            let mut gv = vec![0.0f64; inter];
            let mut uv = vec![0.0f64; inter];
            for r in 0..inter {
                for c in 0..latent {
                    gv[r] += g[r * latent + c] as f64 * x[c] as f64;
                    uv[r] += u[r * latent + c] as f64 * x[c] as f64;
                }
            }
            let act: Vec<f32> = gv
                .iter()
                .zip(uv.iter())
                .map(|(&a, &b)| engine_core::glm5_ref::situ(a as f32, b as f32))
                .collect();
            let mut want_v = vec![0.0f64; latent];
            for r in 0..latent {
                let mut want = 0.0f64;
                for c in 0..inter {
                    want += d[r * inter + c] as f64 * act[c] as f64;
                }
                want_v[r] = want;
                let diff = (got[e][r] as f64 - want).abs();
                abs_sum += diff;
                ref_sum += want.abs();
                if diff > max_abs {
                    max_abs = diff;
                }
            }
            if e == 0 {
                // Which plane does the device's down stage actually multiply? Same length for all
                // three projections, so a pointer mix-up is invisible without this control.
                let dot_with = |plane: &[f32]| -> Vec<f32> {
                    (0..latent)
                        .map(|r| {
                            let mut a = 0.0f64;
                            for c in 0..inter {
                                a += plane[r * inter + c] as f64 * act[c] as f64;
                            }
                            a as f32
                        })
                        .collect()
                };
                println!("dev       {:?}", &got[e][0..4]);
                println!("want_down {:?}", &want_v[0..4]);
                println!("want_gate {:?}", &dot_with(&g)[0..4]);
                println!("want_up   {:?}", &dot_with(&u)[0..4]);
                println!("act       {:?}", &act[0..4]);
            }
        }
        let backward = abs_sum / ref_sum.max(1e-30);
        println!("batched experts {n_exp_batch}: max_abs {max_abs:.3e} backward_rel {backward:.3e}");
        anyhow::ensure!(backward <= 1e-5, "batched FFN disagrees: {backward}");
        println!("PASS: batched IQ1_S FFN (gate/up/situ/down) ran through the device");
        return Ok(());
    }

    let (role, k, n, slot, sym) = match which {
        "gate" => ("moe_gate_exps", latent, inter, "iq1s_3072_3584", "k3_iq1s_3072_3584"),
        "up" => ("moe_up_exps", latent, inter, "iq1s_3072_3584", "k3_iq1s_3072_3584"),
        "down" => ("moe_down_exps", inter, latent, "iq1s_3584_3072", "k3_iq1s_3584_3072"),
        other => anyhow::bail!("projection must be gate|up|down, got {other:?}"),
    };
    let name = gguf_name(layer, role);
    let (bytes, ttype, per_expert) = sg.raw_expert(&name, expert, n_expert)?;
    anyhow::ensure!(ttype == GgmlType::IQ1_S, "{name} is {ttype:?}, not IQ1_S");
    anyhow::ensure!(per_expert == k * n, "{name}: per-expert {per_expert} != k*n {}", k * n);
    println!("{name} expert {expert}: k={k} n={n}, {} bytes", bytes.len());

    // Deterministic activation, the same shape of values the w8a8 example uses.
    let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();

    // The grid table travels as an argument: a .rodata constant would land at VMA 0 in the
    // `ld -r -Ttext=0` ELF and overlap .text (see the kernel header).
    let mut grid = Vec::with_capacity(2048 * 8);
    for g in iq1s_grid() {
        grid.extend_from_slice(&g.to_le_bytes());
    }

    let dev = DeviceLaunch::open(Path::new(elf), dev_id)?;
    let xb: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
    let got = dev.run_by_symbol_contiguous(
        slot,
        sym,
        Partitioning::ByRow,
        &[bytes, xb, &grid],
        n,
    )?;
    anyhow::ensure!(got.len() == n, "device returned {} rows, expected {n}", got.len());

    let plane = dequant_iq1_s(bytes);
    anyhow::ensure!(plane.len() == k * n, "decoder returned {} elements", plane.len());
    let mut inner = vec![0.0f64; n];
    for r in 0..n {
        let mut acc = 0.0f64;
        for c in 0..k {
            acc += plane[r * k + c] as f64 * x[c] as f64;
        }
        inner[r] = acc;
    }

    let (mut abs_sum, mut ref_sum, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
    for r in 0..n {
        let d = (got[r] as f64 - inner[r]).abs();
        abs_sum += d;
        ref_sum += inner[r].abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    let backward = abs_sum / ref_sum.max(1e-30);
    println!("device vs CPU: max_abs {max_abs:.3e}  backward_rel {backward:.3e}");
    anyhow::ensure!(backward <= 1e-5, "device and CPU disagree: {backward}");
    println!("PASS: a real K3 expert's {which} projection ran through the IQ1_S device kernel");
    Ok(())
}
