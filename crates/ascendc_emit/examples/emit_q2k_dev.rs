//! Emit the two deployed Q2_K device-decode kernels as AscendC C++.
//!
//! This exists because the step from \`examples/q2k_matvec/tile/*.tile\` to the
//! \`.cpp\` the device harness compiles had no recorded command, and round 390 had to
//! rediscover it. The \`.tile\` files hold the matvec call only; the deployed kernels also
//! carry a \`__tile_store_at_f32\`, which is what gives the result a GM destination and
//! what the row partition's sliced store is emitted by. So the MLIR is spelled out here
//! rather than read from the \`.tile\`, and the two must be kept in step.
//!
//!     cargo run -p ascendc_emit --example emit_q2k_dev -- <out_dir>
//!
//! writes \`q2k_gate_up_1x2048_k4096.cpp\` and \`q2k_down_1x4096_k2048.cpp\` there.

use ascendc_emit::mlir_to_cpp::convert_mlir_to_cpp;

/// The 910B2 unified buffer, the same figure the emitter tests pass.
const UB_910B: usize = 192 * 1024;

fn mlir(name: &str, n: i32, k: i32) -> String {
    format!(
        r#"module {{
  llvm.func @{name}(%w: !llvm.ptr<1>, %x: !llvm.ptr<1>, %y: !llvm.ptr<1>) attributes {{hacc.entry}} {{
    %k = llvm.mlir.constant({k} : i32) : i32
    %n = llvm.mlir.constant({n} : i32) : i32
    %z = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %r = llvm.call @__tile_matvec_q2k_dev_f32(%w, %x, %n, %k) : (!llvm.ptr<1>, !llvm.ptr<1>, i32, i32) -> i32
    %s = llvm.call @__tile_store_at_f32(%y, %r, %z, %one, %n) : (!llvm.ptr<1>, i32, i32, i32, i32) -> i32
    llvm.return
  }}
}}
"#
    )
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    for (name, n, k) in [
        ("q2k_gate_up_1x2048_k4096", 2048, 4096),
        ("q2k_down_1x4096_k2048", 4096, 2048),
    ] {
        let out = convert_mlir_to_cpp(&mlir(name, n, k), UB_910B)
            .unwrap_or_else(|e| panic!("{name} did not emit: {e}"));
        let path = format!("{dir}/{name}.cpp");
        std::fs::write(&path, &out.source).unwrap_or_else(|e| panic!("cannot write {path}: {e}"));
        eprintln!("{path}: {} bytes", out.source.len());
    }
}
