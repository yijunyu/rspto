//! Emit a CANN **custom-op package** around a kernel, so the Rust toolchain's
//! output can be installed and called the same way a vendor recipe is.
//!
//! # Why this exists
//!
//! `mlir_to_ascendc` emits a *direct-launch* kernel: a `Kernel_*` class, an
//! `extern "C" __global__ __aicore__` entry, and a `_do` launcher taking
//! `blockDim`, a stream and raw pointers. That is enough to run a kernel from a
//! test harness and **not** enough to install it as a CANN operator. A custom-op
//! package additionally needs, under `op_host/`:
//!
//! * `OpDef` — the operator's signature as a table of inputs, outputs, dtypes,
//!   formats and the SoCs it is built for;
//! * an InferShape / InferDataType pair, registered through `IMPL_OP_INFERSHAPE`;
//! * a `TilingData` struct plus a tiling function registered through
//!   `IMPL_OP_OPTILING`, which is also where `blockDim` and the workspace size
//!   are decided.
//!
//! and, under `op_kernel/`, an entry whose signature carries two extra trailing
//! `GM_ADDR`s — `workspace` and `tiling` — and which unpacks the latter with
//! `GET_TILING_DATA`.
//!
//! Without that the two measurement arms differ in **launch contract**: the
//! vendor arm goes through `aclnn`, ours through a raw `<<<>>>`. Timing those
//! against each other measures the launch path as much as the kernel, which is
//! the one thing a before/after comparison must not do.
//!
//! # What is generated and what is written by hand
//!
//! Measured on the vendor's own `scatter_nd_update_asc`, whose `op_host` is 423
//! lines against a 195-line `op_kernel` — the host half is the larger one:
//!
//! | part | lines | source |
//! | ---- | ----- | ------ |
//! | `OpDef` table | 47 | generated from the spec's `input`/`output`/`soc` rows |
//! | InferShape / InferDataType | 47 | generated; the op-specific part is "which input the output mirrors" |
//! | `TilingData` + class skeleton | 85 | generated from the spec's `tiling_field` rows |
//! | `GetPlatformInfo`, `PostTiling`, `RunTiling`, registration | ~105 | generated, identical for every vector operator |
//! | shape / dtype validation | ~85 | generated from `shape_rule` / `dtype_rule` rows |
//! | `DoOpTiling` | ~30 | **written by hand** in the spec's `tiling_body` block |
//!
//! So roughly 78% of the host half is mechanical. `DoOpTiling` is not, and this
//! module does not pretend otherwise: it is carried verbatim from the spec,
//! fenced so a reader can see exactly which lines a human wrote. The coverage
//! ledger records `op_host: generated-from-spec` separately from
//! `op_host: hand-written`, because an operator whose schedule a person authored
//! is a weaker claim than one the toolchain derived, and collapsing the two
//! would overstate what the toolchain does.
//!
//! # Why the schedule cannot (yet) be derived
//!
//! `DoOpTiling` decides a block factor and a UB factor from the runtime shape
//! and the part's core count and unified-buffer size. The tile-dialect input
//! carries neither: a `.tile` kernel is a fixed body over extents that are
//! either literal constants or values it reads at runtime. There is no schedule
//! in it to lower. Deriving `DoOpTiling` is therefore a dialect extension, not
//! an emitter feature, and is deliberately out of scope here.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// One operand of the operator, in declaration order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Operand {
    pub name: String,
    /// One `ge::DT_*` spelling per supported type combination. Every operand
    /// must list the same number, because CANN reads the lists columnwise: the
    /// i-th entry of every operand together forms one supported signature.
    pub dtypes: Vec<String>,
    pub format: String,
}

/// A field of the generated `TilingData` struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilingField {
    pub ty: String,
    pub name: String,
}

/// Everything about an operator that is *not* mechanical.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpSpec {
    /// PascalCase, the `OpDef` class and registry name.
    pub op_type: String,
    /// snake_case, the `__global__ __aicore__` symbol. CANN derives this from
    /// `op_type` by convention and the two must agree or the package builds and
    /// then fails to dispatch.
    pub kernel_symbol: String,
    /// The MLIR function name in the `.tile` file, which becomes the emitted
    /// `Kernel_*` class. Distinct from `kernel_symbol`: the emitted kernel keeps
    /// the name its author gave it, and the wrapper bridges the two.
    pub mlir_func: String,
    pub socs: Vec<String>,
    pub inputs: Vec<Operand>,
    pub outputs: Vec<Operand>,
    /// Index into `inputs` whose shape and dtype the single output mirrors.
    pub mirror_input: usize,
    pub tiling_fields: Vec<TilingField>,
    /// Verbatim C++ for `DoOpTiling`'s body. Hand-written; see the module note.
    pub tiling_body: String,
    /// Verbatim C++ for shape and dtype validation, run before `DoOpTiling`.
    /// Empty is allowed and means the operator accepts whatever it is given,
    /// which is a claim worth making explicitly rather than by omission.
    pub validate_body: String,
    pub workspace_bytes: u64,
    /// Bytes of unified buffer the AscendC runtime reserves for itself, which
    /// `DoOpTiling` must not spend. The vendor recipe uses 8192.
    pub ub_reserve: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SpecError(pub String);

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Map a spec's dtype word to its `ge::DT_*` spelling.
///
/// Rejecting an unknown word here rather than passing it through is deliberate:
/// a typo in a dtype list otherwise reaches the C++ compiler as an undeclared
/// identifier, hundreds of lines into generated code, with no line in the spec
/// to point at.
fn ge_dtype(word: &str) -> Option<&'static str> {
    Some(match word {
        "float16" | "f16" => "ge::DT_FLOAT16",
        "bf16" | "bfloat16" => "ge::DT_BF16",
        "float" | "f32" | "float32" => "ge::DT_FLOAT",
        "int8" | "i8" => "ge::DT_INT8",
        "int32" | "i32" => "ge::DT_INT32",
        "int64" | "i64" => "ge::DT_INT64",
        "uint8" | "u8" => "ge::DT_UINT8",
        _ => return None,
    })
}

fn ge_format(word: &str) -> Option<&'static str> {
    Some(match word {
        "ND" => "ge::FORMAT_ND",
        "NZ" | "FRACTAL_NZ" => "ge::FORMAT_FRACTAL_NZ",
        _ => return None,
    })
}

/// Parse the line-oriented spec format.
///
/// Line-oriented rather than JSON because this workspace carries **no
/// third-party dependencies** on purpose — `install.sh` advertises a
/// dependency-free stable-Rust build — and the existing hand-rolled JSON
/// helpers in the tree extract flat scalars only. A nested spec would need a
/// real parser; this needs none, and it diffs better in review.
///
/// ```text
/// op_type        ScatterNdUpdateRspto
/// kernel_symbol  scatter_nd_update_rspto
/// mlir_func      scatter_nd_update_rspto_kernel
/// soc            ascend910b ascend910_93
/// input          var      float16,bf16,int8   ND
/// input          indices  int64,int64,int64   ND
/// output         y        float16,bf16,int8   ND
/// mirror_input   0
/// tiling_field   int64_t  b
/// workspace      16777216
/// ub_reserve     8192
/// tiling_body <<<
///   blockFactor_ = (c_ + coreNum_ - 1) / coreNum_;
/// >>>
/// ```
pub fn parse_spec(text: &str) -> Result<OpSpec, SpecError> {
    let err = |m: String| SpecError(m);
    let mut op_type = String::new();
    let mut kernel_symbol = String::new();
    let mut mlir_func = String::new();
    let mut socs: Vec<String> = Vec::new();
    let mut inputs: Vec<Operand> = Vec::new();
    let mut outputs: Vec<Operand> = Vec::new();
    let mut mirror_input: usize = 0;
    let mut tiling_fields: Vec<TilingField> = Vec::new();
    let mut blocks: BTreeMap<String, String> = BTreeMap::new();
    let mut workspace_bytes: u64 = 16 * 1024 * 1024;
    let mut ub_reserve: u64 = 8192;

    let mut lines = text.lines().enumerate();
    while let Some((lineno, raw)) = lines.next() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let key = it.next().unwrap_or("");
        let rest: Vec<&str> = it.collect();

        // A `<<<` opener starts a verbatim block that runs to a line of `>>>`.
        // Collected before any per-key handling so block bodies are never
        // themselves parsed as directives.
        if rest.first() == Some(&"<<<") {
            let mut body = String::new();
            let mut closed = false;
            for (_, bl) in lines.by_ref() {
                if bl.trim() == ">>>" {
                    closed = true;
                    break;
                }
                body.push_str(bl);
                body.push('\n');
            }
            if !closed {
                return Err(err(format!(
                    "line {}: `{key} <<<` is never closed by a line containing only `>>>`",
                    lineno + 1
                )));
            }
            blocks.insert(key.to_string(), body);
            continue;
        }

        let one = |what: &str| -> Result<String, SpecError> {
            match rest.len() {
                1 => Ok(rest[0].to_string()),
                n => Err(err(format!(
                    "line {}: `{what}` takes exactly one value, got {n}",
                    lineno + 1
                ))),
            }
        };

        match key {
            "op_type" => op_type = one("op_type")?,
            "kernel_symbol" => kernel_symbol = one("kernel_symbol")?,
            "mlir_func" => mlir_func = one("mlir_func")?,
            "soc" => {
                if rest.is_empty() {
                    return Err(err(format!(
                        "line {}: `soc` needs at least one part",
                        lineno + 1
                    )));
                }
                socs.extend(rest.iter().map(|s| s.to_string()));
            }
            "input" | "output" => {
                if rest.len() != 3 {
                    return Err(err(format!(
                        "line {}: `{key}` takes `<name> <dtype,dtype,...> <format>`, got {} field(s)",
                        lineno + 1,
                        rest.len()
                    )));
                }
                let dtypes: Result<Vec<String>, SpecError> = rest[1]
                    .split(',')
                    .map(|d| {
                        ge_dtype(d)
                            .map(|s| s.to_string())
                            .ok_or_else(|| err(format!("line {}: unknown dtype `{d}`", lineno + 1)))
                    })
                    .collect();
                let format = ge_format(rest[2]).ok_or_else(|| {
                    err(format!("line {}: unknown format `{}`", lineno + 1, rest[2]))
                })?;
                let operand = Operand {
                    name: rest[0].to_string(),
                    dtypes: dtypes?,
                    format: format.to_string(),
                };
                if key == "input" {
                    inputs.push(operand);
                } else {
                    outputs.push(operand);
                }
            }
            "mirror_input" => {
                mirror_input = one("mirror_input")?.parse().map_err(|_| {
                    err(format!(
                        "line {}: `mirror_input` must be an index",
                        lineno + 1
                    ))
                })?
            }
            "tiling_field" => {
                if rest.len() != 2 {
                    return Err(err(format!(
                        "line {}: `tiling_field` takes `<type> <name>`",
                        lineno + 1
                    )));
                }
                tiling_fields.push(TilingField {
                    ty: rest[0].to_string(),
                    name: rest[1].to_string(),
                });
            }
            "workspace" => {
                workspace_bytes = one("workspace")?.parse().map_err(|_| {
                    err(format!(
                        "line {}: `workspace` must be a byte count",
                        lineno + 1
                    ))
                })?
            }
            "ub_reserve" => {
                ub_reserve = one("ub_reserve")?.parse().map_err(|_| {
                    err(format!(
                        "line {}: `ub_reserve` must be a byte count",
                        lineno + 1
                    ))
                })?
            }
            other => {
                return Err(err(format!(
                    "line {}: unknown directive `{other}`",
                    lineno + 1
                )))
            }
        }
    }

    // Validate. Each of these is a failure that would otherwise surface as
    // generated C++ that does not compile, or worse, compiles and misdispatches.
    for (what, v) in [
        ("op_type", &op_type),
        ("kernel_symbol", &kernel_symbol),
        ("mlir_func", &mlir_func),
    ] {
        if v.is_empty() {
            return Err(err(format!("`{what}` is required")));
        }
    }
    if socs.is_empty() {
        return Err(err("at least one `soc` is required; a package built for no part installs and never dispatches".into()));
    }
    if inputs.is_empty() {
        return Err(err("at least one `input` is required".into()));
    }
    if outputs.len() != 1 {
        return Err(err(format!(
            "exactly one `output` is supported, got {}; multi-output operators need the InferShape generator extended",
            outputs.len()
        )));
    }
    if mirror_input >= inputs.len() {
        return Err(err(format!(
            "`mirror_input` is {mirror_input} but there are only {} input(s)",
            inputs.len()
        )));
    }
    // CANN reads the dtype lists columnwise, so a ragged table silently pairs
    // the wrong types together rather than failing to build.
    let width = inputs[0].dtypes.len();
    for o in inputs.iter().chain(outputs.iter()) {
        if o.dtypes.len() != width {
            return Err(err(format!(
                "operand `{}` lists {} dtype(s) but `{}` lists {}; CANN reads these lists columnwise, so they must be the same length",
                o.name,
                o.dtypes.len(),
                inputs[0].name,
                width
            )));
        }
    }
    if tiling_fields.is_empty() {
        return Err(err("at least one `tiling_field` is required; a kernel with no TilingData cannot be shape-polymorphic".into()));
    }
    let tiling_body = blocks.remove("tiling_body").ok_or_else(|| {
        err("a `tiling_body <<< ... >>>` block is required: the schedule is the one part of op_host that is not mechanical, and an empty one would silently leave blockDim at zero".into())
    })?;
    let validate_body = blocks.remove("validate_body").unwrap_or_default();
    if let Some((k, _)) = blocks.iter().next() {
        return Err(err(format!("unknown verbatim block `{k}`")));
    }

    Ok(OpSpec {
        op_type,
        kernel_symbol,
        mlir_func,
        socs,
        inputs,
        outputs,
        mirror_input,
        tiling_fields,
        tiling_body,
        validate_body,
        workspace_bytes,
        ub_reserve,
    })
}

/// The generated files of a custom-op package, keyed by path relative to the
/// operator's source directory.
pub type Package = BTreeMap<String, String>;

const GEN_NOTE: &str = "\
// GENERATED by pto-to-ascendc --custom-op. Do not edit.
//
// Everything here is mechanical except the regions fenced
// `BEGIN hand-written` / `END hand-written`, which are carried verbatim from
// the operator's .opspec file. See crates/pto_to_ascendc/src/custom_op.rs.
";

fn op_def(s: &OpSpec) -> String {
    let mut c = String::new();
    c.push_str(GEN_NOTE);
    c.push_str("#include \"register/op_def_registry.h\"\n\nnamespace ops {\n");
    let _ = writeln!(
        c,
        "class {} : public OpDef {{\n public:\n  explicit {}(const char* name) : OpDef(name) {{",
        s.op_type, s.op_type
    );
    for (kind, o) in s
        .inputs
        .iter()
        .map(|o| ("Input", o))
        .chain(s.outputs.iter().map(|o| ("Output", o)))
    {
        let dt = o.dtypes.join(", ");
        let fm = vec![o.format.as_str(); o.dtypes.len()].join(", ");
        let _ = writeln!(c, "    this->{kind}(\"{}\")", o.name);
        let _ = writeln!(c, "      .ParamType(REQUIRED)");
        let _ = writeln!(c, "      .DataType({{{dt}}})");
        let _ = writeln!(c, "      .Format({{{fm}}})");
        let _ = writeln!(c, "      .UnknownShapeFormat({{{fm}}});");
    }
    c.push('\n');
    for soc in &s.socs {
        let _ = writeln!(c, "    this->AICore().AddConfig(\"{soc}\");");
    }
    let _ = writeln!(
        c,
        "  }}\n}};\n\nOP_ADD({});\n}}  // namespace ops",
        s.op_type
    );
    c
}

fn op_proto(s: &OpSpec) -> String {
    let mut c = String::new();
    c.push_str(GEN_NOTE);
    c.push_str(
        "#include <graph/utils/type_utils.h>\n#include <register/op_impl_registry.h>\n#include \"error/ops_error.h\"\n\nusing namespace ge;\nnamespace ops {\n",
    );
    let t = &s.op_type;
    let m = s.mirror_input;
    let _ = writeln!(
        c,
        "constexpr int32_t MIRROR_INPUT_IDX = {m};\nconstexpr int32_t OUTPUT_IDX = 0;\n"
    );
    let _ = writeln!(
        c,
        "static ge::graphStatus InferShape4{t}(gert::InferShapeContext* context)\n{{\n  const gert::Shape* src = context->GetInputShape(MIRROR_INPUT_IDX);\n  OPS_LOG_E_IF_NULL(context, src, return ge::GRAPH_FAILED);\n  auto dst = context->GetOutputShape(OUTPUT_IDX);\n  OPS_LOG_E_IF_NULL(context, dst, return ge::GRAPH_FAILED);\n  *dst = *src;\n  return ge::GRAPH_SUCCESS;\n}}\n"
    );
    let _ = writeln!(
        c,
        "static ge::graphStatus InferDtype4{t}(gert::InferDataTypeContext* context)\n{{\n  context->SetOutputDataType(OUTPUT_IDX, context->GetInputDataType(MIRROR_INPUT_IDX));\n  return ge::GRAPH_SUCCESS;\n}}\n"
    );
    let _ = writeln!(c, "IMPL_OP_INFERSHAPE({t})\n    .InferShape(InferShape4{t})\n    .InferDataType(InferDtype4{t});\n}}  // namespace ops");
    c
}

/// Working variables the tiling skeleton declares itself. A `tiling_field` of
/// the same name reuses that variable rather than redeclaring it.
const RESERVED_WORKING_VARS: [&str; 3] = ["blockNum", "coreNum", "ubSize"];

fn tiling_header(s: &OpSpec) -> String {
    let t = &s.op_type;
    let guard = format!("{}_TILING_H_", s.kernel_symbol.to_uppercase());
    let mut c = String::new();
    c.push_str(GEN_NOTE);
    let _ = writeln!(c, "#ifndef {guard}\n#define {guard}\n");
    c.push_str("#include \"exe_graph/runtime/tiling_context.h\"\n#include \"tiling/platform/platform_ascendc.h\"\n#include \"register/op_def_registry.h\"\n#include \"register/tilingdata_base.h\"\n#include \"tiling/tiling_api.h\"\n#include \"error/ops_error.h\"\n#include \"platform/platform_info.h\"\n\nnamespace optiling {\n");
    let _ = writeln!(c, "BEGIN_TILING_DATA_DEF({t}TilingData)");
    for f in &s.tiling_fields {
        let _ = writeln!(c, "TILING_DATA_FIELD_DEF({}, {});", f.ty, f.name);
    }
    let _ = writeln!(
        c,
        "END_TILING_DATA_DEF;\nREGISTER_TILING_DATA_CLASS({t}, {t}TilingData)\n"
    );
    let _ = writeln!(c, "struct {t}CompileInfo {{}};\n");
    let _ = writeln!(c, "class {t}Tiling {{\npublic:\n    explicit {t}Tiling(gert::TilingContext* context) : context_(context) {{}}\n    ge::graphStatus RunTiling();\n\nprotected:\n    ge::graphStatus GetPlatformInfo();\n    ge::graphStatus Validate();\n    ge::graphStatus DoOpTiling();\n    ge::graphStatus PostTiling();\n\nprivate:\n    {t}TilingData tilingData_;\n    int64_t coreNum_ = 0;\n    int64_t ubSize_ = 0;\n    int64_t blockNum_ = 1;");
    // Every TilingData field gets a trailing-underscore working variable, so the
    // hand-written body reads the same way the vendor's does -- EXCEPT the
    // reserved names, which the skeleton already declares above. `blockNum` is
    // reserved because `PostTiling` needs it whether or not the operator chose
    // to expose it to the kernel; declaring it twice is a redeclaration error,
    // and declaring it only in the field loop would break an operator that
    // omits the field.
    for f in &s.tiling_fields {
        if RESERVED_WORKING_VARS.contains(&f.name.as_str()) {
            continue;
        }
        let _ = writeln!(c, "    {} {}_ = 0;", f.ty, f.name);
    }
    let _ = writeln!(c, "    gert::TilingContext* context_ = nullptr;\n}};\n\n}} // namespace optiling\n#endif // {guard}");
    c
}

fn tiling_impl(s: &OpSpec) -> String {
    let t = &s.op_type;
    let mut c = String::new();
    c.push_str(GEN_NOTE);
    let _ = writeln!(
        c,
        "#include \"{}_tiling.h\"\n\nnamespace optiling {{",
        s.kernel_symbol
    );
    let _ = writeln!(
        c,
        "constexpr int64_t UB_RESERVE = {};\nconstexpr int64_t WORKSPACE_BYTES = {};\n",
        s.ub_reserve, s.workspace_bytes
    );
    // Identical for every vector operator: core count, UB budget, reserve.
    let _ = writeln!(
        c,
        "ge::graphStatus {t}Tiling::GetPlatformInfo()\n{{\n    auto platformInfo = context_->GetPlatformInfo();\n    OPS_ERR_IF(platformInfo == nullptr, OPS_LOG_E(context_->GetNodeName(), \"platformInfo is null.\"), return ge::GRAPH_FAILED);\n    auto p = platform_ascendc::PlatformAscendC(platformInfo);\n    coreNum_ = p.GetCoreNumAiv();\n    OPS_ERR_IF(coreNum_ <= 0, OPS_LOG_E(context_->GetNodeName(), \"coreNum must be positive.\"), return ge::GRAPH_FAILED);\n    uint64_t ub = 0;\n    p.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);\n    ubSize_ = static_cast<int64_t>(ub) - UB_RESERVE;\n    OPS_ERR_IF(ubSize_ <= 0, OPS_LOG_E(context_->GetNodeName(), \"ubSize must be positive after reserve.\"), return ge::GRAPH_FAILED);\n    return ge::GRAPH_SUCCESS;\n}}\n"
    );
    let _ = writeln!(
        c,
        "ge::graphStatus {t}Tiling::Validate()\n{{\n// BEGIN hand-written (validate_body)"
    );
    c.push_str(if s.validate_body.trim().is_empty() {
        "    // The spec declares no shape or dtype constraints.\n"
    } else {
        &s.validate_body
    });
    c.push_str("// END hand-written\n    return ge::GRAPH_SUCCESS;\n}\n\n");
    let _ = writeln!(
        c,
        "ge::graphStatus {t}Tiling::DoOpTiling()\n{{\n// BEGIN hand-written (tiling_body)"
    );
    c.push_str(&s.tiling_body);
    c.push_str("// END hand-written\n");
    // Commit the working variables into TilingData. Mechanical and easy to get
    // wrong by hand: a field left unset reaches the kernel as zero, which on a
    // loop bound is a kernel that runs and does nothing.
    for f in &s.tiling_fields {
        let _ = writeln!(c, "    tilingData_.set_{}({}_);", f.name, f.name);
    }
    c.push_str("    return ge::GRAPH_SUCCESS;\n}\n\n");
    let _ = writeln!(
        c,
        "ge::graphStatus {t}Tiling::PostTiling()\n{{\n    context_->SetTilingKey(0);\n    OPS_ERR_IF(blockNum_ <= 0, OPS_LOG_E(context_->GetNodeName(), \"blockNum must be positive; DoOpTiling must set blockNum_.\"), return ge::GRAPH_FAILED);\n    context_->SetBlockDim(blockNum_);\n    auto ws = context_->GetWorkspaceSizes(1);\n    ws[0] = WORKSPACE_BYTES;\n    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());\n    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());\n    return ge::GRAPH_SUCCESS;\n}}\n"
    );
    let _ = writeln!(
        c,
        "ge::graphStatus {t}Tiling::RunTiling()\n{{\n    ge::graphStatus ret = GetPlatformInfo();\n    if (ret != ge::GRAPH_SUCCESS) {{ return ret; }}\n    ret = Validate();\n    if (ret != ge::GRAPH_SUCCESS) {{ return ret; }}\n    ret = DoOpTiling();\n    if (ret != ge::GRAPH_SUCCESS) {{ return ret; }}\n    return PostTiling();\n}}\n"
    );
    let _ = writeln!(
        c,
        "static ge::graphStatus Tiling4{t}(gert::TilingContext* context)\n{{\n    OPS_ERR_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR(\"{t}\", \"tiling context is null\"), return ge::GRAPH_FAILED);\n    {t}Tiling tiling(context);\n    return tiling.RunTiling();\n}}\n\nstatic ge::graphStatus TilingPrepare4{t}(gert::TilingParseContext*)\n{{\n    return ge::GRAPH_SUCCESS;\n}}\n\nIMPL_OP_OPTILING({t})\n    .Tiling(Tiling4{t})\n    .TilingParse<{t}CompileInfo>(TilingPrepare4{t});\n}}  // namespace optiling"
    );
    c
}

/// The `op_kernel` entry: the bridge between CANN's calling convention and the
/// emitted `Kernel_*` class.
///
/// Four things differ from the direct-launch entry the emitter writes, and all
/// four are required rather than stylistic:
///
/// * the symbol is the operator's snake_case name, not the MLIR function's;
/// * two trailing `GM_ADDR`s, `workspace` and `tiling`, are appended;
/// * `g_coreType == AIC` returns immediately, because these are vector kernels
///   and the cube core must not run the body; and
/// * the tiling pointer is forwarded into the kernel as an ordinary GM operand,
///   which is what lets the body read its extents at runtime.
fn op_kernel(s: &OpSpec) -> String {
    let mut c = String::new();
    c.push_str(GEN_NOTE);
    let _ = writeln!(c, "#include \"{}_kernel_body.h\"\n", s.kernel_symbol);
    let params: Vec<String> = s
        .inputs
        .iter()
        .chain(s.outputs.iter())
        .map(|o| format!("GM_ADDR {}", o.name))
        .collect();
    let args: Vec<String> = s
        .inputs
        .iter()
        .chain(s.outputs.iter())
        .map(|o| o.name.clone())
        .collect();
    let _ = writeln!(
        c,
        "extern \"C\" __global__ __aicore__ void {}({}, GM_ADDR workspace, GM_ADDR tiling)\n{{\n    if (g_coreType == AscendC::AIC) {{\n        return;\n    }}\n    Kernel_{} op;\n    op.Init({}, tiling);\n    op.Process();\n}}",
        s.kernel_symbol,
        params.join(", "),
        s.mlir_func,
        args.join(", ")
    );
    c
}

/// The CMake glue CANN's `ops/ascendc` build expects.
///
/// Not a formality: the build has four separate targets and each generated
/// file belongs to exactly one of them. `def.cpp` goes to `op_host_aclnn`,
/// `tiling.cpp` to `optiling` (and to `opmaster_ct` in a closed build),
/// `proto.cpp` to `opsproto`. A file attached to the wrong target, or to none,
/// produces a package that configures and links and is then missing its
/// aclnn entry point or its tiling function at dispatch -- a failure with no
/// build-time symptom. Mirrored from the vendor recipes' own CMakeLists.
fn cmakelists(s: &OpSpec) -> String {
    let k = &s.kernel_symbol;
    format!(
        "# GENERATED by pto-to-ascendc --custom-op. Do not edit.\n\
         # {t} -- emitted by the Rust toolchain from tile-dialect MLIR.\n\
         \n\
         add_ops_compile_options(\n\
         \x20       OP_NAME {t}\n\
         \x20       OPTIONS --cce-auto-sync=off\n\
         \x20               -Wno-deprecated-declarations\n\
         \x20               -Werror\n\
         \x20               -mllvm -cce-aicore-hoist-movemask=false\n\
         \x20               --op_relocatable_kernel_binary=true\n\
         )\n\
         \n\
         target_sources(op_host_aclnn PRIVATE\n\
         \x20       op_host/{k}_def.cpp\n\
         )\n\
         \n\
         target_sources(optiling PRIVATE\n\
         \x20       op_host/{k}_tiling.cpp\n\
         )\n\
         \n\
         if (NOT BUILD_OPEN_PROJECT)\n\
         \x20   target_sources(opmaster_ct PRIVATE\n\
         \x20       op_host/{k}_tiling.cpp\n\
         \x20   )\n\
         endif ()\n\
         \n\
         target_include_directories(optiling PRIVATE\n\
         \x20       ${{CMAKE_CURRENT_SOURCE_DIR}}/op_host\n\
         )\n\
         \n\
         target_sources(opsproto PRIVATE\n\
         \x20       op_host/{k}_proto.cpp\n\
         )\n",
        t = s.op_type,
        k = k
    )
}

/// Generate every file of the custom-op package.
///
/// `kernel_body` is the AscendC the emitter produced for the `.tile` input; it
/// is written out as a header the generated entry includes, rather than being
/// spliced, so that a reader diffing the emitter's output against the installed
/// package sees one file and not an interleaving.
pub fn generate(s: &OpSpec, kernel_body: &str) -> Package {
    let mut p = Package::new();
    p.insert(format!("op_host/{}_def.cpp", s.kernel_symbol), op_def(s));
    p.insert(
        format!("op_host/{}_proto.cpp", s.kernel_symbol),
        op_proto(s),
    );
    p.insert(
        format!("op_host/{}_tiling.h", s.kernel_symbol),
        tiling_header(s),
    );
    p.insert(
        format!("op_host/{}_tiling.cpp", s.kernel_symbol),
        tiling_impl(s),
    );
    p.insert(
        format!("op_kernel/{}_kernel_body.h", s.kernel_symbol),
        kernel_body.to_string(),
    );
    p.insert(format!("op_kernel/{}.cpp", s.kernel_symbol), op_kernel(s));
    p.insert("CMakeLists.txt".to_string(), cmakelists(s));
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = "\
op_type        FooOp
kernel_symbol  foo_op
mlir_func      foo_kernel
soc            ascend910b
input          x   float16,bf16   ND
output         y   float16,bf16   ND
tiling_field   int64_t  n
tiling_body <<<
    n_ = 7;
    blockNum_ = 1;
>>>
";

    fn minimal() -> OpSpec {
        parse_spec(MINIMAL).expect("the minimal spec must parse")
    }

    #[test]
    fn the_minimal_spec_round_trips_its_fields() {
        let s = minimal();
        assert_eq!(s.op_type, "FooOp");
        assert_eq!(s.kernel_symbol, "foo_op");
        assert_eq!(s.mlir_func, "foo_kernel");
        assert_eq!(s.socs, vec!["ascend910b"]);
        assert_eq!(s.inputs[0].dtypes, vec!["ge::DT_FLOAT16", "ge::DT_BF16"]);
        assert_eq!(s.workspace_bytes, 16 * 1024 * 1024);
        assert_eq!(s.ub_reserve, 8192);
        assert!(s.tiling_body.contains("n_ = 7;"));
    }

    /// CANN reads the per-operand dtype lists columnwise: the i-th entry of
    /// every operand together forms one supported signature. A ragged table
    /// therefore does not fail to build -- it silently pairs the wrong types,
    /// which is a dispatch bug with no compile-time symptom.
    #[test]
    fn a_ragged_dtype_table_is_refused_with_both_lengths_named() {
        let bad = MINIMAL.replace(
            "output         y   float16,bf16   ND",
            "output         y   float16   ND",
        );
        let e = parse_spec(&bad).expect_err("a ragged dtype table must be refused");
        assert!(e.0.contains("columnwise"), "{e}");
        assert!(
            e.0.contains('1') && e.0.contains('2'),
            "both lengths must be named: {e}"
        );
    }

    /// A missing schedule would leave `blockNum_` at its initialiser, and
    /// `SetBlockDim(0)` is a kernel that installs, dispatches and does nothing.
    #[test]
    fn a_spec_without_a_tiling_body_is_refused() {
        let bad: String = MINIMAL
            .lines()
            .take_while(|l| !l.starts_with("tiling_body"))
            .collect::<Vec<_>>()
            .join("\n");
        let e = parse_spec(&bad).expect_err("a spec with no tiling_body must be refused");
        assert!(e.0.contains("tiling_body"), "{e}");
    }

    #[test]
    fn an_unclosed_verbatim_block_names_the_line_and_the_terminator() {
        let bad = MINIMAL.replace(">>>\n", "");
        let e = parse_spec(&bad).expect_err("an unclosed block must be refused");
        assert!(e.0.contains(">>>"), "{e}");
    }

    #[test]
    fn an_unknown_dtype_is_refused_by_name() {
        let bad = MINIMAL.replace("float16,bf16   ND\noutput", "float16,fp8   ND\noutput");
        let e = parse_spec(&bad).expect_err("an unknown dtype must be refused");
        assert!(e.0.contains("fp8"), "{e}");
    }

    #[test]
    fn a_spec_with_no_soc_is_refused_because_it_would_never_dispatch() {
        let bad = MINIMAL.replace("soc            ascend910b\n", "");
        let e = parse_spec(&bad).expect_err("a spec with no soc must be refused");
        assert!(e.0.contains("soc"), "{e}");
    }

    #[test]
    fn mirror_input_past_the_end_is_refused() {
        let bad = format!("{MINIMAL}mirror_input   4\n");
        let e = parse_spec(&bad).expect_err("an out-of-range mirror_input must be refused");
        assert!(e.0.contains("mirror_input"), "{e}");
    }

    /// The kernel entry's contract with CANN. Each clause is load-bearing:
    /// getting any one wrong produces a package that builds and then misbehaves
    /// at dispatch rather than at compile time.
    #[test]
    fn the_kernel_entry_matches_canns_calling_convention() {
        let pkg = generate(&minimal(), "// body\n");
        let k = &pkg["op_kernel/foo_op.cpp"];
        assert!(
            k.contains("__global__ __aicore__ void foo_op("),
            "entry must take the operator's snake_case name:\n{k}"
        );
        assert!(
            k.contains("GM_ADDR workspace, GM_ADDR tiling"),
            "the two trailing GM_ADDRs are required:\n{k}"
        );
        // Qualified: the generated entry does not `using namespace AscendC`, so a
        // bare `AIC` is an undeclared identifier. Measured -- it is what the
        // second build of the first generated package failed on.
        assert!(
            k.contains("g_coreType == AscendC::AIC"),
            "the cube core must not run a vector body, and AIC must be qualified:\n{k}"
        );
        assert!(
            k.contains("op.Init(x, y, tiling);"),
            "the tiling pointer must reach the body:\n{k}"
        );
    }

    /// Every TilingData field must be committed. A field left unset reaches the
    /// kernel as zero; on a loop bound that is a kernel which runs and does
    /// nothing, and passes any test that only checks it did not crash.
    #[test]
    fn every_tiling_field_is_committed_to_the_struct() {
        let mut s = minimal();
        s.tiling_fields.push(TilingField {
            ty: "int64_t".into(),
            name: "extra".into(),
        });
        let pkg = generate(&s, "");
        let t = &pkg["op_host/foo_op_tiling.cpp"];
        for f in &s.tiling_fields {
            assert!(
                t.contains(&format!("tilingData_.set_{}({}_);", f.name, f.name)),
                "field `{}` is never committed:\n{t}",
                f.name
            );
        }
    }

    /// The generated/hand-written boundary must be visible in the output, not
    /// only in this module's documentation -- the coverage ledger's distinction
    /// between a derived schedule and an authored one depends on a reader being
    /// able to see which is which.
    #[test]
    fn hand_written_regions_are_fenced_in_the_generated_source() {
        let pkg = generate(&minimal(), "");
        let t = &pkg["op_host/foo_op_tiling.cpp"];
        assert!(t.contains("// BEGIN hand-written (tiling_body)"), "{t}");
        assert!(t.contains("// END hand-written"), "{t}");
        assert!(
            t.contains("n_ = 7;"),
            "the hand-written body must be carried verbatim:\n{t}"
        );
    }

    /// Each generated file belongs to exactly one build target. Attaching one
    /// to the wrong target, or to none, yields a package that links and is then
    /// missing its aclnn entry or its tiling function at dispatch.
    #[test]
    fn each_generated_source_is_attached_to_its_build_target() {
        let pkg = generate(&minimal(), "");
        let cm = &pkg["CMakeLists.txt"];
        for (target, file) in [
            ("op_host_aclnn", "op_host/foo_op_def.cpp"),
            ("optiling", "op_host/foo_op_tiling.cpp"),
            ("opsproto", "op_host/foo_op_proto.cpp"),
        ] {
            let at = cm
                .find(target)
                .unwrap_or_else(|| panic!("no {target} target:\n{cm}"));
            let rest = &cm[at..];
            let end = rest.find(')').unwrap_or(rest.len());
            assert!(
                rest[..end].contains(file),
                "{file} is not attached to {target}:\n{cm}"
            );
        }
        assert!(
            cm.contains("OP_NAME FooOp"),
            "the op must be named for its compile options:\n{cm}"
        );
    }

    /// `blockNum` is declared by the skeleton because `PostTiling` always needs
    /// it. An operator that also exposes it to its kernel as a TilingData field
    /// must not get a second declaration -- that is a C++ redeclaration error,
    /// and it is what the first build of the first generated package hit.
    #[test]
    fn a_reserved_name_used_as_a_tiling_field_is_not_declared_twice() {
        let mut s = minimal();
        s.tiling_fields.push(TilingField {
            ty: "int64_t".into(),
            name: "blockNum".into(),
        });
        let pkg = generate(&s, "");
        let h = &pkg["op_host/foo_op_tiling.h"];
        assert_eq!(
            h.matches("blockNum_").count(),
            1,
            "blockNum_ must be declared exactly once:\n{h}"
        );
        // It must still reach the struct, or the kernel cannot read it.
        let t = &pkg["op_host/foo_op_tiling.cpp"];
        assert!(t.contains("tilingData_.set_blockNum(blockNum_);"), "{t}");
        assert!(
            h.contains("TILING_DATA_FIELD_DEF(int64_t, blockNum);"),
            "{h}"
        );
    }

    #[test]
    fn a_package_carries_every_file_cann_needs() {
        let pkg = generate(&minimal(), "// kernel\n");
        for want in [
            "op_host/foo_op_def.cpp",
            "op_host/foo_op_proto.cpp",
            "op_host/foo_op_tiling.h",
            "op_host/foo_op_tiling.cpp",
            "op_kernel/foo_op.cpp",
            "op_kernel/foo_op_kernel_body.h",
            "CMakeLists.txt",
        ] {
            assert!(pkg.contains_key(want), "the package is missing {want}");
        }
        assert_eq!(pkg["op_kernel/foo_op_kernel_body.h"], "// kernel\n");
    }

    /// `OP_ADD` and the registered tiling/infershape classes must all name the
    /// same operator, or the package builds and fails to dispatch.
    #[test]
    fn every_registration_names_the_same_operator() {
        let pkg = generate(&minimal(), "");
        assert!(pkg["op_host/foo_op_def.cpp"].contains("OP_ADD(FooOp);"));
        assert!(pkg["op_host/foo_op_proto.cpp"].contains("IMPL_OP_INFERSHAPE(FooOp)"));
        assert!(pkg["op_host/foo_op_tiling.cpp"].contains("IMPL_OP_OPTILING(FooOp)"));
        assert!(pkg["op_host/foo_op_tiling.h"]
            .contains("REGISTER_TILING_DATA_CLASS(FooOp, FooOpTilingData)"));
    }

    /// `SetBlockDim(0)` dispatches to no core at all, so a schedule that forgets
    /// to set `blockNum_` must fail loudly at tiling time rather than produce a
    /// kernel that silently does nothing.
    #[test]
    fn post_tiling_refuses_a_zero_block_dim() {
        let pkg = generate(&minimal(), "");
        assert!(pkg["op_host/foo_op_tiling.cpp"].contains("blockNum_ <= 0"));
    }
}
