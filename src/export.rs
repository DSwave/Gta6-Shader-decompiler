use serde::{Deserialize, Serialize};

use crate::analysis::ShaderAnalysis;
use crate::backend::BackendCompatibilityReport;
use crate::container::metadata::{DxbcMetadata, RootParamInfo, SignatureElement};
use crate::container::{ShaderBackend, stage_short};
use crate::decompiler::SourceLineSpan;
use crate::ir::{MemoryDependency, ValueMeta};
use crate::isa::coverage::{OpcodeSemantics, describe_instruction};
use crate::pipeline::DecompiledShader;
use crate::raytracing::RayTracingAnalysis;
use crate::validation::VerificationStatus;
use crate::xbox::XboxAnalysis;

pub const SCHEMA_VERSION: &str = "1.0.0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonInstructionItem {
    pub offset: usize,
    pub dwords: usize,
    pub text: String,
    pub semantics: OpcodeSemantics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonCfgEdge {
    pub to: usize,
    pub kind: String,
    pub is_backedge: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonCfgBlock {
    pub id: usize,
    pub start_offset: usize,
    pub end_offset: usize,
    pub preds: Vec<usize>,
    pub succs: Vec<JsonCfgEdge>,
    pub branch_cond: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonResources {
    pub root_params: Vec<RootParamInfo>,
    pub inputs: Vec<SignatureElement>,
    pub outputs: Vec<SignatureElement>,
    pub prim_outputs: Vec<SignatureElement>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonHlslBundle {
    pub exact: String,
    pub readable: String,
    pub recompilable: String,
    pub unsupported_for_dxc: Vec<String>,
    pub used_irreducible_fallback: bool,
    pub readable_line_spans: Vec<SourceLineSpan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderExportPackage {
    pub schema_version: String,
    pub tool_version: String,
    pub shader_id: String,
    pub display_name: String,
    pub source_file: String,
    pub stage: String,
    pub backend_kind: String,
    pub wave64: bool,
    pub vgprs: u16,
    pub sgprs: u16,
    pub lds_bytes: u32,
    pub metadata: DxbcMetadata,
    pub analysis: ShaderAnalysis,
    pub xbox: XboxAnalysis,
    pub ray_tracing: RayTracingAnalysis,
    pub backend_compatibility: BackendCompatibilityReport,
    pub verification: VerificationStatus,
    pub resources: JsonResources,
    pub instructions: Vec<JsonInstructionItem>,
    pub cfg_blocks: Vec<JsonCfgBlock>,
    pub ir_values: Vec<(u32, ValueMeta)>,
    pub memory_dependencies: Vec<MemoryDependency>,
    pub hlsl: JsonHlslBundle,
}

pub fn build_export_package(dec: &DecompiledShader) -> ShaderExportPackage {
    let instructions = dec
        .instructions
        .iter()
        .map(|i| JsonInstructionItem {
            offset: i.offset,
            dwords: i.words.len(),
            text: i.text(dec.loaded.wave64),
            semantics: describe_instruction(i),
        })
        .collect();

    let cfg_blocks = dec
        .cfg
        .blocks
        .iter()
        .map(|b| JsonCfgBlock {
            id: b.id,
            start_offset: b.start_offset,
            end_offset: b.end_offset,
            preds: b.preds.clone(),
            succs: b
                .succs
                .iter()
                .map(|e| JsonCfgEdge {
                    to: e.to,
                    kind: format!("{:?}", e.kind),
                    is_backedge: e.is_backedge,
                })
                .collect(),
            branch_cond: b.branch_cond.clone(),
        })
        .collect();

    ShaderExportPackage {
        schema_version: SCHEMA_VERSION.to_owned(),
        tool_version: env!("CARGO_PKG_VERSION").to_owned(),
        shader_id: dec.loaded.id.clone(),
        display_name: dec.loaded.display_name.clone(),
        source_file: dec.loaded.source_path.display().to_string(),
        stage: stage_short(dec.loaded.stage).to_owned(),
        backend_kind: match dec.loaded.backend {
            ShaderBackend::NativeRdna2 => "RDNA2".into(),
            ShaderBackend::DxilBitcode {
                sm_major, sm_minor, ..
            } => {
                format!("DXIL_SM_{sm_major}_{sm_minor}")
            }
        },
        wave64: dec.loaded.wave64,
        vgprs: dec.loaded.vgprs,
        sgprs: dec.loaded.sgprs,
        lds_bytes: dec.loaded.lds_bytes,
        metadata: dec.loaded.metadata.clone(),
        analysis: dec.analysis.clone(),
        xbox: dec.xbox.clone(),
        ray_tracing: dec.ray_tracing.clone(),
        backend_compatibility: dec.backend_report.clone(),
        verification: dec.verification.clone(),
        resources: JsonResources {
            root_params: dec.loaded.metadata.root_params.clone(),
            inputs: dec.loaded.metadata.inputs.clone(),
            outputs: dec.loaded.metadata.outputs.clone(),
            prim_outputs: dec.loaded.metadata.prim_outputs.clone(),
        },
        instructions,
        cfg_blocks,
        ir_values: dec
            .ir_readable
            .values
            .iter()
            .map(|(&k, v)| (k, v.clone()))
            .collect(),
        memory_dependencies: dec.ir_readable.memory_deps.clone(),
        hlsl: JsonHlslBundle {
            exact: dec.hlsl_exact.code.clone(),
            readable: dec.hlsl_readable.code.clone(),
            recompilable: dec.hlsl_recompilable.code.clone(),
            unsupported_for_dxc: dec.hlsl_recompilable.unsupported_for_dxc.clone(),
            used_irreducible_fallback: dec.hlsl_readable.used_irreducible_fallback,
            readable_line_spans: dec.hlsl_readable.spans.clone(),
        },
    }
}
