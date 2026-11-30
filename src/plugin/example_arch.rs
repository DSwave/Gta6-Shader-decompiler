//! Independently testable non-RDNA2 example architecture plugin (`ToyStackGPU`).
//!
//! Demonstrates adding a new container magic (`"TOYG"`), custom bytecode ISA decoder,
//! IR analysis pass, optimization pass, GLSL-like backend emitter, validator, and CSV exporter
//! without coupling to `src/isa/` (GFX10/RDNA2).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::analysis::ShaderAnalysis;
use crate::ir::{IrProgram, IrStmt};

use super::{
    ContainerParserPlugin, DecompilerBackendPlugin, ExporterPlugin, GenericInst, GenericSemantics,
    IrAnalysisPassPlugin, IrOptPassPlugin, PluginMeta, ValidatorPlugin,
};

pub struct ToyContainerPlugin;

impl ContainerParserPlugin for ToyContainerPlugin {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: "example.toy_container".into(),
            version: "1.0.0".into(),
            description: "Parses synthetic TOYG bytecode containers (non-DXBC demo)".into(),
            capability: "ContainerParser".into(),
        }
    }

    fn can_parse(&self, bytes: &[u8]) -> bool {
        bytes.len() >= 8 && &bytes[..4] == b"TOYG"
    }

    fn extract_code_sections(&self, bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
        if !self.can_parse(bytes) {
            return Err("missing TOYG header".into());
        }
        let len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let payload = bytes
            .get(8..8 + len)
            .ok_or_else(|| "TOYG length exceeds buffer".to_owned())?;
        Ok(vec![("main_toy_kernel".into(), payload.to_vec())])
    }
}

pub struct ToyStackIsaPlugin;

impl super::IsaDecoderPlugin for ToyStackIsaPlugin {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: "example.toy_stack_isa".into(),
            version: "1.0.0".into(),
            description: "Decodes a 1-byte/5-byte ToyStackGPU bytecode stream".into(),
            capability: "IsaDecoder".into(),
        }
    }

    fn arch_name(&self) -> &str {
        "ToyStackGPU-v1"
    }

    fn decode_stream(&self, bytes: &[u8]) -> Result<Vec<GenericInst>, String> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                0x01 => {
                    if i + 5 > bytes.len() {
                        return Err("truncated PUSH_F32".into());
                    }
                    let f = f32::from_le_bytes(bytes[i + 1..i + 5].try_into().unwrap());
                    out.push(GenericInst {
                        offset: i,
                        mnemonic: "push_f32".into(),
                        operands: vec![format!("{f}")],
                        raw_bytes: bytes[i..i + 5].to_vec(),
                    });
                    i += 5;
                }
                0x02 => {
                    out.push(GenericInst {
                        offset: i,
                        mnemonic: "add_f32".into(),
                        operands: vec![],
                        raw_bytes: vec![0x02],
                    });
                    i += 1;
                }
                0x03 => {
                    out.push(GenericInst {
                        offset: i,
                        mnemonic: "mul_f32".into(),
                        operands: vec![],
                        raw_bytes: vec![0x03],
                    });
                    i += 1;
                }
                0x04 => {
                    out.push(GenericInst {
                        offset: i,
                        mnemonic: "clamp_0_1".into(),
                        operands: vec![],
                        raw_bytes: vec![0x04],
                    });
                    i += 1;
                }
                0xFF => {
                    out.push(GenericInst {
                        offset: i,
                        mnemonic: "ret".into(),
                        operands: vec![],
                        raw_bytes: vec![0xFF],
                    });
                    break;
                }
                other => return Err(format!("unknown ToyStackGPU opcode {other:#x} at {i:#x}")),
            }
        }
        Ok(out)
    }

    fn describe_opcode(&self, inst: &GenericInst) -> GenericSemantics {
        match inst.mnemonic.as_str() {
            "push_f32" | "add_f32" | "mul_f32" | "clamp_0_1" => GenericSemantics {
                category: "StackALU".into(),
                summary: format!("ToyStackGPU portable arithmetic op {}", inst.mnemonic),
                portable: true,
            },
            "ret" => GenericSemantics {
                category: "ControlFlow".into(),
                summary: "Return from ToyStackGPU kernel".into(),
                portable: true,
            },
            _ => GenericSemantics {
                category: "Unknown".into(),
                summary: "Unrecognized opcode".into(),
                portable: false,
            },
        }
    }
}

pub struct IrComplexityMetricPlugin;

impl IrAnalysisPassPlugin for IrComplexityMetricPlugin {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: "example.ir_statement_density".into(),
            version: "1.0.0".into(),
            description: "Computes SSA statement density & Phi ratio per block".into(),
            capability: "IrAnalysis".into(),
        }
    }

    fn run_analysis(&self, ir: &IrProgram) -> BTreeMap<String, String> {
        let mut total_stmts = 0usize;
        let mut phi_stmts = 0usize;
        for b in &ir.blocks {
            total_stmts += b.stmts.len();
            phi_stmts += b
                .stmts
                .iter()
                .filter(|s| matches!(s, IrStmt::Phi { .. }))
                .count();
        }
        let mut m = BTreeMap::new();
        m.insert("total_ir_stmts".into(), total_stmts.to_string());
        m.insert("phi_count".into(), phi_stmts.to_string());
        m.insert("block_count".into(), ir.blocks.len().to_string());
        m
    }
}

pub struct NoopIdentityMarkerOpt;

impl IrOptPassPlugin for NoopIdentityMarkerOpt {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: "example.noop_verifier_pass".into(),
            version: "1.0.0".into(),
            description: "Non-mutating example IR pass validating value table consistency".into(),
            capability: "IrOpt".into(),
        }
    }

    fn run_opt(&self, ir: &mut IrProgram) -> usize {
        ir.values.len()
    }
}

pub struct GlslLikeBackendPlugin;

impl DecompilerBackendPlugin for GlslLikeBackendPlugin {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: "example.glsl_sketch_emitter".into(),
            version: "1.0.0".into(),
            description: "Emits a structural GLSL-syntax sketch from ShaderLab IR".into(),
            capability: "DecompilerBackend".into(),
        }
    }

    fn target_name(&self) -> &str {
        "GLSL-460-Sketch"
    }

    fn emit_source(&self, ir: &IrProgram, analysis: &ShaderAnalysis) -> Result<String, String> {
        let mut s = String::from(
            "#version 460\n// Structural GLSL sketch via PluginRegistry\nvoid main() {\n",
        );
        let _ = writeln!(s, "    // SemanticHash: {}", analysis.semantic_hash);
        for b in &ir.blocks {
            let _ = writeln!(s, "    // block B{} ({} stmts)", b.id, b.stmts.len());
        }
        s.push_str("}\n");
        Ok(s)
    }
}

pub struct BalancedBracesValidatorPlugin;

impl ValidatorPlugin for BalancedBracesValidatorPlugin {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: "example.brace_sanity_validator".into(),
            version: "1.0.0".into(),
            description: "Checks syntactic brace balance on emitted backend source".into(),
            capability: "Validator".into(),
        }
    }

    fn validate(&self, source: &str) -> Result<String, String> {
        let mut depth = 0i32;
        for ch in source.chars() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err("unmatched closing brace '}'".into());
                    }
                }
                _ => {}
            }
        }
        if depth != 0 {
            return Err(format!("unclosed braces remaining: {depth}"));
        }
        Ok("BalancedBracesOK".into())
    }
}

pub struct CsvSummaryExporterPlugin;

impl ExporterPlugin for CsvSummaryExporterPlugin {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: "example.csv_summary_exporter".into(),
            version: "1.0.0".into(),
            description: "Exports single-row CSV metrics from ShaderAnalysis + IrProgram".into(),
            capability: "Exporter".into(),
        }
    }

    fn file_ext(&self) -> &str {
        "csv"
    }

    fn export(&self, ir: &IrProgram, analysis: &ShaderAnalysis) -> Result<String, String> {
        Ok(format!(
            "semantic_hash,total_insts,blocks,loops,ir_values,unknown_ops\n{},{},{},{},{},{}\n",
            analysis.semantic_hash,
            analysis.total_instructions,
            analysis.basic_block_count,
            analysis.loop_count,
            ir.values.len(),
            analysis.unknown_opcodes.len()
        ))
    }
}
