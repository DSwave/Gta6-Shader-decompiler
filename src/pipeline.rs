use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

use crate::analysis::cfg::ControlFlowGraph;
use crate::analysis::{ShaderAnalysis, analyze, is_console_or_special_opcode};
use crate::backend::{
    BackendCompatibilityReport, CompileOutcome, analyze_backend_compatibility,
    compile_recompilable_hlsl_to_dxil,
};
use crate::container::{LoadedShader, ShaderBackend, stage_short};
use crate::decompiler::{DecompileMode, DecompiledHlsl, decompile_to_hlsl};
use crate::error::ShaderError;
use crate::ir::IrProgram;
use crate::ir::lift::lift_program;
use crate::ir::opt::{OptMode, optimize};
use crate::isa::Instruction;
use crate::raytracing::{RayTracingAnalysis, analyze_ray_tracing};
use crate::validation::VerificationStatus;
use crate::xbox::{XboxAnalysis, analyze_xbox_container};

pub struct DecompiledShader {
    pub loaded: LoadedShader,
    pub instructions: Vec<Instruction>,
    pub cfg: ControlFlowGraph,
    pub analysis: ShaderAnalysis,
    pub xbox: XboxAnalysis,
    pub ray_tracing: RayTracingAnalysis,
    pub ir_exact: IrProgram,
    pub ir_readable: IrProgram,
    pub ir_text: String,
    pub hlsl_exact: DecompiledHlsl,
    pub hlsl_readable: DecompiledHlsl,
    pub hlsl_recompilable: DecompiledHlsl,
    pub backend_report: BackendCompatibilityReport,
    pub verification: VerificationStatus,
    pub disasm: String,
    pub disasm_line_offsets: Vec<(usize, usize)>,
    pub dot_cfg: String,
    pub mermaid_cfg: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditSummaryRow {
    pub id: String,
    pub name: String,
    pub source_file: String,
    pub container_offset: usize,
    pub stage: String,
    pub backend_kind: String,
    pub wave64: bool,
    pub vgprs: u16,
    pub sgprs: u16,
    pub lds_bytes: u32,
    pub is_spilled_user_data: bool,
    pub instructions: usize,
    pub blocks: usize,
    pub loops: usize,
    pub ray_tracing_ops: usize,
    pub atomic_ops: usize,
    pub barrier_ops: usize,
    pub console_only_ops: usize,
    pub wave64_hazards: usize,
    pub unknown_opcodes: usize,
    pub divergent_branches: usize,
    pub uniform_branches: usize,
    pub complexity_score: u64,
    pub semantic_hash: String,
    pub diagnostic_codes: Vec<String>,
}

impl DecompiledShader {
    pub fn from_loaded(loaded: LoadedShader) -> Result<Self, ShaderError> {
        Self::from_loaded_with_options(loaded, false)
    }

    pub fn from_loaded_with_options(
        loaded: LoadedShader,
        run_dxc_compile: bool,
    ) -> Result<Self, ShaderError> {
        if let ShaderBackend::DxilBitcode {
            sm_major,
            sm_minor,
            bitcode_bytes,
        } = loaded.backend
        {
            let cfg = ControlFlowGraph {
                blocks: Vec::new(),
                rpo: Vec::new(),
                idom: Vec::new(),
                ipdom: Vec::new(),
                loops: Vec::new(),
            };
            let analysis = analyze(&loaded, &[], &cfg);
            let xbox = analyze_xbox_container(&loaded);
            let ray_tracing = analyze_ray_tracing(&loaded, &[], &cfg);
            let empty_ir = IrProgram {
                blocks: Vec::new(),
                inputs: Vec::new(),
                value_count: 0,
                values: Default::default(),
                memory_deps: Vec::new(),
                live_in: Default::default(),
                live_out: Default::default(),
            };
            let msg = format!(
                "// Standard DXIL LLVM Bitcode Container (Shader Model {sm_major}.{sm_minor}, {bitcode_bytes} bytes)\n\
                 // Inputs: {}, Outputs: {}\n\
                 // Container holds compiled PC/DXIL bitcode (no Xbox native XDAT/FSSM GFX10 section).\n",
                loaded.metadata.inputs.len(),
                loaded.metadata.outputs.len(),
            );
            let empty_hlsl = DecompiledHlsl {
                code: msg.clone(),
                spans: Vec::new(),
                unsupported_for_dxc: vec!["DXIL_BITCODE_INPUT".into()],
                used_irreducible_fallback: false,
            };
            let disasm = format!(
                "; Standard DXIL Shader Model {sm_major}.{sm_minor} ({bitcode_bytes} LLVM bitcode bytes)\n; Parts: {:?}\n",
                loaded.metadata.parts
            );
            return Ok(Self {
                loaded,
                instructions: Vec::new(),
                cfg,
                analysis,
                xbox,
                ray_tracing,
                ir_exact: empty_ir.clone(),
                ir_readable: empty_ir,
                ir_text: disasm.clone(),
                hlsl_exact: empty_hlsl.clone(),
                hlsl_readable: empty_hlsl.clone(),
                hlsl_recompilable: empty_hlsl,
                backend_report: analyze_backend_compatibility(&[]),
                verification: VerificationStatus {
                    decoded: true,
                    lifted: false,
                    decompiled: false,
                    compiled_dxil: None,
                    compiled_note: "Host DXIL container; no RDNA2 machine code to decompile".into(),
                    semantically_validated: None,
                    validation_note: "Not applicable to pre-compiled DXIL bitcode".into(),
                },
                disasm,
                disasm_line_offsets: Vec::new(),
                dot_cfg: "digraph DXIL {}\n".into(),
                mermaid_cfg: "flowchart TD\n  DXIL[\"Standard DXIL Bitcode\"]\n".into(),
            });
        }

        let instructions = loaded.decode()?;
        let cfg = ControlFlowGraph::build(&instructions);
        let analysis = analyze(&loaded, &instructions, &cfg);
        let xbox = analyze_xbox_container(&loaded);
        let ray_tracing = analyze_ray_tracing(&loaded, &instructions, &cfg);

        let mut ir_exact = lift_program(&loaded, &instructions, &cfg);
        optimize(&mut ir_exact, OptMode::ExactPreserve);

        let mut ir_readable = ir_exact.clone();
        optimize(&mut ir_readable, OptMode::ReadableSimplify);

        let ir_text = ir_readable.dump_text();
        let hlsl_exact =
            decompile_to_hlsl(&loaded, &cfg, &ir_exact, &analysis, DecompileMode::Exact);
        let hlsl_readable = decompile_to_hlsl(
            &loaded,
            &cfg,
            &ir_readable,
            &analysis,
            DecompileMode::Readable,
        );
        let mut hlsl_recompilable = decompile_to_hlsl(
            &loaded,
            &cfg,
            &ir_readable,
            &analysis,
            DecompileMode::Recompilable,
        );

        for inst in &instructions {
            let unsupported_flow = match inst.name() {
                Some("s_setpc_b64") => !cfg.blocks.iter().any(|block| {
                    block.end_offset == inst.offset + inst.words.len() * 4
                        && block
                            .succs
                            .iter()
                            .any(|edge| edge.kind == crate::analysis::cfg::EdgeKind::Unconditional)
                }),
                Some(
                    "s_call_b64"
                    | "s_swappc_b64"
                    | "s_subvector_loop_begin"
                    | "s_subvector_loop_end"
                    | "s_endpgm_saved"
                    | "s_endpgm_ordered_ps_done",
                ) => true,
                Some(name) if name.starts_with("s_cbranch_cdbg") => true,
                _ => false,
            };
            if unsupported_flow {
                hlsl_recompilable.unsupported_for_dxc.push(format!(
                    "{} at {:#x}",
                    inst.name().unwrap(),
                    inst.offset
                ));
            }
        }

        let backend_report = analyze_backend_compatibility(&instructions);
        let (compiled_dxil, compiled_note) = if run_dxc_compile {
            match compile_recompilable_hlsl_to_dxil(
                &hlsl_recompilable,
                loaded.stage,
                !loaded.metadata.outputs.is_empty(),
            ) {
                CompileOutcome::CompiledVerified {
                    output_bytes,
                    tool_version,
                } => (
                    Some(true),
                    format!("Compiled OK ({output_bytes} B DXIL) via {tool_version}"),
                ),
                CompileOutcome::BlockedUnsupportedOps { ops } => (
                    Some(false),
                    format!("Blocked by unsupported DXC ops: {}", ops.join(", ")),
                ),
                CompileOutcome::CompilationFailed { stderr } => {
                    (Some(false), format!("DXC compilation failed: {stderr}"))
                }
                CompileOutcome::ToolUnavailable { reason } => (None, reason),
            }
        } else {
            (
                None,
                "Compilation check not executed yet (click Verify DXC or pass --verify-dxc)".into(),
            )
        };

        let verification = VerificationStatus {
            decoded: true,
            lifted: analysis.unknown_opcodes.is_empty(),
            decompiled: !hlsl_readable.code.is_empty(),
            compiled_dxil,
            compiled_note,
            semantically_validated: None,
            validation_note:
                "Static analysis only; run IR differential validation suite for behavioral proof"
                    .into(),
        };

        let (disasm, disasm_line_offsets) = format_annotated_disasm(&loaded, &instructions, &cfg);
        let dot_cfg = cfg.to_dot(&instructions, loaded.wave64);
        let mermaid_cfg = cfg.to_mermaid();

        Ok(Self {
            loaded,
            instructions,
            cfg,
            analysis,
            xbox,
            ray_tracing,
            ir_exact,
            ir_readable,
            ir_text,
            hlsl_exact,
            hlsl_readable,
            hlsl_recompilable,
            backend_report,
            verification,
            disasm,
            disasm_line_offsets,
            dot_cfg,
            mermaid_cfg,
        })
    }

    pub fn hlsl_for(&self, mode: DecompileMode) -> &DecompiledHlsl {
        match mode {
            DecompileMode::Exact => &self.hlsl_exact,
            DecompileMode::Readable => &self.hlsl_readable,
            DecompileMode::Recompilable => &self.hlsl_recompilable,
        }
    }

    pub fn to_summary_row(&self) -> AuditSummaryRow {
        AuditSummaryRow {
            id: self.loaded.id.clone(),
            name: self.loaded.display_name.clone(),
            source_file: self.loaded.source_path.display().to_string(),
            container_offset: self.loaded.container_offset,
            stage: stage_short(self.loaded.stage).to_owned(),
            backend_kind: match self.loaded.backend {
                ShaderBackend::NativeRdna2 => "RDNA2".into(),
                ShaderBackend::DxilBitcode { .. } => "DXIL".into(),
            },
            wave64: self.loaded.wave64,
            vgprs: self.loaded.vgprs,
            sgprs: self.loaded.sgprs,
            lds_bytes: self.loaded.lds_bytes,
            is_spilled_user_data: self.loaded.is_spilled_user_data,
            instructions: self.analysis.total_instructions,
            blocks: self.analysis.basic_block_count,
            loops: self.analysis.loop_count,
            ray_tracing_ops: self.analysis.ray_tracing_count,
            atomic_ops: self.analysis.atomic_count,
            barrier_ops: self.analysis.barrier_count,
            console_only_ops: self.analysis.console_only_count,
            wave64_hazards: self.analysis.wave64_hazard_count,
            unknown_opcodes: self.analysis.unknown_opcodes.len(),
            divergent_branches: self.analysis.divergent_branches,
            uniform_branches: self.analysis.uniform_branches,
            complexity_score: self.analysis.complexity_score,
            semantic_hash: self.analysis.semantic_hash.clone(),
            diagnostic_codes: self
                .analysis
                .diagnostics
                .iter()
                .map(|d| d.code.clone())
                .collect(),
        }
    }
}

fn format_annotated_disasm(
    shader: &LoadedShader,
    insts: &[Instruction],
    cfg: &ControlFlowGraph,
) -> (String, Vec<(usize, usize)>) {
    let mut s = String::with_capacity(insts.len() * 64);
    let mut line_offsets = Vec::with_capacity(insts.len());
    let mut line_no = 1usize;

    let _ = writeln!(
        s,
        "; Shader: {} ({}, Wave{}, VGPRs={}, SGPRs={}, LDS={} B)",
        shader.display_name,
        stage_short(shader.stage),
        if shader.wave64 { 64 } else { 32 },
        shader.vgprs,
        shader.sgprs,
        shader.lds_bytes
    );
    line_no += 1;

    for blk in &cfg.blocks {
        let loop_tag = if cfg.loop_for_header(blk.id).is_some() {
            " [LOOP HEADER]"
        } else {
            ""
        };
        let preds: Vec<String> = blk.preds.iter().map(|p| format!("B{p}")).collect();
        let _ = writeln!(
            s,
            "\n; --- B{} ({:#06x}..{:#06x}) preds=[{}]{} ---",
            blk.id,
            blk.start_offset,
            blk.end_offset,
            preds.join(","),
            loop_tag
        );
        line_no += 2;
        for &ii in &blk.inst_indices {
            let inst = &insts[ii];
            let text = inst.text(shader.wave64);
            line_offsets.push((line_no, inst.offset));
            if let Some(note) = is_console_or_special_opcode(inst) {
                let _ = writeln!(
                    s,
                    "  {:#06x}: {:<52} ; [CONSOLE/SPEC] {note}",
                    inst.offset, text
                );
            } else if inst.name().is_none() {
                let _ = writeln!(
                    s,
                    "  {:#06x}: {:<52} ; [UNKNOWN_OPCODE {:#x}]",
                    inst.offset, text, inst.opcode
                );
            } else {
                let _ = writeln!(s, "  {:#06x}: {text}", inst.offset);
            }
            line_no += 1;
        }
    }
    (s, line_offsets)
}
