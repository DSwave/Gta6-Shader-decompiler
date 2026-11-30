use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

use crate::analysis::cfg::ControlFlowGraph;
use crate::analysis::{ShaderAnalysis, analyze, is_console_or_special_opcode};
use crate::container::{LoadedShader, ShaderBackend, stage_short};
use crate::decompiler::decompile_to_hlsl;
use crate::error::ShaderError;
use crate::ir::lift::lift_program;
use crate::ir::opt::optimize_for_decompile;
use crate::isa::{Instruction, decode};

pub struct DecompiledShader {
    pub loaded: LoadedShader,
    pub instructions: Vec<Instruction>,
    pub cfg: ControlFlowGraph,
    pub analysis: ShaderAnalysis,
    pub ir_text: String,
    pub hlsl: String,
    pub disasm: String,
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
    pub diagnostic_codes: Vec<String>,
}

impl DecompiledShader {
    pub fn from_loaded(loaded: LoadedShader) -> Result<Self, ShaderError> {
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
            let hlsl = format!(
                "// Standard DXIL LLVM Bitcode Container (Shader Model {sm_major}.{sm_minor}, {bitcode_bytes} bytes)\n\
                 // Inputs: {}, Outputs: {}\n\
                 // Note: Container holds compiled host DXIL (no Xbox native XDAT/FSSM GFX10 section).\n\
                 // Run Windows SDK `dxc.exe -dumpbin` on the extracted DXIL part for full LLVM bitcode text.\n",
                loaded.metadata.inputs.len(),
                loaded.metadata.outputs.len(),
            );
            let disasm = format!(
                "; Standard DXIL Shader Model {sm_major}.{sm_minor} ({} LLVM bitcode bytes)\n; Parts: {:?}\n",
                bitcode_bytes, loaded.metadata.parts
            );
            let ir_text = disasm.clone();
            return Ok(Self {
                loaded,
                instructions: Vec::new(),
                cfg,
                analysis,
                ir_text,
                hlsl,
                disasm,
                dot_cfg: "digraph DXIL {}\n".into(),
                mermaid_cfg: "flowchart TD\n  DXIL[\"Standard DXIL Bitcode\"]\n".into(),
            });
        }
        let instructions = decode(&loaded.raw_code)?;
        let cfg = ControlFlowGraph::build(&instructions);
        let analysis = analyze(&loaded, &instructions, &cfg);
        let mut ir = lift_program(&loaded, &instructions, &cfg);
        optimize_for_decompile(&mut ir);
        let ir_text = ir.dump_text();
        let hlsl = decompile_to_hlsl(&loaded, &cfg, &ir, &analysis);
        let disasm = format_annotated_disasm(&loaded, &instructions, &cfg);
        let dot_cfg = cfg.to_dot(&instructions, loaded.wave64);
        let mermaid_cfg = cfg.to_mermaid();
        Ok(Self {
            loaded,
            instructions,
            cfg,
            analysis,
            ir_text,
            hlsl,
            disasm,
            dot_cfg,
            mermaid_cfg,
        })
    }

    pub fn to_summary_row(&self) -> AuditSummaryRow {
        AuditSummaryRow {
            id: self.loaded.id.clone(),
            name: self.loaded.display_name.clone(),
            source_file: self.loaded.source_path.display().to_string(),
            container_offset: self.loaded.container_offset,
            stage: stage_short(self.loaded.stage).to_owned(),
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
) -> String {
    let mut s = String::with_capacity(insts.len() * 64);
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
        for &ii in &blk.inst_indices {
            let inst = &insts[ii];
            let text = inst.text(shader.wave64);
            if let Some(note) = is_console_or_special_opcode(inst) {
                let _ = writeln!(s, "  {:#06x}: {:<52} ; [CONSOLE/SPEC] {note}", inst.offset, text);
            } else {
                let _ = writeln!(s, "  {:#06x}: {text}", inst.offset);
            }
        }
    }
    s
}
