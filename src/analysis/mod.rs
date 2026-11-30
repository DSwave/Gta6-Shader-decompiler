pub mod cfg;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::container::LoadedShader;
use crate::isa::{Encoding, Instruction};
use cfg::ControlFlowGraph;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InstCategory {
    Arithmetic,
    Memory,
    ControlFlow,
    RayTracing,
    SpecialSync,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticNote {
    pub severity: String,
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderAnalysis {
    pub total_instructions: usize,
    pub arithmetic_count: usize,
    pub memory_count: usize,
    pub control_flow_count: usize,
    pub ray_tracing_count: usize,
    pub special_sync_count: usize,
    pub basic_block_count: usize,
    pub loop_count: usize,
    pub atomic_count: usize,
    pub barrier_count: usize,
    pub console_only_count: usize,
    pub wave64_hazard_count: usize,
    pub top_opcodes: Vec<(String, usize)>,
    pub console_only_opcodes: Vec<(String, usize)>,
    pub diagnostics: Vec<DiagnosticNote>,
}

impl ShaderAnalysis {
    pub fn pct(&self, count: usize) -> f32 {
        if self.total_instructions == 0 {
            0.0
        } else {
            (count as f32) * 100.0 / (self.total_instructions as f32)
        }
    }
}

pub fn classify_instruction(inst: &Instruction) -> InstCategory {
    let name = inst.name().unwrap_or("");
    if name.contains("bvh") {
        return InstCategory::RayTracing;
    }
    match inst.encoding {
        Encoding::Sopp => {
            if name.starts_with("s_branch") || name.starts_with("s_cbranch") || name.starts_with("s_endpgm") {
                InstCategory::ControlFlow
            } else {
                InstCategory::SpecialSync
            }
        }
        Encoding::Sop2 | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopk => {
            if name.contains("exec") || name.contains("setpc") || name.contains("swappc") {
                InstCategory::ControlFlow
            } else {
                InstCategory::Arithmetic
            }
        }
        Encoding::Smem | Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global | Encoding::Scratch => {
            if name.contains("atomic") {
                InstCategory::SpecialSync
            } else {
                InstCategory::Memory
            }
        }
        Encoding::Ds => {
            if name.contains("swizzle") || name.contains("permute") || name.contains("bpermute") {
                InstCategory::SpecialSync
            } else {
                InstCategory::Memory
            }
        }
        Encoding::Exp | Encoding::Vintrp => InstCategory::SpecialSync,
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vop3 | Encoding::Vop3p | Encoding::Vopc => {
            if name.contains("permlane") || name.contains("readfirstlane") || name.contains("readlane") || name.contains("writelane") {
                InstCategory::SpecialSync
            } else {
                InstCategory::Arithmetic
            }
        }
    }
}

pub fn is_console_or_special_opcode(inst: &Instruction) -> Option<&'static str> {
    let name = inst.name()?;
    if name.contains("bvh64_intersect_ray") || name.contains("bvh_intersect_ray") {
        return Some("Xbox/RDNA2 HW BVH ray-box/ray-tri traversal (requires software loop or DXR RayQuery lift)");
    }
    if name.contains("permlane") || name.contains("bpermute") || name.contains("ds_swizzle") {
        return Some("Cross-lane wave shuffle / permutation (requires wave32/wave64 lane remapping)");
    }
    if name.contains("readfirstlane") || name.contains("readlane") {
        return Some("SGPR/VGPR lane extraction (divergent lane hazards if un-uniformed)");
    }
    if name == "s_barrier" {
        return Some("Workgroup sync barrier (Wave64->Wave32 spinlock risk if conditional/inside non-uniform branch)");
    }
    if name.contains("buffer_atomic") || name.contains("global_atomic") {
        return Some("Global/Buffer atomic RMW (spilled RT shaders emit heavy device-memory fences)");
    }
    if name == "s_sendmsg" {
        return Some("Console hardware message / GS_ALLOC_REQ / wave message");
    }
    None
}

pub fn analyze(shader: &LoadedShader, insts: &[Instruction], cfg: &ControlFlowGraph) -> ShaderAnalysis {
    let mut arithmetic_count = 0usize;
    let mut memory_count = 0usize;
    let mut control_flow_count = 0usize;
    let mut ray_tracing_count = 0usize;
    let mut special_sync_count = 0usize;
    let mut atomic_count = 0usize;
    let mut barrier_count = 0usize;
    let mut console_only_count = 0usize;
    let mut wave64_hazard_count = 0usize;

    let mut op_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut console_hist: BTreeMap<String, usize> = BTreeMap::new();

    for inst in insts {
        let cat = classify_instruction(inst);
        match cat {
            InstCategory::Arithmetic => arithmetic_count += 1,
            InstCategory::Memory => memory_count += 1,
            InstCategory::ControlFlow => control_flow_count += 1,
            InstCategory::RayTracing => ray_tracing_count += 1,
            InstCategory::SpecialSync => special_sync_count += 1,
        }
        let opname = inst.name().unwrap_or("<unknown>").to_owned();
        *op_hist.entry(opname.clone()).or_default() += 1;

        if opname.contains("atomic") {
            atomic_count += 1;
        }
        if opname == "s_barrier" {
            barrier_count += 1;
        }
        if is_console_or_special_opcode(inst).is_some() {
            console_only_count += 1;
            *console_hist.entry(opname.clone()).or_default() += 1;
        }
        if shader.wave64
            && (opname.contains("mbcnt")
                || opname.contains("permlane")
                || opname.contains("bpermute")
                || opname.contains("readfirstlane")
                || opname == "s_and_saveexec_b64")
        {
            wave64_hazard_count += 1;
        }
    }

    let mut top_opcodes: Vec<(String, usize)> = op_hist.into_iter().collect();
    top_opcodes.sort_by(|a, b| b.1.cmp(&a.1));
    top_opcodes.truncate(12);

    let mut console_only_opcodes: Vec<(String, usize)> = console_hist.into_iter().collect();
    console_only_opcodes.sort_by(|a, b| b.1.cmp(&a.1));

    let mut diagnostics = Vec::new();
    if ray_tracing_count > 0 {
        diagnostics.push(DiagnosticNote {
            severity: "HIGH".into(),
            code: "RT_BVH_TRAVERSAL".into(),
            message: format!(
                "{ray_tracing_count} Xbox BVH intersection op(s) detected. Emulated software slab/watertight tests run slowly on NVIDIA shader cores; prime candidate for DXR 1.1 RayQuery<RAY_FLAG_NONE> lifting."
            ),
        });
    }
    if shader.is_spilled_user_data {
        diagnostics.push(DiagnosticNote {
            severity: "HIGH".into(),
            code: "SPILLED_USER_DATA".into(),
            message: "Root signature exceeds user-SGPR budget; 40-bit table pointer arrives via s0/(s1 & 0xff). Spilled shaders also bypass root-bias shadows (SLOT_MEMORY fallback) and trigger double atomic fences.".into(),
        });
    }
    if shader.wave64 && wave64_hazard_count > 0 {
        diagnostics.push(DiagnosticNote {
            severity: "WARN".into(),
            code: "WAVE64_LANE_HAZARD".into(),
            message: format!(
                "Wave64 shader uses {wave64_hazard_count} wave-wide / lane-index op(s); translating directly to NVIDIA Wave32 without dual-wave splitting risks wrong masks or spinlock deadlocks."
            ),
        });
    }
    if shader.vgprs >= 96 {
        diagnostics.push(DiagnosticNote {
            severity: "WARN".into(),
            code: "HIGH_VGPR_PRESSURE".into(),
            message: format!(
                "High VGPR usage ({} VGPRs) limits SM occupancy on PC GPUs; check for redundant temporaries or spilled RT stack arrays.",
                shader.vgprs
            ),
        });
    }
    if atomic_count > 0 && barrier_count > 0 {
        diagnostics.push(DiagnosticNote {
            severity: "INFO".into(),
            code: "SYNC_HOTSPOT".into(),
            message: format!(
                "Contains {atomic_count} global/buffer atomic(s) and {barrier_count} s_barrier sync(s); check for spin-wait polling loops on Wave32."
            ),
        });
    }
    if cfg.loops.iter().any(|l| l.body.len() <= 3 && !l.body.is_empty()) && barrier_count > 0 {
        diagnostics.push(DiagnosticNote {
            severity: "WARN".into(),
            code: "COMPACT_POLL_LOOP".into(),
            message: "Compact natural loop near barrier/atomic detected — inspect for spin-wait starvation across waves.".into(),
        });
    }

    ShaderAnalysis {
        total_instructions: insts.len(),
        arithmetic_count,
        memory_count,
        control_flow_count,
        ray_tracing_count,
        special_sync_count,
        basic_block_count: cfg.blocks.len(),
        loop_count: cfg.loops.len(),
        atomic_count,
        barrier_count,
        console_only_count,
        wave64_hazard_count,
        top_opcodes,
        console_only_opcodes,
        diagnostics,
    }
}
