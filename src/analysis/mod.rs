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
pub struct UnknownOpcodeHit {
    pub offset: usize,
    pub encoding: String,
    pub opcode: u16,
    pub words: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderAnalysis {
    pub semantic_hash: String,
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
    pub unknown_opcodes: Vec<UnknownOpcodeHit>,
    pub divergent_branches: usize,
    pub uniform_branches: usize,
    pub complexity_score: u64,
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
            if name.starts_with("s_branch")
                || name.starts_with("s_cbranch")
                || name.starts_with("s_endpgm")
            {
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
        Encoding::Smem
        | Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Mimg
        | Encoding::Flat
        | Encoding::Global
        | Encoding::Scratch => {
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
            if name.contains("permlane")
                || name.contains("readfirstlane")
                || name.contains("readlane")
                || name.contains("writelane")
            {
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
        return Some(
            "Xbox/RDNA2 HW BVH ray-box/ray-tri traversal (requires software loop or DXR RayQuery lift)",
        );
    }
    if name.contains("permlane") || name.contains("bpermute") || name.contains("ds_swizzle") {
        return Some(
            "Cross-lane wave shuffle / permutation (requires wave32/wave64 lane remapping)",
        );
    }
    if name.contains("readfirstlane") || name.contains("readlane") {
        return Some("SGPR/VGPR lane extraction (divergent lane hazards if un-uniformed)");
    }
    if name == "s_barrier" {
        return Some(
            "Workgroup sync barrier (Wave64->Wave32 spinlock risk if conditional/inside non-uniform branch)",
        );
    }
    if name.contains("buffer_atomic") || name.contains("global_atomic") {
        return Some(
            "Global/Buffer atomic RMW (spilled RT shaders emit heavy device-memory fences)",
        );
    }
    if name == "s_sendmsg" {
        return Some("Console hardware message / GS_ALLOC_REQ / wave message");
    }
    None
}

pub fn analyze(
    shader: &LoadedShader,
    insts: &[Instruction],
    cfg: &ControlFlowGraph,
) -> ShaderAnalysis {
    let mut arithmetic_count = 0usize;
    let mut memory_count = 0usize;
    let mut control_flow_count = 0usize;
    let mut ray_tracing_count = 0usize;
    let mut special_sync_count = 0usize;
    let mut atomic_count = 0usize;
    let mut barrier_count = 0usize;
    let mut console_only_count = 0usize;
    let mut wave64_hazard_count = 0usize;
    let mut unknown_opcodes = Vec::new();

    let mut op_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut console_hist: BTreeMap<String, usize> = BTreeMap::new();

    // FNV-1a semantic fingerprint across normalized opcodes & CFG shape (independent of literal constants/register names)
    let mut sem_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };

    for inst in insts {
        let cat = classify_instruction(inst);
        match cat {
            InstCategory::Arithmetic => arithmetic_count += 1,
            InstCategory::Memory => memory_count += 1,
            InstCategory::ControlFlow => control_flow_count += 1,
            InstCategory::RayTracing => ray_tracing_count += 1,
            InstCategory::SpecialSync => special_sync_count += 1,
        }
        let opname = if let Some(n) = inst.name() {
            n.to_owned()
        } else {
            let enc = format!("{:?}", inst.encoding);
            unknown_opcodes.push(UnknownOpcodeHit {
                offset: inst.offset,
                encoding: enc.clone(),
                opcode: inst.opcode,
                words: inst.words.clone(),
            });
            format!("<unknown:{enc}:{:#x}>", inst.opcode)
        };
        mix(&mut sem_hash, opname.as_bytes());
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

    let mut divergent_branches = 0usize;
    let mut uniform_branches = 0usize;
    for blk in &cfg.blocks {
        mix(&mut sem_hash, &(blk.succs.len() as u32).to_le_bytes());
        if let Some(ref c) = blk.branch_cond {
            if c.contains("vcc") || c.contains("exec") {
                divergent_branches += 1;
            } else {
                uniform_branches += 1;
            }
        }
    }

    let mut top_opcodes: Vec<(String, usize)> = op_hist.into_iter().collect();
    top_opcodes.sort_by_key(|a| std::cmp::Reverse(a.1));
    top_opcodes.truncate(12);

    let mut console_only_opcodes: Vec<(String, usize)> = console_hist.into_iter().collect();
    console_only_opcodes.sort_by_key(|a| std::cmp::Reverse(a.1));

    let mut diagnostics = Vec::new();
    if !unknown_opcodes.is_empty() {
        diagnostics.push(DiagnosticNote {
            severity: "WARN".into(),
            code: "UNKNOWN_OPCODE".into(),
            message: format!(
                "{} unrecognized opcode(s) preserved explicitly as UnsupportedOp (first at {:#x}: {} {:#x}); semantics were NOT fabricated.",
                unknown_opcodes.len(),
                unknown_opcodes[0].offset,
                unknown_opcodes[0].encoding,
                unknown_opcodes[0].opcode
            ),
        });
    }
    if ray_tracing_count > 0 {
        diagnostics.push(DiagnosticNote {
            severity: "HIGH".into(),
            code: "RT_BVH_TRAVERSAL".into(),
            message: format!(
                "{ray_tracing_count} Xbox BVH intersection op(s) detected. Emulated software traversal is costly on shader cores; check RayTracingAnalysis for DXR RayQuery eligibility."
            ),
        });
    }
    if shader.is_spilled_user_data {
        diagnostics.push(DiagnosticNote {
            severity: "HIGH".into(),
            code: "SPILLED_USER_DATA".into(),
            message: "Root signature exceeds user-SGPR budget; 40-bit table pointer arrives via s0/(s1 & 0xff). Bypassing root-bias shadows incurs SLOT_MEMORY + extra atomic fence overhead on PC.".into(),
        });
    }
    if shader.wave64 && wave64_hazard_count > 0 {
        diagnostics.push(DiagnosticNote {
            severity: "WARN".into(),
            code: "WAVE64_LANE_HAZARD".into(),
            message: format!(
                "Wave64 shader uses {wave64_hazard_count} wave-wide / lane-index op(s); translating to PC Wave32 without lane remapping risks mask errors or deadlocks."
            ),
        });
    }
    if shader.vgprs >= 96 {
        diagnostics.push(DiagnosticNote {
            severity: "WARN".into(),
            code: "HIGH_VGPR_PRESSURE".into(),
            message: format!(
                "High VGPR usage ({} VGPRs) limits occupancy on PC GPUs; inspect register spill/stack lifetime.",
                shader.vgprs
            ),
        });
    }
    if atomic_count > 0 && barrier_count > 0 {
        diagnostics.push(DiagnosticNote {
            severity: "INFO".into(),
            code: "SYNC_HOTSPOT".into(),
            message: format!("Contains {atomic_count} atomic(s) and {barrier_count} s_barrier(s)."),
        });
    }
    if cfg
        .loops
        .iter()
        .any(|l| l.body.len() <= 3 && !l.body.is_empty())
        && barrier_count > 0
    {
        diagnostics.push(DiagnosticNote {
            severity: "WARN".into(),
            code: "COMPACT_POLL_LOOP".into(),
            message: "Compact natural loop near barrier/atomic detected — inspect for spin-wait starvation across waves.".into(),
        });
    }

    // Static complexity estimate only (NOT a measured GPU runtime benchmark)
    let complexity_score = (arithmetic_count as u64)
        + (memory_count as u64) * 4
        + (atomic_count as u64 + barrier_count as u64) * 12
        + (ray_tracing_count as u64) * 40
        + (cfg.loops.len() as u64) * 20;

    ShaderAnalysis {
        semantic_hash: format!("{sem_hash:016x}"),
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
        unknown_opcodes,
        divergent_branches,
        uniform_branches,
        complexity_score,
        top_opcodes,
        console_only_opcodes,
        diagnostics,
    }
}
