//! Phase 6 — Architecture-aware static GPU performance and occupancy analyzer.
//!
//! Computes analytical occupancy bounds, register/LDS bottlenecks, pipeline stall risks,
//! memory coalescing heuristics, and synchronization/atomic contention estimates.
//! EXPLICITLY labeled as static estimation — never claimed as hardware performance counter data.

use serde::{Deserialize, Serialize};

use crate::analysis::InstCategory;
use crate::ir::{IrExpr, IrProgram, IrStmt, Uniformity};
use crate::pipeline::DecompiledShader;

pub const STATIC_PERF_NOTICE: &str =
    "Static architectural model estimate ONLY (not hardware GPU profiler timing)";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuArchProfile {
    pub name: String,
    pub native_wave_size: u32,
    pub simds_per_cu: u32,
    pub max_waves_per_simd: u32,
    pub vgpr_pool_per_simd_wave32: u32,
    pub sgpr_pool_per_cu: u32,
    pub lds_bytes_per_cu: u32,
    pub supports_hw_bvh: bool,
    pub supports_wave64: bool,
}

impl GpuArchProfile {
    pub fn xbox_series_x_rdna2() -> Self {
        Self {
            name: "Xbox Series X (RDNA2 Custom SoC)".into(),
            native_wave_size: 64,
            simds_per_cu: 2,
            max_waves_per_simd: 16,
            vgpr_pool_per_simd_wave32: 1024,
            sgpr_pool_per_cu: 800,
            lds_bytes_per_cu: 65536,
            supports_hw_bvh: true,
            supports_wave64: true,
        }
    }

    pub fn desktop_rdna2_rx6800() -> Self {
        Self {
            name: "AMD Radeon RX 6800 (Desktop RDNA2 Wave32)".into(),
            native_wave_size: 32,
            simds_per_cu: 4,
            max_waves_per_simd: 16,
            vgpr_pool_per_simd_wave32: 1024,
            sgpr_pool_per_cu: 800,
            lds_bytes_per_cu: 65536,
            supports_hw_bvh: true,
            supports_wave64: true,
        }
    }

    pub fn nvidia_ada_translation() -> Self {
        Self {
            name: "PC NVIDIA Ada Translation Target (Wave32)".into(),
            native_wave_size: 32,
            simds_per_cu: 4,
            max_waves_per_simd: 12,
            vgpr_pool_per_simd_wave32: 1024,
            sgpr_pool_per_cu: 1024,
            lds_bytes_per_cu: 102400,
            supports_hw_bvh: true,
            supports_wave64: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccupancyEstimate {
    pub profile_name: String,
    pub max_waves_by_vgpr: u32,
    pub max_waves_by_sgpr: u32,
    pub max_waves_by_lds: u32,
    pub effective_waves_per_simd: u32,
    pub occupancy_pct: f64,
    pub limiting_factor: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoalescingNote {
    pub offset: usize,
    pub op: String,
    pub pattern: String,
    pub risk: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StallEstimate {
    pub estimated_valu_cycles: u64,
    pub estimated_mem_cycles: u64,
    pub raw_memory_deps: usize,
    pub waitcnt_count: usize,
    pub barrier_count: usize,
    pub critical_chain_depth: usize,
    pub dominant_bottleneck: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfAnalysisReport {
    pub notice: String,
    pub occupancy: OccupancyEstimate,
    pub stall_estimate: StallEstimate,
    pub coalescing_notes: Vec<CoalescingNote>,
    pub atomic_contention_risk: String,
    pub wave_divergence_risk_pct: f64,
    pub translation_overhead_notes: Vec<String>,
}

pub fn analyze_performance(dec: &DecompiledShader, profile: &GpuArchProfile) -> PerfAnalysisReport {
    let vgprs = u32::from(dec.loaded.vgprs.max(4));
    let sgprs = u32::from(dec.loaded.sgprs.max(8));
    let vgpr_per_wave = if dec.loaded.wave64 { vgprs * 2 } else { vgprs };

    let max_waves_by_vgpr =
        (profile.vgpr_pool_per_simd_wave32 / vgpr_per_wave).clamp(1, profile.max_waves_per_simd);
    let max_waves_by_sgpr = (profile.sgpr_pool_per_cu / (sgprs * profile.simds_per_cu.max(1)))
        .clamp(1, profile.max_waves_per_simd);
    let wg_threads = dec
        .loaded
        .cs_threads
        .map_or(64, |[x, y, z]| (x * y * z).max(1));
    let wave_sz = if dec.loaded.wave64 { 64 } else { 32 };
    let waves_per_wg = wg_threads.div_ceil(wave_sz).max(1);
    let max_waves_by_lds = match profile.lds_bytes_per_cu.checked_div(dec.loaded.lds_bytes) {
        None => profile.max_waves_per_simd,
        Some(wgs) => (wgs.max(1) * waves_per_wg / profile.simds_per_cu.max(1))
            .clamp(1, profile.max_waves_per_simd),
    };

    let effective_waves_per_simd = max_waves_by_vgpr
        .min(max_waves_by_sgpr)
        .min(max_waves_by_lds)
        .min(profile.max_waves_per_simd);

    let limiting_factor = if effective_waves_per_simd == max_waves_by_vgpr
        && max_waves_by_vgpr < profile.max_waves_per_simd
    {
        format!("VGPR pressure ({vgprs} VGPRs/thread)")
    } else if effective_waves_per_simd == max_waves_by_lds
        && max_waves_by_lds < profile.max_waves_per_simd
    {
        format!("LDS allocation ({} B/workgroup)", dec.loaded.lds_bytes)
    } else if effective_waves_per_simd == max_waves_by_sgpr
        && max_waves_by_sgpr < profile.max_waves_per_simd
    {
        format!("SGPR pressure ({sgprs} SGPRs)")
    } else {
        "SIMD Wave Slot Cap (Max Occupancy)".into()
    };

    let occupancy_pct = (f64::from(effective_waves_per_simd) * 100.0)
        / f64::from(profile.max_waves_per_simd.max(1));

    let occupancy = OccupancyEstimate {
        profile_name: profile.name.clone(),
        max_waves_by_vgpr,
        max_waves_by_sgpr,
        max_waves_by_lds,
        effective_waves_per_simd,
        occupancy_pct,
        limiting_factor,
    };

    // Instruction latency & stall estimation
    let mut waitcnt_count = 0usize;
    let mut estim_valu = 0u64;
    let mut estim_mem = 0u64;
    for inst in &dec.instructions {
        let name = inst.name().unwrap_or("");
        if name.starts_with("s_waitcnt") {
            waitcnt_count += 1;
        }
        match crate::analysis::classify_instruction(inst) {
            InstCategory::Arithmetic => {
                estim_valu += if name.contains("rcp") || name.contains("sqrt") {
                    16
                } else {
                    4
                }
            }
            InstCategory::Memory => estim_mem += if name.starts_with("s_") { 25 } else { 180 },
            InstCategory::RayTracing => estim_mem += 240,
            InstCategory::ControlFlow => estim_valu += 4,
            InstCategory::SpecialSync => estim_mem += if name == "s_barrier" { 40 } else { 8 },
        }
    }

    let critical_chain_depth = estimate_ssa_depth(&dec.ir_readable);
    let dominant_bottleneck = if estim_mem > estim_valu * 2 {
        "Memory Latency Bound (high global/buffer stall exposure)".into()
    } else if dec.analysis.atomic_count >= 4 {
        "Atomic Contention / Coherence Bound".into()
    } else if dec.analysis.ray_tracing_count > 0 {
        "RT BVH Traversal Bound".into()
    } else {
        "VALU / Compute Balanced".into()
    };

    let stall_estimate = StallEstimate {
        estimated_valu_cycles: estim_valu,
        estimated_mem_cycles: estim_mem,
        raw_memory_deps: dec.ir_readable.memory_deps.len(),
        waitcnt_count,
        barrier_count: dec.analysis.barrier_count,
        critical_chain_depth,
        dominant_bottleneck,
    };

    let coalescing_notes = inspect_coalescing(&dec.ir_readable);
    let atomic_contention_risk = match dec.analysis.atomic_count {
        0 => "None".into(),
        1..=3 => format!("Low ({} atomic ops)", dec.analysis.atomic_count),
        4..=15 => format!("Moderate ({} atomic ops)", dec.analysis.atomic_count),
        n => format!("High ({n} atomic ops across active lanes)"),
    };

    let total_br = dec.analysis.divergent_branches + dec.analysis.uniform_branches;
    let wave_divergence_risk_pct = if total_br == 0 {
        0.0
    } else {
        (dec.analysis.divergent_branches as f64) * 100.0 / (total_br as f64)
    };

    let mut translation_overhead_notes = Vec::new();
    if dec.loaded.wave64 && !profile.supports_wave64 {
        translation_overhead_notes.push(format!(
            "Target profile '{}' lacks hardware Wave64: Wave64 mask/shuffle instructions require dual-wave emulation (~2x VGPR/lane coordination overhead).",
            profile.name
        ));
    }
    if dec.loaded.is_spilled_user_data {
        translation_overhead_notes.push(
            "Spilled user data ABI (s0/s1 40-bit VA): naive SLOT_MEMORY indirection adds extra pointer dereferences & potential global fences on PC.".into(),
        );
    }

    PerfAnalysisReport {
        notice: STATIC_PERF_NOTICE.into(),
        occupancy,
        stall_estimate,
        coalescing_notes,
        atomic_contention_risk,
        wave_divergence_risk_pct,
        translation_overhead_notes,
    }
}

fn estimate_ssa_depth(ir: &IrProgram) -> usize {
    ir.values
        .len()
        .min(ir.blocks.iter().map(|b| b.stmts.len()).sum::<usize>())
}

fn inspect_coalescing(ir: &IrProgram) -> Vec<CoalescingNote> {
    let mut notes = Vec::new();
    for b in &ir.blocks {
        for st in &b.stmts {
            if let IrStmt::Effect {
                op,
                args,
                source_offset,
                ..
            } = st
                && (op.contains("global_") || op.contains("buffer_"))
            {
                let uses_tid_x = args.iter().any(expr_mentions_tidx);
                let divergent = args.iter().any(|a| expr_is_divergent(a, ir));
                let (pattern, risk) = if uses_tid_x {
                    (
                        "Linear tid.x indexed access".into(),
                        "Low (coalesced warp transaction likely)".into(),
                    )
                } else if divergent {
                    (
                        "Per-lane indirect/divergent address".into(),
                        "High (uncoalesced scatter/gather risk)".into(),
                    )
                } else {
                    (
                        "Uniform / SGPR-offset address".into(),
                        "Low (broadcast / constant cache friendly)".into(),
                    )
                };
                notes.push(CoalescingNote {
                    offset: *source_offset,
                    op: op.clone(),
                    pattern,
                    risk,
                });
            }
        }
    }
    notes.truncate(64);
    notes
}

fn expr_mentions_tidx(e: &IrExpr) -> bool {
    match e {
        IrExpr::Input { name, .. } => name == "tid.x",
        IrExpr::Unary(_, x) => expr_mentions_tidx(x),
        IrExpr::Binary(_, a, b) => expr_mentions_tidx(a) || expr_mentions_tidx(b),
        IrExpr::Fma(a, b, c) => {
            expr_mentions_tidx(a) || expr_mentions_tidx(b) || expr_mentions_tidx(c)
        }
        _ => false,
    }
}

fn expr_is_divergent(e: &IrExpr, ir: &IrProgram) -> bool {
    match e {
        IrExpr::Val(id) => ir
            .values
            .get(&id.0)
            .is_some_and(|m| m.uniformity == Uniformity::Divergent),
        IrExpr::Unary(_, x) => expr_is_divergent(x, ir),
        IrExpr::Binary(_, a, b) => expr_is_divergent(a, ir) || expr_is_divergent(b, ir),
        _ => false,
    }
}
