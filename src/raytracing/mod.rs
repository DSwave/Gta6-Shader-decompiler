use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use crate::analysis::cfg::ControlFlowGraph;
use crate::container::LoadedShader;
use crate::isa::{Encoding, Fields, Instruction};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RayQueryCandidateStatus {
    NotRayTracing,
    StrongRayQueryCandidate,
    NeedsTraversalLoopRewrite,
    NonTrivialBlocked,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BvhCallSite {
    pub offset: usize,
    pub block_id: usize,
    pub opcode: String,
    pub is_64bit_va: bool,
    pub a16: bool,
    pub in_natural_loop: bool,
    pub enclosing_loop_blocks: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RayTracingAnalysis {
    pub bvh_call_count: usize,
    pub call_sites: Vec<BvhCallSite>,
    pub traversal_loop_count: usize,
    pub uses_lds_traversal_stack: bool,
    pub uses_scratch_stack: bool,
    pub global_pointer_loads: usize,
    pub buffer_atomics: usize,
    pub candidate_status: RayQueryCandidateStatus,
    pub eligibility_reasons: Vec<String>,
    pub blockers: Vec<String>,
}

pub fn analyze_ray_tracing(
    shader: &LoadedShader,
    insts: &[Instruction],
    cfg: &ControlFlowGraph,
) -> RayTracingAnalysis {
    let mut call_sites = Vec::new();
    let mut uses_lds_traversal_stack = false;
    let mut uses_scratch_stack = false;
    let mut global_pointer_loads = 0usize;
    let mut buffer_atomics = 0usize;
    let mut loop_headers_with_bvh: BTreeSet<usize> = BTreeSet::new();

    // Map each instruction index to its block ID
    let mut inst_block = vec![0usize; insts.len()];
    for blk in &cfg.blocks {
        for &ii in &blk.inst_indices {
            if ii < inst_block.len() {
                inst_block[ii] = blk.id;
            }
        }
    }

    for (ii, inst) in insts.iter().enumerate() {
        let name = inst.name().unwrap_or("");
        if name.contains("bvh") {
            let bid = inst_block[ii];
            let loop_info = cfg.loops.iter().find(|l| l.body.contains(&bid));
            if let Some(l) = loop_info {
                loop_headers_with_bvh.insert(l.header);
            }
            let a16 = matches!(inst.fields(shader.wave64), Fields::Image { a16: true, .. });
            call_sites.push(BvhCallSite {
                offset: inst.offset,
                block_id: bid,
                opcode: name.to_owned(),
                is_64bit_va: name.contains("64"),
                a16,
                in_natural_loop: loop_info.is_some(),
                enclosing_loop_blocks: loop_info.map_or(0, |l| l.body.len()),
            });
        }
        if matches!(inst.encoding, Encoding::Ds)
            && (name.contains("read") || name.contains("write"))
        {
            uses_lds_traversal_stack = true;
        }
        if matches!(inst.encoding, Encoding::Scratch) {
            uses_scratch_stack = true;
        }
        if matches!(inst.encoding, Encoding::Global | Encoding::Flat) && name.contains("load") {
            global_pointer_loads += 1;
        }
        if name.contains("atomic") {
            buffer_atomics += 1;
        }
    }

    if call_sites.is_empty() {
        return RayTracingAnalysis {
            bvh_call_count: 0,
            call_sites,
            traversal_loop_count: 0,
            uses_lds_traversal_stack,
            uses_scratch_stack,
            global_pointer_loads,
            buffer_atomics,
            candidate_status: RayQueryCandidateStatus::NotRayTracing,
            eligibility_reasons: Vec::new(),
            blockers: Vec::new(),
        };
    }

    let mut eligibility_reasons = Vec::new();
    let mut blockers = Vec::new();

    if !loop_headers_with_bvh.is_empty() {
        eligibility_reasons.push(format!(
            "Found {} natural BVH traversal loop(s) wrapping {} intersection call(s); short-stack pattern matches standard inline ray-query loop structure.",
            loop_headers_with_bvh.len(),
            call_sites.len()
        ));
    } else {
        blockers.push("BVH intersection instruction sits outside any recognized natural loop (single-step or unrolled inline traversal).".into());
    }

    if call_sites.iter().any(|c| c.is_64bit_va) {
        blockers.push("Uses image_bvh64_intersect_ray (raw 64-bit/40-bit Xbox node GPU VAs); host BLAS/TLAS VA remapping + XboxBvhBuilder replacement required before RayQuery TraceRayInline works.".into());
    }
    if shader.is_spilled_user_data {
        blockers.push("Spilled user-data ABI routes acceleration-structure pointers through s0/(s1 & 0xff) instead of standard root SRVs.".into());
    }
    if uses_lds_traversal_stack {
        eligibility_reasons.push("Traversal stack uses LDS/groupshared array, which can be elided when replacing software loop with hardware RayQuery traversal.".into());
    }
    if uses_scratch_stack {
        blockers.push("Uses per-lane Scratch memory stack for traversal state; lifting requires isolating hit state outputs cleanly from stack spill writes.".into());
    }
    if shader.wave64 {
        blockers.push("Wave64 wave-mask semantics around traversal termination conditions require careful per-lane EXEC verification.".into());
    }

    let candidate_status = if blockers.is_empty() && !loop_headers_with_bvh.is_empty() {
        RayQueryCandidateStatus::StrongRayQueryCandidate
    } else if !loop_headers_with_bvh.is_empty() && call_sites.len() <= 8 {
        RayQueryCandidateStatus::NeedsTraversalLoopRewrite
    } else {
        RayQueryCandidateStatus::NonTrivialBlocked
    };

    RayTracingAnalysis {
        bvh_call_count: call_sites.len(),
        call_sites,
        traversal_loop_count: loop_headers_with_bvh.len(),
        uses_lds_traversal_stack,
        uses_scratch_stack,
        global_pointer_loads,
        buffer_atomics,
        candidate_status,
        eligibility_reasons,
        blockers,
    }
}
