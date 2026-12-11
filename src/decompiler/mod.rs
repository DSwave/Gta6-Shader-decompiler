use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::analysis::ShaderAnalysis;
use crate::analysis::cfg::{ControlFlowGraph, EdgeKind, dominates};
use crate::container::native::{HwStage, ResourceType, RootType};
use crate::container::{LoadedShader, stage_full};
use crate::ir::{BinOp, IrBlock, IrExpr, IrProgram, IrStmt, IrType, UnOp, fmt_f32};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecompileMode {
    Exact,
    Readable,
    Recompilable,
}

impl DecompileMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "Exact",
            Self::Readable => "Readable",
            Self::Recompilable => "Recompilable (DXC)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceLineSpan {
    pub hlsl_line: usize,
    pub block_id: usize,
    pub guest_offset: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct DecompiledHlsl {
    pub code: String,
    pub spans: Vec<SourceLineSpan>,
    pub unsupported_for_dxc: Vec<String>,
    pub used_irreducible_fallback: bool,
}

pub fn decompile_to_hlsl(
    shader: &LoadedShader,
    cfg: &ControlFlowGraph,
    ir: &IrProgram,
    analysis: &ShaderAnalysis,
    mode: DecompileMode,
) -> DecompiledHlsl {
    let mut ctx = EmitCtx {
        cfg,
        ir,
        mode,
        declared: HashSet::new(),
        multi_block_vars: find_cross_block_values(ir),
        visited_blocks: HashSet::new(),
        active_loops: HashSet::new(),
        hoisted_conds: HashMap::new(),
        spans: Vec::new(),
        unsupported_for_dxc: Vec::new(),
        out: String::with_capacity(8192),
        current_line: 1,
    };

    ctx.raw_line("// ============================================================================");
    ctx.raw_line(&format!(
        "// Reconstructed HLSL [{} Mode] — GTA VI ShaderLab",
        mode.label()
    ));
    ctx.raw_line(&format!("// Shader:       {}", shader.display_name));
    if let Some(ref pdb) = shader.metadata.pdb_path {
        ctx.raw_line(&format!("// PDB Source:   {pdb} [verified]"));
    }
    ctx.raw_line(&format!(
        "// Target Stage: {} | Wave{} | VGPRs={} SGPRs={} LDS={}B",
        stage_full(shader.stage),
        if shader.wave64 { 64 } else { 32 },
        shader.vgprs,
        shader.sgprs,
        shader.lds_bytes
    ));
    ctx.raw_line(&format!(
        "// Coverage:     {} insts ({:.1}% ALU, {:.1}% Mem, {:.1}% CF, {:.1}% RT/BVH, {:.1}% Sync/Spec)",
        analysis.total_instructions,
        analysis.pct(analysis.arithmetic_count),
        analysis.pct(analysis.memory_count),
        analysis.pct(analysis.control_flow_count),
        analysis.pct(analysis.ray_tracing_count),
        analysis.pct(analysis.special_sync_count),
    ));
    if shader.is_spilled_user_data {
        ctx.raw_line("// ABI [verified]: Root table spilled via 40-bit pointer (s0, s1 & 0xff)");
    }
    ctx.raw_line(
        "// ============================================================================\n",
    );

    emit_resources(&mut ctx, shader, analysis);
    emit_signatures(&mut ctx, shader);
    emit_entry_header(&mut ctx, shader, ir);

    // Pre-declare Phi values & cross-block temporaries at function scope so inner branches stay well-scoped
    let mut predeclared: Vec<(u32, &IrType, &str)> = Vec::new();
    for b in &ir.blocks {
        for st in &b.stmts {
            match st {
                IrStmt::Phi {
                    dst, reg_hint, ty, ..
                } => {
                    if ctx.declared.insert(dst.0) {
                        predeclared.push((dst.0, ty, reg_hint));
                    }
                }
                IrStmt::Assign {
                    dst, reg_hint, ty, ..
                } if ctx.multi_block_vars.contains(&dst.0) && ctx.declared.insert(dst.0) => {
                    predeclared.push((dst.0, ty, reg_hint));
                }
                _ => {}
            }
        }
    }
    if !predeclared.is_empty() {
        for (id, ty, reg) in predeclared {
            let init = default_init_for(ty);
            ctx.emit_line(
                1,
                0,
                None,
                &format!("{} t{id} = {init}; // SSA/phi ({reg})", ty.hlsl_name()),
            );
        }
        ctx.raw_line("");
    }

    // Bind any uninitialized registers referenced as inputs cleanly in Recompilable mode
    if mode == DecompileMode::Recompilable {
        for (name, ty) in &ir.inputs {
            if !name.starts_with("tid.")
                && !name.starts_with("vertexId")
                && !name.starts_with("instanceId")
                && !name.contains('.')
            {
                let init = default_init_for(ty);
                ctx.emit_line(
                    1,
                    0,
                    None,
                    &format!(
                        "{} {name} = {init}; // [inferred HW register input]",
                        ty.hlsl_name()
                    ),
                );
            }
        }
    }

    let reducible = is_cfg_reducible(cfg);
    if !cfg.blocks.is_empty() {
        if reducible {
            ctx.emit_region(0, None, 1);
        } else {
            ctx.emit_irreducible_state_machine();
        }
    }

    if (shader.stage == HwStage::Ps && !shader.metadata.outputs.is_empty())
        || shader.stage == HwStage::Vs
    {
        ctx.emit_line(1, 0, None, "return output;");
    }
    ctx.raw_line("}");

    DecompiledHlsl {
        code: ctx.out,
        spans: ctx.spans,
        unsupported_for_dxc: ctx.unsupported_for_dxc,
        used_irreducible_fallback: !reducible,
    }
}

fn find_cross_block_values(ir: &IrProgram) -> HashSet<u32> {
    let mut set = HashSet::new();
    for (vid, meta) in &ir.values {
        if meta.use_count == 0 {
            continue;
        }
        for b in &ir.blocks {
            if b.id == meta.def_block {
                continue;
            }
            let used_here = b.stmts.iter().any(|st| stmt_uses(st, *vid))
                || b.term_cond.as_ref().is_some_and(|c| expr_uses(c, *vid));
            if used_here {
                set.insert(*vid);
                break;
            }
        }
    }
    set
}

fn stmt_uses(st: &IrStmt, target: u32) -> bool {
    match st {
        IrStmt::Phi { incoming, .. } => incoming.iter().any(|&(_, v)| v.0 == target),
        IrStmt::Assign { expr, .. } => expr_uses(expr, target),
        IrStmt::Effect { args, .. } => args.iter().any(|a| expr_uses(a, target)),
        IrStmt::BvhIntersect {
            node_addr,
            ray_extent,
            origin_or_addrs,
            ..
        } => {
            expr_uses(node_addr, target)
                || expr_uses(ray_extent, target)
                || origin_or_addrs.iter().any(|a| expr_uses(a, target))
        }
        IrStmt::Export { values, .. } => values.iter().any(|v| expr_uses(v, target)),
        IrStmt::Barrier { .. } => false,
    }
}

fn expr_uses(e: &IrExpr, target: u32) -> bool {
    match e {
        IrExpr::Val(v) => v.0 == target,
        IrExpr::Unary(_, x) => expr_uses(x, target),
        IrExpr::Binary(_, a, b) => expr_uses(a, target) || expr_uses(b, target),
        IrExpr::Fma(a, b, c) | IrExpr::Lerp(a, b, c) => {
            expr_uses(a, target) || expr_uses(b, target) || expr_uses(c, target)
        }
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => expr_uses(cond, target) || expr_uses(if_true, target) || expr_uses(if_false, target),
        IrExpr::Intrinsic { args, .. } => args.iter().any(|a| expr_uses(a, target)),
        _ => false,
    }
}

fn is_cfg_reducible(cfg: &ControlFlowGraph) -> bool {
    let n = cfg.blocks.len();
    if n == 0 {
        return true;
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mark {
        Unvisited,
        Visiting,
        Done,
    }
    fn dfs(u: usize, cfg: &ControlFlowGraph, marks: &mut [Mark]) -> bool {
        marks[u] = Mark::Visiting;
        for edge in &cfg.blocks[u].succs {
            let v = edge.to;
            match marks[v] {
                Mark::Visiting => {
                    if !dominates(&cfg.idom, v, u) {
                        return false;
                    }
                }
                Mark::Unvisited => {
                    if !dfs(v, cfg, marks) {
                        return false;
                    }
                }
                Mark::Done => {}
            }
        }
        marks[u] = Mark::Done;
        true
    }
    let mut marks = vec![Mark::Unvisited; n];
    for b in 0..n {
        if marks[b] == Mark::Unvisited && !dfs(b, cfg, &mut marks) {
            return false;
        }
    }
    true
}

fn default_init_for(ty: &IrType) -> &'static str {
    match ty {
        IrType::F32 => "0.0f",
        IrType::F16 => "(half)0.0",
        IrType::Bool => "false",
        IrType::Vec4F32 => "float4(0, 0, 0, 0)",
        IrType::I32 => "0",
        _ => "0u",
    }
}

fn emit_resources(ctx: &mut EmitCtx<'_>, shader: &LoadedShader, analysis: &ShaderAnalysis) {
    let mut emitted_any = false;
    if analysis.ray_tracing_count > 0 {
        ctx.raw_line("RaytracingAccelerationStructure g_SceneBVH : register(t0, space200); // [inferred] Xbox BVH handle");
        emitted_any = true;
    }
    if let Some(ref np) = shader.native {
        let mut reg_counters = [0u32; 4];
        for r in &np.used {
            let decl = match r.kind {
                ResourceType::Uav => {
                    let reg = reg_counters[1];
                    reg_counters[1] += 1;
                    format!(
                        "RWByteAddressBuffer uav_{}_{} : register(u{}); // [verified FSSM] bound={} stride={} dwords={}",
                        r.slot, reg, reg, r.lower_bound, r.stride, r.dwords
                    )
                }
                ResourceType::Srv => {
                    let reg = reg_counters[0];
                    reg_counters[0] += 1;
                    if r.dwords >= 8 {
                        format!(
                            "Texture2D<float4> srv_tex_{}_{} : register(t{}); // [verified FSSM] bound={}",
                            r.slot, reg, reg, r.lower_bound
                        )
                    } else {
                        format!(
                            "ByteAddressBuffer srv_buf_{}_{} : register(t{}); // [verified FSSM] bound={} dwords={}",
                            r.slot, reg, reg, r.lower_bound, r.dwords
                        )
                    }
                }
                ResourceType::Sampler => {
                    let reg = reg_counters[3];
                    reg_counters[3] += 1;
                    format!(
                        "SamplerState samp_{}_{} : register(s{}); // [verified FSSM]",
                        r.slot, reg, reg
                    )
                }
                ResourceType::Cbv => {
                    let reg = reg_counters[2];
                    reg_counters[2] += 1;
                    format!(
                        "cbuffer CB_{}_{} : register(b{}) {{ uint4 cb{}_data[64]; }};",
                        r.slot, reg, reg, reg
                    )
                }
                ResourceType::Other(k) => {
                    format!(
                        "// Resource slot={} kind=Other({k}) bound={}",
                        r.slot, r.lower_bound
                    )
                }
            };
            ctx.raw_line(&decl);
            emitted_any = true;
        }
        for l in &np.layout {
            if l.root == RootType::Constants {
                ctx.raw_line(&format!(
                    "cbuffer RootConstants_slot{} : register(b{}, space99) {{ uint root_const_{}[{}]; }};",
                    l.slot, l.slot, l.slot, l.sgprs
                ));
                emitted_any = true;
            }
        }
    }
    if ctx.mode == DecompileMode::Recompilable && shader.is_spilled_user_data {
        ctx.raw_line(
            "cbuffer RecompilableSpilledRoot : register(b98, space0) { uint root_spilled[64]; };",
        );
        emitted_any = true;
    }
    if emitted_any {
        ctx.raw_line("");
    }
}

fn emit_signatures(ctx: &mut EmitCtx<'_>, shader: &LoadedShader) {
    let inputs = &shader.metadata.inputs;
    let outputs = &shader.metadata.outputs;

    match shader.stage {
        HwStage::Ps if !inputs.is_empty() => {
            ctx.raw_line("struct PS_Input {");
            for (i, el) in inputs.iter().enumerate() {
                ctx.raw_line(&format!(
                    "    {} in{i} : {}{};",
                    el.hlsl_type(),
                    el.semantic_name,
                    el.semantic_index
                ));
            }
            ctx.raw_line("};\n");
            if !outputs.is_empty() {
                ctx.raw_line("struct PS_Output {");
                for (i, el) in outputs.iter().enumerate() {
                    ctx.raw_line(&format!(
                        "    {} target{i} : {}{};",
                        el.hlsl_type(),
                        el.semantic_name,
                        el.semantic_index
                    ));
                }
                ctx.raw_line("};\n");
            }
        }
        HwStage::Vs => {
            ctx.raw_line("struct VS_Output {");
            if outputs.is_empty() {
                ctx.raw_line("    float4 pos : SV_Position;");
            } else {
                for (i, el) in outputs.iter().enumerate() {
                    ctx.raw_line(&format!(
                        "    {} out{i} : {}{};",
                        el.hlsl_type(),
                        el.semantic_name,
                        el.semantic_index
                    ));
                }
            }
            ctx.raw_line("};\n");
        }
        _ => {}
    }
}

fn emit_entry_header(ctx: &mut EmitCtx<'_>, shader: &LoadedShader, _ir: &IrProgram) {
    match shader.stage {
        HwStage::Cs => {
            let [x, y, z] = shader.cs_threads.unwrap_or([64, 1, 1]);
            ctx.raw_line(&format!("[numthreads({x}, {y}, {z})]"));
            ctx.raw_line(
                "void CSMain(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)\n{",
            );
        }
        HwStage::Ps => {
            if shader.metadata.outputs.is_empty() {
                ctx.raw_line("float4 PSMain(PS_Input input) : SV_Target0\n{");
            } else {
                ctx.raw_line("PS_Output PSMain(PS_Input input)\n{");
                ctx.raw_line("    PS_Output output = (PS_Output)0;");
            }
        }
        HwStage::Vs => {
            ctx.raw_line(
                "VS_Output VSMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)\n{",
            );
            ctx.raw_line("    VS_Output output = (VS_Output)0;");
        }
        HwStage::Ms => {
            let [x, y, z] = shader.cs_threads.unwrap_or([128, 1, 1]);
            ctx.raw_line(&format!("[numthreads({x}, {y}, {z})]"));
            ctx.raw_line("[outputtopology(\"triangle\")]");
            ctx.raw_line("void MSMain(uint gtid : SV_GroupThreadID, uint gid : SV_GroupID)\n{");
        }
        _ => ctx.raw_line("void main()\n{"),
    }
}

struct EmitCtx<'a> {
    cfg: &'a ControlFlowGraph,
    ir: &'a IrProgram,
    mode: DecompileMode,
    declared: HashSet<u32>,
    multi_block_vars: HashSet<u32>,
    visited_blocks: HashSet<usize>,
    active_loops: HashSet<usize>,
    /// Branch conditions saved to a variable before a block's phi copies,
    /// which may overwrite values the condition reads.
    hoisted_conds: HashMap<usize, String>,
    spans: Vec<SourceLineSpan>,
    unsupported_for_dxc: Vec<String>,
    out: String,
    current_line: usize,
}

impl<'a> EmitCtx<'a> {
    fn raw_line(&mut self, text: &str) {
        for part in text.lines() {
            let _ = writeln!(self.out, "{part}");
            self.current_line += 1;
        }
        if text.is_empty() {
            self.out.push('\n');
            self.current_line += 1;
        }
    }

    fn emit_line(
        &mut self,
        indent: usize,
        block_id: usize,
        guest_offset: Option<usize>,
        text: &str,
    ) {
        self.spans.push(SourceLineSpan {
            hlsl_line: self.current_line,
            block_id,
            guest_offset,
        });
        for _ in 0..indent {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
        self.current_line += 1;
    }

    fn emit_irreducible_state_machine(&mut self) {
        self.emit_line(
            1,
            0,
            None,
            "uint _cfg_pc = 0u; // Irreducible CFG state-machine fallback",
        );
        self.emit_line(1, 0, None, "while (true) {");
        self.emit_line(2, 0, None, "switch (_cfg_pc) {");
        for b in &self.cfg.blocks {
            self.emit_line(
                2,
                b.id,
                Some(b.start_offset),
                &format!("case {}u: {{", b.id),
            );
            self.emit_block(b.id, 3);
            if b.ends_with_endpgm {
                self.emit_line(3, b.id, None, "return;");
            } else if let Some((taken, not_taken)) = split_cond_succs(&b.succs) {
                let cond_s = self.block_cond(b.id);
                self.emit_line(
                    3,
                    b.id,
                    None,
                    &format!("_cfg_pc = ({cond_s}) ? {taken}u : {not_taken}u; break;"),
                );
            } else if let Some(s0) = b.succs.first() {
                self.emit_line(3, b.id, None, &format!("_cfg_pc = {}u; break;", s0.to));
            } else {
                self.emit_line(3, b.id, None, "return;");
            }
            self.emit_line(2, b.id, None, "}");
        }
        self.emit_line(2, 0, None, "default: return;");
        self.emit_line(2, 0, None, "}");
        self.emit_line(1, 0, None, "}");
    }

    fn emit_region(&mut self, bid: usize, stop_at: Option<usize>, indent: usize) {
        let mut cur = Some(bid);
        while let Some(b) = cur {
            if Some(b) == stop_at || self.visited_blocks.contains(&b) {
                break;
            }
            if indent > 24 {
                self.emit_line(indent, b, None, &format!("// [depth cap -> B{b}]"));
                break;
            }

            if !self.active_loops.contains(&b) && self.cfg.loop_for_header(b).is_some() {
                self.active_loops.insert(b);
                let l = self.cfg.loop_for_header(b).unwrap();
                let loop_exit = l
                    .body
                    .iter()
                    .flat_map(|&m| self.cfg.blocks[m].succs.iter())
                    .map(|e| e.to)
                    .find(|succ| !l.body.contains(succ));

                self.emit_line(
                    indent,
                    b,
                    Some(self.cfg.blocks[b].start_offset),
                    &format!("while (true) {{ // Loop B{b}"),
                );
                self.visited_blocks.insert(b);
                self.emit_block(b, indent + 1);

                let succs = &self.cfg.blocks[b].succs;
                if let Some((taken, not_taken)) = split_cond_succs(succs) {
                    let cond_s = self.block_cond(b);
                    if !l.body.contains(&taken) {
                        self.emit_line(indent + 1, b, None, &format!("if ({cond_s}) {{ break; }}"));
                        self.emit_region(not_taken, Some(b), indent + 1);
                    } else if !l.body.contains(&not_taken) {
                        self.emit_line(
                            indent + 1,
                            b,
                            None,
                            &format!("if (!({cond_s})) {{ break; }}"),
                        );
                        self.emit_region(taken, Some(b), indent + 1);
                    } else {
                        self.emit_branch_or_seq(b, loop_exit.or(stop_at), indent + 1);
                    }
                } else if let Some(s0) = succs.first()
                    && s0.to != b
                    && l.body.contains(&s0.to)
                {
                    self.emit_region(s0.to, Some(b), indent + 1);
                }

                self.emit_line(indent, b, None, "}");
                self.active_loops.remove(&b);
                cur = loop_exit.filter(|e| Some(*e) != stop_at);
                continue;
            }

            self.visited_blocks.insert(b);
            self.emit_block(b, indent);

            if self.cfg.blocks[b].ends_with_endpgm {
                self.emit_line(indent, b, None, "return;");
                break;
            }

            cur = self.emit_branch_or_seq(b, stop_at, indent);
        }
    }

    fn emit_branch_or_seq(
        &mut self,
        bid: usize,
        stop_at: Option<usize>,
        indent: usize,
    ) -> Option<usize> {
        let succs = &self.cfg.blocks[bid].succs;
        if succs.is_empty() {
            return None;
        }
        if succs.len() == 1 {
            let next = succs[0].to;
            if succs[0].is_backedge && self.active_loops.contains(&next) {
                self.emit_line(indent, bid, None, &format!("continue; // -> B{next}"));
                return None;
            }
            if Some(next) == stop_at {
                return None;
            }
            return Some(next);
        }

        if let Some((taken, not_taken)) = split_cond_succs(succs) {
            let merge = self.cfg.ipdom.get(bid).copied().flatten().or(stop_at);
            let cond_s = self.block_cond(bid);

            let has_then = Some(taken) != merge && !self.visited_blocks.contains(&taken);
            let has_else = Some(not_taken) != merge && !self.visited_blocks.contains(&not_taken);

            if has_then && has_else {
                self.emit_line(indent, bid, None, &format!("if ({cond_s}) {{"));
                self.emit_region(taken, merge, indent + 1);
                self.emit_line(indent, bid, None, "} else {");
                self.emit_region(not_taken, merge, indent + 1);
                self.emit_line(indent, bid, None, "}");
                return merge.filter(|&m| Some(m) != stop_at);
            } else if has_then {
                self.emit_line(indent, bid, None, &format!("if ({cond_s}) {{"));
                self.emit_region(taken, merge, indent + 1);
                self.emit_line(indent, bid, None, "}");
                return merge.filter(|&m| Some(m) != stop_at);
            } else if has_else {
                self.emit_line(indent, bid, None, &format!("if (!({cond_s})) {{"));
                self.emit_region(not_taken, merge, indent + 1);
                self.emit_line(indent, bid, None, "}");
                return merge.filter(|&m| Some(m) != stop_at);
            }
        }
        None
    }

    fn block_cond(&self, bid: usize) -> String {
        self.hoisted_conds
            .get(&bid)
            .cloned()
            .unwrap_or_else(|| fmt_block_cond(&self.ir.blocks[bid]))
    }

    /// A block's statements, then the values its successors' phis take from it.
    fn emit_block(&mut self, bid: usize, indent: usize) {
        self.emit_block_stmts(&self.ir.blocks[bid], indent);
        self.emit_phi_copies(bid, indent);
    }

    /// Phi variables are assigned on the way out of each predecessor. The
    /// copies are parallel: when one reads another phi being assigned here,
    /// all go through temporaries first.
    fn emit_phi_copies(&mut self, bid: usize, indent: usize) {
        let mut targets: Vec<usize> = self.cfg.blocks[bid].succs.iter().map(|e| e.to).collect();
        targets.sort_unstable();
        targets.dedup();
        let mut copies: Vec<(u32, &IrType, u32)> = Vec::new();
        for t in targets {
            for st in &self.ir.blocks[t].stmts {
                if let IrStmt::Phi {
                    dst, ty, incoming, ..
                } = st
                    && let Some(&(_, src)) = incoming.iter().find(|&&(p, _)| p == bid)
                    && src != *dst
                {
                    copies.push((dst.0, ty, src.0));
                }
            }
        }
        if copies.is_empty() {
            return;
        }
        if split_cond_succs(&self.cfg.blocks[bid].succs).is_some() {
            let cond = fmt_block_cond(&self.ir.blocks[bid]);
            self.emit_line(indent, bid, None, &format!("bool c{bid} = {cond};"));
            self.hoisted_conds.insert(bid, format!("c{bid}"));
        }
        let dsts: HashSet<u32> = copies.iter().map(|c| c.0).collect();
        let staged = copies.iter().any(|c| dsts.contains(&c.2));
        for &(dst, ty, src) in &copies {
            let value = self.retyped(src, ty);
            if staged {
                let name = ty.hlsl_name();
                self.emit_line(indent, bid, None, &format!("{name} p{dst} = {value};"));
            } else {
                self.emit_line(indent, bid, None, &format!("t{dst} = {value}; // phi"));
            }
        }
        if staged {
            for &(dst, ..) in &copies {
                self.emit_line(indent, bid, None, &format!("t{dst} = p{dst}; // phi"));
            }
        }
    }

    /// `t{src}` as a `ty`, keeping its bits.
    fn retyped(&self, src: u32, ty: &IrType) -> String {
        let from = self.ir.values.get(&src).map(|m| &m.ty);
        let v = format!("t{src}");
        match (from, ty) {
            (Some(IrType::U32 | IrType::I32), IrType::F32) => format!("asfloat({v})"),
            (Some(IrType::F32), IrType::U32) => format!("asuint({v})"),
            (Some(IrType::F32), IrType::I32) => format!("asint({v})"),
            (Some(IrType::U32 | IrType::I32 | IrType::U64), IrType::Bool) => format!("({v} != 0)"),
            _ => v,
        }
    }

    fn emit_block_stmts(&mut self, block: &IrBlock, indent: usize) {
        if block.id > 0 && !block.stmts.is_empty() {
            self.emit_line(indent, block.id, None, &format!("// block B{}", block.id));
        }
        for st in &block.stmts {
            match st {
                IrStmt::Phi { .. } => {
                    // Already pre-declared & updated along incoming predecessors via SSA assignments
                }
                IrStmt::Assign {
                    dst,
                    reg_hint,
                    ty,
                    expr,
                    source_offset,
                    ..
                } => {
                    if let IrExpr::UnsupportedOp { mnemonic, .. } = expr {
                        self.unsupported_for_dxc.push(mnemonic.clone());
                    }
                    if matches!(expr, IrExpr::Intrinsic { name, .. } if is_non_dxc_intrinsic(name))
                        && let IrExpr::Intrinsic { name, .. } = expr
                    {
                        self.unsupported_for_dxc.push(name.clone());
                    }
                    let vname = format!("t{}", dst.0);
                    let rhs = fmt_hlsl_expr(expr, true, self.mode);
                    let off_note = if self.mode == DecompileMode::Exact {
                        format!(" // @{source_offset:#06x} {reg_hint}")
                    } else {
                        format!(" // {reg_hint}")
                    };
                    if self.declared.insert(dst.0) {
                        self.emit_line(
                            indent,
                            block.id,
                            Some(*source_offset),
                            &format!("{} {vname} = {rhs};{off_note}", ty.hlsl_name()),
                        );
                    } else {
                        self.emit_line(
                            indent,
                            block.id,
                            Some(*source_offset),
                            &format!("{vname} = {rhs};{off_note}"),
                        );
                    }
                }
                IrStmt::BvhIntersect {
                    dst_regs,
                    is_64bit,
                    node_addr,
                    ray_extent,
                    origin_or_addrs,
                    source_offset,
                } => {
                    self.unsupported_for_dxc.push(
                        if *is_64bit {
                            "image_bvh64_intersect_ray"
                        } else {
                            "image_bvh_intersect_ray"
                        }
                        .into(),
                    );
                    let n = fmt_hlsl_expr(node_addr, true, self.mode);
                    let t = fmt_hlsl_expr(ray_extent, true, self.mode);
                    let extra: Vec<String> = origin_or_addrs
                        .iter()
                        .map(|e| fmt_hlsl_expr(e, true, self.mode))
                        .collect();
                    self.emit_line(
                        indent,
                        block.id,
                        Some(*source_offset),
                        &format!(
                            "// Hardware BVH{} step ({dst_regs}): node={n}, tmax={t}, desc=[{}]",
                            if *is_64bit { "64" } else { "" },
                            extra.join(", ")
                        ),
                    );
                }
                IrStmt::Effect {
                    op,
                    args,
                    comment,
                    source_offset,
                    ..
                } => {
                    if is_non_dxc_intrinsic(op) {
                        self.unsupported_for_dxc.push(op.clone());
                    }
                    let a: Vec<String> = args
                        .iter()
                        .map(|e| fmt_hlsl_expr(e, true, self.mode))
                        .collect();
                    let note = comment
                        .as_deref()
                        .map(|c| format!(" // {c}"))
                        .unwrap_or_default();
                    if self.mode == DecompileMode::Recompilable && is_non_dxc_intrinsic(op) {
                        self.emit_line(
                            indent,
                            block.id,
                            Some(*source_offset),
                            &format!("// [UNSUPPORTED_FOR_DXC] {op}({});{note}", a.join(", ")),
                        );
                    } else {
                        self.emit_line(
                            indent,
                            block.id,
                            Some(*source_offset),
                            &format!("{op}({});{note}", a.join(", ")),
                        );
                    }
                }
                IrStmt::Export {
                    target,
                    values,
                    done,
                    source_offset,
                } => {
                    let a: Vec<String> = values
                        .iter()
                        .map(|e| fmt_hlsl_expr(e, true, self.mode))
                        .collect();
                    self.emit_line(
                        indent,
                        block.id,
                        Some(*source_offset),
                        &format!(
                            "// export {target} = float4({});{}",
                            a.join(", "),
                            if *done { " [done]" } else { "" }
                        ),
                    );
                }
                IrStmt::Barrier {
                    kind,
                    source_offset,
                } => {
                    self.emit_line(indent, block.id, Some(*source_offset), &format!("{kind};"));
                }
            }
        }
    }
}

/// Whether an intrinsic or effect has no HLSL spelling: everything named
/// after an ISA opcode, and the lifter's own placeholders.
fn is_non_dxc_intrinsic(op: &str) -> bool {
    [
        "v_",
        "s_",
        "ds_",
        "image_",
        "tbuffer_",
        "scratch_",
        "lane_mask_bit",
    ]
    .iter()
    .any(|p| op.starts_with(p))
        || op.contains("bvh")
        || op.starts_with("global_")
        || op.starts_with("flat_")
        || op.starts_with("buffer_")
        || op.starts_with("s_load")
        || op.starts_with("s_addk")
        || op.starts_with("s_bitset")
        || op.contains("sendmsg")
        || op.contains("permlane")
        || op.contains("bpermute")
        || op.contains("ds_swizzle")
}

fn split_cond_succs(succs: &[crate::analysis::cfg::CfgEdge]) -> Option<(usize, usize)> {
    let taken = succs.iter().find(|e| e.kind == EdgeKind::CondTaken)?.to;
    let not_taken = succs.iter().find(|e| e.kind == EdgeKind::CondNotTaken)?.to;
    Some((taken, not_taken))
}

fn fmt_block_cond(block: &IrBlock) -> String {
    if let Some(ref expr) = block.term_cond {
        fmt_hlsl_expr(expr, true, DecompileMode::Readable)
    } else if let Some(ref raw) = block.term_cond_raw {
        raw.clone()
    } else {
        "true".into()
    }
}

fn fmt_hlsl_expr(e: &IrExpr, top_level: bool, mode: DecompileMode) -> String {
    match e {
        IrExpr::Val(v) => format!("t{}", v.0),
        IrExpr::Input { name, .. } => name.clone(),
        IrExpr::ConstF32(f) => fmt_f32(*f),
        IrExpr::ConstU32(u) => {
            if *u <= 64 {
                format!("{u}u")
            } else {
                format!("{u:#x}u")
            }
        }
        IrExpr::ConstI32(i) => format!("{i}"),
        IrExpr::Unary(op, x) => {
            let inner = fmt_hlsl_expr(x, false, mode);
            match op {
                UnOp::Neg => format!("-{inner}"),
                UnOp::Abs => format!("abs({inner})"),
                UnOp::BitNot => format!("~{inner}"),
                UnOp::LogNot => format!("!{inner}"),
                UnOp::Sqrt => format!("sqrt({inner})"),
                UnOp::Rsqrt => format!("rsqrt({inner})"),
                UnOp::Rcp => format!("rcp({inner})"),
                UnOp::Sin => format!("sin({inner})"),
                UnOp::Cos => format!("cos({inner})"),
                UnOp::Exp2 => format!("exp2({inner})"),
                UnOp::Log2 => format!("log2({inner})"),
                UnOp::Floor => format!("floor({inner})"),
                UnOp::Ceil => format!("ceil({inner})"),
                UnOp::Trunc => format!("trunc({inner})"),
                UnOp::Frac => format!("frac({inner})"),
                UnOp::Saturate => format!("saturate({})", fmt_hlsl_expr(x, true, mode)),
                UnOp::FToI => format!("(int){inner}"),
                UnOp::FToU => format!("(uint){inner}"),
                UnOp::IToF | UnOp::UToF => format!("(float){inner}"),
                UnOp::F16ToF32 => format!("f16tof32({inner})"),
                UnOp::F32ToF16 => format!("f32tof16({inner})"),
                UnOp::AsInt => format!("asint({})", fmt_hlsl_expr(x, true, mode)),
                UnOp::AsUint => format!("asuint({})", fmt_hlsl_expr(x, true, mode)),
                UnOp::AsFloat => format!("asfloat({})", fmt_hlsl_expr(x, true, mode)),
            }
        }
        IrExpr::Binary(op, a, b) => {
            let is_fn = matches!(op, BinOp::Min | BinOp::Max);
            let sa = fmt_hlsl_expr(a, is_fn, mode);
            let sb = fmt_hlsl_expr(b, is_fn, mode);
            match op {
                BinOp::Min => return format!("min({sa}, {sb})"),
                BinOp::Max => return format!("max({sa}, {sb})"),
                _ => {}
            }
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::BitAnd => "&",
                BinOp::BitOr => "|",
                BinOp::BitXor => "^",
                BinOp::Shl => "<<",
                BinOp::Shr | BinOp::Ashr => ">>",
                BinOp::Eq => "==",
                BinOp::Ne => "!=",
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::Min | BinOp::Max => unreachable!(),
            };
            let body = format!("{sa} {sym} {sb}");
            if top_level { body } else { format!("({body})") }
        }
        IrExpr::Fma(a, b, c) => {
            if mode == DecompileMode::Exact {
                format!(
                    "fma({}, {}, {})",
                    fmt_hlsl_expr(a, true, mode),
                    fmt_hlsl_expr(b, true, mode),
                    fmt_hlsl_expr(c, true, mode)
                )
            } else {
                let body = format!(
                    "{} * {} + {}",
                    fmt_hlsl_expr(a, false, mode),
                    fmt_hlsl_expr(b, false, mode),
                    fmt_hlsl_expr(c, false, mode)
                );
                if top_level { body } else { format!("({body})") }
            }
        }
        IrExpr::Lerp(a, b, t) => format!(
            "lerp({}, {}, {})",
            fmt_hlsl_expr(a, true, mode),
            fmt_hlsl_expr(b, true, mode),
            fmt_hlsl_expr(t, true, mode)
        ),
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => {
            let body = format!(
                "{} ? {} : {}",
                fmt_hlsl_expr(cond, false, mode),
                fmt_hlsl_expr(if_true, false, mode),
                fmt_hlsl_expr(if_false, false, mode)
            );
            if top_level { body } else { format!("({body})") }
        }
        IrExpr::LoadSpilledParam {
            user_data_idx,
            slot_desc,
        } => {
            if mode == DecompileMode::Recompilable {
                format!("root_spilled[{user_data_idx}]")
            } else {
                format!("root_spilled[{user_data_idx} /* {slot_desc} */]")
            }
        }
        IrExpr::Intrinsic { name, args } => {
            let a: Vec<String> = args.iter().map(|x| fmt_hlsl_expr(x, true, mode)).collect();
            format!("{name}({})", a.join(", "))
        }
        IrExpr::UnsupportedOp {
            mnemonic,
            raw_words,
        } => {
            format!(
                "0u /* UNSUPPORTED {mnemonic} ({} words) */",
                raw_words.len()
            )
        }
    }
}
