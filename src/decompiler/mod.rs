use std::collections::HashSet;
use std::fmt::Write as _;

use crate::analysis::ShaderAnalysis;
use crate::analysis::cfg::{ControlFlowGraph, EdgeKind};
use crate::container::native::{HwStage, ResourceType, RootType};
use crate::container::{LoadedShader, stage_full};
use crate::ir::{BinOp, IrBlock, IrExpr, IrProgram, IrStmt, UnOp, fmt_f32};

pub fn decompile_to_hlsl(
    shader: &LoadedShader,
    cfg: &ControlFlowGraph,
    ir: &IrProgram,
    analysis: &ShaderAnalysis,
) -> String {
    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "// ============================================================================");
    let _ = writeln!(out, "// Reconstructed HLSL — GTA VI ShaderLab Decompiler");
    let _ = writeln!(out, "// Shader:       {}", shader.display_name);
    if let Some(ref pdb) = shader.metadata.pdb_path {
        let _ = writeln!(out, "// PDB Source:   {pdb}");
    }
    let _ = writeln!(
        out,
        "// Target Stage: {} | Wave{} | VGPRs={} SGPRs={} LDS={}B",
        stage_full(shader.stage),
        if shader.wave64 { 64 } else { 32 },
        shader.vgprs,
        shader.sgprs,
        shader.lds_bytes
    );
    let _ = writeln!(
        out,
        "// Instructions: {} ({:.1}% ALU, {:.1}% Mem, {:.1}% CF, {:.1}% RT/BVH, {:.1}% Sync/Special)",
        analysis.total_instructions,
        analysis.pct(analysis.arithmetic_count),
        analysis.pct(analysis.memory_count),
        analysis.pct(analysis.control_flow_count),
        analysis.pct(analysis.ray_tracing_count),
        analysis.pct(analysis.special_sync_count),
    );
    if shader.is_spilled_user_data {
        let _ = writeln!(out, "// ABI Note:     Root table spilled to 40-bit pointer (s0, s1 & 0xff)");
    }
    let _ = writeln!(out, "// ============================================================================\n");

    emit_resources(&mut out, shader, analysis);
    emit_signatures(&mut out, shader);

    match shader.stage {
        HwStage::Cs => {
            let [x, y, z] = shader.cs_threads.unwrap_or([64, 1, 1]);
            let _ = writeln!(out, "[numthreads({x}, {y}, {z})]");
            let _ = writeln!(
                out,
                "void CSMain(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)\n{{"
            );
        }
        HwStage::Ps => {
            if shader.metadata.outputs.is_empty() {
                let _ = writeln!(out, "float4 PSMain(PS_Input input) : SV_Target0\n{{");
            } else {
                let _ = writeln!(out, "PS_Output PSMain(PS_Input input)\n{{");
                let _ = writeln!(out, "    PS_Output output = (PS_Output)0;");
            }
        }
        HwStage::Vs => {
            let _ = writeln!(out, "VS_Output VSMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)\n{{");
            let _ = writeln!(out, "    VS_Output output = (VS_Output)0;");
        }
        HwStage::Ms => {
            let [x, y, z] = shader.cs_threads.unwrap_or([128, 1, 1]);
            let _ = writeln!(out, "[numthreads({x}, {y}, {z})]");
            let _ = writeln!(out, "[outputtopology(\"triangle\")]");
            let _ = writeln!(out, "void MSMain(uint gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)\n{{");
        }
        _ => {
            let _ = writeln!(out, "void main()\n{{");
        }
    }

    if !ir.inputs.is_empty() && shader.stage != HwStage::Cs && shader.stage != HwStage::Ps && shader.stage != HwStage::Vs {
        for (name, ty) in &ir.inputs {
            let _ = writeln!(out, "    // input {} {name};", ty.hlsl_name());
        }
    }

    let mut ctx = EmitCtx {
        cfg,
        ir,
        declared: HashSet::new(),
        visited_blocks: HashSet::new(),
        active_loops: HashSet::new(),
        out,
    };

    if !cfg.blocks.is_empty() {
        ctx.emit_region(0, None, 1);
    }

    if shader.stage == HwStage::Ps && !shader.metadata.outputs.is_empty() {
        let _ = writeln!(ctx.out, "    return output;");
    } else if shader.stage == HwStage::Vs {
        let _ = writeln!(ctx.out, "    return output;");
    }
    let _ = writeln!(ctx.out, "}}");
    ctx.out
}

fn emit_resources(out: &mut String, shader: &LoadedShader, analysis: &ShaderAnalysis) {
    let mut emitted_any = false;
    if analysis.ray_tracing_count > 0 {
        let _ = writeln!(out, "RaytracingAccelerationStructure g_SceneBVH : register(t0, space200); // Mapped from Xbox BVH descriptor");
        emitted_any = true;
    }
    if let Some(ref np) = shader.native {
        let mut reg_counters = [0u32; 4]; // srv, uav, cbv, sampler
        for r in &np.used {
            let decl = match r.kind {
                ResourceType::Uav => {
                    let reg = reg_counters[1];
                    reg_counters[1] += 1;
                    format!(
                        "RWByteAddressBuffer uav_{}_{reg} : register(u{}, space0); // dwords={} stride={}",
                        r.slot, r.lower_bound, r.dwords, r.stride
                    )
                }
                ResourceType::Srv => {
                    let reg = reg_counters[0];
                    reg_counters[0] += 1;
                    if r.dwords >= 8 {
                        format!(
                            "Texture2D<float4> srv_tex_{}_{reg} : register(t{}, space0); // dwords={}",
                            r.slot, r.lower_bound, r.dwords
                        )
                    } else {
                        format!(
                            "ByteAddressBuffer srv_buf_{}_{reg} : register(t{}, space0); // dwords={} stride={}",
                            r.slot, r.lower_bound, r.dwords, r.stride
                        )
                    }
                }
                ResourceType::Sampler => {
                    let reg = reg_counters[3];
                    reg_counters[3] += 1;
                    format!("SamplerState samp_{}_{reg} : register(s{}, space0);", r.slot, r.lower_bound)
                }
                ResourceType::Cbv => {
                    let reg = reg_counters[2];
                    reg_counters[2] += 1;
                    format!(
                        "cbuffer CB_{}_{reg} : register(b{}, space0) {{ uint4 cb{reg}_data[64]; }};",
                        r.slot, r.lower_bound
                    )
                }
                ResourceType::Other(k) => {
                    format!("// Resource slot={} kind=Other({k}) lower_bound={}", r.slot, r.lower_bound)
                }
            };
            let spilled_note = if u32::from(r.user_data) >= 16 {
                " // spilled user-data table"
            } else {
                ""
            };
            let _ = writeln!(out, "{decl}{spilled_note}");
            emitted_any = true;
        }
        for l in &np.layout {
            if l.root == RootType::Constants {
                let _ = writeln!(
                    out,
                    "cbuffer RootConstants_slot{} : register(b{}, space99) {{ uint root_const_{}[{}]; }};",
                    l.slot, l.slot, l.slot, l.sgprs
                );
                emitted_any = true;
            }
        }
    }
    if !shader.metadata.root_params.is_empty() && !emitted_any {
        for p in &shader.metadata.root_params {
            let _ = writeln!(out, "// RootSlot[{}] {} ({}): {}", p.slot, p.kind, p.visibility, p.detail);
            emitted_any = true;
        }
    }
    if emitted_any {
        out.push('\n');
    }
}

fn emit_signatures(out: &mut String, shader: &LoadedShader) {
    let inputs = &shader.metadata.inputs;
    let outputs = &shader.metadata.outputs;

    match shader.stage {
        HwStage::Ps if !inputs.is_empty() => {
            let _ = writeln!(out, "struct PS_Input {{");
            for (i, el) in inputs.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "    {} in{i} : {}{};",
                    el.hlsl_type(),
                    el.semantic_name,
                    el.semantic_index
                );
            }
            let _ = writeln!(out, "}};\n");
            if !outputs.is_empty() {
                let _ = writeln!(out, "struct PS_Output {{");
                for (i, el) in outputs.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "    {} target{i} : {}{};",
                        el.hlsl_type(),
                        el.semantic_name,
                        el.semantic_index
                    );
                }
                let _ = writeln!(out, "}};\n");
            }
        }
        HwStage::Vs => {
            let _ = writeln!(out, "struct VS_Output {{");
            if outputs.is_empty() {
                let _ = writeln!(out, "    float4 pos : SV_Position;");
            } else {
                for (i, el) in outputs.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "    {} out{i} : {}{};",
                        el.hlsl_type(),
                        el.semantic_name,
                        el.semantic_index
                    );
                }
            }
            let _ = writeln!(out, "}};\n");
        }
        _ => {}
    }
}

struct EmitCtx<'a> {
    cfg: &'a ControlFlowGraph,
    ir: &'a IrProgram,
    declared: HashSet<u32>,
    visited_blocks: HashSet<usize>,
    active_loops: HashSet<usize>,
    out: String,
}

impl<'a> EmitCtx<'a> {
    fn emit_region(&mut self, bid: usize, stop_at: Option<usize>, indent: usize) {
        let mut cur = Some(bid);
        while let Some(b) = cur {
            if Some(b) == stop_at || self.visited_blocks.contains(&b) {
                break;
            }
            if indent > 24 {
                self.indent_line(indent, &format!("// [depth cap -> B{b}]"));
                break;
            }

            // Natural loop header
            if !self.active_loops.contains(&b) && self.cfg.loop_for_header(b).is_some() {
                self.active_loops.insert(b);
                let l = self.cfg.loop_for_header(b).unwrap();
                let loop_exit = l
                    .body
                    .iter()
                    .flat_map(|&m| self.cfg.blocks[m].succs.iter())
                    .map(|e| e.to)
                    .find(|succ| !l.body.contains(succ));

                self.indent_line(indent, &format!("while (true) {{ // Loop header B{b}"));
                self.visited_blocks.insert(b);
                self.emit_block_stmts(&self.ir.blocks[b], indent + 1);

                let succs = &self.cfg.blocks[b].succs;
                if let Some((taken, not_taken)) = split_cond_succs(succs) {
                    let cond_s = fmt_block_cond(&self.ir.blocks[b]);
                    if !l.body.contains(&taken) {
                        self.indent_line(indent + 1, &format!("if ({cond_s}) {{ break; }}"));
                        self.emit_region(not_taken, Some(b), indent + 1);
                    } else if !l.body.contains(&not_taken) {
                        self.indent_line(indent + 1, &format!("if (!({cond_s})) {{ break; }}"));
                        self.emit_region(taken, Some(b), indent + 1);
                    } else {
                        self.emit_branch_or_seq(b, loop_exit.or(stop_at), indent + 1);
                    }
                } else if let Some(s0) = succs.first() {
                    if s0.to != b && l.body.contains(&s0.to) {
                        self.emit_region(s0.to, Some(b), indent + 1);
                    }
                }

                self.indent_line(indent, "}");
                self.active_loops.remove(&b);
                cur = loop_exit.filter(|e| Some(*e) != stop_at);
                continue;
            }

            self.visited_blocks.insert(b);
            self.emit_block_stmts(&self.ir.blocks[b], indent);

            if self.cfg.blocks[b].ends_with_endpgm {
                self.indent_line(indent, "return;");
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
                self.indent_line(indent, &format!("continue; // -> B{next}"));
                return None;
            }
            if Some(next) == stop_at {
                return None;
            }
            return Some(next);
        }

        if let Some((taken, not_taken)) = split_cond_succs(succs) {
            let merge = self.cfg.ipdom.get(bid).copied().flatten().or(stop_at);
            let cond_s = fmt_block_cond(&self.ir.blocks[bid]);

            let has_then = Some(taken) != merge && !self.visited_blocks.contains(&taken);
            let has_else = Some(not_taken) != merge && !self.visited_blocks.contains(&not_taken);

            if has_then && has_else {
                self.indent_line(indent, &format!("if ({cond_s}) {{"));
                self.emit_region(taken, merge, indent + 1);
                self.indent_line(indent, "} else {");
                self.emit_region(not_taken, merge, indent + 1);
                self.indent_line(indent, "}");
                return merge.filter(|&m| Some(m) != stop_at);
            } else if has_then {
                self.indent_line(indent, &format!("if ({cond_s}) {{"));
                self.emit_region(taken, merge, indent + 1);
                self.indent_line(indent, "}");
                return merge.filter(|&m| Some(m) != stop_at);
            } else if has_else {
                self.indent_line(indent, &format!("if (!({cond_s})) {{"));
                self.emit_region(not_taken, merge, indent + 1);
                self.indent_line(indent, "}");
                return merge.filter(|&m| Some(m) != stop_at);
            }
        }
        None
    }

    fn emit_block_stmts(&mut self, block: &IrBlock, indent: usize) {
        if block.id > 0 && !block.stmts.is_empty() {
            self.indent_line(indent, &format!("// block B{}", block.id));
        }
        for st in &block.stmts {
            match st {
                IrStmt::Assign {
                    dst,
                    reg_hint,
                    ty,
                    expr,
                    ..
                } => {
                    let vname = format!("t{}", dst.0);
                    let rhs = fmt_hlsl_expr(expr, true);
                    if self.declared.insert(dst.0) {
                        self.indent_line(
                            indent,
                            &format!("{} {vname} = {rhs}; // {reg_hint}", ty.hlsl_name()),
                        );
                    } else {
                        self.indent_line(indent, &format!("{vname} = {rhs}; // {reg_hint}"));
                    }
                }
                IrStmt::BvhIntersect {
                    dst_regs,
                    is_64bit,
                    node_addr,
                    ray_extent,
                    origin_or_addrs,
                } => {
                    let n = fmt_hlsl_expr(node_addr, true);
                    let t = fmt_hlsl_expr(ray_extent, true);
                    let extra: Vec<String> = origin_or_addrs
                        .iter()
                        .map(|e| fmt_hlsl_expr(e, true))
                        .collect();
                    self.indent_line(
                        indent,
                        &format!(
                            "// Hardware RT BVH{} step ({dst_regs}): node={n}, tmax={t}, desc=[{}]",
                            if *is_64bit { "64" } else { "" },
                            extra.join(", ")
                        ),
                    );
                    self.indent_line(
                        indent,
                        "// Native DXR translation: RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(g_SceneBVH, ...); q.Proceed();",
                    );
                }
                IrStmt::Effect { op, args, comment } => {
                    let a: Vec<String> = args.iter().map(|e| fmt_hlsl_expr(e, true)).collect();
                    let note = comment
                        .as_deref()
                        .map(|c| format!(" // {c}"))
                        .unwrap_or_default();
                    self.indent_line(indent, &format!("{op}({});{note}", a.join(", ")));
                }
                IrStmt::Export { target, values, done } => {
                    let a: Vec<String> = values.iter().map(|e| fmt_hlsl_expr(e, true)).collect();
                    if target.starts_with("SV_Target") {
                        self.indent_line(
                            indent,
                            &format!(
                                "// export {target} = float4({});{}",
                                a.join(", "),
                                if *done { " [done]" } else { "" }
                            ),
                        );
                    } else {
                        self.indent_line(
                            indent,
                            &format!("// export {target} = float4({});", a.join(", ")),
                        );
                    }
                }
                IrStmt::Barrier { kind } => {
                    self.indent_line(indent, &format!("{kind};"));
                }
            }
        }
    }

    fn indent_line(&mut self, level: usize, text: &str) {
        for _ in 0..level {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }
}

fn split_cond_succs(succs: &[crate::analysis::cfg::CfgEdge]) -> Option<(usize, usize)> {
    let taken = succs.iter().find(|e| e.kind == EdgeKind::CondTaken)?.to;
    let not_taken = succs.iter().find(|e| e.kind == EdgeKind::CondNotTaken)?.to;
    Some((taken, not_taken))
}

fn fmt_block_cond(block: &IrBlock) -> String {
    if let Some(ref expr) = block.term_cond {
        fmt_hlsl_expr(expr, true)
    } else if let Some(ref raw) = block.term_cond_raw {
        raw.clone()
    } else {
        "cond".into()
    }
}

fn fmt_hlsl_expr(e: &IrExpr, top_level: bool) -> String {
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
            let inner = fmt_hlsl_expr(x, false);
            let s = match op {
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
                UnOp::Saturate => format!("saturate({})", fmt_hlsl_expr(x, true)),
                UnOp::FToI => format!("(int){inner}"),
                UnOp::FToU => format!("(uint){inner}"),
                UnOp::IToF | UnOp::UToF => format!("(float){inner}"),
                UnOp::F16ToF32 => format!("f16tof32({inner})"),
                UnOp::F32ToF16 => format!("f32tof16({inner})"),
            };
            let _ = top_level;
            s
        }
        IrExpr::Binary(op, a, b) => {
            let is_fn = matches!(op, BinOp::Min | BinOp::Max);
            let sa = fmt_hlsl_expr(a, is_fn);
            let sb = fmt_hlsl_expr(b, is_fn);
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
            if top_level {
                body
            } else {
                format!("({body})")
            }
        }
        IrExpr::Fma(a, b, c) => {
            let body = format!(
                "{} * {} + {}",
                fmt_hlsl_expr(a, false),
                fmt_hlsl_expr(b, false),
                fmt_hlsl_expr(c, false)
            );
            if top_level {
                body
            } else {
                format!("({body})")
            }
        }
        IrExpr::Lerp(a, b, t) => format!(
            "lerp({}, {}, {})",
            fmt_hlsl_expr(a, true),
            fmt_hlsl_expr(b, true),
            fmt_hlsl_expr(t, true)
        ),
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => {
            let body = format!(
                "{} ? {} : {}",
                fmt_hlsl_expr(cond, false),
                fmt_hlsl_expr(if_true, false),
                fmt_hlsl_expr(if_false, false)
            );
            if top_level {
                body
            } else {
                format!("({body})")
            }
        }
        IrExpr::LoadSpilledParam {
            user_data_idx,
            slot_desc,
        } => format!("root_spilled[{user_data_idx} /* {slot_desc} */]"),
        IrExpr::Intrinsic { name, args } => {
            let a: Vec<String> = args.iter().map(|x| fmt_hlsl_expr(x, true)).collect();
            format!("{name}({})", a.join(", "))
        }
    }
}
