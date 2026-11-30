use std::collections::{BTreeMap, HashMap};

use crate::analysis::cfg::ControlFlowGraph;
use crate::container::LoadedShader;
use crate::container::native::HwStage;
use crate::isa::{Encoding, Fields, Instruction, NULL, Operand};

use super::{
    BinOp, BitWidth, FpPrecision, IrBlock, IrExpr, IrProgram, IrStmt, IrType, MemoryDependency,
    MemorySpace, UnOp, Uniformity, ValueId, ValueMeta,
};

struct Lifter<'a> {
    shader: &'a LoadedShader,
    next_id: u32,
    reg_vals: HashMap<String, (ValueId, IrType)>,
    values: BTreeMap<u32, ValueMeta>,
    inputs: BTreeMap<String, IrType>,
    last_scc: Option<IrExpr>,
    last_vcc: Option<IrExpr>,
    last_scc_uniform: bool,
    spilled_ptr_regs: HashMap<String, bool>,
    current_block: usize,
}

impl<'a> Lifter<'a> {
    fn new(shader: &'a LoadedShader) -> Self {
        let mut spilled_ptr_regs = HashMap::new();
        if shader.is_spilled_user_data {
            spilled_ptr_regs.insert("s0".into(), true);
            spilled_ptr_regs.insert("s1".into(), true);
        }
        Self {
            shader,
            next_id: 0,
            reg_vals: HashMap::new(),
            values: BTreeMap::new(),
            inputs: BTreeMap::new(),
            last_scc: None,
            last_vcc: None,
            last_scc_uniform: true,
            spilled_ptr_regs,
            current_block: 0,
        }
    }

    fn fresh_meta(
        &mut self,
        ty: IrType,
        width: BitWidth,
        uniformity: Uniformity,
        precision: FpPrecision,
        reg_hint: String,
        def_offset: Option<usize>,
    ) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        self.values.insert(
            id.0,
            ValueMeta {
                ty,
                width,
                uniformity,
                precision,
                reg_hint,
                def_block: self.current_block,
                def_offset,
                use_count: 0,
            },
        );
        id
    }

    fn semantic_input_name(&self, reg: &str) -> String {
        match (self.shader.stage, reg) {
            (HwStage::Cs, "v0") => "tid.x".into(),
            (HwStage::Cs, "v1") => "tid.y".into(),
            (HwStage::Cs, "v2") => "tid.z".into(),
            (HwStage::Vs, "v0") => "vertexId".into(),
            (HwStage::Vs, "v2") => "primitiveId".into(),
            (HwStage::Vs, "v3") => "instanceId".into(),
            (HwStage::Ps, "v0") => "bary_i".into(),
            (HwStage::Ps, "v1") => "bary_j".into(),
            (HwStage::Ps, "v2") => "fragPos.x".into(),
            (HwStage::Ps, "v3") => "fragPos.y".into(),
            _ => reg.to_owned(),
        }
    }

    fn read_operand(&mut self, op: &Operand, expect_float: bool) -> IrExpr {
        match *op {
            Operand::Const(c) => const_expr(c, expect_float),
            Operand::Literal(lit) => {
                if expect_float {
                    let f = f32::from_bits(lit);
                    if f.is_finite() && (f == 0.0 || (f.abs() >= 1e-5 && f.abs() <= 1e6)) {
                        IrExpr::ConstF32(f)
                    } else {
                        IrExpr::ConstU32(lit)
                    }
                } else {
                    IrExpr::ConstU32(lit)
                }
            }
            Operand::Scalar { code, .. } => {
                if code == NULL {
                    return IrExpr::ConstU32(0);
                }
                if code == 251 || code == 106 || code == 107 {
                    return self.last_vcc.clone().unwrap_or_else(|| IrExpr::Input {
                        name: "vcc".into(),
                        ty: IrType::Bool,
                    });
                }
                if code == 253 {
                    return self.last_scc.clone().unwrap_or_else(|| IrExpr::Input {
                        name: "scc".into(),
                        ty: IrType::Bool,
                    });
                }
                let rname = scalar_name(code);
                if let Some(&(vid, _)) = self.reg_vals.get(&rname) {
                    IrExpr::Val(vid)
                } else {
                    let ty = if expect_float {
                        IrType::F32
                    } else {
                        IrType::U32
                    };
                    let sname = self.semantic_input_name(&rname);
                    self.inputs
                        .entry(sname.clone())
                        .or_insert_with(|| ty.clone());
                    IrExpr::Input { name: sname, ty }
                }
            }
            Operand::Vector { reg, .. } => {
                let rname = format!("v{reg}");
                if let Some(&(vid, _)) = self.reg_vals.get(&rname) {
                    IrExpr::Val(vid)
                } else {
                    let ty = if expect_float {
                        IrType::F32
                    } else {
                        IrType::U32
                    };
                    let sname = self.semantic_input_name(&rname);
                    self.inputs
                        .entry(sname.clone())
                        .or_insert_with(|| ty.clone());
                    IrExpr::Input { name: sname, ty }
                }
            }
            Operand::Attr { index, chan, high } => {
                let ch = ['x', 'y', 'z', 'w'][usize::from(chan.min(3))];
                let sem = self
                    .shader
                    .metadata
                    .inputs
                    .iter()
                    .find(|i| i.register == u32::from(index))
                    .map(|i| format!("{}{}.{}", i.semantic_name, i.semantic_index, ch))
                    .unwrap_or_else(|| {
                        format!("attr{index}.{ch}{}", if high { "_hi" } else { "" })
                    });
                self.inputs.entry(sem.clone()).or_insert(IrType::F32);
                IrExpr::Input {
                    name: sem,
                    ty: if high { IrType::F16 } else { IrType::F32 },
                }
            }
        }
    }

    fn apply_valu_src(
        &mut self,
        op: &Operand,
        idx: usize,
        abs: u8,
        neg: u8,
        expect_float: bool,
    ) -> IrExpr {
        let mut e = self.read_operand(op, expect_float);
        if (abs & (1 << idx)) != 0 {
            e = IrExpr::Unary(UnOp::Abs, Box::new(e));
        }
        if (neg & (1 << idx)) != 0 {
            e = IrExpr::Unary(UnOp::Neg, Box::new(e));
        }
        e
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_dst(
        &mut self,
        op: &Operand,
        ty: IrType,
        width: BitWidth,
        uniformity: Uniformity,
        precision: FpPrecision,
        expr: IrExpr,
        stmts: &mut Vec<IrStmt>,
        guarded: bool,
        source_offset: usize,
    ) {
        let reg_hint = match *op {
            Operand::Vector { reg, .. } => format!("v{reg}"),
            Operand::Scalar { code, .. } => {
                if code == NULL {
                    return;
                }
                scalar_name(code)
            }
            _ => return,
        };
        let vid = self.fresh_meta(
            ty.clone(),
            width,
            uniformity,
            precision,
            reg_hint.clone(),
            Some(source_offset),
        );
        self.reg_vals.insert(reg_hint.clone(), (vid, ty.clone()));
        stmts.push(IrStmt::Assign {
            dst: vid,
            reg_hint,
            ty,
            expr,
            exec_guarded: guarded,
            source_offset,
        });
    }
}

pub fn lift_program(
    shader: &LoadedShader,
    insts: &[Instruction],
    cfg: &ControlFlowGraph,
) -> IrProgram {
    let mut lifter = Lifter::new(shader);
    let mut ir_blocks: Vec<Option<IrBlock>> = vec![None; cfg.blocks.len()];
    let mut live_in: HashMap<usize, HashMap<String, (ValueId, IrType)>> = HashMap::new();
    let mut live_out: HashMap<usize, HashMap<String, (ValueId, IrType)>> = HashMap::new();
    let mut phi_placeholders: Vec<(usize, String, ValueId)> = Vec::new();
    let mut memory_deps: Vec<MemoryDependency> = Vec::new();

    for &bid in &cfg.rpo {
        let blk = &cfg.blocks[bid];
        lifter.current_block = bid;
        let mut stmts = Vec::new();

        // Multi-block SSA entry setup & Phi insertion
        let reached_preds: Vec<usize> = blk
            .preds
            .iter()
            .copied()
            .filter(|p| live_out.contains_key(p))
            .collect();
        let is_loop_header = cfg.loop_for_header(bid).is_some();

        lifter.reg_vals.clear();
        if reached_preds.len() == 1 && !is_loop_header {
            lifter.reg_vals = live_out[&reached_preds[0]].clone();
        } else if !reached_preds.is_empty() {
            let mut candidate_regs: BTreeMap<String, IrType> = BTreeMap::new();
            for &p in &reached_preds {
                for (r, (_, t)) in &live_out[&p] {
                    candidate_regs.entry(r.clone()).or_insert_with(|| t.clone());
                }
            }
            for (reg, ty) in candidate_regs {
                let mut distinct_vals: Vec<(usize, ValueId)> = Vec::new();
                for &p in &reached_preds {
                    if let Some(&(vid, _)) = live_out[&p].get(&reg) {
                        distinct_vals.push((p, vid));
                    }
                }
                let first_val = distinct_vals.first().map(|x| x.1);
                let all_same = !is_loop_header
                    && first_val.is_some()
                    && distinct_vals.iter().all(|x| Some(x.1) == first_val);
                if all_same {
                    lifter.reg_vals.insert(reg, (first_val.unwrap(), ty));
                } else {
                    let phi_id = lifter.fresh_meta(
                        ty.clone(),
                        infer_width(&ty),
                        if reg.starts_with('v') {
                            Uniformity::Divergent
                        } else {
                            Uniformity::Uniform
                        },
                        FpPrecision::IntegerOrMask,
                        reg.clone(),
                        Some(blk.start_offset),
                    );
                    lifter.reg_vals.insert(reg.clone(), (phi_id, ty.clone()));
                    phi_placeholders.push((bid, reg.clone(), phi_id));
                    stmts.push(IrStmt::Phi {
                        dst: phi_id,
                        reg_hint: reg,
                        ty,
                        incoming: distinct_vals,
                    });
                }
            }
        }
        live_in.insert(bid, lifter.reg_vals.clone());

        let mut term_cond = None;
        let mut term_cond_raw = None;
        let mut term_uniform = true;
        let mut last_space_access: HashMap<MemorySpace, (usize, bool)> = HashMap::new();

        for &ii in &blk.inst_indices {
            let inst = &insts[ii];
            let off = inst.offset;

            let Some(name) = inst.name() else {
                // Unknown instruction: preserve explicitly without fabricating semantics
                let dst_id = lifter.fresh_meta(
                    IrType::Unknown,
                    BitWidth::B32,
                    Uniformity::Divergent,
                    FpPrecision::IntegerOrMask,
                    "unk".into(),
                    Some(off),
                );
                stmts.push(IrStmt::Assign {
                    dst: dst_id,
                    reg_hint: "unk".into(),
                    ty: IrType::Unknown,
                    expr: IrExpr::UnsupportedOp {
                        mnemonic: format!("{:?}_{:#x}", inst.encoding, inst.opcode),
                        raw_words: inst.words.clone(),
                    },
                    exec_guarded: true,
                    source_offset: off,
                });
                continue;
            };

            let expect_float = is_float_op(name);
            let precision = infer_precision(name);

            match inst.fields(shader.wave64) {
                Fields::Valu(v) => {
                    let s0 = v
                        .src
                        .first()
                        .map(|o| lifter.apply_valu_src(o, 0, v.abs, v.neg, expect_float));
                    let s1 = v
                        .src
                        .get(1)
                        .map(|o| lifter.apply_valu_src(o, 1, v.abs, v.neg, expect_float));
                    let s2 = v
                        .src
                        .get(2)
                        .map(|o| lifter.apply_valu_src(o, 2, v.abs, v.neg, expect_float));

                    if name.starts_with("v_cmp") || name.starts_with("v_cmpx") {
                        if let (Some(a), Some(b)) = (s0, s1) {
                            let cmp = map_cmp_op(name, a, b);
                            lifter.last_vcc = Some(cmp.clone());
                            if let Some(dst) = v.dst.as_ref().or(v.carry.as_ref()) {
                                lifter.bind_dst(
                                    dst,
                                    IrType::Bool,
                                    BitWidth::B1,
                                    Uniformity::Divergent,
                                    FpPrecision::IntegerOrMask,
                                    cmp,
                                    &mut stmts,
                                    true,
                                    off,
                                );
                            }
                        }
                        continue;
                    }

                    if name == "v_cndmask_b32" {
                        if let (Some(f_branch), Some(t_branch)) = (s0, s1) {
                            let cond = s2.unwrap_or_else(|| {
                                lifter.last_vcc.clone().unwrap_or(IrExpr::Input {
                                    name: "vcc".into(),
                                    ty: IrType::Bool,
                                })
                            });
                            let expr = IrExpr::Select {
                                cond: Box::new(cond),
                                if_true: Box::new(t_branch),
                                if_false: Box::new(f_branch),
                            };
                            if let Some(dst) = v.dst.as_ref() {
                                lifter.bind_dst(
                                    dst,
                                    IrType::F32,
                                    BitWidth::B32,
                                    Uniformity::Divergent,
                                    FpPrecision::ExactIEEE,
                                    expr,
                                    &mut stmts,
                                    true,
                                    off,
                                );
                            }
                        }
                        continue;
                    }

                    let dst_ty = infer_dst_type(name);
                    let width = infer_width(&dst_ty);
                    let mut expr_opt =
                        lift_valu_expr(name, s0, s1, s2, &mut lifter, v.dst.as_ref());
                    if let Some(mut e) = expr_opt.take() {
                        if v.clamp {
                            e = IrExpr::Unary(UnOp::Saturate, Box::new(e));
                        }
                        match v.omod {
                            1 => {
                                e = IrExpr::Binary(
                                    BinOp::Mul,
                                    Box::new(e),
                                    Box::new(IrExpr::ConstF32(2.0)),
                                );
                            }
                            2 => {
                                e = IrExpr::Binary(
                                    BinOp::Mul,
                                    Box::new(e),
                                    Box::new(IrExpr::ConstF32(4.0)),
                                );
                            }
                            3 => {
                                e = IrExpr::Binary(
                                    BinOp::Mul,
                                    Box::new(e),
                                    Box::new(IrExpr::ConstF32(0.5)),
                                );
                            }
                            _ => {}
                        }
                        if let Some(dst) = v.dst.as_ref() {
                            lifter.bind_dst(
                                dst,
                                dst_ty,
                                width,
                                Uniformity::Divergent,
                                precision,
                                e,
                                &mut stmts,
                                true,
                                off,
                            );
                        }
                    } else if let Some(dst) = v.dst.as_ref() {
                        let args: Vec<IrExpr> = v
                            .src
                            .iter()
                            .enumerate()
                            .map(|(k, o)| lifter.apply_valu_src(o, k, v.abs, v.neg, expect_float))
                            .collect();
                        let e = IrExpr::Intrinsic {
                            name: name.to_owned(),
                            args,
                        };
                        lifter.bind_dst(
                            dst,
                            dst_ty,
                            width,
                            Uniformity::Divergent,
                            precision,
                            e,
                            &mut stmts,
                            true,
                            off,
                        );
                    }
                }
                Fields::Sop { dst, src, imm } => {
                    let mut args: Vec<IrExpr> = src
                        .iter()
                        .map(|o| lifter.read_operand(o, expect_float))
                        .collect();
                    if let Some(k) = imm {
                        args.push(IrExpr::ConstU32(u32::from(k)));
                    }
                    if name.starts_with("s_cmp") || name.starts_with("s_bitcmp") {
                        if args.len() >= 2 {
                            let cmp = map_cmp_op(name, args[0].clone(), args[1].clone());
                            lifter.last_scc = Some(cmp);
                            lifter.last_scc_uniform = true;
                        }
                        continue;
                    }
                    if (name == "s_and_saveexec_b64" || name == "s_and_saveexec_b32")
                        && let Some(a) = args.first()
                    {
                        lifter.last_scc = Some(a.clone());
                        lifter.last_scc_uniform = false;
                    }
                    if let Some(ref d) = dst {
                        let dname = match *d {
                            Operand::Scalar { code, .. } => scalar_name(code),
                            _ => "s_dst".into(),
                        };
                        if let Some(Operand::Scalar { code: s0c, .. }) = src.first() {
                            let sn = scalar_name(*s0c);
                            if lifter.spilled_ptr_regs.get(&sn).copied() == Some(true)
                                && (name.starts_with("s_mov") || name.starts_with("s_and_b"))
                            {
                                lifter.spilled_ptr_regs.insert(dname, true);
                            }
                        }
                        let ty = if expect_float {
                            IrType::F32
                        } else if name.ends_with("b64") || name.ends_with("u64") {
                            IrType::U64
                        } else {
                            IrType::U32
                        };
                        let w = infer_width(&ty);
                        let expr = lift_salu_expr(name, args);
                        lifter.bind_dst(
                            d,
                            ty,
                            w,
                            Uniformity::Uniform,
                            FpPrecision::IntegerOrMask,
                            expr,
                            &mut stmts,
                            false,
                            off,
                        );
                    }
                }
                Fields::Smem {
                    data,
                    base,
                    offset,
                    soffset,
                    ..
                } => {
                    record_mem_dep(
                        &mut last_space_access,
                        &mut memory_deps,
                        bid,
                        off,
                        MemorySpace::ConstantBuffer,
                        false,
                    );
                    let base_reg = match base {
                        Operand::Scalar { code, .. } => scalar_name(code),
                        _ => "s_base".into(),
                    };
                    let base_expr = lifter.read_operand(&base, false);
                    let off_expr = if matches!(soffset, Operand::Const(125)) {
                        IrExpr::ConstI32(offset)
                    } else {
                        lifter.read_operand(&soffset, false)
                    };
                    let is_spilled_load = lifter.spilled_ptr_regs.get(&base_reg).copied()
                        == Some(true)
                        || (lifter.shader.is_spilled_user_data
                            && matches!(base, Operand::Scalar { code: 0, .. }));
                    if let Some(ref d) = data {
                        if is_spilled_load && offset >= 0 && (offset % 4) == 0 {
                            let ud_idx = 16 + (offset as u32) / 4;
                            let desc = resolve_spilled_slot_desc(lifter.shader, ud_idx);
                            lifter.bind_dst(
                                d,
                                IrType::U32,
                                BitWidth::B32,
                                Uniformity::Uniform,
                                FpPrecision::IntegerOrMask,
                                IrExpr::LoadSpilledParam {
                                    user_data_idx: ud_idx,
                                    slot_desc: desc,
                                },
                                &mut stmts,
                                false,
                                off,
                            );
                        } else {
                            lifter.bind_dst(
                                d,
                                IrType::U32,
                                BitWidth::B32,
                                Uniformity::Uniform,
                                FpPrecision::IntegerOrMask,
                                IrExpr::Intrinsic {
                                    name: name.to_owned(),
                                    args: vec![base_expr, off_expr],
                                },
                                &mut stmts,
                                false,
                                off,
                            );
                        }
                    }
                }
                Fields::Image {
                    data,
                    addr,
                    rsrc,
                    sampler,
                    dim,
                    ..
                } => {
                    let is_bvh = name.contains("bvh");
                    let is_write = name.contains("store") || name.contains("atomic");
                    let space = if is_bvh {
                        MemorySpace::AccelerationStructure
                    } else {
                        MemorySpace::TypedImage
                    };
                    record_mem_dep(
                        &mut last_space_access,
                        &mut memory_deps,
                        bid,
                        off,
                        space,
                        is_write,
                    );

                    let addr_e = addr
                        .first()
                        .map(|a| lifter.read_operand(a, is_bvh))
                        .unwrap_or(IrExpr::ConstU32(0));
                    let rsrc_e = lifter.read_operand(&rsrc, false);
                    if is_bvh {
                        let dst_str = format_op_short(&data);
                        stmts.push(IrStmt::BvhIntersect {
                            dst_regs: dst_str,
                            is_64bit: name.contains("64"),
                            node_addr: addr_e.clone(),
                            ray_extent: IrExpr::Input {
                                name: "ray_tmax".into(),
                                ty: IrType::F32,
                            },
                            origin_or_addrs: vec![rsrc_e.clone()],
                            source_offset: off,
                        });
                        lifter.bind_dst(
                            &data,
                            IrType::Vec4F32,
                            BitWidth::B32,
                            Uniformity::Divergent,
                            FpPrecision::ExactIEEE,
                            IrExpr::Intrinsic {
                                name: name.to_owned(),
                                args: vec![addr_e, rsrc_e],
                            },
                            &mut stmts,
                            true,
                            off,
                        );
                    } else {
                        let mut args = vec![addr_e, rsrc_e];
                        if let Some(ref smp) = sampler {
                            args.push(lifter.read_operand(smp, false));
                        }
                        args.push(IrExpr::ConstU32(u32::from(dim)));
                        if is_write {
                            stmts.push(IrStmt::Effect {
                                op: name.to_owned(),
                                space,
                                is_write: true,
                                args,
                                comment: Some("Texture/Image write".into()),
                                source_offset: off,
                            });
                        } else {
                            lifter.bind_dst(
                                &data,
                                IrType::Vec4F32,
                                BitWidth::B32,
                                Uniformity::Divergent,
                                FpPrecision::ExactIEEE,
                                IrExpr::Intrinsic {
                                    name: name.to_owned(),
                                    args,
                                },
                                &mut stmts,
                                true,
                                off,
                            );
                        }
                    }
                }
                Fields::Buffer {
                    data,
                    addr,
                    rsrc,
                    offset,
                    ..
                } => {
                    let is_write = name.contains("store") || name.contains("atomic");
                    record_mem_dep(
                        &mut last_space_access,
                        &mut memory_deps,
                        bid,
                        off,
                        MemorySpace::BufferSrvUav,
                        is_write,
                    );
                    let a_e = lifter.read_operand(&addr, false);
                    let r_e = lifter.read_operand(&rsrc, false);
                    let o_e = IrExpr::ConstU32(u32::from(offset));
                    if is_write {
                        let mut args = vec![r_e, a_e, o_e];
                        if let Some(ref d) = data {
                            args.push(lifter.read_operand(d, expect_float));
                        }
                        stmts.push(IrStmt::Effect {
                            op: name.to_owned(),
                            space: MemorySpace::BufferSrvUav,
                            is_write: true,
                            args,
                            comment: if name.contains("atomic") {
                                Some("UAV atomic RMW".into())
                            } else {
                                Some("UAV/Buffer store".into())
                            },
                            source_offset: off,
                        });
                    } else if let Some(ref d) = data {
                        let dt = infer_dst_type(name);
                        let w = infer_width(&dt);
                        lifter.bind_dst(
                            d,
                            dt,
                            w,
                            Uniformity::Divergent,
                            FpPrecision::IntegerOrMask,
                            IrExpr::Intrinsic {
                                name: name.to_owned(),
                                args: vec![r_e, a_e, o_e],
                            },
                            &mut stmts,
                            true,
                            off,
                        );
                    }
                }
                Fields::Flat {
                    dst,
                    data,
                    addr,
                    offset,
                    ..
                } => {
                    let space = match inst.encoding {
                        Encoding::Scratch => MemorySpace::ThreadScratch,
                        _ => MemorySpace::GlobalVirtualAddress,
                    };
                    let is_write = name.contains("store") || name.contains("atomic");
                    record_mem_dep(
                        &mut last_space_access,
                        &mut memory_deps,
                        bid,
                        off,
                        space,
                        is_write,
                    );
                    let a_e = addr
                        .as_ref()
                        .map(|a| lifter.read_operand(a, false))
                        .unwrap_or(IrExpr::ConstU32(0));
                    let o_e = IrExpr::ConstI32(i32::from(offset));
                    if is_write {
                        let mut args = vec![a_e, o_e];
                        if let Some(ref d) = data {
                            args.push(lifter.read_operand(d, expect_float));
                        }
                        stmts.push(IrStmt::Effect {
                            op: name.to_owned(),
                            space,
                            is_write: true,
                            args,
                            comment: Some("Flat/Global/Scratch memory write".into()),
                            source_offset: off,
                        });
                    } else if let Some(ref d) = dst {
                        let dt = infer_dst_type(name);
                        let w = infer_width(&dt);
                        lifter.bind_dst(
                            d,
                            dt,
                            w,
                            Uniformity::Divergent,
                            FpPrecision::IntegerOrMask,
                            IrExpr::Intrinsic {
                                name: name.to_owned(),
                                args: vec![a_e, o_e],
                            },
                            &mut stmts,
                            true,
                            off,
                        );
                    }
                }
                Fields::Ds {
                    dst, addr, data, ..
                } => {
                    let is_write =
                        name.contains("write") || name.contains("wrxchg") || name.contains("add");
                    record_mem_dep(
                        &mut last_space_access,
                        &mut memory_deps,
                        bid,
                        off,
                        MemorySpace::GroupSharedLds,
                        is_write,
                    );
                    let mut args = Vec::new();
                    if let Some(ref a) = addr {
                        args.push(lifter.read_operand(a, false));
                    }
                    for d in &data {
                        args.push(lifter.read_operand(d, expect_float));
                    }
                    if let Some(ref dest) = dst {
                        let dt = infer_dst_type(name);
                        let w = infer_width(&dt);
                        lifter.bind_dst(
                            dest,
                            dt,
                            w,
                            Uniformity::Divergent,
                            FpPrecision::IntegerOrMask,
                            IrExpr::Intrinsic {
                                name: name.to_owned(),
                                args,
                            },
                            &mut stmts,
                            true,
                            off,
                        );
                    } else {
                        stmts.push(IrStmt::Effect {
                            op: name.to_owned(),
                            space: MemorySpace::GroupSharedLds,
                            is_write: true,
                            args,
                            comment: Some("LDS shared memory store".into()),
                            source_offset: off,
                        });
                    }
                }
                Fields::Vintrp { dst, src, attr } => {
                    let attr_e = lifter.read_operand(&attr, true);
                    let _ = src;
                    lifter.bind_dst(
                        &dst,
                        IrType::F32,
                        BitWidth::B32,
                        Uniformity::Divergent,
                        FpPrecision::ExactIEEE,
                        attr_e,
                        &mut stmts,
                        true,
                        off,
                    );
                }
                Fields::Exp {
                    target, src, done, ..
                } => {
                    let tname = match target {
                        0..=7 => format!("SV_Target{target}"),
                        8 => "SV_Depth".into(),
                        12..=15 => format!("SV_Position/pos{}", target - 12),
                        20 => "prim".into(),
                        32..=63 => format!("param{}", target - 32),
                        t => format!("exp_{t}"),
                    };
                    let vals = src
                        .iter()
                        .flatten()
                        .map(|o| lifter.read_operand(o, true))
                        .collect();
                    stmts.push(IrStmt::Export {
                        target: tname,
                        values: vals,
                        done,
                        source_offset: off,
                    });
                }
                Fields::Sopp { .. } => {
                    if name == "s_barrier" {
                        stmts.push(IrStmt::Barrier {
                            kind: "GroupMemoryBarrierWithGroupSync()".into(),
                            source_offset: off,
                        });
                    } else if name.starts_with("s_cbranch") {
                        term_cond_raw = blk.branch_cond.clone();
                        term_uniform = matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1")
                            && lifter.last_scc_uniform;
                        term_cond = match name {
                            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                                let c = lifter.last_scc.clone().unwrap_or_else(|| {
                                    lifter.inputs.entry("scc".into()).or_insert(IrType::Bool);
                                    IrExpr::Input {
                                        name: "scc".into(),
                                        ty: IrType::Bool,
                                    }
                                });
                                if name == "s_cbranch_scc0" {
                                    Some(IrExpr::Unary(UnOp::LogNot, Box::new(c)))
                                } else {
                                    Some(c)
                                }
                            }
                            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                                let c = lifter.last_vcc.clone().unwrap_or_else(|| {
                                    lifter.inputs.entry("vcc".into()).or_insert(IrType::Bool);
                                    IrExpr::Input {
                                        name: "vcc".into(),
                                        ty: IrType::Bool,
                                    }
                                });
                                if name == "s_cbranch_vccz" {
                                    Some(IrExpr::Unary(UnOp::LogNot, Box::new(c)))
                                } else {
                                    Some(c)
                                }
                            }
                            _ => None,
                        };
                    }
                }
            }
        }

        live_out.insert(bid, lifter.reg_vals.clone());
        ir_blocks[bid] = Some(IrBlock {
            id: bid,
            stmts,
            term_cond,
            term_cond_raw,
            term_uniform,
        });
    }

    // Backpatch phi incoming edges for loop-backedge predecessors once all blocks finished
    for (bid, reg, phi_id) in phi_placeholders {
        let preds = &cfg.blocks[bid].preds;
        let final_incoming: Vec<(usize, ValueId)> = preds
            .iter()
            .filter_map(|&p| live_out.get(&p)?.get(&reg).map(|&(vid, _)| (p, vid)))
            .filter(|&(_, vid)| vid != phi_id)
            .collect();
        if let Some(Some(blk)) = ir_blocks.get_mut(bid) {
            for st in &mut blk.stmts {
                if let IrStmt::Phi { dst, incoming, .. } = st
                    && *dst == phi_id
                    && !final_incoming.is_empty()
                {
                    *incoming = final_incoming.clone();
                }
            }
        }
    }

    let ordered_blocks: Vec<IrBlock> = ir_blocks
        .into_iter()
        .enumerate()
        .map(|(id, b)| {
            b.unwrap_or(IrBlock {
                id,
                stmts: Vec::new(),
                term_cond: None,
                term_cond_raw: None,
                term_uniform: true,
            })
        })
        .collect();

    IrProgram {
        blocks: ordered_blocks,
        inputs: lifter.inputs.into_iter().collect(),
        value_count: lifter.next_id,
        values: lifter.values,
        memory_deps,
        live_in,
        live_out,
    }
}

fn record_mem_dep(
    last: &mut HashMap<MemorySpace, (usize, bool)>,
    deps: &mut Vec<MemoryDependency>,
    block_id: usize,
    offset: usize,
    space: MemorySpace,
    is_write: bool,
) {
    if let Some(&(prev_off, prev_write)) = last.get(&space) {
        let kind = match (prev_write, is_write) {
            (true, false) => "RAW (Read-After-Write)",
            (true, true) => "WAW (Write-After-Write)",
            (false, true) => "WAR (Write-After-Read)",
            (false, false) => return,
        };
        deps.push(MemoryDependency {
            block_id,
            from_offset: prev_off,
            to_offset: offset,
            space,
            kind: kind.to_owned(),
        });
    }
    last.insert(space, (offset, is_write));
}

fn infer_width(ty: &IrType) -> BitWidth {
    match ty {
        IrType::Bool => BitWidth::B1,
        IrType::F16 => BitWidth::B16,
        IrType::U64 => BitWidth::B64,
        _ => BitWidth::B32,
    }
}

fn infer_precision(name: &str) -> FpPrecision {
    if name.starts_with("v_rcp")
        || name.starts_with("v_rsq")
        || name.starts_with("v_sin")
        || name.starts_with("v_cos")
        || name.starts_with("v_exp")
        || name.starts_with("v_log")
    {
        FpPrecision::ApproxTranscendental
    } else if name.contains("_f16") {
        FpPrecision::F16Half
    } else if is_float_op(name) {
        FpPrecision::ExactIEEE
    } else {
        FpPrecision::IntegerOrMask
    }
}

fn format_op_short(op: &Operand) -> String {
    match *op {
        Operand::Vector { reg, dwords } => {
            if dwords <= 1 {
                format!("v{reg}")
            } else {
                format!("v[{reg}:{}]", reg + dwords - 1)
            }
        }
        Operand::Scalar { code, dwords } => {
            if dwords <= 1 {
                scalar_name(code)
            } else {
                format!("s[{code}:{}]", code + dwords - 1)
            }
        }
        _ => "op".into(),
    }
}

fn scalar_name(code: u8) -> String {
    match code {
        0..=105 => format!("s{code}"),
        106 => "vcc_lo".into(),
        107 => "vcc_hi".into(),
        124 => "m0".into(),
        125 => "null".into(),
        126 => "exec_lo".into(),
        127 => "exec_hi".into(),
        _ => format!("s_special_{code}"),
    }
}

fn resolve_spilled_slot_desc(shader: &LoadedShader, user_data_idx: u32) -> String {
    if let Some(ref np) = shader.native {
        for r in &np.used {
            let ud = u32::from(r.user_data);
            if user_data_idx >= ud && user_data_idx < ud + u32::from(r.dwords.max(1)) {
                return format!("slot={} {:?} reg={}", r.slot, r.kind, r.lower_bound);
            }
        }
        for l in &np.layout {
            let ud = u32::from(l.user_data);
            if user_data_idx >= ud && user_data_idx < ud + l.sgprs.max(1) {
                return format!("root_slot={} {:?} dwords={}", l.slot, l.root, l.sgprs);
            }
        }
    }
    "user_data".into()
}

fn const_expr(code: u8, expect_float: bool) -> IrExpr {
    match code {
        128 => {
            if expect_float {
                IrExpr::ConstF32(0.0)
            } else {
                IrExpr::ConstU32(0)
            }
        }
        129..=192 => {
            let k = (code - 128) as i32;
            if expect_float {
                IrExpr::ConstF32(k as f32)
            } else {
                IrExpr::ConstI32(k)
            }
        }
        193..=208 => {
            let k = -((code - 192) as i32);
            if expect_float {
                IrExpr::ConstF32(k as f32)
            } else {
                IrExpr::ConstI32(k)
            }
        }
        240 => IrExpr::ConstF32(0.5),
        241 => IrExpr::ConstF32(-0.5),
        242 => IrExpr::ConstF32(1.0),
        243 => IrExpr::ConstF32(-1.0),
        244 => IrExpr::ConstF32(2.0),
        245 => IrExpr::ConstF32(-2.0),
        246 => IrExpr::ConstF32(4.0),
        247 => IrExpr::ConstF32(-4.0),
        248 => IrExpr::ConstF32(0.159_154_94),
        _ => IrExpr::Input {
            name: format!("hw_const_{code}"),
            ty: IrType::U32,
        },
    }
}

fn is_float_op(name: &str) -> bool {
    name.contains("_f32")
        || name.contains("_f16")
        || (name.starts_with("v_mul_")
            && !name.contains("u32")
            && !name.contains("i32")
            && !name.contains("u24"))
        || name.starts_with("v_add_f")
        || (name.starts_with("v_sub") && name.contains("_f"))
        || name.starts_with("v_fma")
        || name.starts_with("v_mad_f")
        || name.starts_with("v_mac_f")
        || name.starts_with("v_min_f")
        || name.starts_with("v_max_f")
        || name.starts_with("v_interp")
        || name == "exp"
}

fn infer_dst_type(name: &str) -> IrType {
    if name.contains("_f16") {
        IrType::F16
    } else if is_float_op(name) {
        IrType::F32
    } else if name.contains("_i32") {
        IrType::I32
    } else if name.contains("b64") || name.contains("u64") {
        IrType::U64
    } else if name.contains("cmp") {
        IrType::Bool
    } else {
        IrType::U32
    }
}

fn map_cmp_op(name: &str, a: IrExpr, b: IrExpr) -> IrExpr {
    let op = if name.contains("_eq_") || name.ends_with("_eq") {
        BinOp::Eq
    } else if name.contains("_ne_") || name.contains("_lg_") || name.contains("_neq") {
        BinOp::Ne
    } else if name.contains("_le_") {
        BinOp::Le
    } else if name.contains("_lt_") {
        BinOp::Lt
    } else if name.contains("_ge_") {
        BinOp::Ge
    } else if name.contains("_gt_") {
        BinOp::Gt
    } else {
        return IrExpr::Intrinsic {
            name: name.to_owned(),
            args: vec![a, b],
        };
    };
    IrExpr::Binary(op, Box::new(a), Box::new(b))
}

fn lift_valu_expr(
    name: &str,
    s0: Option<IrExpr>,
    s1: Option<IrExpr>,
    s2: Option<IrExpr>,
    lifter: &mut Lifter<'_>,
    dst: Option<&Operand>,
) -> Option<IrExpr> {
    if name.starts_with("v_mov_") {
        return s0;
    }
    if name.starts_with("v_not_") {
        return s0.map(|x| IrExpr::Unary(UnOp::BitNot, Box::new(x)));
    }
    if name.starts_with("v_sqrt_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Sqrt, Box::new(x)));
    }
    if name.starts_with("v_rsq_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Rsqrt, Box::new(x)));
    }
    if name.starts_with("v_rcp_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Rcp, Box::new(x)));
    }
    if name.starts_with("v_sin_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Sin, Box::new(x)));
    }
    if name.starts_with("v_cos_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Cos, Box::new(x)));
    }
    if name.starts_with("v_exp_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Exp2, Box::new(x)));
    }
    if name.starts_with("v_log_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Log2, Box::new(x)));
    }
    if name.starts_with("v_floor_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Floor, Box::new(x)));
    }
    if name.starts_with("v_ceil_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Ceil, Box::new(x)));
    }
    if name.starts_with("v_trunc_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Trunc, Box::new(x)));
    }
    if name.starts_with("v_fract_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Frac, Box::new(x)));
    }
    if name == "v_cvt_i32_f32" {
        return s0.map(|x| IrExpr::Unary(UnOp::FToI, Box::new(x)));
    }
    if name == "v_cvt_u32_f32" {
        return s0.map(|x| IrExpr::Unary(UnOp::FToU, Box::new(x)));
    }
    if name == "v_cvt_f32_i32" {
        return s0.map(|x| IrExpr::Unary(UnOp::IToF, Box::new(x)));
    }
    if name == "v_cvt_f32_u32" {
        return s0.map(|x| IrExpr::Unary(UnOp::UToF, Box::new(x)));
    }
    if name == "v_cvt_f32_f16" {
        return s0.map(|x| IrExpr::Unary(UnOp::F16ToF32, Box::new(x)));
    }
    if name == "v_cvt_f16_f32" {
        return s0.map(|x| IrExpr::Unary(UnOp::F32ToF16, Box::new(x)));
    }

    if let (Some(a), Some(b), Some(c)) = (&s0, &s1, &s2)
        && (name.starts_with("v_fma_") || name.starts_with("v_mad_"))
    {
        return Some(IrExpr::Fma(
            Box::new(a.clone()),
            Box::new(b.clone()),
            Box::new(c.clone()),
        ));
    }

    if (name.starts_with("v_fmac_") || name.starts_with("v_mac_"))
        && let (Some(a), Some(b), Some(d)) = (s0.clone(), s1.clone(), dst)
    {
        let c = lifter.read_operand(d, true);
        return Some(IrExpr::Fma(Box::new(a), Box::new(b), Box::new(c)));
    }

    if let (Some(a), Some(b)) = (s0, s1) {
        let bin = if name.starts_with("v_add_") {
            Some(BinOp::Add)
        } else if name.starts_with("v_subrev_") {
            return Some(IrExpr::Binary(BinOp::Sub, Box::new(b), Box::new(a)));
        } else if name.starts_with("v_sub_") {
            Some(BinOp::Sub)
        } else if name.starts_with("v_mul_") {
            Some(BinOp::Mul)
        } else if name.starts_with("v_min_") {
            Some(BinOp::Min)
        } else if name.starts_with("v_max_") {
            Some(BinOp::Max)
        } else if name.starts_with("v_and_") {
            Some(BinOp::BitAnd)
        } else if name.starts_with("v_or_") {
            Some(BinOp::BitOr)
        } else if name.starts_with("v_xor_") {
            Some(BinOp::BitXor)
        } else if name.starts_with("v_lshlrev_") {
            return Some(IrExpr::Binary(BinOp::Shl, Box::new(b), Box::new(a)));
        } else if name.starts_with("v_lshl_") {
            Some(BinOp::Shl)
        } else if name.starts_with("v_lshrrev_") {
            return Some(IrExpr::Binary(BinOp::Shr, Box::new(b), Box::new(a)));
        } else if name.starts_with("v_ashrrev_") {
            return Some(IrExpr::Binary(BinOp::Ashr, Box::new(b), Box::new(a)));
        } else {
            None
        };
        if let Some(op) = bin {
            return Some(IrExpr::Binary(op, Box::new(a), Box::new(b)));
        }
    }
    None
}

fn lift_salu_expr(name: &str, args: Vec<IrExpr>) -> IrExpr {
    if name.starts_with("s_mov_") && args.len() == 1 {
        return args[0].clone();
    }
    if args.len() >= 2 {
        let (a, b) = (args[0].clone(), args[1].clone());
        let op = if name.starts_with("s_add_") {
            Some(BinOp::Add)
        } else if name.starts_with("s_sub_") {
            Some(BinOp::Sub)
        } else if name.starts_with("s_mul_") {
            Some(BinOp::Mul)
        } else if name.starts_with("s_and_") {
            Some(BinOp::BitAnd)
        } else if name.starts_with("s_or_") {
            Some(BinOp::BitOr)
        } else if name.starts_with("s_xor_") {
            Some(BinOp::BitXor)
        } else if name.starts_with("s_lshl_") {
            Some(BinOp::Shl)
        } else if name.starts_with("s_lshr_") {
            Some(BinOp::Shr)
        } else if name.starts_with("s_ashr_") {
            Some(BinOp::Ashr)
        } else {
            None
        };
        if let Some(bin) = op {
            return IrExpr::Binary(bin, Box::new(a), Box::new(b));
        }
    }
    IrExpr::Intrinsic {
        name: name.to_owned(),
        args,
    }
}
