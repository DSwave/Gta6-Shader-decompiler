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

    /// An operand as a float (`expect_float`) or an unsigned integer, keeping
    /// its bits.
    fn read_operand(&mut self, op: &Operand, expect_float: bool) -> IrExpr {
        self.read_as(op, if expect_float { Dom::F } else { Dom::U })
    }

    /// An operand in the domain the instruction reads it in. Registers hold
    /// bits: a value defined with another type is reinterpreted (`asfloat`,
    /// `asuint`, `asint`), never converted.
    fn read_as(&mut self, op: &Operand, dom: Dom) -> IrExpr {
        let float = match dom {
            Dom::F => true,
            Dom::Raw(f) => f,
            Dom::U | Dom::I => false,
        };
        let e = self.read_raw(op, float);
        self.coerce(e, dom)
    }

    /// The IR type an expression evaluates to, when known.
    fn expr_ty(&self, e: &IrExpr) -> Option<IrType> {
        use IrType::*;
        Some(match e {
            IrExpr::Val(v) => self.values.get(&v.0)?.ty.clone(),
            IrExpr::Input { name, ty } => self.inputs.get(name).cloned().unwrap_or(ty.clone()),
            IrExpr::ConstF32(_) => F32,
            IrExpr::ConstU32(_) => U32,
            IrExpr::ConstI32(_) => I32,
            IrExpr::Unary(op, x) => match op {
                UnOp::Neg | UnOp::Abs | UnOp::BitNot => self.expr_ty(x)?,
                UnOp::LogNot => Bool,
                UnOp::FToI | UnOp::AsInt => I32,
                UnOp::FToU | UnOp::AsUint | UnOp::F32ToF16 => U32,
                _ => F32,
            },
            IrExpr::Binary(op, a, b) => match op {
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => Bool,
                _ => {
                    let (ta, tb) = (self.expr_ty(a)?, self.expr_ty(b)?);
                    if ta == F32 || tb == F32 {
                        F32
                    } else if matches!(op, BinOp::Shl | BinOp::Shr | BinOp::Ashr) {
                        ta
                    } else if ta == I32 && tb == I32 {
                        I32
                    } else {
                        U32
                    }
                }
            },
            IrExpr::Fma(..) | IrExpr::Lerp(..) => F32,
            IrExpr::Select {
                if_true, if_false, ..
            } => {
                let (ta, tb) = (self.expr_ty(if_true)?, self.expr_ty(if_false)?);
                if ta != tb {
                    return None;
                }
                ta
            }
            _ => return None,
        })
    }

    fn coerce(&self, e: IrExpr, dom: Dom) -> IrExpr {
        let un = |op, e| IrExpr::Unary(op, Box::new(e));
        match (dom, &e) {
            (Dom::F, IrExpr::ConstU32(k)) => IrExpr::ConstF32(f32::from_bits(*k)),
            (Dom::F, IrExpr::ConstI32(k)) => IrExpr::ConstF32(f32::from_bits(*k as u32)),
            (Dom::U, IrExpr::ConstF32(f)) => IrExpr::ConstU32(f.to_bits()),
            (Dom::I, IrExpr::ConstF32(f)) => IrExpr::ConstI32(f.to_bits() as i32),
            (Dom::I, IrExpr::ConstU32(k)) => IrExpr::ConstI32(*k as i32),
            (_, IrExpr::ConstF32(_) | IrExpr::ConstU32(_) | IrExpr::ConstI32(_)) => e,
            _ => match (dom, self.expr_ty(&e)) {
                (Dom::F, Some(IrType::U32 | IrType::I32)) => un(UnOp::AsFloat, e),
                (Dom::U, Some(IrType::F32)) => un(UnOp::AsUint, e),
                (Dom::I, Some(IrType::F32 | IrType::U32)) => un(UnOp::AsInt, e),
                _ => e,
            },
        }
    }

    fn read_raw(&mut self, op: &Operand, expect_float: bool) -> IrExpr {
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
                self.read_reg(rname, expect_float)
            }
            Operand::Vector { reg, .. } => self.read_reg(format!("v{reg}"), expect_float),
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

    /// A register's current value, or a shader input named after it. An
    /// input keeps the type of its first read (system values have theirs).
    fn read_reg(&mut self, rname: String, expect_float: bool) -> IrExpr {
        if let Some(&(vid, _)) = self.reg_vals.get(&rname) {
            return IrExpr::Val(vid);
        }
        let sname = self.semantic_input_name(&rname);
        let fixed = if sname.starts_with("tid.")
            || matches!(sname.as_str(), "vertexId" | "instanceId" | "primitiveId")
        {
            Some(IrType::U32)
        } else if sname.starts_with("fragPos.") || sname.starts_with("bary_") {
            Some(IrType::F32)
        } else {
            None
        };
        let ty = fixed.unwrap_or(if expect_float {
            IrType::F32
        } else {
            IrType::U32
        });
        let ty = self.inputs.entry(sname.clone()).or_insert(ty).clone();
        IrExpr::Input { name: sname, ty }
    }

    fn apply_valu_src(&mut self, op: &Operand, idx: usize, abs: u8, neg: u8, dom: Dom) -> IrExpr {
        let e = self.read_as(op, dom);
        modifiers(e, idx, abs, neg)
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
        // The variable holds the expression's bits in its own type.
        let expr = match ty {
            IrType::F32 => self.coerce(expr, Dom::F),
            IrType::U32 => self.coerce(expr, Dom::U),
            IrType::I32 => self.coerce(expr, Dom::I),
            _ => expr,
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
                    // Lane permutes (DPP), float SDWA selects, sign-extending
                    // SDWA writes and 16-bit half selection (op_sel) change the
                    // value, and the IR has no form for them: keep them explicit
                    // rather than lifting the plain opcode.
                    let packed = inst.encoding == Encoding::Vop3p;
                    // Moves keep the type of what they move; a select with
                    // modifiers selects floats.
                    let is_move = matches!(name, "v_mov_b32" | "v_cndmask_b32");
                    let dom = |i: usize| {
                        if is_move && (v.abs | v.neg) & 3 != 0 {
                            Dom::F
                        } else if is_move && i < 2 {
                            Dom::Raw(false)
                        } else {
                            src_domain(name, i)
                        }
                    };
                    // SDWA selects bits: modelled for 32-bit sources and for a
                    // destination field holding integer bits.
                    let sdwa_unmodelled = v.sdwa.is_some_and(|s| {
                        let raw_src = (0..v.src.len().min(2))
                            .any(|i| s.src_sel[i] != 6 && matches!(dom(i), Dom::Raw(_)));
                        let dst_bits = matches!(infer_dst_type(name), IrType::U32 | IrType::I32);
                        let dst_field = !name.starts_with("v_cmp") && s.dst_sel != 6;
                        raw_src || (dst_field && (!dst_bits || s.dst_unused == 1))
                    });
                    // abs/neg act on floats; on a source read as bits they
                    // would apply to a half (v_cvt_f32_f16) or mean nothing.
                    let int_modifiers = (0..v.src.len().min(3)).any(|i| {
                        (v.abs | v.neg) >> i & 1 != 0 && matches!(dom(i), Dom::U | Dom::I)
                    });
                    let unmodelled = if v.dpp.is_some() {
                        Some("DPP")
                    } else if sdwa_unmodelled {
                        Some("SDWA")
                    } else if int_modifiers && !is_move {
                        Some("abs/neg")
                    } else if !packed && v.opsel != 0 && !name.starts_with("v_permlane") {
                        Some("op_sel")
                    } else {
                        None
                    };
                    if let Some(what) = unmodelled {
                        let e = IrExpr::UnsupportedOp {
                            mnemonic: format!("{name} with {what}"),
                            raw_words: inst.words.clone(),
                        };
                        let compare = name.starts_with("v_cmp");
                        if compare {
                            lifter.last_vcc = Some(e.clone());
                        }
                        for dst in [v.dst.as_ref(), v.carry.as_ref()].into_iter().flatten() {
                            if matches!(dst, Operand::Scalar { code: 106, .. }) {
                                lifter.last_vcc = Some(e.clone());
                            }
                            let ty = if compare || matches!(dst, Operand::Scalar { .. }) {
                                IrType::Bool
                            } else {
                                infer_dst_type(name)
                            };
                            let w = infer_width(&ty);
                            lifter.bind_dst(
                                dst,
                                ty,
                                w,
                                Uniformity::Divergent,
                                precision,
                                e.clone(),
                                &mut stmts,
                                true,
                                off,
                            );
                        }
                        continue;
                    }
                    // A source: its SDWA byte/word (zero- or sign-extended
                    // bits) in the instruction's domain, then abs/neg.
                    let read_src = |lifter: &mut Lifter<'_>, o: &Operand, i: usize| -> IrExpr {
                        match v.sdwa.map(|s| (s.src_sel[i], s.sext >> i & 1 != 0)) {
                            Some((sel @ 0..=5, sext)) => {
                                let bits = lifter.read_as(o, Dom::U);
                                let field = sdwa_field(bits, sel, sext);
                                let e = lifter.coerce(field, dom(i));
                                modifiers(e, i, v.abs, v.neg)
                            }
                            _ => lifter.apply_valu_src(o, i, v.abs, v.neg, dom(i)),
                        }
                    };
                    let s0 = v.src.first().map(|o| read_src(&mut lifter, o, 0));
                    let s1 = v.src.get(1).map(|o| read_src(&mut lifter, o, 1));
                    let s2 = v
                        .src
                        .get(2)
                        .map(|o| lifter.apply_valu_src(o, 2, v.abs, v.neg, dom(2)));

                    if name.starts_with("v_cmp") || name.starts_with("v_cmpx") {
                        if let (Some(a), Some(b)) = (s0, s1) {
                            let cmp = map_cmp_op(name, a, b);
                            let dst = v.dst.as_ref().or(v.carry.as_ref());
                            // Only a compare into VCC replaces it (v_cmpx writes EXEC,
                            // a VOP3 compare may name any SGPR pair).
                            if matches!(dst, Some(Operand::Scalar { code: 106, .. })) {
                                lifter.last_vcc = Some(cmp.clone());
                            }
                            if let Some(dst) = dst {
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
                            // Floats if either side is a float value, otherwise bits.
                            let is_f = |e: &IrExpr| {
                                !matches!(e, IrExpr::ConstF32(_))
                                    && lifter.expr_ty(e) == Some(IrType::F32)
                            };
                            let (ty, d) = if is_f(&f_branch) || is_f(&t_branch) {
                                (IrType::F32, Dom::F)
                            } else {
                                (IrType::U32, Dom::U)
                            };
                            let f_branch = lifter.coerce(f_branch, d);
                            let t_branch = lifter.coerce(t_branch, d);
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
                                    ty,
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

                    let dst_ty = match (&s0, is_move) {
                        (Some(e), true) => match lifter.expr_ty(e) {
                            Some(t @ (IrType::F32 | IrType::I32)) => t,
                            _ => IrType::U32,
                        },
                        _ => infer_dst_type(name),
                    };
                    let width = infer_width(&dst_ty);
                    let srcs: Vec<IrExpr> =
                        [&s0, &s1, &s2].into_iter().flatten().cloned().collect();
                    // Carry/borrow out (and v_div_scale's flag), into VCC or an SGPR pair.
                    if let Some(carry) = v.carry.as_ref() {
                        let c = carry_out(name, &srcs);
                        if matches!(carry, Operand::Scalar { code: 106, .. }) {
                            lifter.last_vcc = Some(c.clone());
                        }
                        lifter.bind_dst(
                            carry,
                            IrType::Bool,
                            BitWidth::B1,
                            Uniformity::Divergent,
                            FpPrecision::IntegerOrMask,
                            c,
                            &mut stmts,
                            true,
                            off,
                        );
                    }
                    let mut expr_opt =
                        lift_valu_expr(name, s0, s1, s2, &mut lifter, v.dst.as_ref());
                    if let Some(mut e) = expr_opt.take() {
                        // The output modifier scales before the clamp.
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
                        if v.clamp && expect_float {
                            e = IrExpr::Unary(UnOp::Saturate, Box::new(e));
                        } else if v.clamp {
                            // An integer clamp saturates instead of wrapping.
                            e = IrExpr::Intrinsic {
                                name: format!("{name}_clamp"),
                                args: srcs.clone(),
                            };
                        }
                        // SDWA destination: the field, zero-padded or merged into the old value.
                        if let (Some(s), Some(dst)) = (v.sdwa, v.dst.as_ref())
                            && s.dst_sel != 6
                        {
                            let (shift, mask) = if s.dst_sel < 4 {
                                (8 * u32::from(s.dst_sel), 0xFFu32)
                            } else {
                                (16 * u32::from(s.dst_sel - 4), 0xFFFF)
                            };
                            let field = IrExpr::Binary(
                                BinOp::Shl,
                                Box::new(IrExpr::Binary(
                                    BinOp::BitAnd,
                                    Box::new(e),
                                    Box::new(IrExpr::ConstU32(mask)),
                                )),
                                Box::new(IrExpr::ConstU32(shift)),
                            );
                            e = if s.dst_unused == 2 {
                                let old = lifter.read_operand(dst, false);
                                IrExpr::Binary(
                                    BinOp::BitOr,
                                    Box::new(IrExpr::Binary(
                                        BinOp::BitAnd,
                                        Box::new(old),
                                        Box::new(IrExpr::ConstU32(!(mask << shift))),
                                    )),
                                    Box::new(field),
                                )
                            } else {
                                field
                            };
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
                        let e = IrExpr::Intrinsic {
                            name: name.to_owned(),
                            args: srcs,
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
                        .enumerate()
                        .map(|(i, o)| lifter.read_as(o, src_domain(name, i)))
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
                                lifter.spilled_ptr_regs.insert(dname.clone(), true);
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
                        // A lane mask written to VCC: the per-lane condition it holds.
                        let vcc_lanes = matches!(d, Operand::Scalar { code: 106, .. })
                            .then(|| salu_lane_bool(&lifter, name, &src));
                        let scc_args = args.clone();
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
                        let result = lifter
                            .reg_vals
                            .get(&dname)
                            .map(|&(vid, _)| IrExpr::Val(vid));
                        if let Some(lanes) = vcc_lanes {
                            lifter.last_vcc = Some(lanes.unwrap_or_else(|| IrExpr::Intrinsic {
                                name: "lane_mask_bit".into(),
                                args: result.clone().into_iter().collect(),
                            }));
                        }
                        // SCC from everything but s_cmp (handled above).
                        if !name.contains("saveexec")
                            && let Some(scc) = salu_scc(name, result, scc_args)
                        {
                            lifter.last_scc = Some(scc);
                            lifter.last_scc_uniform = true;
                        }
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
        // Integer inline constants are bit patterns, also in float operands.
        129..=192 => {
            let k = (code - 128) as i32;
            if expect_float {
                IrExpr::ConstF32(f32::from_bits(k as u32))
            } else {
                IrExpr::ConstI32(k)
            }
        }
        193..=208 => {
            let k = -((code - 192) as i32);
            if expect_float {
                IrExpr::ConstF32(f32::from_bits(k as u32))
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

/// The abs and neg source modifiers of source `idx`, in that order.
fn modifiers(mut e: IrExpr, idx: usize, abs: u8, neg: u8) -> IrExpr {
    if (abs & (1 << idx)) != 0 {
        e = IrExpr::Unary(UnOp::Abs, Box::new(e));
    }
    if (neg & (1 << idx)) != 0 {
        e = IrExpr::Unary(UnOp::Neg, Box::new(e));
    }
    e
}

/// An SDWA source select of `bits`: byte 0-3 or word 4-5, zero- or
/// sign-extended to 32 bits.
fn sdwa_field(bits: IrExpr, sel: u8, sext: bool) -> IrExpr {
    let (shift, width) = if sel < 4 {
        (8 * u32::from(sel), 8)
    } else {
        (16 * u32::from(sel - 4), 16)
    };
    let bin = |op, a, k| IrExpr::Binary(op, Box::new(a), Box::new(IrExpr::ConstU32(k)));
    if sext {
        // Move the field to the top, then shift it back down arithmetically.
        let top = IrExpr::Unary(UnOp::AsInt, Box::new(bits));
        let top = if 32 - shift - width == 0 {
            top
        } else {
            bin(BinOp::Shl, top, 32 - shift - width)
        };
        bin(BinOp::Ashr, top, 32 - width)
    } else {
        let low = if shift == 0 {
            bits
        } else {
            bin(BinOp::Shr, bits, shift)
        };
        bin(BinOp::BitAnd, low, (1 << width) - 1)
    }
}

/// How an instruction reads a source: as a float, an unsigned or a signed
/// integer, or as it is (`Raw`, with constants as floats when set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dom {
    F,
    U,
    I,
    Raw(bool),
}

/// The domain source `idx` of `name` is read in.
fn src_domain(name: &str, idx: usize) -> Dom {
    const TYPES: [&str; 9] = [
        "f16", "f32", "f64", "u16", "u32", "u64", "i16", "i32", "i64",
    ];
    let of = |t: &str| match t {
        "f32" => Dom::F,
        "i32" | "i24" | "i16" | "i8" | "i4" => Dom::I,
        "f16" | "f64" => Dom::Raw(true),
        _ => Dom::U,
    };
    let last = name.rsplit('_').next().unwrap_or_default();
    if name.starts_with("v_cvt_") || name.starts_with("s_cvt_") {
        // v_cvt_<dst>_<src>; v_cvt_pk_u8_f32 packs into its integer sources.
        if name == "v_cvt_pk_u8_f32" && idx > 0 {
            return Dom::U;
        }
        // A half is converted from its bits (`f16tof32` takes a uint).
        return if last.starts_with("ubyte") || last == "f16" {
            Dom::U
        } else {
            of(last)
        };
    }
    if name.starts_with("v_pk_") || name.starts_with("v_fma_mix") || name.starts_with("v_dot") {
        return Dom::Raw(true);
    }
    match (name, idx) {
        (n, 1) if n.starts_with("v_cmp_class_") || n.starts_with("v_cmpx_class_") => {
            return Dom::U;
        }
        ("v_ldexp_f32", 1) => return Dom::I,
        _ => {}
    }
    let typed = name.split('_').find(|p| TYPES.contains(p) || *p == "i24");
    match typed {
        Some("f16" | "f64") => Dom::Raw(true),
        Some(t) if t.starts_with('f') => Dom::F,
        Some(t) if t.starts_with('i') => Dom::I,
        _ if is_float_op(name) => Dom::F,
        _ => Dom::U,
    }
}

fn infer_dst_type(name: &str) -> IrType {
    // v_cvt_<dst>_<src>: f32tof16 gives the half's bits as a uint.
    if let Some(rest) = name.strip_prefix("v_cvt_") {
        let dst = rest
            .split('_')
            .find(|p| ["f32", "f16", "u32", "i32", "u16", "i16"].contains(p));
        match dst {
            Some("f32") => return IrType::F32,
            Some("i32") => return IrType::I32,
            Some("u32") => return IrType::U32,
            Some("f16") if name == "v_cvt_f16_f32" => return IrType::U32,
            _ => {}
        }
    }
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
    let bin =
        |op, a: &IrExpr, b: &IrExpr| IrExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()));
    let not = |e| IrExpr::Unary(UnOp::LogNot, Box::new(e));
    // Float predicates: `lg` is ordered (false for NaN, unlike `!=`), and the
    // `n*` forms are the negations, true for NaN.
    if name.starts_with("v_cmp") && ["_f16", "_f32", "_f64"].iter().any(|t| name.ends_with(t)) {
        let pred = name.split('_').nth(2).unwrap_or_default();
        let ordered_ne = || bin(BinOp::Ne, &bin(BinOp::Lt, &a, &b), &bin(BinOp::Gt, &a, &b));
        // Neither operand is NaN.
        let ordered = || IrExpr::Select {
            cond: Box::new(bin(BinOp::Eq, &a, &a)),
            if_true: Box::new(bin(BinOp::Eq, &b, &b)),
            if_false: Box::new(IrExpr::ConstU32(0)),
        };
        let e = match pred {
            "o" => ordered(),
            "u" => not(ordered()),
            "lg" => ordered_ne(),
            "nlg" => not(ordered_ne()),
            "nge" => not(bin(BinOp::Ge, &a, &b)),
            "ngt" => not(bin(BinOp::Gt, &a, &b)),
            "nle" => not(bin(BinOp::Le, &a, &b)),
            "nlt" => not(bin(BinOp::Lt, &a, &b)),
            _ => IrExpr::ConstU32(0),
        };
        if !matches!(e, IrExpr::ConstU32(_)) {
            return e;
        }
    }
    // The constant predicates.
    match name.split('_').nth(2) {
        Some("f") if name.starts_with("v_cmp") => return IrExpr::ConstU32(0),
        Some("t" | "tru") if name.starts_with("v_cmp") => return IrExpr::ConstU32(1),
        _ => {}
    }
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
    // v_sin/v_cos take the angle in revolutions: sin(x * 2pi).
    let turns = |x: IrExpr| {
        IrExpr::Binary(
            BinOp::Mul,
            Box::new(x),
            Box::new(IrExpr::ConstF32(std::f32::consts::TAU)),
        )
    };
    if name.starts_with("v_sin_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Sin, Box::new(turns(x))));
    }
    if name.starts_with("v_cos_") {
        return s0.map(|x| IrExpr::Unary(UnOp::Cos, Box::new(turns(x))));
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
    if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte")
        && let Ok(n) = n.parse::<u32>()
    {
        return s0.map(|x| {
            let shifted = if n == 0 {
                x
            } else {
                IrExpr::Binary(BinOp::Shr, Box::new(x), Box::new(IrExpr::ConstU32(8 * n)))
            };
            let byte = IrExpr::Binary(
                BinOp::BitAnd,
                Box::new(shifted),
                Box::new(IrExpr::ConstU32(0xFF)),
            );
            IrExpr::Unary(UnOp::UToF, Box::new(byte))
        });
    }
    if name == "v_cvt_f16_f32" {
        return s0.map(|x| IrExpr::Unary(UnOp::F32ToF16, Box::new(x)));
    }

    let bin =
        |op, a: &IrExpr, b: &IrExpr| IrExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()));
    let u = IrExpr::ConstU32;
    let carry_in = |c: &IrExpr| IrExpr::Select {
        cond: Box::new(c.clone()),
        if_true: Box::new(u(1)),
        if_false: Box::new(u(0)),
    };
    let mask24 = |x: &IrExpr| bin(BinOp::BitAnd, x, &u(0xFF_FFFF));
    // Opcodes a prefix match below would lift wrongly: 24-bit and high-half
    // multiplies, three-operand logic, carries in, 64-bit and legacy/mixed
    // multiply-adds. Those without an exact form stay intrinsics.
    match (name, &s0, &s1, &s2) {
        ("v_add3_u32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Add, &bin(BinOp::Add, a, b), c));
        }
        ("v_and_or_b32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::BitOr, &bin(BinOp::BitAnd, a, b), c));
        }
        ("v_or3_b32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::BitOr, &bin(BinOp::BitOr, a, b), c));
        }
        ("v_xor3_b32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::BitXor, &bin(BinOp::BitXor, a, b), c));
        }
        ("v_xad_u32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Add, &bin(BinOp::BitXor, a, b), c));
        }
        ("v_lshl_add_u32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Add, &bin(BinOp::Shl, a, b), c));
        }
        ("v_add_lshl_u32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Shl, &bin(BinOp::Add, a, b), c));
        }
        ("v_lshl_or_b32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::BitOr, &bin(BinOp::Shl, a, b), c));
        }
        ("v_mul_u32_u24", Some(a), Some(b), _) => {
            return Some(bin(BinOp::Mul, &mask24(a), &mask24(b)));
        }
        ("v_mad_u32_u24", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Add, &bin(BinOp::Mul, &mask24(a), &mask24(b)), c));
        }
        ("v_add_co_ci_u32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Add, &bin(BinOp::Add, a, b), &carry_in(c)));
        }
        ("v_sub_co_ci_u32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Sub, &bin(BinOp::Sub, a, b), &carry_in(c)));
        }
        ("v_subrev_co_ci_u32", Some(a), Some(b), Some(c)) => {
            return Some(bin(BinOp::Sub, &bin(BinOp::Sub, b, a), &carry_in(c)));
        }
        (
            "v_mul_hi_u32" | "v_mul_hi_i32" | "v_mul_hi_u32_u24" | "v_mul_hi_i32_i24"
            | "v_mul_i32_i24" | "v_mad_i32_i24" | "v_mul_legacy_f32" | "v_mad_legacy_f32"
            | "v_mac_legacy_f32" | "v_fma_legacy_f32" | "v_fmac_legacy_f32" | "v_mad_u64_u32"
            | "v_mad_i64_i32" | "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16"
            | "v_mad_u32_u16" | "v_mad_i32_i16" | "v_add_co_ci_u32" | "v_sub_co_ci_u32"
            | "v_subrev_co_ci_u32" | "v_add3_u32" | "v_and_or_b32" | "v_or3_b32" | "v_xor3_b32"
            | "v_xad_u32" | "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_mad_u32_u24"
            | "v_mul_u32_u24" | "v_div_scale_f32" | "v_div_scale_f64" | "v_div_fmas_f32"
            | "v_div_fmas_f64" | "v_div_fixup_f32" | "v_div_fixup_f64" | "v_div_fixup_f16",
            ..,
        ) => return None,
        _ => {}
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

/// The per-lane condition a SALU lane-mask operation leaves in VCC, when it
/// combines lane conditions the lifter already knows (compares, VCC, EXEC).
fn salu_lane_bool(lifter: &Lifter<'_>, name: &str, src: &[Operand]) -> Option<IrExpr> {
    let lane = |op: &Operand| -> Option<IrExpr> {
        match *op {
            Operand::Scalar { code: 106, .. } => lifter.last_vcc.clone(),
            // EXEC: every lane that runs has its bit set.
            Operand::Scalar { code: 126, .. } | Operand::Const(193) => Some(IrExpr::ConstU32(1)),
            Operand::Const(128) => Some(IrExpr::ConstU32(0)),
            Operand::Scalar { code, .. } => lifter
                .reg_vals
                .get(&scalar_name(code))
                .filter(|(_, t)| matches!(t, IrType::Bool))
                .map(|&(v, _)| IrExpr::Val(v)),
            _ => None,
        }
    };
    let is_exec = |op: &Operand| matches!(op, Operand::Scalar { code: 126, .. });
    let bin = |op, a, b| IrExpr::Binary(op, Box::new(a), Box::new(b));
    let not = |e| IrExpr::Unary(UnOp::LogNot, Box::new(e));
    let op = name.strip_prefix("s_")?.rsplit_once('_')?.0;
    match (op, src) {
        ("mov", [a]) => lane(a),
        ("not", [a]) => Some(not(lane(a)?)),
        ("and", [a, b]) if is_exec(a) => lane(b),
        ("and", [a, b]) if is_exec(b) => lane(a),
        ("and", [a, b]) => Some(bin(BinOp::BitAnd, lane(a)?, lane(b)?)),
        ("andn2", [a, b]) => Some(bin(BinOp::BitAnd, lane(a)?, not(lane(b)?))),
        ("or", [a, b]) => Some(bin(BinOp::BitOr, lane(a)?, lane(b)?)),
        ("xor", [a, b]) => Some(bin(BinOp::Ne, lane(a)?, lane(b)?)),
        _ => None,
    }
}

/// The SCC a SALU opcode other than s_cmp leaves: `result != 0` for the
/// logic, shift and bit-count opcodes, the carry/compare for arithmetic.
fn salu_scc(name: &str, result: Option<IrExpr>, args: Vec<IrExpr>) -> Option<IrExpr> {
    let op = name.strip_prefix("s_")?;
    let nonzero = [
        "and_",
        "or_",
        "xor_",
        "andn2_",
        "orn2_",
        "nand_",
        "nor_",
        "xnor_",
        "not_",
        "lshl_b",
        "lshr_",
        "ashr_",
        "bfe_",
        "wqm_",
        "bcnt0_",
        "bcnt1_",
        "quadmask_",
        "abs_",
        "absdiff_",
    ];
    let arithmetic = [
        "add_", "sub_", "addc_", "subb_", "min_", "max_", "addk_", "lshl1_", "lshl2_", "lshl3_",
        "lshl4_",
    ];
    if nonzero.iter().any(|p| op.starts_with(p)) {
        Some(IrExpr::Binary(
            BinOp::Ne,
            Box::new(result?),
            Box::new(IrExpr::ConstU32(0)),
        ))
    } else if arithmetic.iter().any(|p| op.starts_with(p)) {
        Some(IrExpr::Intrinsic {
            name: format!("{name}_scc"),
            args,
        })
    } else {
        None
    }
}

/// The carry or borrow out of an opcode with a carry destination.
fn carry_out(name: &str, srcs: &[IrExpr]) -> IrExpr {
    let bin =
        |op, a: &IrExpr, b: &IrExpr| IrExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()));
    match (name, srcs) {
        ("v_add_co_u32", [a, b, ..]) => bin(BinOp::Lt, &bin(BinOp::Add, a, b), a),
        ("v_sub_co_u32", [a, b, ..]) => bin(BinOp::Lt, a, b),
        ("v_subrev_co_u32", [a, b, ..]) => bin(BinOp::Lt, b, a),
        _ => IrExpr::Intrinsic {
            name: format!("{name}_carry"),
            args: srcs.to_vec(),
        },
    }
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
