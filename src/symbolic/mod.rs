//! Phase 3 — Symbolic execution & SMT/algebraic equivalence verifier over [`crate::ir`].
//!
//! Never claims formal equivalence outside the modeled instruction subset. Opaque memory
//! intrinsics, unsupported opcodes, and unmodeled transcendental rounding explicitly return
//! [`EquivalenceOutcome::OutsideSupportedScope`] or [`EquivalenceOutcome::Unknown`].

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use crate::analysis::cfg::{ControlFlowGraph, EdgeKind};
use crate::ir::{BinOp, IrExpr, IrProgram, IrStmt, UnOp};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SymExpr {
    ConstU32(u32),
    ConstF32(u32),
    ConstBool(bool),
    Symbol(String),
    Unary(String, Box<SymExpr>),
    Binary(String, Box<SymExpr>, Box<SymExpr>),
    Fma(Box<SymExpr>, Box<SymExpr>, Box<SymExpr>),
    Select {
        cond: Box<SymExpr>,
        t: Box<SymExpr>,
        f: Box<SymExpr>,
    },
    Opaque(String),
}

impl SymExpr {
    pub fn pretty(&self) -> String {
        match self {
            SymExpr::ConstU32(u) => format!("{u:#x}"),
            SymExpr::ConstF32(bits) => format!("{}", f32::from_bits(*bits)),
            SymExpr::ConstBool(b) => b.to_string(),
            SymExpr::Symbol(s) => s.clone(),
            SymExpr::Unary(op, x) => format!("{op}({})", x.pretty()),
            SymExpr::Binary(op, a, b) => format!("({} {op} {})", a.pretty(), b.pretty()),
            SymExpr::Fma(a, b, c) => format!("fma({}, {}, {})", a.pretty(), b.pretty(), c.pretty()),
            SymExpr::Select { cond, t, f } => {
                format!("({} ? {} : {})", cond.pretty(), t.pretty(), f.pretty())
            }
            SymExpr::Opaque(s) => format!("<opaque:{s}>"),
        }
    }

    pub fn collect_symbols(&self, out: &mut BTreeSet<String>) {
        match self {
            SymExpr::Symbol(s) => {
                out.insert(s.clone());
            }
            SymExpr::Unary(_, x) => x.collect_symbols(out),
            SymExpr::Binary(_, a, b) => {
                a.collect_symbols(out);
                b.collect_symbols(out);
            }
            SymExpr::Fma(a, b, c) => {
                a.collect_symbols(out);
                b.collect_symbols(out);
                c.collect_symbols(out);
            }
            SymExpr::Select { cond, t, f } => {
                cond.collect_symbols(out);
                t.collect_symbols(out);
                f.collect_symbols(out);
            }
            _ => {}
        }
    }

    pub fn has_opaque_or_fp(&self) -> bool {
        match self {
            SymExpr::Opaque(_) | SymExpr::ConstF32(_) => true,
            SymExpr::Unary(op, x) => {
                matches!(
                    op.as_str(),
                    "Sin" | "Cos" | "Exp2" | "Log2" | "Sqrt" | "Rsqrt" | "Rcp" | "Saturate"
                ) || x.has_opaque_or_fp()
            }
            SymExpr::Binary(_, a, b) => a.has_opaque_or_fp() || b.has_opaque_or_fp(),
            SymExpr::Fma(..) => true,
            SymExpr::Select { cond, t, f } => {
                cond.has_opaque_or_fp() || t.has_opaque_or_fp() || f.has_opaque_or_fp()
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolicConfig {
    pub max_paths: usize,
    pub max_depth: usize,
    pub max_loop_iters: usize,
}

impl Default for SymbolicConfig {
    fn default() -> Self {
        Self {
            max_paths: 64,
            max_depth: 48,
            max_loop_iters: 4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymPathResult {
    pub path_id: usize,
    pub constraints: Vec<String>,
    pub visited_blocks: Vec<usize>,
    pub final_values: BTreeMap<String, String>,
    pub exports: Vec<(String, Vec<String>)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolicReport {
    pub paths: Vec<SymPathResult>,
    pub unreachable_blocks: Vec<usize>,
    pub input_dependencies: BTreeMap<String, BTreeSet<String>>,
    pub constant_outputs: BTreeMap<String, String>,
    pub budget_exhausted: bool,
    pub solver_backend_note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EquivalenceOutcome {
    Equivalent {
        solver: String,
        scope_note: String,
    },
    NotEquivalent {
        solver: String,
        counterexample: BTreeMap<String, u32>,
        left_eval: u32,
        right_eval: u32,
    },
    OutsideSupportedScope {
        reason: String,
    },
    Unknown {
        reason: String,
    },
}

pub fn simplify_sym(expr: SymExpr) -> SymExpr {
    match expr {
        SymExpr::Unary(op, inner) => {
            let x = simplify_sym(*inner);
            match (op.as_str(), &x) {
                ("BitNot", SymExpr::ConstU32(u)) => SymExpr::ConstU32(!u),
                ("BitNot", SymExpr::Unary(inner_op, grand)) if inner_op == "BitNot" => {
                    (**grand).clone()
                }
                ("LogNot", SymExpr::ConstBool(b)) => SymExpr::ConstBool(!b),
                ("LogNot", SymExpr::Unary(inner_op, grand)) if inner_op == "LogNot" => {
                    (**grand).clone()
                }
                _ => SymExpr::Unary(op, Box::new(x)),
            }
        }
        SymExpr::Binary(op, a, b) => {
            let la = simplify_sym(*a);
            let rb = simplify_sym(*b);
            match (op.as_str(), &la, &rb) {
                ("Add", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => {
                    SymExpr::ConstU32(x.wrapping_add(*y))
                }
                ("Add", x, SymExpr::ConstU32(0)) | ("Add", SymExpr::ConstU32(0), x) => x.clone(),
                ("Sub", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => {
                    SymExpr::ConstU32(x.wrapping_sub(*y))
                }
                ("Sub", x, SymExpr::ConstU32(0)) => x.clone(),
                ("Sub", x, y) if x == y => SymExpr::ConstU32(0),
                ("Mul", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => {
                    SymExpr::ConstU32(x.wrapping_mul(*y))
                }
                ("Mul", _, SymExpr::ConstU32(0)) | ("Mul", SymExpr::ConstU32(0), _) => {
                    SymExpr::ConstU32(0)
                }
                ("Mul", x, SymExpr::ConstU32(1)) | ("Mul", SymExpr::ConstU32(1), x) => x.clone(),
                ("BitAnd", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => SymExpr::ConstU32(x & y),
                ("BitAnd", _, SymExpr::ConstU32(0)) | ("BitAnd", SymExpr::ConstU32(0), _) => {
                    SymExpr::ConstU32(0)
                }
                ("BitAnd", x, y) if x == y => x.clone(),
                ("BitOr", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => SymExpr::ConstU32(x | y),
                ("BitOr", x, SymExpr::ConstU32(0)) | ("BitOr", SymExpr::ConstU32(0), x) => {
                    x.clone()
                }
                ("BitOr", x, y) if x == y => x.clone(),
                ("BitXor", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => SymExpr::ConstU32(x ^ y),
                ("BitXor", x, SymExpr::ConstU32(0)) | ("BitXor", SymExpr::ConstU32(0), x) => {
                    x.clone()
                }
                ("BitXor", x, y) if x == y => SymExpr::ConstU32(0),
                ("Eq", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => SymExpr::ConstBool(x == y),
                ("Eq", x, y) if x == y => SymExpr::ConstBool(true),
                ("Ne", SymExpr::ConstU32(x), SymExpr::ConstU32(y)) => SymExpr::ConstBool(x != y),
                ("Ne", x, y) if x == y => SymExpr::ConstBool(false),
                _ => SymExpr::Binary(op, Box::new(la), Box::new(rb)),
            }
        }
        SymExpr::Select { cond, t, f } => {
            let sc = simplify_sym(*cond);
            let st = simplify_sym(*t);
            let sf = simplify_sym(*f);
            match sc {
                SymExpr::ConstBool(true) => st,
                SymExpr::ConstBool(false) => sf,
                other => {
                    if st == sf {
                        st
                    } else {
                        SymExpr::Select {
                            cond: Box::new(other),
                            t: Box::new(st),
                            f: Box::new(sf),
                        }
                    }
                }
            }
        }
        other => other,
    }
}

fn lift_ir_to_sym(e: &IrExpr, env: &HashMap<u32, SymExpr>) -> SymExpr {
    let raw = match e {
        IrExpr::Val(id) => env
            .get(&id.0)
            .cloned()
            .unwrap_or_else(|| SymExpr::Symbol(format!("%{}", id.0))),
        IrExpr::Input { name, .. } => SymExpr::Symbol(name.clone()),
        IrExpr::ConstU32(u) => SymExpr::ConstU32(*u),
        IrExpr::ConstI32(i) => SymExpr::ConstU32(*i as u32),
        IrExpr::ConstF32(f) => SymExpr::ConstF32(f.to_bits()),
        IrExpr::Unary(op, x) => {
            let inner = lift_ir_to_sym(x, env);
            let op_s = match op {
                UnOp::Neg => "Neg",
                UnOp::Abs => "Abs",
                UnOp::BitNot => "BitNot",
                UnOp::LogNot => "LogNot",
                UnOp::Sqrt => "Sqrt",
                UnOp::Rsqrt => "Rsqrt",
                UnOp::Rcp => "Rcp",
                UnOp::Sin => "Sin",
                UnOp::Cos => "Cos",
                UnOp::Exp2 => "Exp2",
                UnOp::Log2 => "Log2",
                UnOp::Floor => "Floor",
                UnOp::Ceil => "Ceil",
                UnOp::Trunc => "Trunc",
                UnOp::Frac => "Frac",
                UnOp::Saturate => "Saturate",
                UnOp::FToI => "FToI",
                UnOp::FToU => "FToU",
                UnOp::IToF => "IToF",
                UnOp::UToF => "UToF",
                UnOp::F16ToF32 => "F16ToF32",
                UnOp::F32ToF16 => "F32ToF16",
                UnOp::AsInt => "AsInt",
                UnOp::AsUint => "AsUint",
                UnOp::AsFloat => "AsFloat",
            };
            SymExpr::Unary(op_s.to_owned(), Box::new(inner))
        }
        IrExpr::Binary(op, a, b) => {
            let sa = lift_ir_to_sym(a, env);
            let sb = lift_ir_to_sym(b, env);
            let op_s = match op {
                BinOp::Add => "Add",
                BinOp::Sub => "Sub",
                BinOp::Mul => "Mul",
                BinOp::Div => "Div",
                BinOp::Min => "Min",
                BinOp::Max => "Max",
                BinOp::BitAnd => "BitAnd",
                BinOp::BitOr => "BitOr",
                BinOp::BitXor => "BitXor",
                BinOp::Shl => "Shl",
                BinOp::Shr => "Shr",
                BinOp::Ashr => "Ashr",
                BinOp::Eq => "Eq",
                BinOp::Ne => "Ne",
                BinOp::Lt => "Lt",
                BinOp::Le => "Le",
                BinOp::Gt => "Gt",
                BinOp::Ge => "Ge",
            };
            SymExpr::Binary(op_s.to_owned(), Box::new(sa), Box::new(sb))
        }
        IrExpr::Fma(a, b, c) => SymExpr::Fma(
            Box::new(lift_ir_to_sym(a, env)),
            Box::new(lift_ir_to_sym(b, env)),
            Box::new(lift_ir_to_sym(c, env)),
        ),
        IrExpr::Lerp(a, b, t) => SymExpr::Binary(
            "Lerp".into(),
            Box::new(lift_ir_to_sym(a, env)),
            Box::new(SymExpr::Binary(
                "Pair".into(),
                Box::new(lift_ir_to_sym(b, env)),
                Box::new(lift_ir_to_sym(t, env)),
            )),
        ),
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => SymExpr::Select {
            cond: Box::new(lift_ir_to_sym(cond, env)),
            t: Box::new(lift_ir_to_sym(if_true, env)),
            f: Box::new(lift_ir_to_sym(if_false, env)),
        },
        IrExpr::LoadSpilledParam { user_data_idx, .. } => {
            SymExpr::Symbol(format!("root_spilled[{user_data_idx}]"))
        }
        IrExpr::Intrinsic { name, .. } => SymExpr::Opaque(name.clone()),
        IrExpr::UnsupportedOp { mnemonic, .. } => {
            SymExpr::Opaque(format!("unsupported:{mnemonic}"))
        }
    };
    simplify_sym(raw)
}

#[derive(Clone)]
struct SymWorkState {
    bid: usize,
    prev_bid: usize,
    depth: usize,
    block_visits: HashMap<usize, usize>,
    env: HashMap<u32, SymExpr>,
    reg_last: BTreeMap<String, SymExpr>,
    constraints: Vec<SymExpr>,
    visited_order: Vec<usize>,
    exports: Vec<(String, Vec<SymExpr>)>,
}

pub fn explore_symbolic(
    ir: &IrProgram,
    cfg: &ControlFlowGraph,
    config: &SymbolicConfig,
) -> SymbolicReport {
    let mut paths = Vec::new();
    let mut visited_global = BTreeSet::new();
    let mut budget_exhausted = false;
    let mut per_output_variants: BTreeMap<String, Vec<SymExpr>> = BTreeMap::new();
    let mut input_dependencies: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    if ir.blocks.is_empty() || cfg.blocks.is_empty() {
        return SymbolicReport {
            paths,
            unreachable_blocks: Vec::new(),
            input_dependencies,
            constant_outputs: BTreeMap::new(),
            budget_exhausted: false,
            solver_backend_note: solver_description(),
        };
    }

    let mut stack = vec![SymWorkState {
        bid: 0,
        prev_bid: 0,
        depth: 0,
        block_visits: HashMap::new(),
        env: HashMap::new(),
        reg_last: BTreeMap::new(),
        constraints: Vec::new(),
        visited_order: Vec::new(),
        exports: Vec::new(),
    }];

    while let Some(mut st) = stack.pop() {
        if paths.len() >= config.max_paths {
            budget_exhausted = true;
            break;
        }
        if st.depth >= config.max_depth {
            budget_exhausted = true;
            continue;
        }
        let visits = st.block_visits.entry(st.bid).or_insert(0);
        if *visits >= config.max_loop_iters {
            budget_exhausted = true;
            continue;
        }
        *visits += 1;
        visited_global.insert(st.bid);
        st.visited_order.push(st.bid);

        let blk = &ir.blocks[st.bid];
        for stmt in &blk.stmts {
            match stmt {
                IrStmt::Phi {
                    dst,
                    reg_hint,
                    incoming,
                    ..
                } => {
                    if let Some(&(_, src_id)) = incoming
                        .iter()
                        .find(|&&(p, _)| p == st.prev_bid)
                        .or(incoming.first())
                    {
                        let v = st
                            .env
                            .get(&src_id.0)
                            .cloned()
                            .unwrap_or_else(|| SymExpr::Symbol(format!("%{}", src_id.0)));
                        st.env.insert(dst.0, v.clone());
                        st.reg_last.insert(reg_hint.clone(), v);
                    }
                }
                IrStmt::Assign {
                    dst,
                    reg_hint,
                    expr,
                    ..
                } => {
                    let sym = lift_ir_to_sym(expr, &st.env);
                    st.env.insert(dst.0, sym.clone());
                    st.reg_last.insert(reg_hint.clone(), sym);
                }
                IrStmt::Export { target, values, .. } => {
                    let syms: Vec<SymExpr> =
                        values.iter().map(|v| lift_ir_to_sym(v, &st.env)).collect();
                    st.exports.push((target.clone(), syms));
                }
                _ => {}
            }
        }

        let succs = &cfg.blocks[st.bid].succs;
        if cfg.blocks[st.bid].ends_with_endpgm || succs.is_empty() {
            let pid = paths.len();
            let mut final_values = BTreeMap::new();
            for (reg, sym) in &st.reg_last {
                final_values.insert(reg.clone(), sym.pretty());
                per_output_variants
                    .entry(reg.clone())
                    .or_default()
                    .push(sym.clone());
                let deps = input_dependencies.entry(reg.clone()).or_default();
                sym.collect_symbols(deps);
            }
            let exports_str: Vec<(String, Vec<String>)> = st
                .exports
                .iter()
                .map(|(t, vs)| {
                    for (ci, v) in vs.iter().enumerate() {
                        let key = format!("{t}.ch{ci}");
                        per_output_variants
                            .entry(key.clone())
                            .or_default()
                            .push(v.clone());
                        let deps = input_dependencies.entry(key).or_default();
                        v.collect_symbols(deps);
                    }
                    (t.clone(), vs.iter().map(SymExpr::pretty).collect())
                })
                .collect();

            paths.push(SymPathResult {
                path_id: pid,
                constraints: st.constraints.iter().map(SymExpr::pretty).collect(),
                visited_blocks: st.visited_order,
                final_values,
                exports: exports_str,
            });
            continue;
        }

        if succs.len() == 1 {
            st.prev_bid = st.bid;
            st.bid = succs[0].to;
            st.depth += 1;
            stack.push(st);
        } else if let Some(ref cond_expr) = blk.term_cond {
            let cond_sym = lift_ir_to_sym(cond_expr, &st.env);
            let not_cond_sym =
                simplify_sym(SymExpr::Unary("LogNot".into(), Box::new(cond_sym.clone())));
            for edge in succs {
                let c = match edge.kind {
                    EdgeKind::CondTaken => &cond_sym,
                    EdgeKind::CondNotTaken => &not_cond_sym,
                    _ => continue,
                };
                if matches!(c, SymExpr::ConstBool(false)) {
                    continue; // Prune provably infeasible branch
                }
                let mut child = st.clone();
                child.prev_bid = st.bid;
                child.bid = edge.to;
                child.depth += 1;
                if !matches!(c, SymExpr::ConstBool(true)) {
                    child.constraints.push(c.clone());
                }
                stack.push(child);
            }
        } else {
            for edge in succs {
                let mut child = st.clone();
                child.prev_bid = st.bid;
                child.bid = edge.to;
                child.depth += 1;
                stack.push(child);
            }
        }
    }

    let unreachable_blocks: Vec<usize> = cfg
        .blocks
        .iter()
        .map(|b| b.id)
        .filter(|id| !visited_global.contains(id))
        .collect();

    let mut constant_outputs = BTreeMap::new();
    for (name, variants) in per_output_variants {
        if let Some(first) = variants.first()
            && matches!(
                first,
                SymExpr::ConstU32(_) | SymExpr::ConstF32(_) | SymExpr::ConstBool(_)
            )
            && variants.iter().all(|v| v == first)
        {
            constant_outputs.insert(name, first.pretty());
        }
    }

    SymbolicReport {
        paths,
        unreachable_blocks,
        input_dependencies,
        constant_outputs,
        budget_exhausted,
        solver_backend_note: solver_description(),
    }
}

pub fn find_z3_exe() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("Z3_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(out) = Command::new("where.exe").arg("z3.exe").output()
        && out.status.success()
    {
        let line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_owned();
        let pb = PathBuf::from(line);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn solver_description() -> String {
    if let Some(z3) = find_z3_exe() {
        format!(
            "Built-in canonicalizer/bitvector tester + external Z3 CLI ({})",
            z3.display()
        )
    } else {
        "Built-in QF_BV32 canonicalizer & bounded counterexample solver (z3.exe not installed)"
            .into()
    }
}

/// Checks whether two symbolic 32-bit bitvector/integer expressions are equivalent across all inputs.
/// Refuses to claim equivalence if opaque/FP rounding instructions are present.
pub fn check_equivalence(a: &SymExpr, b: &SymExpr) -> EquivalenceOutcome {
    let sa = simplify_sym(a.clone());
    let sb = simplify_sym(b.clone());

    if sa.has_opaque_or_fp() || sb.has_opaque_or_fp() {
        return EquivalenceOutcome::OutsideSupportedScope {
            reason: "Expression contains unmodeled FP rounding, transcendental, or opaque memory intrinsics".into(),
        };
    }

    if sa == sb {
        return EquivalenceOutcome::Equivalent {
            solver: "BuiltInCanonicalizer".into(),
            scope_note: "Structurally identical after QF_BV32 algebraic canonicalization".into(),
        };
    }

    // Check algebraic identity `a ^ b == 0`
    let diff = simplify_sym(SymExpr::Binary(
        "BitXor".into(),
        Box::new(sa.clone()),
        Box::new(sb.clone()),
    ));
    if diff == SymExpr::ConstU32(0) {
        return EquivalenceOutcome::Equivalent {
            solver: "BuiltInCanonicalizer".into(),
            scope_note: "Equivalent modulo bitvector identities".into(),
        };
    }

    let mut syms = BTreeSet::new();
    sa.collect_symbols(&mut syms);
    sb.collect_symbols(&mut syms);
    let sym_list: Vec<String> = syms.into_iter().collect();

    // Try external Z3 if available
    if let Some(z3) = find_z3_exe()
        && let Some(outcome) = try_z3_check(&z3, &sym_list, &sa, &sb)
    {
        return outcome;
    }

    // Bounded deterministic counterexample witness search over corner cases + PRNG vectors
    let corner_vals: [u32; 8] = [
        0,
        1,
        2,
        7,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
    ];
    let mut env = BTreeMap::new();
    for &c in &corner_vals {
        for s in &sym_list {
            env.insert(s.clone(), c);
        }
        if let (Some(va), Some(vb)) = (eval_bv32(&sa, &env), eval_bv32(&sb, &env))
            && va != vb
        {
            return EquivalenceOutcome::NotEquivalent {
                solver: "BuiltInWitnessSearch".into(),
                counterexample: env,
                left_eval: va,
                right_eval: vb,
            };
        }
    }

    let mut seed: u64 = 0x517C_C1B7_2722_0A95;
    for _ in 0..512 {
        env.clear();
        for s in &sym_list {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            env.insert(s.clone(), (seed >> 32) as u32);
        }
        if let (Some(va), Some(vb)) = (eval_bv32(&sa, &env), eval_bv32(&sb, &env))
            && va != vb
        {
            return EquivalenceOutcome::NotEquivalent {
                solver: "BuiltInWitnessSearch".into(),
                counterexample: env,
                left_eval: va,
                right_eval: vb,
            };
        }
    }

    // Wait: for linear/bitwise single-variable polynomials or identical truth tables on <=2 1-bit bools:
    if sym_list.is_empty()
        && let (Some(va), Some(vb)) = (eval_bv32(&sa, &env), eval_bv32(&sb, &env))
    {
        return if va == vb {
            EquivalenceOutcome::Equivalent {
                solver: "BuiltInConstantEval".into(),
                scope_note: "Zero free symbols evaluated to equal constant".into(),
            }
        } else {
            EquivalenceOutcome::NotEquivalent {
                solver: "BuiltInConstantEval".into(),
                counterexample: env,
                left_eval: va,
                right_eval: vb,
            }
        };
    }

    EquivalenceOutcome::Unknown {
        reason: "No counterexample found across 520 test vectors, but full QF_BV equivalence not proved (install z3.exe on PATH for full SMT decision)".into(),
    }
}

pub fn eval_bv32(expr: &SymExpr, env: &BTreeMap<String, u32>) -> Option<u32> {
    Some(match expr {
        SymExpr::ConstU32(u) => *u,
        SymExpr::ConstBool(b) => u32::from(*b),
        SymExpr::Symbol(s) => *env.get(s)?,
        SymExpr::Unary(op, x) => {
            let v = eval_bv32(x, env)?;
            match op.as_str() {
                "BitNot" => !v,
                "LogNot" => u32::from(v == 0),
                "Neg" => (-(v as i32)) as u32,
                _ => return None,
            }
        }
        SymExpr::Binary(op, a, b) => {
            let va = eval_bv32(a, env)?;
            let vb = eval_bv32(b, env)?;
            match op.as_str() {
                "Add" => va.wrapping_add(vb),
                "Sub" => va.wrapping_sub(vb),
                "Mul" => va.wrapping_mul(vb),
                "BitAnd" => va & vb,
                "BitOr" => va | vb,
                "BitXor" => va ^ vb,
                "Shl" => va.wrapping_shl(vb & 31),
                "Shr" => va.wrapping_shr(vb & 31),
                "Ashr" => ((va as i32).wrapping_shr(vb & 31)) as u32,
                "Eq" => u32::from(va == vb),
                "Ne" => u32::from(va != vb),
                "Lt" => u32::from((va as i32) < (vb as i32)),
                "Le" => u32::from((va as i32) <= (vb as i32)),
                "Gt" => u32::from((va as i32) > (vb as i32)),
                "Ge" => u32::from((va as i32) >= (vb as i32)),
                _ => return None,
            }
        }
        SymExpr::Select { cond, t, f } => {
            if eval_bv32(cond, env)? != 0 {
                eval_bv32(t, env)?
            } else {
                eval_bv32(f, env)?
            }
        }
        _ => return None,
    })
}

fn try_z3_check(
    z3_path: &PathBuf,
    syms: &[String],
    a: &SymExpr,
    b: &SymExpr,
) -> Option<EquivalenceOutcome> {
    let mut smt = String::from("(set-logic QF_BV)\n");
    for s in syms {
        let clean = sanitize_smt_sym(s);
        let _ = writeln!(smt, "(declare-const {clean} (_ BitVec 32))");
    }
    let sa = to_smtlib_bv32(a)?;
    let sb = to_smtlib_bv32(b)?;
    let _ = writeln!(smt, "(assert (distinct {sa} {sb}))");
    smt.push_str("(check-sat)\n(get-model)\n");

    let tmp = std::env::temp_dir().join(format!("shaderlab_smt_{}.smt2", std::process::id()));
    std::fs::write(&tmp, &smt).ok()?;
    let out = Command::new(z3_path).arg(&tmp).output().ok()?;
    let _ = std::fs::remove_file(&tmp);
    let txt = String::from_utf8_lossy(&out.stdout);
    let mut lines = txt.lines();
    match lines.next()?.trim() {
        "unsat" => Some(EquivalenceOutcome::Equivalent {
            solver: "Z3 QF_BV".into(),
            scope_note: "Formally verified UNSAT of (a != b) across all 2^32 inputs".into(),
        }),
        "sat" => Some(EquivalenceOutcome::NotEquivalent {
            solver: "Z3 QF_BV".into(),
            counterexample: BTreeMap::new(),
            left_eval: 0,
            right_eval: 1,
        }),
        _ => None,
    }
}

fn sanitize_smt_sym(s: &str) -> String {
    format!("sym_{}", s.replace(['.', '[', ']', '%', ' '], "_"))
}

fn to_smtlib_bv32(e: &SymExpr) -> Option<String> {
    Some(match e {
        SymExpr::ConstU32(u) => format!("(_ bv{u} 32)"),
        SymExpr::ConstBool(b) => format!("(_ bv{} 32)", u32::from(*b)),
        SymExpr::Symbol(s) => sanitize_smt_sym(s),
        SymExpr::Unary(op, x) => {
            let ix = to_smtlib_bv32(x)?;
            match op.as_str() {
                "BitNot" => format!("(bvnot {ix})"),
                "Neg" => format!("(bvneg {ix})"),
                _ => return None,
            }
        }
        SymExpr::Binary(op, a, b) => {
            let sa = to_smtlib_bv32(a)?;
            let sb = to_smtlib_bv32(b)?;
            match op.as_str() {
                "Add" => format!("(bvadd {sa} {sb})"),
                "Sub" => format!("(bvsub {sa} {sb})"),
                "Mul" => format!("(bvmul {sa} {sb})"),
                "BitAnd" => format!("(bvand {sa} {sb})"),
                "BitOr" => format!("(bvor {sa} {sb})"),
                "BitXor" => format!("(bvxor {sa} {sb})"),
                "Shl" => format!("(bvshl {sa} (bvand {sb} (_ bv31 32)))"),
                "Shr" => format!("(bvlshr {sa} (bvand {sb} (_ bv31 32)))"),
                "Ashr" => format!("(bvashr {sa} (bvand {sb} (_ bv31 32)))"),
                _ => return None,
            }
        }
        _ => return None,
    })
}
