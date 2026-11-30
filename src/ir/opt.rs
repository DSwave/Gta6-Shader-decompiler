use std::collections::{HashMap, HashSet};

use super::{BinOp, IrExpr, IrProgram, IrStmt, UnOp, ValueId};

/// Performs copy propagation, algebraic simplification, `saturate` / `fma` / `lerp`
/// idiom recognition, and expression tree inlining for readable decompilation.
pub fn optimize_for_decompile(prog: &mut IrProgram) {
    // Pass 1: Build map of SSA value -> defining expression (for pure values defined once)
    let mut defs: HashMap<ValueId, IrExpr> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();

    for b in &prog.blocks {
        for st in &b.stmts {
            match st {
                IrStmt::Assign { dst, expr, .. } => {
                    defs.insert(*dst, expr.clone());
                    count_uses(expr, &mut use_counts);
                }
                IrStmt::Effect { args, .. } => {
                    for a in args {
                        count_uses(a, &mut use_counts);
                    }
                }
                IrStmt::BvhIntersect {
                    node_addr,
                    ray_extent,
                    origin_or_addrs,
                    ..
                } => {
                    count_uses(node_addr, &mut use_counts);
                    count_uses(ray_extent, &mut use_counts);
                    for a in origin_or_addrs {
                        count_uses(a, &mut use_counts);
                    }
                }
                IrStmt::Export { values, .. } => {
                    for v in values {
                        count_uses(v, &mut use_counts);
                    }
                }
                IrStmt::Barrier { .. } => {}
            }
        }
        if let Some(ref cond) = b.term_cond {
            count_uses(cond, &mut use_counts);
        }
    }

    // Pass 2: Inline single-use pure expressions (up to depth 10) and fold algebraic idioms
    let mut inlined: HashSet<ValueId> = HashSet::new();
    for b in &mut prog.blocks {
        for st in &mut b.stmts {
            match st {
                IrStmt::Assign { expr, .. } => {
                    *expr = inline_and_fold(expr.clone(), &defs, &use_counts, &mut inlined, 0);
                }
                IrStmt::Effect { args, .. } => {
                    for a in args {
                        *a = inline_and_fold(a.clone(), &defs, &use_counts, &mut inlined, 0);
                    }
                }
                IrStmt::BvhIntersect {
                    node_addr,
                    ray_extent,
                    origin_or_addrs,
                    ..
                } => {
                    *node_addr = inline_and_fold(node_addr.clone(), &defs, &use_counts, &mut inlined, 0);
                    *ray_extent = inline_and_fold(ray_extent.clone(), &defs, &use_counts, &mut inlined, 0);
                    for a in origin_or_addrs {
                        *a = inline_and_fold(a.clone(), &defs, &use_counts, &mut inlined, 0);
                    }
                }
                IrStmt::Export { values, .. } => {
                    for v in values {
                        *v = inline_and_fold(v.clone(), &defs, &use_counts, &mut inlined, 0);
                    }
                }
                IrStmt::Barrier { .. } => {}
            }
        }
        if let Some(ref mut cond) = b.term_cond {
            *cond = inline_and_fold(cond.clone(), &defs, &use_counts, &mut inlined, 0);
        }
    }

    // Pass 3: Remove assignments whose values were completely inlined into parent expressions
    for b in &mut prog.blocks {
        b.stmts.retain(|st| match st {
            IrStmt::Assign { dst, .. } => !inlined.contains(dst),
            _ => true,
        });
    }
}

fn is_inlineable(expr: &IrExpr) -> bool {
    !matches!(expr, IrExpr::Intrinsic { name, .. } if name.contains("atomic") || name.contains("bvh") || name.contains("load"))
}

fn count_uses(e: &IrExpr, counts: &mut HashMap<ValueId, usize>) {
    match e {
        IrExpr::Val(v) => *counts.entry(*v).or_default() += 1,
        IrExpr::Unary(_, x) => count_uses(x, counts),
        IrExpr::Binary(_, a, b) => {
            count_uses(a, counts);
            count_uses(b, counts);
        }
        IrExpr::Fma(a, b, c) | IrExpr::Lerp(a, b, c) => {
            count_uses(a, counts);
            count_uses(b, counts);
            count_uses(c, counts);
        }
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => {
            count_uses(cond, counts);
            count_uses(if_true, counts);
            count_uses(if_false, counts);
        }
        IrExpr::Intrinsic { args, .. } => {
            for a in args {
                count_uses(a, counts);
            }
        }
        _ => {}
    }
}

fn inline_and_fold(
    e: IrExpr,
    defs: &HashMap<ValueId, IrExpr>,
    counts: &HashMap<ValueId, usize>,
    inlined: &mut HashSet<ValueId>,
    depth: usize,
) -> IrExpr {
    if depth > 12 {
        return fold_idioms(e);
    }
    let resolved = match e {
        IrExpr::Val(v) => {
            let cnt = counts.get(&v).copied().unwrap_or(0);
            if cnt == 1 {
                if let Some(def) = defs.get(&v) {
                    if is_inlineable(def) {
                        inlined.insert(v);
                        return inline_and_fold(def.clone(), defs, counts, inlined, depth + 1);
                    }
                }
            } else if let Some(def @ (IrExpr::ConstF32(_) | IrExpr::ConstU32(_) | IrExpr::ConstI32(_) | IrExpr::Input { .. })) = defs.get(&v) {
                return def.clone();
            }
            IrExpr::Val(v)
        }
        IrExpr::Unary(op, x) => {
            IrExpr::Unary(op, Box::new(inline_and_fold(*x, defs, counts, inlined, depth + 1)))
        }
        IrExpr::Binary(op, a, b) => IrExpr::Binary(
            op,
            Box::new(inline_and_fold(*a, defs, counts, inlined, depth + 1)),
            Box::new(inline_and_fold(*b, defs, counts, inlined, depth + 1)),
        ),
        IrExpr::Fma(a, b, c) => IrExpr::Fma(
            Box::new(inline_and_fold(*a, defs, counts, inlined, depth + 1)),
            Box::new(inline_and_fold(*b, defs, counts, inlined, depth + 1)),
            Box::new(inline_and_fold(*c, defs, counts, inlined, depth + 1)),
        ),
        IrExpr::Lerp(a, b, t) => IrExpr::Lerp(
            Box::new(inline_and_fold(*a, defs, counts, inlined, depth + 1)),
            Box::new(inline_and_fold(*b, defs, counts, inlined, depth + 1)),
            Box::new(inline_and_fold(*t, defs, counts, inlined, depth + 1)),
        ),
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => IrExpr::Select {
            cond: Box::new(inline_and_fold(*cond, defs, counts, inlined, depth + 1)),
            if_true: Box::new(inline_and_fold(*if_true, defs, counts, inlined, depth + 1)),
            if_false: Box::new(inline_and_fold(*if_false, defs, counts, inlined, depth + 1)),
        },
        IrExpr::Intrinsic { name, args } => IrExpr::Intrinsic {
            name,
            args: args
                .into_iter()
                .map(|a| inline_and_fold(a, defs, counts, inlined, depth + 1))
                .collect(),
        },
        other => other,
    };
    fold_idioms(resolved)
}

fn is_f(e: &IrExpr, target: f32) -> bool {
    matches!(e, IrExpr::ConstF32(f) if (*f - target).abs() < 1e-6)
        || (target == 0.0 && matches!(e, IrExpr::ConstU32(0) | IrExpr::ConstI32(0)))
}

fn fold_idioms(e: IrExpr) -> IrExpr {
    match e {
        // Double negation / saturate(saturate(x))
        IrExpr::Unary(UnOp::Neg, inner) => match *inner {
            IrExpr::Unary(UnOp::Neg, x) => *x,
            IrExpr::ConstF32(f) => IrExpr::ConstF32(-f),
            other => IrExpr::Unary(UnOp::Neg, Box::new(other)),
        },
        IrExpr::Unary(UnOp::Saturate, inner) => match *inner {
            IrExpr::Unary(UnOp::Saturate, x) => IrExpr::Unary(UnOp::Saturate, x),
            other => IrExpr::Unary(UnOp::Saturate, Box::new(other)),
        },
        // min(1.0, max(0.0, x)) / max(0.0, min(1.0, x)) -> saturate(x)
        IrExpr::Binary(BinOp::Min, a, b) => {
            if let (true, IrExpr::Binary(BinOp::Max, ma, mb)) = (is_f(&b, 1.0), &*a) {
                if is_f(ma, 0.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**mb).clone()));
                }
                if is_f(mb, 0.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**ma).clone()));
                }
            }
            if let (true, IrExpr::Binary(BinOp::Max, ma, mb)) = (is_f(&a, 1.0), &*b) {
                if is_f(ma, 0.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**mb).clone()));
                }
                if is_f(mb, 0.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**ma).clone()));
                }
            }
            IrExpr::Binary(BinOp::Min, a, b)
        }
        IrExpr::Binary(BinOp::Max, a, b) => {
            if let (true, IrExpr::Binary(BinOp::Min, ma, mb)) = (is_f(&b, 0.0), &*a) {
                if is_f(ma, 1.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**mb).clone()));
                }
                if is_f(mb, 1.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**ma).clone()));
                }
            }
            if let (true, IrExpr::Binary(BinOp::Min, ma, mb)) = (is_f(&a, 0.0), &*b) {
                if is_f(ma, 1.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**mb).clone()));
                }
                if is_f(mb, 1.0) {
                    return IrExpr::Unary(UnOp::Saturate, Box::new((**ma).clone()));
                }
            }
            IrExpr::Binary(BinOp::Max, a, b)
        }
        // x + 0 -> x, (a * b) + c -> Fma(a, b, c) / lerp
        IrExpr::Binary(BinOp::Add, a, b) => {
            if is_f(&b, 0.0) {
                return *a;
            }
            if is_f(&a, 0.0) {
                return *b;
            }
            // lerp(a, b, t) pattern: (b - a) * t + a
            if let IrExpr::Binary(BinOp::Mul, mul_l, t) = &*a {
                if let IrExpr::Binary(BinOp::Sub, b_end, a_start) = &**mul_l {
                    if format!("{:?}", &**a_start) == format!("{:?}", &*b) {
                        return IrExpr::Lerp(
                            Box::new(*b),
                            Box::new((**b_end).clone()),
                            Box::new((**t).clone()),
                        );
                    }
                }
            }
            // FMA canonicalization: (a * b) + c or c + (a * b)
            if let IrExpr::Binary(BinOp::Mul, ma, mb) = *a {
                return IrExpr::Fma(ma, mb, b);
            }
            if let IrExpr::Binary(BinOp::Mul, ma, mb) = *b {
                return IrExpr::Fma(ma, mb, a);
            }
            IrExpr::Binary(BinOp::Add, a, b)
        }
        IrExpr::Binary(BinOp::Sub, a, b) => {
            if is_f(&b, 0.0) {
                return *a;
            }
            IrExpr::Binary(BinOp::Sub, a, b)
        }
        IrExpr::Binary(BinOp::Mul, a, b) => {
            if is_f(&b, 1.0) {
                return *a;
            }
            if is_f(&a, 1.0) {
                return *b;
            }
            if is_f(&a, 0.0) || is_f(&b, 0.0) {
                return IrExpr::ConstF32(0.0);
            }
            IrExpr::Binary(BinOp::Mul, a, b)
        }
        IrExpr::Fma(a, b, c) => {
            if is_f(&c, 0.0) {
                return fold_idioms(IrExpr::Binary(BinOp::Mul, a, b));
            }
            if is_f(&a, 0.0) || is_f(&b, 0.0) {
                return *c;
            }
            IrExpr::Fma(a, b, c)
        }
        other => other,
    }
}
