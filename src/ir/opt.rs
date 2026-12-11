use std::collections::{HashMap, HashSet};

use super::{BinOp, IrExpr, IrProgram, IrStmt, UnOp, ValueId, fmt_ir_expr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptMode {
    /// Fidelity-preserving mode: updates def-use counts only, disables FP fusion & algebraic reassociation.
    ExactPreserve,
    /// Full optimization: local CSE, constant folding, saturate/fma/lerp recognition, single-use inlining.
    ReadableSimplify,
}

/// Runs def-use tracking and optional semantic-preserving simplification on `prog`.
pub fn optimize(prog: &mut IrProgram, mode: OptMode) {
    if mode == OptMode::ExactPreserve {
        refresh_use_counts(prog);
        return;
    }

    // Pass 0: Intra-block Local CSE (only for pure algebraic expressions in ReadableSimplify)
    for b in &mut prog.blocks {
        let mut seen_expr: HashMap<String, ValueId> = HashMap::new();
        for st in &mut b.stmts {
            if let IrStmt::Assign { dst, expr, .. } = st
                && is_inlineable(expr)
                && !matches!(
                    expr,
                    IrExpr::Val(_)
                        | IrExpr::ConstF32(_)
                        | IrExpr::ConstU32(_)
                        | IrExpr::ConstI32(_)
                )
            {
                let key = fmt_ir_expr(expr);
                if let Some(&prev_id) = seen_expr.get(&key) {
                    *expr = IrExpr::Val(prev_id);
                } else {
                    seen_expr.insert(key, *dst);
                }
            }
        }
    }

    // Pass 1: Build map of SSA value -> defining expression (only within single defining block so phis & loops aren't hoisted dangerously)
    let mut defs: HashMap<ValueId, IrExpr> = HashMap::new();
    let mut def_blocks: HashMap<ValueId, usize> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut use_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();

    for b in &prog.blocks {
        for st in &b.stmts {
            match st {
                IrStmt::Phi { incoming, .. } => {
                    for &(_, vid) in incoming {
                        *use_counts.entry(vid).or_default() += 1;
                        use_blocks.entry(vid).or_default().insert(b.id);
                    }
                }
                IrStmt::Assign { dst, expr, .. } => {
                    defs.insert(*dst, expr.clone());
                    def_blocks.insert(*dst, b.id);
                    count_uses(expr, b.id, &mut use_counts, &mut use_blocks);
                }
                IrStmt::Effect { args, .. } => {
                    for a in args {
                        count_uses(a, b.id, &mut use_counts, &mut use_blocks);
                    }
                }
                IrStmt::BvhIntersect {
                    node_addr,
                    ray_extent,
                    origin_or_addrs,
                    ..
                } => {
                    count_uses(node_addr, b.id, &mut use_counts, &mut use_blocks);
                    count_uses(ray_extent, b.id, &mut use_counts, &mut use_blocks);
                    for a in origin_or_addrs {
                        count_uses(a, b.id, &mut use_counts, &mut use_blocks);
                    }
                }
                IrStmt::Export { values, .. } => {
                    for v in values {
                        count_uses(v, b.id, &mut use_counts, &mut use_blocks);
                    }
                }
                IrStmt::Barrier { .. } => {}
            }
        }
        if let Some(ref cond) = b.term_cond {
            count_uses(cond, b.id, &mut use_counts, &mut use_blocks);
        }
    }

    // Pass 2: Inline single-use pure expressions defined in the same block & fold algebraic idioms
    let mut inlined: HashSet<ValueId> = HashSet::new();
    for b in &mut prog.blocks {
        let cur_bid = b.id;
        for st in &mut b.stmts {
            match st {
                IrStmt::Phi { .. } => {}
                IrStmt::Assign { expr, .. } => {
                    *expr = inline_and_fold(
                        expr.clone(),
                        cur_bid,
                        &defs,
                        &def_blocks,
                        &use_counts,
                        &use_blocks,
                        &mut inlined,
                        0,
                    );
                }
                IrStmt::Effect { args, .. } => {
                    for a in args {
                        *a = inline_and_fold(
                            a.clone(),
                            cur_bid,
                            &defs,
                            &def_blocks,
                            &use_counts,
                            &use_blocks,
                            &mut inlined,
                            0,
                        );
                    }
                }
                IrStmt::BvhIntersect {
                    node_addr,
                    ray_extent,
                    origin_or_addrs,
                    ..
                } => {
                    *node_addr = inline_and_fold(
                        node_addr.clone(),
                        cur_bid,
                        &defs,
                        &def_blocks,
                        &use_counts,
                        &use_blocks,
                        &mut inlined,
                        0,
                    );
                    *ray_extent = inline_and_fold(
                        ray_extent.clone(),
                        cur_bid,
                        &defs,
                        &def_blocks,
                        &use_counts,
                        &use_blocks,
                        &mut inlined,
                        0,
                    );
                    for a in origin_or_addrs {
                        *a = inline_and_fold(
                            a.clone(),
                            cur_bid,
                            &defs,
                            &def_blocks,
                            &use_counts,
                            &use_blocks,
                            &mut inlined,
                            0,
                        );
                    }
                }
                IrStmt::Export { values, .. } => {
                    for v in values {
                        *v = inline_and_fold(
                            v.clone(),
                            cur_bid,
                            &defs,
                            &def_blocks,
                            &use_counts,
                            &use_blocks,
                            &mut inlined,
                            0,
                        );
                    }
                }
                IrStmt::Barrier { .. } => {}
            }
        }
        if let Some(ref mut cond) = b.term_cond {
            *cond = inline_and_fold(
                cond.clone(),
                cur_bid,
                &defs,
                &def_blocks,
                &use_counts,
                &use_blocks,
                &mut inlined,
                0,
            );
        }
    }

    // Pass 3: Remove assignments whose values were completely inlined into parent expressions
    for b in &mut prog.blocks {
        b.stmts.retain(|st| match st {
            IrStmt::Assign { dst, .. } => !inlined.contains(dst),
            _ => true,
        });
    }

    refresh_use_counts(prog);
}

fn refresh_use_counts(prog: &mut IrProgram) {
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut dummy_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for b in &prog.blocks {
        for st in &b.stmts {
            match st {
                IrStmt::Phi { incoming, .. } => {
                    for &(_, vid) in incoming {
                        *use_counts.entry(vid).or_default() += 1;
                    }
                }
                IrStmt::Assign { expr, .. } => {
                    count_uses(expr, b.id, &mut use_counts, &mut dummy_blocks)
                }
                IrStmt::Effect { args, .. } => {
                    for a in args {
                        count_uses(a, b.id, &mut use_counts, &mut dummy_blocks);
                    }
                }
                IrStmt::BvhIntersect {
                    node_addr,
                    ray_extent,
                    origin_or_addrs,
                    ..
                } => {
                    count_uses(node_addr, b.id, &mut use_counts, &mut dummy_blocks);
                    count_uses(ray_extent, b.id, &mut use_counts, &mut dummy_blocks);
                    for a in origin_or_addrs {
                        count_uses(a, b.id, &mut use_counts, &mut dummy_blocks);
                    }
                }
                IrStmt::Export { values, .. } => {
                    for v in values {
                        count_uses(v, b.id, &mut use_counts, &mut dummy_blocks);
                    }
                }
                IrStmt::Barrier { .. } => {}
            }
        }
        if let Some(ref c) = b.term_cond {
            count_uses(c, b.id, &mut use_counts, &mut dummy_blocks);
        }
    }
    for (vid, meta) in &mut prog.values {
        meta.use_count = use_counts.get(&ValueId(*vid)).copied().unwrap_or(0);
    }
}

fn is_inlineable(expr: &IrExpr) -> bool {
    !matches!(expr, IrExpr::UnsupportedOp { .. })
        && !matches!(expr, IrExpr::Intrinsic { name, .. } if name.contains("atomic") || name.contains("bvh") || name.contains("load"))
}

fn count_uses(
    e: &IrExpr,
    bid: usize,
    counts: &mut HashMap<ValueId, usize>,
    blocks: &mut HashMap<ValueId, HashSet<usize>>,
) {
    match e {
        IrExpr::Val(v) => {
            *counts.entry(*v).or_default() += 1;
            blocks.entry(*v).or_default().insert(bid);
        }
        IrExpr::Unary(_, x) => count_uses(x, bid, counts, blocks),
        IrExpr::Binary(_, a, b) => {
            count_uses(a, bid, counts, blocks);
            count_uses(b, bid, counts, blocks);
        }
        IrExpr::Fma(a, b, c) | IrExpr::Lerp(a, b, c) => {
            count_uses(a, bid, counts, blocks);
            count_uses(b, bid, counts, blocks);
            count_uses(c, bid, counts, blocks);
        }
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => {
            count_uses(cond, bid, counts, blocks);
            count_uses(if_true, bid, counts, blocks);
            count_uses(if_false, bid, counts, blocks);
        }
        IrExpr::Intrinsic { args, .. } => {
            for a in args {
                count_uses(a, bid, counts, blocks);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn inline_and_fold(
    e: IrExpr,
    cur_bid: usize,
    defs: &HashMap<ValueId, IrExpr>,
    def_blocks: &HashMap<ValueId, usize>,
    counts: &HashMap<ValueId, usize>,
    use_blocks: &HashMap<ValueId, HashSet<usize>>,
    inlined: &mut HashSet<ValueId>,
    depth: usize,
) -> IrExpr {
    if depth > 12 {
        return fold_idioms(e);
    }
    let resolved = match e {
        IrExpr::Val(v) => {
            let cnt = counts.get(&v).copied().unwrap_or(0);
            let same_block = def_blocks.get(&v).copied() == Some(cur_bid)
                && use_blocks
                    .get(&v)
                    .is_some_and(|bs| bs.len() == 1 && bs.contains(&cur_bid));
            if cnt == 1 && same_block {
                if let Some(def) = defs.get(&v)
                    && is_inlineable(def)
                {
                    inlined.insert(v);
                    return inline_and_fold(
                        def.clone(),
                        cur_bid,
                        defs,
                        def_blocks,
                        counts,
                        use_blocks,
                        inlined,
                        depth + 1,
                    );
                }
            } else if let Some(
                def @ (IrExpr::ConstF32(_)
                | IrExpr::ConstU32(_)
                | IrExpr::ConstI32(_)
                | IrExpr::Input { .. }),
            ) = defs.get(&v)
            {
                return def.clone();
            }
            IrExpr::Val(v)
        }
        IrExpr::Unary(op, x) => IrExpr::Unary(
            op,
            Box::new(inline_and_fold(
                *x,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
        ),
        IrExpr::Binary(op, a, b) => IrExpr::Binary(
            op,
            Box::new(inline_and_fold(
                *a,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
            Box::new(inline_and_fold(
                *b,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
        ),
        IrExpr::Fma(a, b, c) => IrExpr::Fma(
            Box::new(inline_and_fold(
                *a,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
            Box::new(inline_and_fold(
                *b,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
            Box::new(inline_and_fold(
                *c,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
        ),
        IrExpr::Lerp(a, b, t) => IrExpr::Lerp(
            Box::new(inline_and_fold(
                *a,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
            Box::new(inline_and_fold(
                *b,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
            Box::new(inline_and_fold(
                *t,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
        ),
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => IrExpr::Select {
            cond: Box::new(inline_and_fold(
                *cond,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
            if_true: Box::new(inline_and_fold(
                *if_true,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
            if_false: Box::new(inline_and_fold(
                *if_false,
                cur_bid,
                defs,
                def_blocks,
                counts,
                use_blocks,
                inlined,
                depth + 1,
            )),
        },
        IrExpr::Intrinsic { name, args } => IrExpr::Intrinsic {
            name,
            args: args
                .into_iter()
                .map(|a| {
                    inline_and_fold(
                        a,
                        cur_bid,
                        defs,
                        def_blocks,
                        counts,
                        use_blocks,
                        inlined,
                        depth + 1,
                    )
                })
                .collect(),
        },
        other => other,
    };
    fold_idioms(resolved)
}

/// `e` is the float constant `target`, bit for bit (so -0.0 is not 0.0).
fn is_f(e: &IrExpr, target: f32) -> bool {
    matches!(e, IrExpr::ConstF32(f) if f.to_bits() == target.to_bits())
}

/// `e` is the integer constant `k`.
fn is_int(e: &IrExpr, k: u32) -> bool {
    matches!(e, IrExpr::ConstU32(x) if *x == k)
        || matches!(e, IrExpr::ConstI32(x) if *x as u32 == k)
}

fn fold_idioms(e: IrExpr) -> IrExpr {
    match e {
        IrExpr::Unary(UnOp::Neg, inner) => match *inner {
            IrExpr::Unary(UnOp::Neg, x) => *x,
            IrExpr::ConstF32(f) => IrExpr::ConstF32(-f),
            other => IrExpr::Unary(UnOp::Neg, Box::new(other)),
        },
        IrExpr::Unary(UnOp::Saturate, inner) => match *inner {
            IrExpr::Unary(UnOp::Saturate, x) => IrExpr::Unary(UnOp::Saturate, x),
            other => IrExpr::Unary(UnOp::Saturate, Box::new(other)),
        },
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
        IrExpr::Binary(BinOp::Add, a, b) => {
            // x + -0.0 is x for every x; x + 0.0 is not (-0.0 + 0.0 = 0.0).
            if is_f(&b, -0.0) || is_int(&b, 0) {
                return *a;
            }
            if is_f(&a, -0.0) || is_int(&a, 0) {
                return *b;
            }
            if let IrExpr::Binary(BinOp::Mul, mul_l, t) = &*a
                && let IrExpr::Binary(BinOp::Sub, b_end, a_start) = &**mul_l
                && format!("{:?}", **a_start) == format!("{:?}", *b)
            {
                return IrExpr::Lerp(
                    Box::new(*b),
                    Box::new((**b_end).clone()),
                    Box::new((**t).clone()),
                );
            }
            if let IrExpr::Binary(BinOp::Mul, ma, mb) = *a {
                return IrExpr::Fma(ma, mb, b);
            }
            if let IrExpr::Binary(BinOp::Mul, ma, mb) = *b {
                return IrExpr::Fma(ma, mb, a);
            }
            IrExpr::Binary(BinOp::Add, a, b)
        }
        IrExpr::Binary(BinOp::Sub, a, b) => {
            if is_f(&b, 0.0) || is_int(&b, 0) {
                return *a;
            }
            IrExpr::Binary(BinOp::Sub, a, b)
        }
        IrExpr::Binary(BinOp::Mul, a, b) => {
            if is_f(&b, 1.0) || is_int(&b, 1) {
                return *a;
            }
            if is_f(&a, 1.0) || is_int(&a, 1) {
                return *b;
            }
            // Only an integer product is zero whatever the other side is
            // (a float one is NaN for an infinity or NaN, and keeps signs).
            if is_int(&a, 0) || is_int(&b, 0) {
                return IrExpr::ConstU32(0);
            }
            IrExpr::Binary(BinOp::Mul, a, b)
        }
        IrExpr::Fma(a, b, c) => {
            if is_f(&c, -0.0) {
                return fold_idioms(IrExpr::Binary(BinOp::Mul, a, b));
            }
            IrExpr::Fma(a, b, c)
        }
        other => other,
    }
}
