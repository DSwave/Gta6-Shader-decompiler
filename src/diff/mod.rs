//! Phase 4 — Multi-layer shader comparison and semantic fingerprinting engine.
//!
//! Compares two shaders across raw bytes, disassembled instructions (raw and register-normalized),
//! CFG topology, normalized SSA IR expressions, resource bindings, and weighted similarity scores.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::cfg::ControlFlowGraph;
use crate::ir::{IrExpr, IrProgram, IrStmt};
use crate::pipeline::DecompiledShader;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ByteDiffHunk {
    pub offset: usize,
    pub len_a: usize,
    pub len_b: usize,
    pub bytes_a_hex: String,
    pub bytes_b_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffTag {
    Same,
    OnlyLeft,
    OnlyRight,
    Changed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstDiffRow {
    pub tag: DiffTag,
    pub left_offset: Option<usize>,
    pub left_text: Option<String>,
    pub right_offset: Option<usize>,
    pub right_text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CfgDiffSummary {
    pub left_blocks: usize,
    pub right_blocks: usize,
    pub left_loops: usize,
    pub right_loops: usize,
    pub left_edges: usize,
    pub right_edges: usize,
    pub reducible_left: bool,
    pub reducible_right: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceDiffRow {
    pub tag: DiffTag,
    pub descriptor: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrExprDiffRow {
    pub tag: DiffTag,
    pub left_expr: Option<String>,
    pub right_expr: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderDiffReport {
    pub left_id: String,
    pub right_id: String,
    pub left_semantic_hash: String,
    pub right_semantic_hash: String,
    pub semantic_exact_match: bool,
    pub raw_byte_hunks: Vec<ByteDiffHunk>,
    pub inst_diff: Vec<InstDiffRow>,
    pub normalized_inst_similarity: f64,
    pub cfg_diff: CfgDiffSummary,
    pub resource_diff: Vec<ResourceDiffRow>,
    pub normalized_ir_diff: Vec<IrExprDiffRow>,
    pub equivalent_ir_expr_count: usize,
    pub overall_similarity_pct: f64,
}

/// Normalizes a decoded SP3 instruction into a register-independent mnemonic + operand-class shape
/// (`s*`, `v*`, `c`, `lit`) for cross-allocation and cross-build similarity detection.
pub fn normalize_sp3_instruction(line: &str) -> String {
    let trimmed = line.split("//").next().unwrap_or("").trim();
    let mut parts = trimmed.split_whitespace();
    let Some(op) = parts.next() else {
        return String::new();
    };
    let rest: String = parts.collect::<Vec<_>>().join(" ");
    let norm_args: Vec<String> = rest
        .split(',')
        .map(|arg| {
            let a = arg.trim();
            if a.is_empty() {
                String::new()
            } else if a.starts_with("v[") {
                "v[..]".to_owned()
            } else if a.starts_with("s[") {
                "s[..]".to_owned()
            } else if a.starts_with('v') && a[1..].chars().all(|c| c.is_ascii_digit()) {
                "vN".to_owned()
            } else if a.starts_with('s') && a[1..].chars().all(|c| c.is_ascii_digit()) {
                "sN".to_owned()
            } else if a.starts_with("0x") {
                "lit".to_owned()
            } else {
                a.to_owned()
            }
        })
        .filter(|s| !s.is_empty())
        .collect();
    if norm_args.is_empty() {
        op.to_owned()
    } else {
        format!("{op} {}", norm_args.join(", "))
    }
}

pub fn normalize_ir_expr(expr: &IrExpr, ir: &IrProgram) -> String {
    fn rec(e: &IrExpr, ir: &IrProgram, depth: usize) -> String {
        if depth > 16 {
            return "...".into();
        }
        match e {
            IrExpr::Val(id) => {
                // Inline canonical form for tree shape equivalence modulo register allocation
                for b in &ir.blocks {
                    for st in &b.stmts {
                        if let IrStmt::Assign {
                            dst, expr: inner, ..
                        } = st
                            && dst.0 == id.0
                        {
                            return rec(inner, ir, depth + 1);
                        }
                    }
                }
                "val".into()
            }
            IrExpr::Input { name, .. } => {
                if name.starts_with("v") && name[1..].chars().all(|c| c.is_ascii_digit()) {
                    "in_v".into()
                } else if name.starts_with("s") && name[1..].chars().all(|c| c.is_ascii_digit()) {
                    "in_s".into()
                } else {
                    name.clone()
                }
            }
            IrExpr::ConstF32(f) => format!("{f:.4}"),
            IrExpr::ConstU32(u) => format!("{u:#x}"),
            IrExpr::ConstI32(i) => format!("{i}"),
            IrExpr::Unary(op, x) => format!("{op:?}({})", rec(x, ir, depth + 1)),
            IrExpr::Binary(op, a, b) => format!(
                "({} {op:?} {})",
                rec(a, ir, depth + 1),
                rec(b, ir, depth + 1)
            ),
            IrExpr::Fma(a, b, c) => format!(
                "FMA({}, {}, {})",
                rec(a, ir, depth + 1),
                rec(b, ir, depth + 1),
                rec(c, ir, depth + 1)
            ),
            IrExpr::Lerp(a, b, t) => format!(
                "LERP({}, {}, {})",
                rec(a, ir, depth + 1),
                rec(b, ir, depth + 1),
                rec(t, ir, depth + 1)
            ),
            IrExpr::Select {
                cond,
                if_true,
                if_false,
            } => format!(
                "SEL({}, {}, {})",
                rec(cond, ir, depth + 1),
                rec(if_true, ir, depth + 1),
                rec(if_false, ir, depth + 1)
            ),
            IrExpr::LoadSpilledParam { user_data_idx, .. } => format!("spilled[{user_data_idx}]"),
            IrExpr::Intrinsic { name, args } => format!("intr:{name}({})", args.len()),
            IrExpr::UnsupportedOp { mnemonic, .. } => format!("unsup:{mnemonic}"),
        }
    }
    rec(expr, ir, 0)
}

pub fn diff_shaders(left: &DecompiledShader, right: &DecompiledShader) -> ShaderDiffReport {
    let raw_byte_hunks = compute_byte_diff(&left.loaded.raw_code, &right.loaded.raw_code);

    let left_insts: Vec<(usize, String)> = left
        .instructions
        .iter()
        .map(|i| (i.offset, i.text(left.loaded.wave64)))
        .collect();
    let right_insts: Vec<(usize, String)> = right
        .instructions
        .iter()
        .map(|i| (i.offset, i.text(right.loaded.wave64)))
        .collect();

    let left_norm: Vec<String> = left_insts
        .iter()
        .map(|(_, s)| normalize_sp3_instruction(s))
        .collect();
    let right_norm: Vec<String> = right_insts
        .iter()
        .map(|(_, s)| normalize_sp3_instruction(s))
        .collect();

    let (lcs_matches, inst_diff) =
        align_sequences(&left_insts, &right_insts, &left_norm, &right_norm);
    let max_inst = left_insts.len().max(right_insts.len()).max(1);
    let normalized_inst_similarity = (lcs_matches as f64) * 100.0 / (max_inst as f64);

    let cfg_diff = CfgDiffSummary {
        left_blocks: left.cfg.blocks.len(),
        right_blocks: right.cfg.blocks.len(),
        left_loops: left.cfg.loops.len(),
        right_loops: right.cfg.loops.len(),
        left_edges: left.cfg.blocks.iter().map(|b| b.succs.len()).sum(),
        right_edges: right.cfg.blocks.iter().map(|b| b.succs.len()).sum(),
        reducible_left: is_reducible_summary(&left.cfg),
        reducible_right: is_reducible_summary(&right.cfg),
    };

    let resource_diff = diff_resources(left, right);

    let left_ir_exprs = collect_normalized_ir_exprs(&left.ir_readable);
    let right_ir_exprs = collect_normalized_ir_exprs(&right.ir_readable);
    let (equivalent_ir_expr_count, normalized_ir_diff) =
        diff_ir_expr_lists(&left_ir_exprs, &right_ir_exprs);

    let ir_max = left_ir_exprs.len().max(right_ir_exprs.len()).max(1);
    let ir_sim = (equivalent_ir_expr_count as f64) * 100.0 / (ir_max as f64);
    let cfg_sim = 100.0
        / (1.0
            + (cfg_diff.left_blocks.abs_diff(cfg_diff.right_blocks)
                + cfg_diff.left_loops.abs_diff(cfg_diff.right_loops)) as f64);

    let semantic_exact_match = left.analysis.semantic_hash == right.analysis.semantic_hash
        && !left.analysis.semantic_hash.is_empty();
    let overall_similarity_pct = if semantic_exact_match && raw_byte_hunks.is_empty() {
        100.0
    } else {
        (0.55 * normalized_inst_similarity + 0.30 * ir_sim + 0.15 * cfg_sim).clamp(0.0, 100.0)
    };

    ShaderDiffReport {
        left_id: left.loaded.display_name.clone(),
        right_id: right.loaded.display_name.clone(),
        left_semantic_hash: left.analysis.semantic_hash.clone(),
        right_semantic_hash: right.analysis.semantic_hash.clone(),
        semantic_exact_match,
        raw_byte_hunks,
        inst_diff,
        normalized_inst_similarity,
        cfg_diff,
        resource_diff,
        normalized_ir_diff,
        equivalent_ir_expr_count,
        overall_similarity_pct,
    }
}

fn compute_byte_diff(a: &[u8], b: &[u8]) -> Vec<ByteDiffHunk> {
    let mut hunks = Vec::new();
    let max_len = a.len().max(b.len());
    let mut i = 0usize;
    while i < max_len && hunks.len() < 128 {
        if a.get(i) != b.get(i) {
            let start = i;
            while i < max_len && a.get(i) != b.get(i) && (i - start) < 16 {
                i += 1;
            }
            let slice_a = a.get(start..i.min(a.len())).unwrap_or(&[]);
            let slice_b = b.get(start..i.min(b.len())).unwrap_or(&[]);
            hunks.push(ByteDiffHunk {
                offset: start,
                len_a: slice_a.len(),
                len_b: slice_b.len(),
                bytes_a_hex: to_hex(slice_a),
                bytes_b_hex: to_hex(slice_b),
            });
        } else {
            i += 1;
        }
    }
    hunks
}

fn to_hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn align_sequences(
    left: &[(usize, String)],
    right: &[(usize, String)],
    left_norm: &[String],
    right_norm: &[String],
) -> (usize, Vec<InstDiffRow>) {
    // Bounded DP LCS for typical shaders; falls back to linear zipped diff for gigantic shaders (>2000 insts)
    if left.len() * right.len() > 1_200_000 {
        let n = left.len().max(right.len());
        let mut matches = 0usize;
        let mut rows = Vec::with_capacity(n.min(500));
        for idx in 0..n {
            let l = left.get(idx);
            let r = right.get(idx);
            let same = left_norm.get(idx).is_some() && left_norm.get(idx) == right_norm.get(idx);
            if same {
                matches += 1;
            }
            if rows.len() < 500 {
                rows.push(InstDiffRow {
                    tag: match (l, r, same) {
                        (Some(_), Some(_), true) => DiffTag::Same,
                        (Some(_), Some(_), false) => DiffTag::Changed,
                        (Some(_), None, _) => DiffTag::OnlyLeft,
                        (None, Some(_), _) => DiffTag::OnlyRight,
                        _ => DiffTag::Same,
                    },
                    left_offset: l.map(|x| x.0),
                    left_text: l.map(|x| x.1.clone()),
                    right_offset: r.map(|x| x.0),
                    right_text: r.map(|x| x.1.clone()),
                });
            }
        }
        return (matches, rows);
    }

    let n = left.len();
    let m = right.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if left_norm[i] == right_norm[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let matches = dp[0][0];
    let mut rows = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n || j < m {
        if i < n && j < m && left_norm[i] == right_norm[j] {
            rows.push(InstDiffRow {
                tag: DiffTag::Same,
                left_offset: Some(left[i].0),
                left_text: Some(left[i].1.clone()),
                right_offset: Some(right[j].0),
                right_text: Some(right[j].1.clone()),
            });
            i += 1;
            j += 1;
        } else if i < n && (j == m || dp[i + 1][j] >= dp[i][j + 1]) {
            rows.push(InstDiffRow {
                tag: DiffTag::OnlyLeft,
                left_offset: Some(left[i].0),
                left_text: Some(left[i].1.clone()),
                right_offset: None,
                right_text: None,
            });
            i += 1;
        } else {
            rows.push(InstDiffRow {
                tag: DiffTag::OnlyRight,
                left_offset: None,
                left_text: None,
                right_offset: Some(right[j].0),
                right_text: Some(right[j].1.clone()),
            });
            j += 1;
        }
    }
    (matches, rows)
}

fn is_reducible_summary(cfg: &ControlFlowGraph) -> bool {
    cfg.loops
        .iter()
        .all(|l| l.body.iter().all(|&b| cfg.blocks.get(b).is_some()))
}

fn describe_resources(s: &DecompiledShader) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if let Some(ref np) = s.loaded.native {
        for r in &np.used {
            out.insert(format!(
                "{:?} slot={} bound={} dwords={}",
                r.kind, r.slot, r.lower_bound, r.dwords
            ));
        }
    }
    for rp in &s.loaded.metadata.root_params {
        out.insert(format!(
            "DXBC root slot={} kind={} vis={} ({})",
            rp.slot, rp.kind, rp.visibility, rp.detail
        ));
    }
    out
}

fn diff_resources(left: &DecompiledShader, right: &DecompiledShader) -> Vec<ResourceDiffRow> {
    let lset = describe_resources(left);
    let rset = describe_resources(right);
    let mut out = Vec::new();
    for item in lset.union(&rset) {
        let tag = match (lset.contains(item), rset.contains(item)) {
            (true, true) => DiffTag::Same,
            (true, false) => DiffTag::OnlyLeft,
            (false, true) => DiffTag::OnlyRight,
            (false, false) => continue,
        };
        out.push(ResourceDiffRow {
            tag,
            descriptor: item.clone(),
        });
    }
    out
}

fn collect_normalized_ir_exprs(ir: &IrProgram) -> Vec<String> {
    let mut out = Vec::new();
    for b in &ir.blocks {
        for st in &b.stmts {
            if let IrStmt::Assign { expr, .. } = st {
                out.push(normalize_ir_expr(expr, ir));
            }
        }
    }
    out
}

fn diff_ir_expr_lists(left: &[String], right: &[String]) -> (usize, Vec<IrExprDiffRow>) {
    let mut r_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for s in right {
        *r_counts.entry(s.as_str()).or_insert(0) += 1;
    }
    let mut equiv = 0usize;
    let mut rows = Vec::new();
    for s in left {
        if let Some(c) = r_counts.get_mut(s.as_str())
            && *c > 0
        {
            *c -= 1;
            equiv += 1;
            rows.push(IrExprDiffRow {
                tag: DiffTag::Same,
                left_expr: Some(s.clone()),
                right_expr: Some(s.clone()),
            });
        } else {
            rows.push(IrExprDiffRow {
                tag: DiffTag::OnlyLeft,
                left_expr: Some(s.clone()),
                right_expr: None,
            });
        }
    }
    for (expr, count) in r_counts {
        for _ in 0..count {
            rows.push(IrExprDiffRow {
                tag: DiffTag::OnlyRight,
                left_expr: None,
                right_expr: Some(expr.to_owned()),
            });
        }
    }
    (equiv, rows)
}
