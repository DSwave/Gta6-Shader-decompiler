use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use crate::isa::{Encoding, Fields, Instruction};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    Fallthrough,
    Unconditional,
    CondTaken,
    CondNotTaken,
}

#[derive(Debug, Clone)]
pub struct CfgEdge {
    pub to: usize,
    pub kind: EdgeKind,
    pub is_backedge: bool,
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: usize,
    pub start_offset: usize,
    pub end_offset: usize,
    pub inst_indices: Vec<usize>,
    pub preds: Vec<usize>,
    pub succs: Vec<CfgEdge>,
    pub branch_cond: Option<String>,
    pub ends_with_endpgm: bool,
}

#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: usize,
    pub backedge_sources: Vec<usize>,
    pub body: BTreeSet<usize>,
}

#[derive(Debug, Clone)]
pub struct ControlFlowGraph {
    pub blocks: Vec<BasicBlock>,
    pub rpo: Vec<usize>,
    pub idom: Vec<Option<usize>>,
    pub ipdom: Vec<Option<usize>>,
    pub loops: Vec<NaturalLoop>,
}

impl ControlFlowGraph {
    pub fn build(insts: &[Instruction]) -> Self {
        if insts.is_empty() {
            return Self {
                blocks: Vec::new(),
                rpo: Vec::new(),
                idom: Vec::new(),
                ipdom: Vec::new(),
                loops: Vec::new(),
            };
        }

        let mut off_to_idx: HashMap<usize, usize> = HashMap::with_capacity(insts.len());
        for (i, inst) in insts.iter().enumerate() {
            off_to_idx.insert(inst.offset, i);
        }

        let mut leaders: BTreeSet<usize> = BTreeSet::new();
        leaders.insert(0);

        for (i, inst) in insts.iter().enumerate() {
            if let Some(target_off) = branch_target_offset(inst) {
                if let Some(&tidx) = off_to_idx.get(&target_off) {
                    leaders.insert(tidx);
                }
                if i + 1 < insts.len() {
                    leaders.insert(i + 1);
                }
            } else if is_block_ender(inst) && i + 1 < insts.len() {
                leaders.insert(i + 1);
            }
        }

        let leader_vec: Vec<usize> = leaders.into_iter().collect();
        let mut idx_to_block: HashMap<usize, usize> = HashMap::with_capacity(insts.len());
        let mut blocks = Vec::with_capacity(leader_vec.len());

        for (bid, &start_i) in leader_vec.iter().enumerate() {
            let end_i = leader_vec
                .get(bid + 1)
                .copied()
                .unwrap_or(insts.len())
                .saturating_sub(1);
            let mut indices = Vec::with_capacity(end_i - start_i + 1);
            for k in start_i..=end_i {
                indices.push(k);
                idx_to_block.insert(k, bid);
            }
            let last = &insts[end_i];
            let ends_with_endpgm = last.name().is_some_and(|n| {
                matches!(
                    n,
                    "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done"
                )
            });
            blocks.push(BasicBlock {
                id: bid,
                start_offset: insts[start_i].offset,
                end_offset: last.offset + last.words.len() * 4,
                inst_indices: indices,
                preds: Vec::new(),
                succs: Vec::new(),
                branch_cond: last
                    .name()
                    .and_then(branch_condition_name)
                    .map(str::to_owned),
                ends_with_endpgm,
            });
        }

        // Wire edges
        for bid in 0..blocks.len() {
            let last_i = *blocks[bid].inst_indices.last().unwrap();
            let last = &insts[last_i];
            if let Some(target_off) = branch_target_offset(last) {
                let target_blk = off_to_idx
                    .get(&target_off)
                    .and_then(|ti| idx_to_block.get(ti))
                    .copied();
                if is_unconditional_branch(last) {
                    if let Some(tb) = target_blk {
                        blocks[bid].succs.push(CfgEdge {
                            to: tb,
                            kind: EdgeKind::Unconditional,
                            is_backedge: false,
                        });
                    }
                } else {
                    // Conditional branch: taken + fallthrough
                    if let Some(tb) = target_blk {
                        blocks[bid].succs.push(CfgEdge {
                            to: tb,
                            kind: EdgeKind::CondTaken,
                            is_backedge: false,
                        });
                    }
                    if bid + 1 < blocks.len() && !target_blk.is_some_and(|tb| tb == bid + 1) {
                        blocks[bid].succs.push(CfgEdge {
                            to: bid + 1,
                            kind: EdgeKind::CondNotTaken,
                            is_backedge: false,
                        });
                    }
                }
            } else if !is_stop_inst(last) && bid + 1 < blocks.len() {
                blocks[bid].succs.push(CfgEdge {
                    to: bid + 1,
                    kind: EdgeKind::Fallthrough,
                    is_backedge: false,
                });
            }
        }

        for bid in 0..blocks.len() {
            let succs: Vec<usize> = blocks[bid].succs.iter().map(|e| e.to).collect();
            for s in succs {
                if !blocks[s].preds.contains(&bid) {
                    blocks[s].preds.push(bid);
                }
            }
        }

        let rpo = compute_rpo(&blocks, 0);
        let idom = compute_dominators(&blocks, &rpo, 0);
        let ipdom = compute_post_dominators(&blocks);

        // Identify backedges (edge u -> h where h dominates u)
        let mut backedges_by_header: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (u, blk) in blocks.iter_mut().enumerate() {
            for edge in &mut blk.succs {
                if dominates(&idom, edge.to, u) {
                    edge.is_backedge = true;
                    backedges_by_header.entry(edge.to).or_default().push(u);
                }
            }
        }

        let mut loops = Vec::new();
        for (header, sources) in backedges_by_header {
            let mut body = BTreeSet::new();
            body.insert(header);
            let mut work = Vec::new();
            for &src in &sources {
                if body.insert(src) {
                    work.push(src);
                }
            }
            while let Some(cur) = work.pop() {
                for &p in &blocks[cur].preds {
                    if dominates(&idom, header, p) && body.insert(p) {
                        work.push(p);
                    }
                }
            }
            loops.push(NaturalLoop {
                header,
                backedge_sources: sources,
                body,
            });
        }

        Self {
            blocks,
            rpo,
            idom,
            ipdom,
            loops,
        }
    }

    pub fn loop_for_header(&self, bid: usize) -> Option<&NaturalLoop> {
        self.loops.iter().find(|l| l.header == bid)
    }

    pub fn to_dot(&self, insts: &[Instruction], wave64: bool) -> String {
        let mut out =
            String::from("digraph ShaderCFG {\n  node [shape=box, fontname=\"Consolas\"];\n");
        for b in &self.blocks {
            let first = insts[b.inst_indices[0]].text(wave64);
            let last = insts[*b.inst_indices.last().unwrap()].text(wave64);
            let label = format!(
                "B{} ({:#x}..{:#x}, {} insts)\\l{}\\l...\\l{}",
                b.id,
                b.start_offset,
                b.end_offset,
                b.inst_indices.len(),
                dot_esc(&first),
                dot_esc(&last)
            );
            let _ = writeln!(out, "  B{} [label=\"{label}\"];", b.id);
            for e in &b.succs {
                let color = if e.is_backedge {
                    "red"
                } else {
                    match e.kind {
                        EdgeKind::CondTaken => "green4",
                        EdgeKind::CondNotTaken => "blue3",
                        _ => "gray30",
                    }
                };
                let _ = writeln!(out, "  B{} -> B{} [color={color}];", b.id, e.to);
            }
        }
        out.push_str("}\n");
        out
    }

    pub fn to_mermaid(&self) -> String {
        let mut out = String::from("flowchart TD\n");
        for b in &self.blocks {
            let cond = b
                .branch_cond
                .as_deref()
                .map(|c| format!(" [{c}]"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "  B{}[\"B{} {:#x} ({} ops){}\"]",
                b.id,
                b.id,
                b.start_offset,
                b.inst_indices.len(),
                cond
            );
            for e in &b.succs {
                let tag = if e.is_backedge {
                    "loop"
                } else {
                    match e.kind {
                        EdgeKind::CondTaken => "T",
                        EdgeKind::CondNotTaken => "F",
                        EdgeKind::Unconditional => "jmp",
                        EdgeKind::Fallthrough => "next",
                    }
                };
                let _ = writeln!(out, "  B{} -->|{tag}| B{}", b.id, e.to);
            }
        }
        out
    }
}

fn dot_esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn branch_target_offset(inst: &Instruction) -> Option<usize> {
    if inst.encoding != Encoding::Sopp {
        return None;
    }
    let name = inst.name()?;
    if !name.starts_with("s_branch") && !name.starts_with("s_cbranch") {
        return None;
    }
    let Fields::Sopp { imm } = inst.fields(false) else {
        return None;
    };
    let delta = (imm as i16 as isize) * 4;
    let next = (inst.offset + 4) as isize;
    usize::try_from(next + delta).ok()
}

fn is_unconditional_branch(inst: &Instruction) -> bool {
    inst.name() == Some("s_branch")
}

fn is_stop_inst(inst: &Instruction) -> bool {
    inst.name().is_some_and(|n| {
        matches!(
            n,
            "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_setpc_b64"
        )
    })
}

fn is_block_ender(inst: &Instruction) -> bool {
    is_stop_inst(inst) || branch_target_offset(inst).is_some()
}

fn branch_condition_name(name: &str) -> Option<&'static str> {
    Some(match name {
        "s_cbranch_scc0" => "scc == 0",
        "s_cbranch_scc1" => "scc != 0",
        "s_cbranch_vccz" => "vcc == 0",
        "s_cbranch_vccnz" => "vcc != 0",
        "s_cbranch_execz" => "exec == 0",
        "s_cbranch_execnz" => "exec != 0",
        "s_cbranch_cdbgsys" => "cdbgsys",
        "s_cbranch_cdbguser" => "cdbguser",
        "s_cbranch_cdbgsys_or_user" => "cdbg_any",
        "s_cbranch_cdbgsys_and_user" => "cdbg_all",
        _ => return None,
    })
}

fn compute_rpo(blocks: &[BasicBlock], entry: usize) -> Vec<usize> {
    let mut visited = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    fn dfs(bid: usize, blocks: &[BasicBlock], visited: &mut [bool], post: &mut Vec<usize>) {
        if visited[bid] {
            return;
        }
        visited[bid] = true;
        for e in &blocks[bid].succs {
            dfs(e.to, blocks, visited, post);
        }
        post.push(bid);
    }
    if entry < blocks.len() {
        dfs(entry, blocks, &mut visited, &mut post);
    }
    post.reverse();
    post
}

fn compute_dominators(blocks: &[BasicBlock], rpo: &[usize], entry: usize) -> Vec<Option<usize>> {
    let n = blocks.len();
    let mut rpo_num = vec![usize::MAX; n];
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_num[b] = idx;
    }
    let mut idom = vec![None; n];
    if entry < n {
        idom[entry] = Some(entry);
    }

    let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>], rpo_num: &[usize]| {
        while b1 != b2 {
            while rpo_num[b1] > rpo_num[b2] {
                b1 = idom[b1].unwrap_or(b1);
                if idom[b1] == Some(b1) && rpo_num[b1] > rpo_num[b2] {
                    break;
                }
            }
            while rpo_num[b2] > rpo_num[b1] {
                b2 = idom[b2].unwrap_or(b2);
                if idom[b2] == Some(b2) && rpo_num[b2] > rpo_num[b1] {
                    break;
                }
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo {
            if b == entry {
                continue;
            }
            let mut new_idom = None;
            for &p in &blocks[b].preds {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom, &rpo_num),
                    });
                }
            }
            if new_idom.is_some() && new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

fn compute_post_dominators(blocks: &[BasicBlock]) -> Vec<Option<usize>> {
    let n = blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let exits: Vec<usize> = blocks
        .iter()
        .filter(|b| b.succs.is_empty())
        .map(|b| b.id)
        .collect();
    // Build reversed graph with synthetic exit node `n`
    let mut rev_succs = vec![Vec::new(); n + 1];
    for b in blocks {
        for e in &b.succs {
            rev_succs[e.to].push(b.id);
        }
        if b.succs.is_empty() {
            rev_succs[n].push(b.id);
        }
    }

    let mut visited = vec![false; n + 1];
    let mut post = Vec::new();
    fn dfs(u: usize, rev_succs: &[Vec<usize>], visited: &mut [bool], post: &mut Vec<usize>) {
        if visited[u] {
            return;
        }
        visited[u] = true;
        for &v in &rev_succs[u] {
            dfs(v, rev_succs, visited, post);
        }
        post.push(u);
    }
    dfs(n, &rev_succs, &mut visited, &mut post);
    post.reverse();

    let mut rpo_num = vec![usize::MAX; n + 1];
    for (i, &u) in post.iter().enumerate() {
        rpo_num[u] = i;
    }

    let mut rev_preds = vec![Vec::new(); n + 1];
    for b in blocks {
        for e in &b.succs {
            rev_preds[b.id].push(e.to);
        }
        if b.succs.is_empty() {
            rev_preds[b.id].push(n);
        }
    }
    let _ = exits;

    let mut ipdom = vec![None; n + 1];
    ipdom[n] = Some(n);

    let intersect = |mut b1: usize, mut b2: usize, ipdom: &[Option<usize>], rpo_num: &[usize]| {
        while b1 != b2 {
            while rpo_num[b1] > rpo_num[b2] {
                let next = ipdom[b1].unwrap_or(n);
                if next == b1 {
                    break;
                }
                b1 = next;
            }
            while rpo_num[b2] > rpo_num[b1] {
                let next = ipdom[b2].unwrap_or(n);
                if next == b2 {
                    break;
                }
                b2 = next;
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &u in &post {
            if u == n {
                continue;
            }
            let mut new_ip = None;
            for &p in &rev_preds[u] {
                if ipdom[p].is_some() {
                    new_ip = Some(match new_ip {
                        None => p,
                        Some(cur) => intersect(p, cur, &ipdom, &rpo_num),
                    });
                }
            }
            if new_ip.is_some() && new_ip != ipdom[u] {
                ipdom[u] = new_ip;
                changed = true;
            }
        }
    }

    ipdom
        .into_iter()
        .take(n)
        .map(|o| o.filter(|&v| v < n))
        .collect()
}

pub fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    if a == b {
        return true;
    }
    let mut visited = HashSet::new();
    while let Some(parent) = idom.get(b).copied().flatten() {
        if parent == a {
            return true;
        }
        if parent == b || !visited.insert(b) {
            break;
        }
        b = parent;
    }
    false
}
