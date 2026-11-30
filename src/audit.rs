use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::analysis::cfg::ControlFlowGraph;
use crate::analysis::{analyze, is_console_or_special_opcode};
use crate::container::{LoadedShader, ShaderBackend, collect_files, load_file, stage_short};
use crate::export::SCHEMA_VERSION;
use crate::isa::decode;
use crate::pipeline::AuditSummaryRow;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticCluster {
    pub semantic_hash: String,
    pub count: usize,
    pub sample_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub schema_version: String,
    pub scanned_path: String,
    pub total_files: usize,
    pub total_programs: usize,
    pub rdna2_programs: usize,
    pub dxil_programs: usize,
    pub decode_failures: usize,
    pub cache_hits: usize,
    pub elapsed_ms: f64,
    pub total_instructions_decoded: usize,
    pub total_unknown_opcodes: usize,
    pub instruction_coverage_pct: f64,
    pub avg_vgprs: f64,
    pub avg_divergence_pct: f64,
    pub by_stage: BTreeMap<String, usize>,
    pub raytracing_shaders: usize,
    pub spilled_shaders: usize,
    pub wave64_hazard_shaders: usize,
    pub barrier_shaders: usize,
    pub duplicate_semantic_clusters: usize,
    pub top_similarity_groups: Vec<SemanticCluster>,
    pub top_console_opcodes: Vec<(String, usize)>,
    pub rows: Vec<AuditSummaryRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditDiffReport {
    pub baseline_path: String,
    pub target_path: String,
    pub added_programs: Vec<String>,
    pub removed_programs: Vec<String>,
    pub changed_semantic_hashes: Vec<(String, String, String)>,
    pub delta_raytracing: isize,
    pub delta_wave64_hazards: isize,
    pub delta_unknown_opcodes: isize,
}

#[derive(Default)]
pub struct AuditControl {
    pub processed_files: AtomicUsize,
    pub total_files: AtomicUsize,
    pub cancel: AtomicBool,
}

pub fn run_audit(
    target: &Path,
    limit: Option<usize>,
    only_raytracing: bool,
) -> Result<AuditReport, String> {
    run_audit_with_options(target, limit, only_raytracing, true, None)
}

pub fn run_audit_with_options(
    target: &Path,
    limit: Option<usize>,
    only_raytracing: bool,
    use_cache: bool,
    ctrl: Option<&AuditControl>,
) -> Result<AuditReport, String> {
    let started = Instant::now();
    let files = if target.is_file() {
        vec![target.to_path_buf()]
    } else if target.is_dir() {
        collect_files(target, limit)
    } else {
        return Err(format!("path does not exist: {}", target.display()));
    };

    if let Some(c) = ctrl {
        c.total_files.store(files.len(), Ordering::Relaxed);
        c.processed_files.store(0, Ordering::Relaxed);
    }

    let cache_dir = cache_root_dir();
    if use_cache && let Some(ref d) = cache_dir {
        let _ = fs::create_dir_all(d);
    }

    let threads = thread::available_parallelism()
        .map_or(8, |n| n.get())
        .max(1);
    let chunk_size = (files.len() / threads).max(1);
    let failures = AtomicUsize::new(0);
    let failures_ref = &failures;
    let cache_hits = AtomicUsize::new(0);
    let cache_hits_ref = &cache_hits;
    let cache_dir_ref = cache_dir.as_deref();

    let per_thread: Vec<(Vec<AuditSummaryRow>, BTreeMap<String, usize>)> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in files.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut rows = Vec::new();
                let mut console_ops: BTreeMap<String, usize> = BTreeMap::new();
                for path in chunk {
                    if ctrl.is_some_and(|c| c.cancel.load(Ordering::Relaxed)) {
                        break;
                    }
                    if use_cache
                        && let Some((cached_rows, cached_cops)) =
                            try_read_cache(cache_dir_ref, path)
                    {
                        cache_hits_ref.fetch_add(1, Ordering::Relaxed);
                        for row in cached_rows {
                            if !only_raytracing || row.ray_tracing_ops > 0 {
                                rows.push(row);
                            }
                        }
                        for (k, v) in cached_cops {
                            *console_ops.entry(k).or_default() += v;
                        }
                        if let Some(c) = ctrl {
                            c.processed_files.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    }

                    let Ok(progs) = load_file(path) else {
                        failures_ref.fetch_add(1, Ordering::Relaxed);
                        if let Some(c) = ctrl {
                            c.processed_files.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    };

                    let mut file_rows = Vec::new();
                    let mut file_cops: BTreeMap<String, usize> = BTreeMap::new();
                    for loaded in progs {
                        if let Some((row, cops)) = analyze_lightweight(&loaded) {
                            for (k, v) in cops {
                                *file_cops.entry(k.clone()).or_default() += v;
                                *console_ops.entry(k).or_default() += v;
                            }
                            file_rows.push(row);
                        } else {
                            failures_ref.fetch_add(1, Ordering::Relaxed);
                        }
                    }

                    if use_cache && !file_rows.is_empty() {
                        let cops_vec: Vec<(String, usize)> = file_cops.into_iter().collect();
                        let _ = write_cache(cache_dir_ref, path, &file_rows, &cops_vec);
                    }

                    for row in file_rows {
                        if !only_raytracing || row.ray_tracing_ops > 0 {
                            rows.push(row);
                        }
                    }
                    if let Some(c) = ctrl {
                        c.processed_files.fetch_add(1, Ordering::Relaxed);
                    }
                }
                (rows, console_ops)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut rows = Vec::new();
    let mut console_tot: BTreeMap<String, usize> = BTreeMap::new();
    for (mut r, c) in per_thread {
        rows.append(&mut r);
        for (k, v) in c {
            *console_tot.entry(k).or_default() += v;
        }
    }

    rows.sort_by(|a, b| {
        b.ray_tracing_ops
            .cmp(&a.ray_tracing_ops)
            .then(b.wave64_hazards.cmp(&a.wave64_hazards))
            .then(b.complexity_score.cmp(&a.complexity_score))
            .then(b.vgprs.cmp(&a.vgprs))
    });

    let mut by_stage: BTreeMap<String, usize> = BTreeMap::new();
    let mut sim_map: HashMap<String, Vec<String>> = HashMap::new();
    let mut rdna2_programs = 0usize;
    let mut dxil_programs = 0usize;
    let mut raytracing_shaders = 0usize;
    let mut spilled_shaders = 0usize;
    let mut wave64_hazard_shaders = 0usize;
    let mut barrier_shaders = 0usize;
    let mut total_instructions_decoded = 0usize;
    let mut total_unknown_opcodes = 0usize;
    let mut sum_vgprs = 0u64;
    let mut sum_div = 0usize;
    let mut sum_br = 0usize;

    for r in &rows {
        *by_stage.entry(r.stage.clone()).or_default() += 1;
        if r.backend_kind == "RDNA2" {
            rdna2_programs += 1;
        } else {
            dxil_programs += 1;
        }
        if r.ray_tracing_ops > 0 {
            raytracing_shaders += 1;
        }
        if r.is_spilled_user_data {
            spilled_shaders += 1;
        }
        if r.wave64_hazards > 0 {
            wave64_hazard_shaders += 1;
        }
        if r.barrier_ops > 0 {
            barrier_shaders += 1;
        }
        total_instructions_decoded += r.instructions;
        total_unknown_opcodes += r.unknown_opcodes;
        sum_vgprs += u64::from(r.vgprs);
        sum_div += r.divergent_branches;
        sum_br += r.divergent_branches + r.uniform_branches;
        if r.instructions > 0 {
            sim_map
                .entry(r.semantic_hash.clone())
                .or_default()
                .push(r.name.clone());
        }
    }

    let mut top_similarity_groups: Vec<SemanticCluster> = sim_map
        .into_iter()
        .filter(|(_, names)| names.len() > 1)
        .map(|(h, mut names)| {
            let count = names.len();
            names.truncate(6);
            SemanticCluster {
                semantic_hash: h,
                count,
                sample_names: names,
            }
        })
        .collect();
    top_similarity_groups.sort_by_key(|a| std::cmp::Reverse(a.count));
    let duplicate_semantic_clusters = top_similarity_groups.len();
    top_similarity_groups.truncate(15);

    let mut top_console_opcodes: Vec<(String, usize)> = console_tot.into_iter().collect();
    top_console_opcodes.sort_by_key(|a| std::cmp::Reverse(a.1));

    let instruction_coverage_pct = if total_instructions_decoded == 0 {
        100.0
    } else {
        let recognized = total_instructions_decoded.saturating_sub(total_unknown_opcodes);
        (recognized as f64) * 100.0 / (total_instructions_decoded as f64)
    };
    let avg_vgprs = if rows.is_empty() {
        0.0
    } else {
        (sum_vgprs as f64) / (rows.len() as f64)
    };
    let avg_divergence_pct = if sum_br == 0 {
        0.0
    } else {
        (sum_div as f64) * 100.0 / (sum_br as f64)
    };

    Ok(AuditReport {
        schema_version: SCHEMA_VERSION.to_owned(),
        scanned_path: target.display().to_string(),
        total_files: files.len(),
        total_programs: rows.len(),
        rdna2_programs,
        dxil_programs,
        decode_failures: failures.load(Ordering::Relaxed),
        cache_hits: cache_hits.load(Ordering::Relaxed),
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        total_instructions_decoded,
        total_unknown_opcodes,
        instruction_coverage_pct,
        avg_vgprs,
        avg_divergence_pct,
        by_stage,
        raytracing_shaders,
        spilled_shaders,
        wave64_hazard_shaders,
        barrier_shaders,
        duplicate_semantic_clusters,
        top_similarity_groups,
        top_console_opcodes,
        rows,
    })
}

pub fn compare_audits(a: &AuditReport, b: &AuditReport) -> AuditDiffReport {
    let map_a: HashMap<&str, &AuditSummaryRow> =
        a.rows.iter().map(|r| (r.name.as_str(), r)).collect();
    let map_b: HashMap<&str, &AuditSummaryRow> =
        b.rows.iter().map(|r| (r.name.as_str(), r)).collect();

    let mut added_programs = Vec::new();
    let mut removed_programs = Vec::new();
    let mut changed_semantic_hashes = Vec::new();

    for (&name, row_b) in &map_b {
        if let Some(row_a) = map_a.get(name) {
            if row_a.semantic_hash != row_b.semantic_hash {
                changed_semantic_hashes.push((
                    name.to_owned(),
                    row_a.semantic_hash.clone(),
                    row_b.semantic_hash.clone(),
                ));
            }
        } else {
            added_programs.push(name.to_owned());
        }
    }
    for &name in map_a.keys() {
        if !map_b.contains_key(name) {
            removed_programs.push(name.to_owned());
        }
    }
    added_programs.sort();
    removed_programs.sort();
    changed_semantic_hashes.sort();

    AuditDiffReport {
        baseline_path: a.scanned_path.clone(),
        target_path: b.scanned_path.clone(),
        added_programs,
        removed_programs,
        changed_semantic_hashes,
        delta_raytracing: b.raytracing_shaders as isize - a.raytracing_shaders as isize,
        delta_wave64_hazards: b.wave64_hazard_shaders as isize - a.wave64_hazard_shaders as isize,
        delta_unknown_opcodes: b.total_unknown_opcodes as isize - a.total_unknown_opcodes as isize,
    }
}

fn cache_root_dir() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::temp_dir().into())
        .map(|d| d.join("gtavi-shaderlab").join("audit-cache-v1"))
}

#[derive(Serialize, Deserialize)]
struct CachedFileEntry {
    file_len: u64,
    mtime_secs: u64,
    rows: Vec<AuditSummaryRow>,
    console_ops: Vec<(String, usize)>,
}

fn cache_key_path(cache_dir: &Path, file: &Path) -> Option<(PathBuf, u64, u64)> {
    let meta = fs::metadata(file).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in file.to_string_lossy().as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    Some((cache_dir.join(format!("{h:016x}.json")), meta.len(), mtime))
}

type CachedAuditPair = (Vec<AuditSummaryRow>, Vec<(String, usize)>);

fn try_read_cache(cache_dir: Option<&Path>, file: &Path) -> Option<CachedAuditPair> {
    let dir = cache_dir?;
    let (cp, len, mtime) = cache_key_path(dir, file)?;
    let raw = fs::read_to_string(cp).ok()?;
    let entry: CachedFileEntry = serde_json::from_str(&raw).ok()?;
    (entry.file_len == len && entry.mtime_secs == mtime).then_some((entry.rows, entry.console_ops))
}

fn write_cache(
    cache_dir: Option<&Path>,
    file: &Path,
    rows: &[AuditSummaryRow],
    console_ops: &[(String, usize)],
) -> Option<()> {
    let dir = cache_dir?;
    let (cp, len, mtime) = cache_key_path(dir, file)?;
    let entry = CachedFileEntry {
        file_len: len,
        mtime_secs: mtime,
        rows: rows.to_vec(),
        console_ops: console_ops.to_vec(),
    };
    let s = serde_json::to_string(&entry).ok()?;
    fs::write(cp, s).ok()
}

fn analyze_lightweight(loaded: &LoadedShader) -> Option<(AuditSummaryRow, Vec<(String, usize)>)> {
    let insts = match loaded.backend {
        ShaderBackend::NativeRdna2 => decode(&loaded.raw_code).ok()?,
        ShaderBackend::DxilBitcode { .. } => Vec::new(),
    };
    let cfg = ControlFlowGraph::build(&insts);
    let analysis = analyze(loaded, &insts, &cfg);
    let row = AuditSummaryRow {
        id: loaded.id.clone(),
        name: loaded.display_name.clone(),
        source_file: loaded.source_path.display().to_string(),
        container_offset: loaded.container_offset,
        stage: stage_short(loaded.stage).to_owned(),
        backend_kind: match loaded.backend {
            ShaderBackend::NativeRdna2 => "RDNA2".into(),
            ShaderBackend::DxilBitcode { .. } => "DXIL".into(),
        },
        wave64: loaded.wave64,
        vgprs: loaded.vgprs,
        sgprs: loaded.sgprs,
        lds_bytes: loaded.lds_bytes,
        is_spilled_user_data: loaded.is_spilled_user_data,
        instructions: analysis.total_instructions,
        blocks: analysis.basic_block_count,
        loops: analysis.loop_count,
        ray_tracing_ops: analysis.ray_tracing_count,
        atomic_ops: analysis.atomic_count,
        barrier_ops: analysis.barrier_count,
        console_only_ops: analysis.console_only_count,
        wave64_hazards: analysis.wave64_hazard_count,
        unknown_opcodes: analysis.unknown_opcodes.len(),
        divergent_branches: analysis.divergent_branches,
        uniform_branches: analysis.uniform_branches,
        complexity_score: analysis.complexity_score,
        semantic_hash: analysis.semantic_hash.clone(),
        diagnostic_codes: analysis
            .diagnostics
            .iter()
            .map(|d| d.code.clone())
            .collect(),
    };
    let mut cops = BTreeMap::new();
    for inst in &insts {
        if is_console_or_special_opcode(inst).is_some() {
            let n = inst.name().unwrap_or("unk").to_owned();
            *cops.entry(n).or_default() += 1;
        }
    }
    Some((row, cops.into_iter().collect()))
}

pub fn format_markdown(report: &AuditReport, top: usize) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# GTA VI Shader Audit Report (Schema {})\n",
        report.schema_version
    );
    let _ = writeln!(s, "- **Source:** `{}`", report.scanned_path);
    let _ = writeln!(
        s,
        "- **Scanned:** `{}` files -> `{}` GPU programs (`{}` RDNA2, `{}` DXIL) in **{:.1} ms** (`{}` cache hits, `{}` decode failures)",
        report.total_files,
        report.total_programs,
        report.rdna2_programs,
        report.dxil_programs,
        report.elapsed_ms,
        report.cache_hits,
        report.decode_failures
    );
    let _ = writeln!(
        s,
        "- **Instruction Coverage:** `{:.2}%` ({} decoded, {} unknown opcodes)",
        report.instruction_coverage_pct,
        report.total_instructions_decoded,
        report.total_unknown_opcodes
    );
    let _ = writeln!(
        s,
        "- **By Stage:** `{:?}` | **Avg VGPRs:** `{:.1}` | **Avg Divergent Branches:** `{:.1}%`",
        report.by_stage, report.avg_vgprs, report.avg_divergence_pct
    );
    let _ = writeln!(
        s,
        "- **Ray-Tracing:** `{}` | **Spilled:** `{}` | **Wave64 Hazards:** `{}` | **Barriers:** `{}` | **Duplicate Semantic Clusters:** `{}`\n",
        report.raytracing_shaders,
        report.spilled_shaders,
        report.wave64_hazard_shaders,
        report.barrier_shaders,
        report.duplicate_semantic_clusters
    );

    if !report.top_console_opcodes.is_empty() {
        let _ = writeln!(s, "## Top Console / Special Instructions\n");
        let _ = writeln!(s, "| Opcode | Occurrences |\n|---|---|");
        for (op, cnt) in report.top_console_opcodes.iter().take(20) {
            let _ = writeln!(s, "| `{op}` | {cnt} |");
        }
        s.push('\n');
    }

    let _ = writeln!(s, "## Top Programs (by RT / Hazards / Complexity)\n");
    let _ = writeln!(
        s,
        "| Shader | Stage | Wave | VGPR | Insts | ComplexScore | BVH | Atomics | Barriers | Spilled | SemanticHash | Diagnostics |\n|---|---|---|---|---|---|---|---|---|---|---|---|"
    );
    for r in report.rows.iter().take(top) {
        let _ = writeln!(
            s,
            "| `{}` | {} | Wave{} | {} | {} | {} | {} | {} | {} | {} | `{}` | {} |",
            r.name,
            r.stage,
            if r.wave64 { 64 } else { 32 },
            r.vgprs,
            r.instructions,
            r.complexity_score,
            r.ray_tracing_ops,
            r.atomic_ops,
            r.barrier_ops,
            if r.is_spilled_user_data { "Yes" } else { "No" },
            &r.semantic_hash[..8.min(r.semantic_hash.len())],
            r.diagnostic_codes.join(", ")
        );
    }
    s
}
