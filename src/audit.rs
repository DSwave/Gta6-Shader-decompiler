use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::analysis::{analyze, is_console_or_special_opcode};
use crate::analysis::cfg::ControlFlowGraph;
use crate::container::{LoadedShader, ShaderBackend, collect_files, load_file, stage_short};
use crate::isa::decode;
use crate::pipeline::AuditSummaryRow;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub scanned_path: String,
    pub total_files: usize,
    pub total_programs: usize,
    pub decode_failures: usize,
    pub elapsed_ms: f64,
    pub by_stage: BTreeMap<String, usize>,
    pub raytracing_shaders: usize,
    pub spilled_shaders: usize,
    pub wave64_hazard_shaders: usize,
    pub barrier_shaders: usize,
    pub top_console_opcodes: Vec<(String, usize)>,
    pub rows: Vec<AuditSummaryRow>,
}

pub fn run_audit(
    target: &Path,
    limit: Option<usize>,
    only_raytracing: bool,
) -> Result<AuditReport, String> {
    let started = Instant::now();
    let files = if target.is_file() {
        vec![target.to_path_buf()]
    } else if target.is_dir() {
        collect_files(target, limit)
    } else {
        return Err(format!("path does not exist: {}", target.display()));
    };

    let threads = thread::available_parallelism().map_or(8, |n| n.get()).max(1);
    let chunk_size = (files.len() / threads).max(1);
    let failures = AtomicUsize::new(0);
    let failures_ref = &failures;

    let per_thread: Vec<(Vec<AuditSummaryRow>, BTreeMap<String, usize>)> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in files.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut rows = Vec::new();
                let mut console_ops: BTreeMap<String, usize> = BTreeMap::new();
                for path in chunk {
                    let Ok(progs) = load_file(path) else {
                        failures_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    for loaded in progs {
                        if let Some((row, cops)) = analyze_lightweight(&loaded) {
                            if !only_raytracing || row.ray_tracing_ops > 0 {
                                for (k, v) in cops {
                                    *console_ops.entry(k).or_default() += v;
                                }
                                rows.push(row);
                            }
                        } else {
                            failures_ref.fetch_add(1, Ordering::Relaxed);
                        }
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
            .then(b.vgprs.cmp(&a.vgprs))
            .then(b.instructions.cmp(&a.instructions))
    });

    let mut by_stage: BTreeMap<String, usize> = BTreeMap::new();
    let mut raytracing_shaders = 0usize;
    let mut spilled_shaders = 0usize;
    let mut wave64_hazard_shaders = 0usize;
    let mut barrier_shaders = 0usize;

    for r in &rows {
        *by_stage.entry(r.stage.clone()).or_default() += 1;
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
    }

    let mut top_console_opcodes: Vec<(String, usize)> = console_tot.into_iter().collect();
    top_console_opcodes.sort_by(|a, b| b.1.cmp(&a.1));

    Ok(AuditReport {
        scanned_path: target.display().to_string(),
        total_files: files.len(),
        total_programs: rows.len(),
        decode_failures: failures.load(Ordering::Relaxed),
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        by_stage,
        raytracing_shaders,
        spilled_shaders,
        wave64_hazard_shaders,
        barrier_shaders,
        top_console_opcodes,
        rows,
    })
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
    let _ = writeln!(s, "# GTA VI Shader Audit Report\n");
    let _ = writeln!(s, "- **Source:** `{}`", report.scanned_path);
    let _ = writeln!(
        s,
        "- **Scanned:** `{}` files -> `{}` GPU programs decoded in **{:.1} ms** (`{}` unreadable/non-shader)",
        report.total_files, report.total_programs, report.elapsed_ms, report.decode_failures
    );
    let _ = writeln!(s, "- **By Stage:** `{:?}`", report.by_stage);
    let _ = writeln!(s, "- **Ray-Tracing / BVH Shaders:** `{}`", report.raytracing_shaders);
    let _ = writeln!(s, "- **Spilled User-Data Compute:** `{}`", report.spilled_shaders);
    let _ = writeln!(s, "- **Wave64 Hazard Shaders:** `{}`", report.wave64_hazard_shaders);
    let _ = writeln!(s, "- **Barrier / Sync Shaders:** `{}`\n", report.barrier_shaders);

    if !report.top_console_opcodes.is_empty() {
        let _ = writeln!(s, "## Top Console / Special Instructions\n");
        let _ = writeln!(s, "| Opcode | Occurrences |\n|---|---|");
        for (op, cnt) in report.top_console_opcodes.iter().take(20) {
            let _ = writeln!(s, "| `{op}` | {cnt} |");
        }
        s.push('\n');
    }

    let _ = writeln!(s, "## Top Programs (by RT / Hazards / Pressure)\n");
    let _ = writeln!(
        s,
        "| Shader | Stage | Wave | VGPR | Insts | BVH | Atomics | Barriers | Spilled | Diagnostics |\n|---|---|---|---|---|---|---|---|---|---|"
    );
    for r in report.rows.iter().take(top) {
        let _ = writeln!(
            s,
            "| `{}` | {} | Wave{} | {} | {} | {} | {} | {} | {} | {} |",
            r.name,
            r.stage,
            if r.wave64 { 64 } else { 32 },
            r.vgprs,
            r.instructions,
            r.ray_tracing_ops,
            r.atomic_ops,
            r.barrier_ops,
            if r.is_spilled_user_data { "Yes" } else { "No" },
            r.diagnostic_codes.join(", ")
        );
    }
    s
}
