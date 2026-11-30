mod gui;

use std::fs;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};

use gtavi_shader_decompiler::audit::{compare_audits, format_markdown, run_audit_with_options};
use gtavi_shader_decompiler::container::{load_file, stage_short};
use gtavi_shader_decompiler::decompiler::DecompileMode;
use gtavi_shader_decompiler::export::build_export_package;
use gtavi_shader_decompiler::pipeline::DecompiledShader;

#[derive(Clone, Copy, ValueEnum)]
enum CliMode {
    Exact,
    Readable,
    Recompilable,
}

impl From<CliMode> for DecompileMode {
    fn from(m: CliMode) -> Self {
        match m {
            CliMode::Exact => DecompileMode::Exact,
            CliMode::Readable => DecompileMode::Readable,
            CliMode::Recompilable => DecompileMode::Recompilable,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "gtavi-shader-decompiler",
    version,
    about = "GTA VI / Xbox Series (RDNA2 / GFX10) Shader Decompiler, SSA IR Lifter, Validator & ShaderLab GUI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Launch the native ShaderLab desktop GUI workbench
    Gui { path: Option<PathBuf> },
    /// Inspect shader containers, metadata, signatures, RT eligibility & Xbox ABI
    Inspect {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long)]
        list: bool,
        #[arg(long)]
        verify_dxc: bool,
    },
    /// Disassemble guest RDNA2 (GFX10) instructions in annotated SP3 syntax
    Disasm {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Lift RDNA2 instructions into ShaderLab typed SSA IR
    Ir {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long)]
        exact: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Decompile guest shader to HLSL (exact, readable, or recompilable mode)
    Decompile {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long, value_enum, default_value_t = CliMode::Readable)]
        mode: CliMode,
        #[arg(long)]
        verify_dxc: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Export structured versioned JSON package (schema v1.0.0) for external tooling
    ExportJson {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long)]
        verify_dxc: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Export Control Flow Graph (.dot or Mermaid)
    Cfg {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long)]
        mermaid: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Parallel batch reverse-engineering scan across a PE/DLL or shader cache directory
    Audit {
        path: PathBuf,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        raytracing: bool,
        #[arg(long)]
        no_cache: bool,
        #[arg(long, default_value_t = 40)]
        top: usize,
        #[arg(long)]
        json: Option<PathBuf>,
        #[arg(long)]
        md: Option<PathBuf>,
    },
    /// Compare two audit JSON reports across builds
    AuditDiff {
        baseline_json: PathBuf,
        target_json: PathBuf,
    },
}

fn load_decompiled(
    path: &Path,
    index: usize,
    verify_dxc: bool,
) -> Result<(usize, DecompiledShader), String> {
    let progs = load_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let total = progs.len();
    let target = progs
        .into_iter()
        .nth(index)
        .ok_or_else(|| format!("program index {index} out of range (found {total})"))?;
    let dec = DecompiledShader::from_loaded_with_options(target, verify_dxc)
        .map_err(|e| format!("decode failed: {e}"))?;
    Ok((total, dec))
}

fn write_or_print(out: Option<PathBuf>, text: &str) -> Result<(), String> {
    if let Some(p) = out {
        fs::write(&p, text).map_err(|e| format!("write {}: {e}", p.display()))?;
        println!("Wrote {} bytes -> {}", text.len(), p.display());
    } else {
        print!("{text}");
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let res: Result<(), String> = match cli.cmd {
        None => gui::launch_gui(None),
        Some(Cmd::Gui { path }) => gui::launch_gui(path.as_deref()),
        Some(Cmd::Inspect {
            path,
            index,
            list,
            verify_dxc,
        }) => (|| {
            let progs = load_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if list || (progs.len() > 1 && index == 0) {
                println!(
                    "Found {} shader program(s) in {}:",
                    progs.len(),
                    path.display()
                );
                for (i, p) in progs.iter().enumerate() {
                    println!(
                        "  [{i:<2}] {:<42} stage={} Wave{} VGPR={:<3} SGPR={:<3} spilled={}",
                        p.display_name,
                        stage_short(p.stage),
                        if p.wave64 { 64 } else { 32 },
                        p.vgprs,
                        p.sgprs,
                        p.is_spilled_user_data
                    );
                }
                if list {
                    return Ok(());
                }
                println!();
            }
            let target = progs
                .into_iter()
                .nth(index)
                .ok_or_else(|| format!("index {index} out of range"))?;
            let dec = DecompiledShader::from_loaded_with_options(target, verify_dxc)
                .map_err(|e| e.to_string())?;
            let a = &dec.analysis;
            println!("=== {} ===", dec.loaded.display_name);
            if let Some(ref pdb) = dec.loaded.metadata.pdb_path {
                println!("PDB:          {pdb}");
            }
            println!("SemanticHash: {}", a.semantic_hash);
            println!("Digest:       {}", dec.loaded.metadata.hash_hex);
            println!("DXBC Parts:   {:?}", dec.loaded.metadata.parts);
            println!(
                "Stage / Wave: {} | Wave{} | VGPR={} | SGPR={} | LDS={} B | Spilled={}",
                stage_short(dec.loaded.stage),
                if dec.loaded.wave64 { 64 } else { 32 },
                dec.loaded.vgprs,
                dec.loaded.sgprs,
                dec.loaded.lds_bytes,
                dec.loaded.is_spilled_user_data
            );
            println!(
                "Distribution: {} insts ({} blocks, {} loops) -> ALU {:.1}%, Mem {:.1}%, CF {:.1}%, RT/BVH {:.1}%, Sync/Spec {:.1}%",
                a.total_instructions,
                a.basic_block_count,
                a.loop_count,
                a.pct(a.arithmetic_count),
                a.pct(a.memory_count),
                a.pct(a.control_flow_count),
                a.pct(a.ray_tracing_count),
                a.pct(a.special_sync_count),
            );
            println!(
                "Verification: decoded={} lifted={} decompiled={} compiled_dxil={:?} ({})",
                dec.verification.decoded,
                dec.verification.lifted,
                dec.verification.decompiled,
                dec.verification.compiled_dxil,
                dec.verification.compiled_note
            );
            if !dec.ray_tracing.call_sites.is_empty() {
                println!(
                    "RayTracing:   status={:?} calls={} loops={}",
                    dec.ray_tracing.candidate_status,
                    dec.ray_tracing.bvh_call_count,
                    dec.ray_tracing.traversal_loop_count
                );
            }
            if !a.diagnostics.is_empty() {
                println!("Diagnostics:");
                for d in &a.diagnostics {
                    println!("  [{}] {}: {}", d.severity, d.code, d.message);
                }
            }
            Ok(())
        })(),
        Some(Cmd::Disasm { path, index, out }) => load_decompiled(&path, index, false)
            .and_then(|(_, dec)| write_or_print(out, &dec.disasm)),
        Some(Cmd::Ir {
            path,
            index,
            exact,
            out,
        }) => load_decompiled(&path, index, false).and_then(|(_, dec)| {
            let txt = if exact {
                dec.ir_exact.dump_text()
            } else {
                dec.ir_text.clone()
            };
            write_or_print(out, &txt)
        }),
        Some(Cmd::Decompile {
            path,
            index,
            mode,
            verify_dxc,
            out,
        }) => load_decompiled(&path, index, verify_dxc).and_then(|(_, dec)| {
            let h = dec.hlsl_for(mode.into());
            if verify_dxc {
                eprintln!(
                    "Verification [compiled_dxil={:?}]: {}",
                    dec.verification.compiled_dxil, dec.verification.compiled_note
                );
            }
            write_or_print(out, &h.code)
        }),
        Some(Cmd::ExportJson {
            path,
            index,
            verify_dxc,
            out,
        }) => load_decompiled(&path, index, verify_dxc).and_then(|(_, dec)| {
            let pkg = build_export_package(&dec);
            let txt = serde_json::to_string_pretty(&pkg).map_err(|e| e.to_string())?;
            write_or_print(out, &txt)
        }),
        Some(Cmd::Cfg {
            path,
            index,
            mermaid,
            out,
        }) => load_decompiled(&path, index, false).and_then(|(_, dec)| {
            let txt = if mermaid {
                &dec.mermaid_cfg
            } else {
                &dec.dot_cfg
            };
            write_or_print(out, txt)
        }),
        Some(Cmd::Audit {
            path,
            limit,
            raytracing,
            no_cache,
            top,
            json,
            md,
        }) => (|| {
            let report = run_audit_with_options(&path, limit, raytracing, !no_cache, None)?;
            let md_text = format_markdown(&report, top);
            println!("{md_text}");
            if let Some(jp) = json {
                let s = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                fs::write(&jp, s).map_err(|e| format!("write {}: {e}", jp.display()))?;
                println!("Wrote JSON audit -> {}", jp.display());
            }
            if let Some(mp) = md {
                fs::write(&mp, &md_text).map_err(|e| format!("write {}: {e}", mp.display()))?;
                println!("Wrote Markdown audit -> {}", mp.display());
            }
            Ok(())
        })(),
        Some(Cmd::AuditDiff {
            baseline_json,
            target_json,
        }) => (|| {
            let a_raw = fs::read_to_string(&baseline_json).map_err(|e| e.to_string())?;
            let b_raw = fs::read_to_string(&target_json).map_err(|e| e.to_string())?;
            let a = serde_json::from_str(&a_raw).map_err(|e| e.to_string())?;
            let b = serde_json::from_str(&b_raw).map_err(|e| e.to_string())?;
            let diff = compare_audits(&a, &b);
            println!(
                "{}",
                serde_json::to_string_pretty(&diff).map_err(|e| e.to_string())?
            );
            Ok(())
        })(),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
