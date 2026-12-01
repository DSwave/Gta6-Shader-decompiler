mod gui;
mod gui_panels;

use std::fs;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};

use gtavi_shader_decompiler::asm::assemble;
use gtavi_shader_decompiler::audit::{compare_audits, format_markdown, run_audit_with_options};
use gtavi_shader_decompiler::container::{LoadedShader, ShaderBackend, load_file, stage_short};
use gtavi_shader_decompiler::db::{ResearchDatabase, default_db_path};
use gtavi_shader_decompiler::decompiler::DecompileMode;
use gtavi_shader_decompiler::diff::diff_shaders;
use gtavi_shader_decompiler::export::build_export_package;
use gtavi_shader_decompiler::interp::{InterpConfig, Interpreter, WaveWidth};
use gtavi_shader_decompiler::perf::{GpuArchProfile, analyze_performance};
use gtavi_shader_decompiler::pipeline::DecompiledShader;
use gtavi_shader_decompiler::plugin::PluginRegistry;
use gtavi_shader_decompiler::replay::{
    ReplayOptions, ReplayStatus, ShaderCaptureBundle, replay_capture_with_options,
};
use gtavi_shader_decompiler::symbolic::{SymbolicConfig, explore_symbolic};

mod hardware_smoke;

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
    /// Emit the GFX10 per-opcode capability matrix as JSON.
    Coverage,
    /// Run a bounded, built-in GPU compute fixture and compare readback with a CPU oracle.
    HardwareSmoke {
        #[arg(long, value_enum, default_value = "vulkan")]
        backend: HardwareBackend,
        /// Select a physical adapter by index.
        #[arg(long)]
        adapter: Option<usize>,
    },
    /// Compile reconstructed HLSL and export the shader binary.
    Compile {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long, value_enum)]
        target: CompileTarget,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 5)]
        shader_model_minor: u8,
        #[arg(long)]
        entry: Option<String>,
        #[arg(long, default_value_t = 3)]
        optimization: u8,
        #[arg(long)]
        debug: bool,
        #[arg(long, default_value_t = 30_000)]
        timeout_ms: u64,
        #[arg(long)]
        cache_directory: Option<PathBuf>,
        #[arg(long)]
        require_external_spirv_validation: bool,
    },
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
    /// Execute a shader in software via the RDNA2 instruction interpreter
    Sim {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long, default_value_t = 10000)]
        max_steps: usize,
        /// Initial byte offset. Accepts decimal or 0x-prefixed hexadecimal.
        #[arg(long, default_value_t = 0, value_parser = parse_offset)]
        start_offset: usize,
    },
    /// Run bounded symbolic exploration & constant-output detection on SSA IR
    Symbolic {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long, default_value_t = 64)]
        max_paths: usize,
    },
    /// Multi-layer shader comparison (bytes, normalized SP3, CFG, IR, resources)
    Diff {
        path_a: PathBuf,
        #[arg(long, default_value_t = 0)]
        index_a: usize,
        path_b: PathBuf,
        #[arg(long, default_value_t = 0)]
        index_b: usize,
    },
    /// Assemble SP3 RDNA2 instructions into verified GFX10 machine code (.rdna2)
    Assemble {
        asm_path: PathBuf,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Architecture-aware static occupancy, stall & coalescing performance estimate
    Perf {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long, default_value = "xbox")]
        profile: String,
    },
    /// Replay a JSON dispatch capture bundle through the RDNA2 software interpreter
    Replay {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        capture_json: PathBuf,
        /// JSON replay options, including the register layout and per-buffer formats
        #[arg(long)]
        options: Option<PathBuf>,
    },
    /// Incrementally index a file/folder or DLL into the persistent SQLite shader database
    DbIndex {
        path: PathBuf,
        #[arg(long, default_value = "default")]
        build_tag: String,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
    /// List registered extensible architecture/analysis/backend plugins
    Plugins,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum HardwareBackend {
    Vulkan,
    D3d12,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum CompileTarget {
    Dxil,
    Spirv,
}

fn load_selected(path: &Path, index: usize) -> Result<(usize, LoadedShader), String> {
    let progs = load_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let total = progs.len();
    let target = progs
        .into_iter()
        .nth(index)
        .ok_or_else(|| format!("program index {index} out of range (found {total})"))?;
    Ok((total, target))
}

fn load_decompiled(
    path: &Path,
    index: usize,
    verify_dxc: bool,
) -> Result<(usize, DecompiledShader), String> {
    let (total, target) = load_selected(path, index)?;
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
        Some(Cmd::Sim {
            path,
            index,
            max_steps,
            start_offset,
        }) => load_selected(&path, index).and_then(|(_, loaded)| {
            if loaded.backend != ShaderBackend::NativeRdna2 {
                return Err("software simulation requires native RDNA2 instructions".into());
            }
            let cfg = InterpConfig {
                wave_width: if loaded.wave64 {
                    WaveWidth::Wave64
                } else {
                    WaveWidth::Wave32
                },
                max_steps,
                ..Default::default()
            };
            let instructions = gtavi_shader_decompiler::isa::decode_entries_for(&loaded.raw_code, &[0, start_offset], loaded.target)
                .map_err(|error| error.to_string())?;
            let mut interp = Interpreter::new(instructions, &cfg);
            interp.state.pc_offset = start_offset;
            interp.state.pc_idx = interp.off_to_idx[&start_offset];
            let sum = interp.run().map_err(|e| e.to_string())?;
            println!(
                "Software RDNA2 Simulation halted={} steps={} exec={:#x} vcc={:#x} scc={} exports={} mem_ops={}",
                sum.halted, sum.steps, sum.final_exec, sum.final_vcc, sum.final_scc, sum.exports, sum.memory_accesses
            );
            Ok(())
        }),
        Some(Cmd::Symbolic {
            path,
            index,
            max_paths,
        }) => load_decompiled(&path, index, false).and_then(|(_, dec)| {
            let cfg = SymbolicConfig {
                max_paths,
                ..Default::default()
            };
            let rep = explore_symbolic(&dec.ir_readable, &dec.cfg, &cfg);
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
            );
            Ok(())
        }),
        Some(Cmd::Diff {
            path_a,
            index_a,
            path_b,
            index_b,
        }) => (|| {
            let (_, a) = load_decompiled(&path_a, index_a, false)?;
            let (_, b) = load_decompiled(&path_b, index_b, false)?;
            let rep = diff_shaders(&a, &b);
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
            );
            Ok(())
        })(),
        Some(Cmd::Assemble { asm_path, out }) => (|| {
            let src = fs::read_to_string(&asm_path).map_err(|e| e.to_string())?;
            let prog = assemble(&src).map_err(|e| e.to_string())?;
            if let Some(p) = out {
                fs::write(&p, &prog.bytes).map_err(|e| e.to_string())?;
                println!(
                    "Assembled {} bytes ({} round-trip insts) -> {}",
                    prog.bytes.len(),
                    prog.round_trip_inst_count,
                    p.display()
                );
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&prog).map_err(|e| e.to_string())?
                );
            }
            Ok(())
        })(),
        Some(Cmd::Perf {
            path,
            index,
            profile,
        }) => load_decompiled(&path, index, false).and_then(|(_, dec)| {
            let p = match profile.to_ascii_lowercase().as_str() {
                "rx6800" | "desktop" => GpuArchProfile::desktop_rdna2_rx6800(),
                "ada" | "nvidia" => GpuArchProfile::nvidia_ada_translation(),
                _ => GpuArchProfile::xbox_series_x_rdna2(),
            };
            let rep = analyze_performance(&dec, &p);
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
            );
            Ok(())
        }),
        Some(Cmd::Coverage) => (|| {
            let matrix = gtavi_shader_decompiler::isa::coverage::opcode_matrix();
            serde_json::to_writer_pretty(std::io::stdout().lock(), &matrix).map_err(|e| e.to_string())?;
            println!();
            Ok(())
        })(),
        Some(Cmd::HardwareSmoke { backend, adapter }) => (|| {
            let report = match backend {
                HardwareBackend::Vulkan => hardware_smoke::vulkan::run_fixture(adapter),
                HardwareBackend::D3d12 => {
                    #[cfg(windows)]
                    { hardware_smoke::d3d12::run_fixture(adapter) }
                    #[cfg(not(windows))]
                    { Err("D3D12 hardware execution requires Windows".into()) }
                }
            }?;
            println!("{}", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?);
            if !report.passed() {
                std::process::exit(2);
            }
            Ok(())
        })(),
        Some(Cmd::Compile { path, index, target, output, shader_model_minor, entry,
            optimization, debug, timeout_ms, cache_directory, require_external_spirv_validation }) => (|| {
            use gtavi_shader_decompiler::backend::{BinaryTarget, CompileOptions, compile_shader};
            let (_, dec) = load_decompiled(&path, index, false)?;
            let opts = CompileOptions {
                target: match target {
                    CompileTarget::Dxil => BinaryTarget::Dxil,
                    CompileTarget::Spirv => BinaryTarget::Spirv,
                },
                shader_model_minor,
                entry_point: entry,
                optimization,
                debug,
                timeout: std::time::Duration::from_millis(timeout_ms),
                cache_directory,
                require_external_spirv_validation,
            };
            match compile_shader(&dec.hlsl_recompilable, dec.loaded.stage, &opts, None) {
                Ok(artifact) => {
                    artifact.save(&output).map_err(|error| error.to_string())?;
                    println!("{}", serde_json::to_string_pretty(&artifact).map_err(|e| e.to_string())?);
                    Ok(())
                }
                Err(error) => {
                    println!("{}", serde_json::to_string_pretty(&error).map_err(|e| e.to_string())?);
                    std::process::exit(2)
                }
            }
        })(),
        Some(Cmd::Replay {
            path,
            index,
            capture_json,
            options,
        }) => (|| {
            let (_, dec) = load_decompiled(&path, index, false)?;
            let cap: ShaderCaptureBundle = read_bounded_json(&capture_json, 128 * 1024 * 1024)?;
            let options: ReplayOptions = options
                .map(|path| read_bounded_json(&path, 1024 * 1024))
                .transpose()?
                .unwrap_or_default();
            let rep = replay_capture_with_options(&dec.instructions, &cap, &options);
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
            );
            match rep.status {
                ReplayStatus::CompletedValidated => Ok(()),
                ReplayStatus::CompletedWithMismatches => std::process::exit(2),
                _ => std::process::exit(3),
            }
        })(),
        Some(Cmd::DbIndex {
            path,
            build_tag,
            db_path,
        }) => (|| {
            let report = run_audit_with_options(&path, None, false, true, None)?;
            let target = db_path.unwrap_or_else(default_db_path);
            let mut db = ResearchDatabase::open(&target).map_err(|e| e.to_string())?;
            let upserted = db
                .index_audit_report(&build_tag, &report)
                .map_err(|e| e.to_string())?;
            println!(
                "Indexed {} programs ({upserted} inserted/updated) under build '{}' -> {}",
                report.total_programs,
                build_tag,
                target.display()
            );
            Ok(())
        })(),
        Some(Cmd::Plugins) => (|| {
            let reg = PluginRegistry::with_builtin_examples();
            println!(
                "{}",
                serde_json::to_string_pretty(&reg.list_plugins()).map_err(|e| e.to_string())?
            );
            Ok(())
        })(),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn read_bounded_json<T: serde::de::DeserializeOwned>(
    path: &std::path::Path,
    limit: u64,
) -> Result<T, String> {
    use std::io::Read;
    let file = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err(format!(
            "{} exceeds the {limit}-byte JSON input limit",
            path.display()
        ));
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn parse_offset(text: &str) -> Result<usize, String> {
    let result = if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        usize::from_str_radix(hex, 16)
    } else {
        text.parse()
    };
    result.map_err(|error| error.to_string())
}
