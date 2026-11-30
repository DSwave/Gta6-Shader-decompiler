#![allow(dead_code)]

mod analysis;
mod audit;
mod container;
mod decompiler;
mod error;
mod gui;
mod ir;
mod isa;
mod pipeline;

use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use container::{load_file, stage_short};
use pipeline::DecompiledShader;

#[derive(Parser)]
#[command(
    name = "gtavi-shader-decompiler",
    version,
    about = "GTA VI / Xbox Series (RDNA2 / GFX10) Shader Decompiler, SSA IR Lifter, Auditor, and ShaderLab GUI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Launch the native ShaderLab desktop GUI workbench (optionally preloading a file or folder)
    Gui {
        path: Option<PathBuf>,
    },
    /// Inspect DXBC / VSH1 / PE-embedded shaders (metadata, signatures, root layout, diagnostics)
    Inspect {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
        #[arg(long)]
        list: bool,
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
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Decompile guest shader to structured high-level HLSL
    Decompile {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        index: usize,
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
        #[arg(long, default_value_t = 40)]
        top: usize,
        #[arg(long)]
        json: Option<PathBuf>,
        #[arg(long)]
        md: Option<PathBuf>,
    },
}

fn load_decompiled(path: &PathBuf, index: usize) -> Result<(usize, DecompiledShader), String> {
    let progs = load_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let total = progs.len();
    let target = progs
        .into_iter()
        .nth(index)
        .ok_or_else(|| format!("program index {index} out of range (found {total})"))?;
    let dec = DecompiledShader::from_loaded(target).map_err(|e| format!("decode failed: {e}"))?;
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
        Some(Cmd::Inspect { path, index, list }) => (|| {
            let progs = load_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if list || progs.len() > 1 && index == 0 {
                println!("Found {} shader program(s) in {}:", progs.len(), path.display());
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
            let dec = DecompiledShader::from_loaded(target).map_err(|e| e.to_string())?;
            let a = &dec.analysis;
            println!("=== {} ===", dec.loaded.display_name);
            if let Some(ref pdb) = dec.loaded.metadata.pdb_path {
                println!("PDB:          {pdb}");
            }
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
            if !a.console_only_opcodes.is_empty() {
                println!("Console / Special Ops ({} total):", a.console_only_count);
                for (op, cnt) in &a.console_only_opcodes {
                    println!("  {op:<36} x{cnt}");
                }
            }
            if !a.diagnostics.is_empty() {
                println!("Diagnostics:");
                for d in &a.diagnostics {
                    println!("  [{}] {}: {}", d.severity, d.code, d.message);
                }
            }
            Ok(())
        })(),
        Some(Cmd::Disasm { path, index, out }) => {
            load_decompiled(&path, index).and_then(|(_, dec)| write_or_print(out, &dec.disasm))
        }
        Some(Cmd::Ir { path, index, out }) => {
            load_decompiled(&path, index).and_then(|(_, dec)| write_or_print(out, &dec.ir_text))
        }
        Some(Cmd::Decompile { path, index, out }) => {
            load_decompiled(&path, index).and_then(|(_, dec)| write_or_print(out, &dec.hlsl))
        }
        Some(Cmd::Cfg {
            path,
            index,
            mermaid,
            out,
        }) => load_decompiled(&path, index).and_then(|(_, dec)| {
            let txt = if mermaid { &dec.mermaid_cfg } else { &dec.dot_cfg };
            write_or_print(out, txt)
        }),
        Some(Cmd::Audit {
            path,
            limit,
            raytracing,
            top,
            json,
            md,
        }) => (|| {
            let report = audit::run_audit(&path, limit, raytracing)?;
            let md_text = audit::format_markdown(&report, top);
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
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use container::metadata::DxbcMetadata;
    use container::native::HwStage;
    use container::{LoadedShader, ShaderBackend};

    #[test]
    fn decompiles_saturate_fma_sequence_to_readable_hlsl() {
        // v_mul_f32 v2, v0, v1
        // v_add_f32 v3, v2, v4
        // v_max_f32 v5, 0.0, v3
        // v_min_f32 v6, 1.0, v5
        // s_endpgm
        let cs_words: [u32; 5] = [
            (0x08 << 25) | (2 << 17) | (1 << 9) | (256 + 0),
            (0x03 << 25) | (3 << 17) | (4 << 9) | (256 + 2),
            (0x10 << 25) | (5 << 17) | (3 << 9) | 128,
            (0x0f << 25) | (6 << 17) | (5 << 9) | 242,
            0xBF81_0000, // s_endpgm
        ];
        let mut raw = Vec::new();
        for w in cs_words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        let loaded = LoadedShader {
            id: "test".into(),
            display_name: "TestSaturate".into(),
            source_path: PathBuf::from("test.rdna2"),
            container_offset: 0,
            program_index: 0,
            backend: ShaderBackend::NativeRdna2,
            metadata: DxbcMetadata::default(),
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            sgprs: 4,
            lds_bytes: 0,
            cs_threads: Some([64, 1, 1]),
            user_sgprs: Some(2),
            is_spilled_user_data: false,
            native: None,
            raw_code: raw,
        };
        let dec = DecompiledShader::from_loaded(loaded).unwrap();
        assert!(dec.hlsl.contains("saturate("), "expected saturate(...) in:\n{}", dec.hlsl);
        assert!(dec.hlsl.contains("tid.x * tid.y + v4"), "expected folded mul+add in:\n{}", dec.hlsl);
    }
}
