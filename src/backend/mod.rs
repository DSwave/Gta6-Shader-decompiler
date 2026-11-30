use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

use crate::container::native::HwStage;
use crate::decompiler::DecompiledHlsl;
use crate::isa::Instruction;
use crate::isa::coverage::{BackendSupportLevel, describe_instruction};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendTarget {
    Hlsl,
    Dxil,
    Spirv,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendCapabilitySummary {
    pub backend: BackendTarget,
    pub native_count: usize,
    pub lowered_count: usize,
    pub emulated_count: usize,
    pub partial_count: usize,
    pub unsupported_count: usize,
    pub blockers: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompileOutcome {
    CompiledVerified {
        output_bytes: usize,
        tool_version: String,
    },
    BlockedUnsupportedOps {
        ops: Vec<String>,
    },
    CompilationFailed {
        stderr: String,
    },
    ToolUnavailable {
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendCompatibilityReport {
    pub summaries: Vec<BackendCapabilitySummary>,
    pub dxc_path: Option<String>,
    pub spirv_val_path: Option<String>,
}

pub fn find_dxc_exe() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("DXC_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(out) = Command::new("where.exe").arg("dxc.exe").output()
        && out.status.success()
    {
        let line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .map(str::trim)
            .unwrap_or("")
            .to_owned();
        if !line.is_empty() {
            let pb = PathBuf::from(line);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    // Check Windows 10/11 SDK standard paths
    let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = fs::read_dir(&kits) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path().join("x64").join("dxc.exe"))
            .filter(|p| p.is_file())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return Some(latest);
        }
    }
    None
}

pub fn find_spirv_val() -> Option<PathBuf> {
    if let Ok(out) = Command::new("where.exe").arg("spirv-val.exe").output()
        && out.status.success()
    {
        let line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .map(str::trim)
            .unwrap_or("")
            .to_owned();
        if !line.is_empty() {
            let pb = PathBuf::from(line);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    None
}

pub fn analyze_backend_compatibility(insts: &[Instruction]) -> BackendCompatibilityReport {
    let mut out = Vec::new();
    for target in [
        BackendTarget::Hlsl,
        BackendTarget::Dxil,
        BackendTarget::Spirv,
    ] {
        let mut native_count = 0usize;
        let mut lowered_count = 0usize;
        let mut emulated_count = 0usize;
        let mut partial_count = 0usize;
        let mut unsupported_count = 0usize;
        let mut blocker_map: BTreeMap<String, usize> = BTreeMap::new();

        for inst in insts {
            let sem = describe_instruction(inst);
            let lvl = match target {
                BackendTarget::Hlsl => sem.hlsl_support,
                BackendTarget::Dxil => sem.dxil_support,
                BackendTarget::Spirv => sem.spirv_support,
            };
            match lvl {
                BackendSupportLevel::NativelySupported => native_count += 1,
                BackendSupportLevel::SemanticLowering => lowered_count += 1,
                BackendSupportLevel::SoftwareEmulation => {
                    emulated_count += 1;
                    *blocker_map.entry(sem.mnemonic).or_default() += 1;
                }
                BackendSupportLevel::PartiallySupported => {
                    partial_count += 1;
                    *blocker_map.entry(sem.mnemonic).or_default() += 1;
                }
                BackendSupportLevel::Unsupported => {
                    unsupported_count += 1;
                    *blocker_map.entry(sem.mnemonic).or_default() += 1;
                }
            }
        }
        let mut blockers: Vec<(String, usize)> = blocker_map.into_iter().collect();
        blockers.sort_by_key(|a| std::cmp::Reverse(a.1));
        out.push(BackendCapabilitySummary {
            backend: target,
            native_count,
            lowered_count,
            emulated_count,
            partial_count,
            unsupported_count,
            blockers: blockers
                .into_iter()
                .take(8)
                .map(|(k, c)| format!("{k} (x{c})"))
                .collect(),
        });
    }

    BackendCompatibilityReport {
        summaries: out,
        dxc_path: find_dxc_exe().map(|p| p.display().to_string()),
        spirv_val_path: find_spirv_val().map(|p| p.display().to_string()),
    }
}

pub fn compile_recompilable_hlsl_to_dxil(
    hlsl: &DecompiledHlsl,
    stage: HwStage,
    _has_outputs: bool,
) -> CompileOutcome {
    if !hlsl.unsupported_for_dxc.is_empty() {
        let mut dedup = hlsl.unsupported_for_dxc.clone();
        dedup.sort();
        dedup.dedup();
        return CompileOutcome::BlockedUnsupportedOps { ops: dedup };
    }
    let Some(dxc) = find_dxc_exe() else {
        return CompileOutcome::ToolUnavailable {
            reason: "Windows SDK dxc.exe was not found on PATH or Windows Kits".into(),
        };
    };

    let (profile, entry) = match stage {
        HwStage::Ps => ("ps_6_5", "PSMain"),
        HwStage::Vs => ("vs_6_5", "VSMain"),
        HwStage::Ms => ("ms_6_5", "MSMain"),
        _ => ("cs_6_5", "CSMain"),
    };

    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let in_path = dir.join(format!("shaderlab_verify_{pid}_{seq}.hlsl"));
    let out_path = dir.join(format!("shaderlab_verify_{pid}_{seq}.dxil"));
    if let Err(e) = fs::write(&in_path, &hlsl.code) {
        return CompileOutcome::CompilationFailed {
            stderr: format!("failed to write temp HLSL: {e}"),
        };
    }

    let output = Command::new(&dxc)
        .args(["-T", profile, "-E", entry, "-Fo"])
        .arg(&out_path)
        .arg(&in_path)
        .output();

    let result = match output {
        Ok(out) if out.status.success() => {
            let size = fs::metadata(&out_path).map_or(0, |m| m.len() as usize);
            CompileOutcome::CompiledVerified {
                output_bytes: size,
                tool_version: dxc.display().to_string(),
            }
        }
        Ok(out) => CompileOutcome::CompilationFailed {
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        },
        Err(e) => CompileOutcome::CompilationFailed {
            stderr: format!("failed to invoke dxc: {e}"),
        },
    };

    let _ = fs::remove_file(&in_path);
    let _ = fs::remove_file(&out_path);
    result
}

pub fn compile_hlsl_to_spirv_and_validate(hlsl: &DecompiledHlsl, stage: HwStage) -> CompileOutcome {
    if !hlsl.unsupported_for_dxc.is_empty() {
        let mut dedup = hlsl.unsupported_for_dxc.clone();
        dedup.sort();
        dedup.dedup();
        return CompileOutcome::BlockedUnsupportedOps { ops: dedup };
    }
    let Some(dxc) = find_dxc_exe() else {
        return CompileOutcome::ToolUnavailable {
            reason: "dxc.exe is unavailable".into(),
        };
    };
    let Some(spirv_val) = find_spirv_val() else {
        return CompileOutcome::ToolUnavailable {
            reason: "spirv-val.exe not found on PATH; SPIR-V validation cannot be claimed without spirv-val".into(),
        };
    };

    let (profile, entry) = match stage {
        HwStage::Ps => ("ps_6_5", "PSMain"),
        HwStage::Vs => ("vs_6_5", "VSMain"),
        _ => ("cs_6_5", "CSMain"),
    };
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let in_path = dir.join(format!("shaderlab_spv_{pid}_{seq}.hlsl"));
    let spv_path = dir.join(format!("shaderlab_spv_{pid}_{seq}.spv"));
    let _ = fs::write(&in_path, &hlsl.code);

    let comp = Command::new(&dxc)
        .args(["-spirv", "-T", profile, "-E", entry, "-Fo"])
        .arg(&spv_path)
        .arg(&in_path)
        .output();

    let res = match comp {
        Ok(o) if o.status.success() => {
            let size = fs::metadata(&spv_path).map_or(0, |m| m.len() as usize);
            match Command::new(&spirv_val).arg(&spv_path).output() {
                Ok(v) if v.status.success() => CompileOutcome::CompiledVerified {
                    output_bytes: size,
                    tool_version: format!("dxc -spirv + {}", spirv_val.display()),
                },
                Ok(v) => CompileOutcome::CompilationFailed {
                    stderr: String::from_utf8_lossy(&v.stderr).trim().to_owned(),
                },
                Err(e) => CompileOutcome::CompilationFailed {
                    stderr: e.to_string(),
                },
            }
        }
        Ok(o) => CompileOutcome::CompilationFailed {
            stderr: String::from_utf8_lossy(&o.stderr).trim().to_owned(),
        },
        Err(e) => CompileOutcome::CompilationFailed {
            stderr: e.to_string(),
        },
    };
    let _ = fs::remove_file(&in_path);
    let _ = fs::remove_file(&spv_path);
    res
}
