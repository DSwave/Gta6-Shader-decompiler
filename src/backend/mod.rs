use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
mod compile;
pub use compile::{
    ArtifactValidation, BinaryTarget, CompileError, CompileOptions, ShaderArtifact, compile_shader,
};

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
    #[serde(default)]
    pub unknown_count: usize,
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
    if let Some(path) = tool_on_path("dxc") {
        return Some(path);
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
    if let Some(path) = std::env::var_os("SPIRV_VAL_PATH").map(PathBuf::from)
        && path.is_file()
    {
        return Some(path);
    }
    tool_on_path("spirv-val")
}

fn tool_on_path(name: &str) -> Option<PathBuf> {
    let binary = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(&binary))
        .find(|path| path.is_file())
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
        let mut unknown_count = 0usize;
        let mut blocker_map: BTreeMap<String, usize> = BTreeMap::new();

        for inst in insts {
            let sem = describe_instruction(inst);
            let lvl = match target {
                BackendTarget::Hlsl => sem.hlsl_support,
                BackendTarget::Dxil => sem.dxil_support,
                BackendTarget::Spirv => sem.spirv_support,
            };
            match lvl {
                BackendSupportLevel::Unknown => unknown_count += 1,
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
        blockers.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.push(BackendCapabilitySummary {
            backend: target,
            native_count,
            lowered_count,
            emulated_count,
            partial_count,
            unsupported_count,
            unknown_count,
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
    legacy_outcome(compile_shader(
        hlsl,
        stage,
        &CompileOptions::default(),
        None,
    ))
}

pub fn compile_hlsl_to_spirv_and_validate(hlsl: &DecompiledHlsl, stage: HwStage) -> CompileOutcome {
    legacy_outcome(compile_shader(
        hlsl,
        stage,
        &CompileOptions {
            target: BinaryTarget::Spirv,
            require_external_spirv_validation: true,
            ..CompileOptions::default()
        },
        None,
    ))
}

fn legacy_outcome(result: Result<ShaderArtifact, CompileError>) -> CompileOutcome {
    match result {
        Ok(artifact) => CompileOutcome::CompiledVerified {
            output_bytes: artifact.size_bytes,
            tool_version: artifact.compiler_version,
        },
        Err(CompileError::UnsupportedOperations(ops)) => {
            CompileOutcome::BlockedUnsupportedOps { ops }
        }
        Err(CompileError::ToolUnavailable(reason)) => CompileOutcome::ToolUnavailable { reason },
        Err(error) => CompileOutcome::CompilationFailed {
            stderr: error.to_string(),
        },
    }
}
