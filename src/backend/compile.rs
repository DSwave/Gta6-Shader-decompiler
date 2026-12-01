use super::*;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryTarget {
    Dxil,
    Spirv,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub target: BinaryTarget,
    pub shader_model_minor: u8,
    pub entry_point: Option<String>,
    pub optimization: u8,
    pub debug: bool,
    pub timeout: Duration,
    pub require_external_spirv_validation: bool,
    pub cache_directory: Option<PathBuf>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target: BinaryTarget::Dxil,
            shader_model_minor: 5,
            entry_point: None,
            optimization: 3,
            debug: false,
            timeout: Duration::from_secs(30),
            require_external_spirv_validation: false,
            cache_directory: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactValidation {
    DxcAcceptedDxil,
    SpirvToolsValidated,
    DxcAcceptedSpirv,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShaderArtifact {
    pub target: BinaryTarget,
    pub profile: String,
    pub entry_point: String,
    pub sha256: String,
    pub size_bytes: usize,
    pub compiler: PathBuf,
    pub compiler_version: String,
    pub compiler_arguments: Vec<String>,
    pub validation: ArtifactValidation,
    pub diagnostics: String,
    pub elapsed_ms: u128,
    pub cache_hit: bool,
    #[serde(skip)]
    pub binary: Vec<u8>,
}

impl ShaderArtifact {
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        write_atomic(path, &self.binary)
    }
}

#[derive(Debug, thiserror::Error, Serialize)]
#[serde(tag = "status", content = "detail", rename_all = "snake_case")]
pub enum CompileError {
    #[error("unsupported stage {0}")]
    UnsupportedStage(String),
    #[error("unsupported operations: {0:?}")]
    UnsupportedOperations(Vec<String>),
    #[error("tool unavailable: {0}")]
    ToolUnavailable(String),
    #[error("invalid configuration: {0}")]
    InvalidConfiguration(String),
    #[error("compilation timed out")]
    TimedOut,
    #[error("compilation cancelled")]
    Cancelled,
    #[error("{0}")]
    Failed(String),
}

pub fn compile_shader(
    hlsl: &DecompiledHlsl,
    stage: HwStage,
    options: &CompileOptions,
    cancel: Option<&AtomicBool>,
) -> Result<ShaderArtifact, CompileError> {
    let (prefix, default_entry) = match stage {
        HwStage::Cs => ("cs", "CSMain"),
        HwStage::Vs => ("vs", "VSMain"),
        HwStage::Ps => ("ps", "PSMain"),
        HwStage::Ms => ("ms", "MSMain"),
        _ => return Err(CompileError::UnsupportedStage(format!("{stage:?}"))),
    };
    if !hlsl.unsupported_for_dxc.is_empty() {
        let mut ops = hlsl.unsupported_for_dxc.clone();
        ops.sort_unstable();
        ops.dedup();
        return Err(CompileError::UnsupportedOperations(ops));
    }
    compile_source(hlsl.code.as_str(), prefix, default_entry, options, cancel)
}

fn compile_source(
    source: &str,
    stage_prefix: &str,
    default_entry: &str,
    options: &CompileOptions,
    cancel: Option<&AtomicBool>,
) -> Result<ShaderArtifact, CompileError> {
    let started = Instant::now();
    if options.optimization > 3 || options.shader_model_minor > 9 || source.len() > 16 * 1024 * 1024
    {
        return Err(CompileError::InvalidConfiguration(
            "invalid shader model, optimization level, or source size".into(),
        ));
    }
    if stage_prefix == "ms" && options.shader_model_minor < 5 {
        return Err(CompileError::InvalidConfiguration(
            "mesh shaders require SM 6.5 or later".into(),
        ));
    }
    let entry = options.entry_point.as_deref().unwrap_or(default_entry);
    if !entry.bytes().enumerate().all(|(index, ch)| {
        ch == b'_' || ch.is_ascii_alphabetic() || (index > 0 && ch.is_ascii_digit())
    }) || entry.is_empty()
    {
        return Err(CompileError::InvalidConfiguration(
            "invalid HLSL entry point".into(),
        ));
    }
    let dxc = find_dxc_exe().ok_or_else(|| CompileError::ToolUnavailable("dxc".into()))?;
    let dxc = dxc.canonicalize().map_err(failed)?;
    let validator = (options.target == BinaryTarget::Spirv)
        .then(find_spirv_val)
        .flatten();
    let validator = validator
        .map(|path| path.canonicalize().map_err(failed))
        .transpose()?;
    if options.target == BinaryTarget::Spirv
        && validator.is_none()
        && options.require_external_spirv_validation
    {
        return Err(CompileError::ToolUnavailable(
            "spirv-val required for independent SPIR-V validation".into(),
        ));
    }
    let dir = tempfile::tempdir().map_err(failed)?;
    let budget = ToolBudget {
        dir: dir.path(),
        started,
        timeout: options.timeout,
        cancel,
    };
    let compiler_version = budget.success(&dxc, &["--version"])?;
    if compiler_version.is_empty() {
        return Err(CompileError::Failed(
            "DXC did not report its version".into(),
        ));
    }
    let validation = match (options.target, validator.is_some()) {
        (BinaryTarget::Dxil, _) => ArtifactValidation::DxcAcceptedDxil,
        (BinaryTarget::Spirv, true) => ArtifactValidation::SpirvToolsValidated,
        (BinaryTarget::Spirv, false) => ArtifactValidation::DxcAcceptedSpirv,
    };
    let profile = format!("{stage_prefix}_6_{}", options.shader_model_minor);
    let opt = format!("-O{}", options.optimization);
    let (name, magic) = match options.target {
        BinaryTarget::Dxil => ("output.dxil", b"DXBC"),
        BinaryTarget::Spirv => ("output.spv", b"\x03\x02\x23\x07"),
    };
    let mut args = vec!["-T", &profile, "-E", entry, &opt];
    if options.debug {
        args.push("-Zi");
        if options.target == BinaryTarget::Dxil {
            args.push("-Qembed_debug");
        }
    }
    if options.target == BinaryTarget::Spirv {
        args.extend(["-spirv", "-fspv-target-env=vulkan1.1"]);
    }
    args.extend(["-Fo", name, "input.hlsl"]);
    let cache_base = options.cache_directory.as_ref().map(|dir| {
        let key = serde_json::to_vec(&("shaderlab-dxc-v1", &dxc, &compiler_version, &args, source))
            .expect("cache key is serializable");
        dir.join(format!("{:x}", Sha256::digest(key)))
    });
    let output_path = dir.path().join(name);
    let (binary, diagnostics, cache_hit) = match cache_base.as_ref().and_then(|path| {
        let cache = read_artifact(path, magic).ok()?;
        // The extra digest detects incomplete or damaged cache files.
        let digest = fs::read_to_string(path.with_extension("sha256")).ok()?;
        (digest == format!("{:x}", Sha256::digest(&cache))).then_some(cache)
    }) {
        Some(binary) => {
            fs::write(&output_path, &binary).map_err(failed)?;
            (binary, String::new(), true)
        }
        None => {
            fs::write(dir.path().join("input.hlsl"), source).map_err(failed)?;
            let diagnostics = budget.success(&dxc, &args).map_err(|error| {
                if options.target == BinaryTarget::Spirv
                    && matches!(&error, CompileError::Failed(detail) if detail.contains("SPIR-V CodeGen not available"))
                {
                    CompileError::ToolUnavailable(
                        "this DXC lacks SPIR-V code generation. Set DXC_PATH to a standalone DXC build with SPIR-V support".into(),
                    )
                } else {
                    error
                }
            })?;
            (read_artifact(&output_path, magic)?, diagnostics, false)
        }
    };
    if let Some(validator) = validator {
        budget.success(&validator, &["--target-env", "vulkan1.1", name])?;
    }
    budget.check()?;
    let sha256 = format!("{:x}", Sha256::digest(&binary));
    if let Some(path) = cache_base
        && !cache_hit
    {
        fs::create_dir_all(path.parent().unwrap()).map_err(failed)?;
        write_atomic(&path, &binary).map_err(failed)?;
        write_atomic(&path.with_extension("sha256"), sha256.as_bytes()).map_err(failed)?;
    }
    let compiler_arguments = args.into_iter().map(str::to_owned).collect();
    Ok(ShaderArtifact {
        target: options.target,
        profile,
        entry_point: entry.to_owned(),
        sha256,
        size_bytes: binary.len(),
        compiler: dxc,
        compiler_version,
        compiler_arguments,
        validation,
        diagnostics,
        elapsed_ms: started.elapsed().as_millis(),
        cache_hit,
        binary,
    })
}

fn read_artifact(path: &Path, magic: &[u8; 4]) -> Result<Vec<u8>, CompileError> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(failed)?
        .take(64 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    if bytes.len() < 20 || bytes.len() > 64 * 1024 * 1024 || !bytes.starts_with(magic) {
        return Err(CompileError::Failed(
            "compiler returned a malformed or oversized artifact".into(),
        ));
    }
    Ok(bytes)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(bytes)?;
    temp.persist(path)?;
    Ok(())
}

fn failed(error: std::io::Error) -> CompileError {
    CompileError::Failed(error.to_string())
}

struct ToolBudget<'a> {
    dir: &'a Path,
    started: Instant,
    timeout: Duration,
    cancel: Option<&'a AtomicBool>,
}

impl ToolBudget<'_> {
    fn check(&self) -> Result<(), CompileError> {
        if self.cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(CompileError::Cancelled);
        }
        if self.started.elapsed() >= self.timeout {
            return Err(CompileError::TimedOut);
        }
        Ok(())
    }

    fn success(&self, executable: &Path, args: &[&str]) -> Result<String, CompileError> {
        self.check()?;
        let stdout = tempfile::tempfile().map_err(failed)?;
        let stderr = tempfile::tempfile().map_err(failed)?;
        let mut child = Command::new(executable)
            .current_dir(self.dir)
            .args(args)
            .stdin(Stdio::null())
            .stdout(stdout.try_clone().map_err(failed)?)
            .stderr(stderr.try_clone().map_err(failed)?)
            .spawn()
            .map_err(failed)?;
        let status: ExitStatus = loop {
            let poll = self.check().and_then(|()| child.try_wait().map_err(failed));
            match poll {
                Ok(Some(status)) => break status,
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(error);
                }
            }
        };
        use std::io::{Seek, SeekFrom};
        let mut diagnostics = Vec::new();
        for mut log in [stdout, stderr] {
            log.seek(SeekFrom::Start(0)).map_err(failed)?;
            log.take(32 * 1024)
                .read_to_end(&mut diagnostics)
                .map_err(failed)?;
            diagnostics.push(b'\n');
        }
        let diagnostics = String::from_utf8_lossy(&diagnostics).trim().to_owned();
        if !status.success() {
            return Err(CompileError::Failed(format!(
                "{} exited with {status}: {diagnostics}",
                executable.display()
            )));
        }
        Ok(diagnostics)
    }
}
