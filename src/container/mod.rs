pub mod dxbc;
pub mod dxil;
mod elf;
pub mod metadata;
pub mod native;

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::ShaderError;
use dxbc::{Container, FourCC, u32_at};
use dxil::{DxilProgram, ShaderKind};
use metadata::DxbcMetadata;
use native::{HwStage, NativeProgram, native_programs};

#[derive(Debug, Clone, Default)]
pub struct XdatRawEntry {
    pub index: usize,
    pub kind: u32,
    pub offset: u32,
    pub size: u32,
}

#[derive(Debug, Clone, Default)]
pub struct XboxContainerFacts {
    pub is_vsh1_wrapper: bool,
    pub has_xdat: bool,
    pub has_xbop: bool,
    pub xdat_entries: Vec<XdatRawEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderBackend {
    NativeRdna2,
    DxilBitcode {
        sm_major: u8,
        sm_minor: u8,
        bitcode_bytes: usize,
    },
}

#[derive(Debug, Clone)]
pub struct LoadedShader {
    pub id: String,
    pub display_name: String,
    pub source_path: PathBuf,
    pub container_offset: usize,
    pub program_index: usize,
    pub backend: ShaderBackend,
    pub target: crate::isa::GfxTarget,
    pub metadata: DxbcMetadata,
    pub stage: HwStage,
    pub wave64: bool,
    pub vgprs: u16,
    pub sgprs: u16,
    pub lds_bytes: u32,
    pub cs_threads: Option<[u32; 3]>,
    pub user_sgprs: Option<u8>,
    pub is_spilled_user_data: bool,
    pub xbox_facts: XboxContainerFacts,
    pub native: Option<NativeProgram>,
    pub raw_code: Vec<u8>,
}

impl LoadedShader {
    pub fn decode(&self) -> Result<Vec<crate::isa::Instruction>, ShaderError> {
        crate::isa::decode_entries_for(&self.raw_code, &[0], self.target)
    }
}

/// Extracts all shaders contained inside `path` (supports `.dxbc`, `VSH1` cache blobs,
/// standalone Xbox native blobs, AMDGPU ELF, PE binaries like `XboxBvhBuilder.dll` containing embedded DXBC chunks, or `.rdna2`/`.bin`).
pub fn load_file(path: &Path) -> Result<Vec<LoadedShader>, ShaderError> {
    let bytes = fs::read(path)?;
    load_bytes(&bytes, path)
}

pub fn load_bytes(bytes: &[u8], source_path: &Path) -> Result<Vec<LoadedShader>, ShaderError> {
    let file_stem = source_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("shader")
        .to_owned();

    if bytes.starts_with(b"\x7fELF") {
        return elf::load(bytes, source_path, &file_stem);
    }
    if [b"FSPX", b"XBCH", b"FSSM"]
        .iter()
        .any(|magic| bytes.starts_with(*magic))
    {
        let programs = native_programs(bytes)?;
        return Ok(loaded_native(
            programs,
            0,
            source_path,
            &file_stem,
            DxbcMetadata::default(),
            XboxContainerFacts::default(),
        ));
    }
    // Case 1: Direct DXBC or VSH1 cache wrapper ("VSH1" + u32 ver + u32 size + "DXBC...")
    if bytes.starts_with(b"DXBC") {
        return parse_dxbc_slice(bytes, 0, source_path, &file_stem, false);
    }
    if bytes.starts_with(b"VSH1")
        && bytes.len() > 16
        && let Some(pos) = bytes
            .get(..bytes.len().min(64))
            .and_then(|h| h.windows(4).position(|w| w == b"DXBC"))
    {
        return parse_dxbc_slice(&bytes[pos..], pos, source_path, &file_stem, true);
    }

    // Case 2: PE/EXE/DLL (e.g. XboxBvhBuilder.dll) or container bundle with embedded DXBC chunks
    let mut embedded = Vec::new();
    let mut i = 0usize;
    while i + 0x20 <= bytes.len() {
        if &bytes[i..i + 4] == b"DXBC"
            && let Ok(total) = u32_at(bytes, i + 0x18).map(|v| v as usize)
            && total >= 0x20
            && i + total <= bytes.len()
            && let Ok(mut list) = parse_dxbc_slice(
                &bytes[i..i + total],
                i,
                source_path,
                &format!("{file_stem}@{i:#x}"),
                false,
            )
        {
            embedded.append(&mut list);
            i += total;
            continue;
        }
        i += 1;
    }
    if !embedded.is_empty() {
        return Ok(embedded);
    }

    // Reject known non-shader / packed game archive & PE formats instead of misclassifying as raw RDNA2
    if bytes.starts_with(b"9FPR")
        || bytes.starts_with(b"RPF6")
        || bytes.starts_with(b"RPF7")
        || bytes.starts_with(b"RPF8")
    {
        return Err(ShaderError::Malformed(
            "RAGE archive (.rpf / 9FPR): encrypted/packed game archive; extract decrypted shader blobs first",
        ));
    }
    if bytes.starts_with(b"MZ") {
        return Err(ShaderError::Malformed(
            "PE binary contains no valid embedded DXBC shader containers",
        ));
    }
    if bytes.starts_with(b"PK") {
        return Err(ShaderError::NotDxbc);
    }

    let is_raw_ext = source_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "rdna2" | "gfx10" | "isa" | "sp3"
            )
        });
    if is_raw_ext && (bytes.is_empty() || bytes.len() > 2 * 1024 * 1024) {
        return Err(ShaderError::Malformed(
            "raw shader code is empty or exceeds 2 MiB",
        ));
    }
    if is_raw_ext
        || (bytes.len() >= 4 && bytes.len() <= 2 * 1024 * 1024 && bytes.len().is_multiple_of(4))
    {
        match crate::isa::decode(bytes) {
            Ok(insts)
                if is_raw_ext || insts.last().is_some_and(|i| i.name() == Some("s_endpgm")) =>
            {
                return Ok(vec![raw_program(source_path, file_stem, 0, 0, bytes)]);
            }
            Err(error) if is_raw_ext => return Err(error),
            _ => {}
        }
    }

    Err(ShaderError::NotDxbc)
}

fn raw_program(
    path: &Path,
    label: String,
    offset: usize,
    index: usize,
    bytes: &[u8],
) -> LoadedShader {
    LoadedShader {
        id: format!("{}@{offset:#x}#{index}", path.display()),
        display_name: label,
        source_path: path.to_path_buf(),
        container_offset: offset,
        program_index: index,
        backend: ShaderBackend::NativeRdna2,
        target: Default::default(),
        metadata: DxbcMetadata::default(),
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        sgprs: 106,
        lds_bytes: 0,
        cs_threads: None,
        user_sgprs: None,
        is_spilled_user_data: false,
        xbox_facts: XboxContainerFacts::default(),
        native: None,
        raw_code: bytes.to_vec(),
    }
}

fn parse_dxbc_slice(
    slice: &[u8],
    container_offset: usize,
    source_path: &Path,
    base_label: &str,
    is_vsh1_wrapper: bool,
) -> Result<Vec<LoadedShader>, ShaderError> {
    let container = Container::parse(slice)?;
    let meta = DxbcMetadata::parse(&container);
    let native_part = container.native_part().ok_or(ShaderError::Malformed(
        "container has no DXIL/ACCC program part",
    ))?;
    let xbox_facts = collect_xbox_facts(&container, is_vsh1_wrapper);
    let progs = native_programs(native_part.data)?;
    if progs.is_empty() {
        let dxil = DxilProgram::parse(native_part.data)?;
        let stage = match dxil.kind {
            ShaderKind::Pixel => HwStage::Ps,
            ShaderKind::Vertex => HwStage::Vs,
            ShaderKind::Geometry => HwStage::Gs,
            ShaderKind::Hull => HwStage::Hs,
            ShaderKind::Mesh => HwStage::Ms,
            _ => HwStage::Cs,
        };
        let label = meta
            .short_name
            .clone()
            .unwrap_or_else(|| base_label.to_owned());
        return Ok(vec![LoadedShader {
            id: if meta.hash_hex.is_empty() {
                format!("{base_label}#dxil")
            } else {
                format!("{}#dxil", &meta.hash_hex[..12.min(meta.hash_hex.len())])
            },
            display_name: label,
            source_path: source_path.to_path_buf(),
            container_offset,
            program_index: 0,
            target: Default::default(),
            backend: ShaderBackend::DxilBitcode {
                sm_major: dxil.shader_model.0,
                sm_minor: dxil.shader_model.1,
                bitcode_bytes: dxil.bitcode.len(),
            },
            metadata: meta,
            stage,
            wave64: false,
            vgprs: 0,
            sgprs: 0,
            lds_bytes: 0,
            cs_threads: None,
            user_sgprs: None,
            is_spilled_user_data: false,
            xbox_facts: xbox_facts.clone(),
            native: None,
            raw_code: dxil.bitcode.to_vec(),
        }]);
    }

    Ok(loaded_native(
        progs,
        container_offset,
        source_path,
        base_label,
        meta,
        xbox_facts,
    ))
}

fn loaded_native(
    progs: Vec<NativeProgram>,
    container_offset: usize,
    source_path: &Path,
    base_label: &str,
    meta: DxbcMetadata,
    xbox_facts: XboxContainerFacts,
) -> Vec<LoadedShader> {
    let mut out = Vec::with_capacity(progs.len());
    for (pidx, np) in progs.into_iter().enumerate() {
        let label = meta
            .short_name
            .clone()
            .unwrap_or_else(|| base_label.to_owned());
        let display = if pidx == 0 {
            label.clone()
        } else {
            format!("{label}[{pidx}:{}]", stage_short(np.stage))
        };
        let (cs_threads, user_sgprs, sgprs, lds_bytes) = match &np.io {
            native::StageIo::Cs(cs) => (
                Some(cs.threads),
                Some(cs.user_sgprs()),
                u16::from(cs.initialized_sgprs()),
                cs.lds_bytes(),
            ),
            native::StageIo::Ms(ms) => (None, None, 32, ms.lds_bytes),
            _ => {
                let sg = np
                    .layout
                    .iter()
                    .map(|l| u16::from(l.user_data) + l.sgprs as u16)
                    .max()
                    .unwrap_or(16)
                    .max(16);
                (None, None, sg, 0)
            }
        };
        let is_spilled = is_spilled_cs(&np);
        let raw_code = np.patched_code();
        out.push(LoadedShader {
            id: if meta.hash_hex.is_empty() {
                format!("{base_label}#{pidx}")
            } else {
                format!("{}#{}", &meta.hash_hex[..12.min(meta.hash_hex.len())], pidx)
            },
            display_name: display,
            source_path: source_path.to_path_buf(),
            container_offset,
            program_index: pidx,
            backend: ShaderBackend::NativeRdna2,
            target: Default::default(),
            metadata: meta.clone(),
            stage: np.stage,
            wave64: np.wave64,
            vgprs: np.vgprs,
            sgprs,
            lds_bytes,
            cs_threads,
            user_sgprs,
            is_spilled_user_data: is_spilled,
            xbox_facts: xbox_facts.clone(),
            raw_code,
            native: Some(np),
        });
    }
    out
}

fn collect_xbox_facts(container: &Container<'_>, is_vsh1_wrapper: bool) -> XboxContainerFacts {
    let mut facts = XboxContainerFacts {
        is_vsh1_wrapper,
        ..Default::default()
    };
    if let Some(part) = container
        .part(FourCC::DXIL)
        .or_else(|| container.part(FourCC::ACCC))
    {
        if let Ok(dxil) = DxilProgram::parse(part.data) {
            let extras = dxil.xbox_extras();
            facts.has_xdat = extras.xdat;
            facts.has_xbop = extras.xbop;
        }
        if part.data.len() >= 0x20 && &part.data[0x18..0x1C] == b"XDAT" {
            facts.has_xdat = true;
            let count = u32_at(part.data, 0x1C).unwrap_or(0).min(64) as usize;
            for idx in 0..count {
                let at = 0x24 + idx * 12;
                if at + 12 > part.data.len() {
                    break;
                }
                facts.xdat_entries.push(XdatRawEntry {
                    index: idx,
                    kind: u32_at(part.data, at).unwrap_or(0),
                    offset: u32_at(part.data, at + 4).unwrap_or(0),
                    size: u32_at(part.data, at + 8).unwrap_or(0),
                });
            }
        }
        if !facts.has_xbop && part.data.windows(4).any(|w| w == b"xbop") {
            facts.has_xbop = true;
        }
    }
    facts
}

fn is_spilled_cs(np: &NativeProgram) -> bool {
    let native::StageIo::Cs(cs) = &np.io else {
        return false;
    };
    let regs = u32::from(cs.user_sgprs());
    let spilled_min = np
        .layout
        .iter()
        .filter(|e| e.sgprs > 0 && u32::from(e.user_data) >= regs)
        .map(|e| u32::from(e.user_data))
        .min();
    spilled_min == Some(16) && regs >= 2
}

pub fn stage_short(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Ls => "LS",
        HwStage::Hs => "HS",
        HwStage::Es => "ES",
        HwStage::Gs => "GS",
        HwStage::Vs => "VS",
        HwStage::Ps => "PS",
        HwStage::Ms => "MS",
        HwStage::Cs => "CS",
    }
}

pub fn stage_full(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Ls => "Local / Hull Input Shader",
        HwStage::Hs => "Hull Shader",
        HwStage::Es => "Export Shader",
        HwStage::Gs => "Geometry Shader",
        HwStage::Vs => "Vertex Shader",
        HwStage::Ps => "Pixel Shader",
        HwStage::Ms => "Mesh Shader",
        HwStage::Cs => "Compute Shader",
    }
}

/// Recursively collects shader files under `root` up to `limit` files.
pub fn collect_files(root: &Path, limit: Option<usize>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if limit == Some(0) {
        return out;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let p = entry.path();
            if kind.is_dir() {
                stack.push(p);
            } else if kind.is_file() {
                out.push(p);
                if limit.is_some_and(|l| out.len() >= l) {
                    return out;
                }
            }
        }
    }
    out.sort();
    out
}
