use serde::{Deserialize, Serialize};

use crate::container::LoadedShader;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XdatEntrySummary {
    pub index: usize,
    pub kind: u32,
    pub kind_label: String,
    pub offset: u32,
    pub size: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct XboxAnalysis {
    pub has_xdat: bool,
    pub has_xbop: bool,
    pub is_vsh1_cache_wrapper: bool,
    pub has_ildn_pdb: bool,
    pub xdat_entries: Vec<XdatEntrySummary>,
    pub spilled_user_data: bool,
    pub spilled_root_slot_count: usize,
    pub has_raw_40bit_va_assumptions: bool,
    pub wave_dependency_notes: Vec<String>,
    pub synchronization_notes: Vec<String>,
}

pub fn analyze_xbox_container(loaded: &LoadedShader) -> XboxAnalysis {
    let mut out = XboxAnalysis {
        has_xdat: loaded.xbox_facts.has_xdat,
        has_xbop: loaded.xbox_facts.has_xbop,
        is_vsh1_cache_wrapper: loaded.xbox_facts.is_vsh1_wrapper,
        has_ildn_pdb: loaded.metadata.pdb_path.is_some(),
        spilled_user_data: loaded.is_spilled_user_data,
        has_raw_40bit_va_assumptions: loaded.is_spilled_user_data,
        ..Default::default()
    };

    if let Some(np) = &loaded.native {
        out.spilled_root_slot_count = np
            .layout
            .iter()
            .filter(|l| u32::from(l.user_data) >= 16)
            .count();
    }

    for entry in &loaded.xbox_facts.xdat_entries {
        let kind_label = match entry.kind {
            0x07 => "ProgramHeader/BitcodeStub",
            0x0a => "xbopCompilerOptions",
            0x0d => "XBCH_ZlibNativeGFX10",
            0x0e => "AuxiliaryMetadataTable",
            0x10 => "ShaderDigest16",
            0x12 => "SecondaryHash16",
            _ => "UnknownXdatBlob",
        }
        .to_owned();
        out.xdat_entries.push(XdatEntrySummary {
            index: entry.index,
            kind: entry.kind,
            kind_label,
            offset: entry.offset,
            size: entry.size,
        });
    }

    if loaded.wave64 {
        out.wave_dependency_notes.push(
            "Compiled for console Wave64 (64-lane EXEC/VCC); PC NVIDIA architectures execute Wave32 and require lane-mask splitting or dual-wave emulation.".into(),
        );
    }
    if loaded.is_spilled_user_data {
        out.wave_dependency_notes.push(
            "Spilled compute ABI: root parameters arrive via 40-bit pointer in s0/(s1 & 0xff) rather than inline user SGPRs; PC host requires SLOT_MEMORY VA translation unless lowered.".into(),
        );
        out.synchronization_notes.push(
            "Spilled ABI triggers global UAV/device-memory fences around atomics if translated naively through SLOT_MEMORY.".into(),
        );
    }

    out
}
