use std::collections::{BTreeMap, btree_map::Entry};
use std::path::Path;

use object::{Object, ObjectSection, ObjectSymbol, SectionKind, SymbolKind};

use super::{LoadedShader, raw_program};
use crate::error::ShaderError;

pub(super) fn load(
    bytes: &[u8],
    path: &Path,
    label: &str,
) -> Result<Vec<LoadedShader>, ShaderError> {
    let bad = |message| ShaderError::Malformed(message);
    if bytes.len() < 64
        || bytes[4..6] != [2, 1]
        || u16::from_le_bytes([bytes[18], bytes[19]]) != object::elf::EM_AMDGPU
    {
        return Err(bad("expected a little-endian ELF64 AMDGPU object"));
    }
    let gfx = bytes[48]; // EF_AMDGPU_MACH is the low byte of e_flags.
    if !matches!(gfx, 0x33..=0x39 | 0x3d..=0x3e | 0x42 | 0x45 | 0x52..=0x53) {
        return Err(bad("ELF target is outside the supported GFX10 family"));
    }
    let target = if matches!(gfx, 0x36..=0x39 | 0x3d..=0x3e | 0x45 | 0x53) {
        crate::isa::GfxTarget::Gfx103x
    } else {
        crate::isa::GfxTarget::Gfx101x
    };
    let file = object::File::parse(bytes).map_err(|_| bad("invalid AMDGPU ELF object"))?;
    let dynamic_relocs: std::collections::BTreeSet<_> = file
        .dynamic_relocations()
        .into_iter()
        .flatten()
        .map(|(address, _)| address)
        .collect();
    let mut ranges = BTreeMap::new();
    let mut total_code = 0;

    for symbol in file.symbols().chain(file.dynamic_symbols()) {
        if symbol.kind() != SymbolKind::Text
            || !symbol.is_definition()
            || symbol.size() == 0
            || symbol.size() > 2 * 1024 * 1024
        {
            continue;
        }
        let Some(section) = symbol
            .section_index()
            .and_then(|index| file.section_by_index(index).ok())
            .filter(|section| section.kind() == SectionKind::Text)
        else {
            continue;
        };
        let Some((file_offset, file_size)) = section.file_range() else {
            continue;
        };
        let Some(offset) = symbol.address().checked_sub(section.address()) else {
            continue;
        };
        let Some(end) = offset
            .checked_add(symbol.size())
            .filter(|&end| end <= file_size)
        else {
            continue;
        };
        let Some(address_end) = symbol.address().checked_add(symbol.size()) else {
            continue;
        };
        if dynamic_relocs
            .range(symbol.address()..address_end)
            .next()
            .is_some()
            || section
                .relocations()
                .any(|(reloc, _)| (offset..end).contains(&reloc))
        {
            continue;
        }
        let Some(offset) = file_offset
            .checked_add(offset)
            .and_then(|offset| usize::try_from(offset).ok())
        else {
            continue;
        };
        let Some(end) = offset.checked_add(symbol.size() as usize) else {
            continue;
        };
        let Some(code) = bytes.get(offset..end) else {
            continue;
        };
        if let Entry::Vacant(entry) = ranges.entry((offset, end)) {
            total_code += code.len();
            entry.insert((symbol.name().ok().unwrap_or(label), code));
            if ranges.len() > 4096 || total_code > 32 * 1024 * 1024 {
                return Err(bad("AMDGPU ELF function ranges exceed extraction limits"));
            }
        }
    }
    let shaders: Vec<_> = ranges
        .into_iter()
        .filter(|(_, (_, code))| crate::isa::decode_entries_for(code, &[0], target).is_ok())
        .enumerate()
        .map(|(index, ((offset, _), (name, code)))| {
            let mut shader = raw_program(path, name.to_owned(), offset, index, code);
            shader.target = target;
            shader
        })
        .collect();
    if shaders.is_empty() {
        return Err(bad(
            "AMDGPU ELF lacks decodable, relocation-free function symbols",
        ));
    }
    Ok(shaders)
}
