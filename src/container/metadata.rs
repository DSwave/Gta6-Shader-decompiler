use serde::{Deserialize, Serialize};

use super::dxbc::{Container, FourCC, u16_at, u32_at};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignatureElement {
    pub stream: u32,
    pub semantic_name: String,
    pub semantic_index: u32,
    pub system_value: u32,
    pub component_type: String,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
}

impl SignatureElement {
    pub fn mask_str(&self) -> String {
        let mut s = String::with_capacity(4);
        for (i, ch) in ['x', 'y', 'z', 'w'].iter().enumerate() {
            if (self.mask & (1 << i)) != 0 {
                s.push(*ch);
            }
        }
        s
    }

    pub fn hlsl_type(&self) -> &'static str {
        let count = (self.mask & 0x0f).count_ones();
        match (self.component_type.as_str(), count) {
            ("f32", 1) => "float",
            ("f32", 2) => "float2",
            ("f32", 3) => "float3",
            ("f32", _) => "float4",
            ("u32", 1) => "uint",
            ("u32", 2) => "uint2",
            ("u32", 3) => "uint3",
            ("u32", _) => "uint4",
            ("i32", 1) => "int",
            ("i32", 2) => "int2",
            ("i32", 3) => "int3",
            ("i32", _) => "int4",
            _ => "float4",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RootRangeInfo {
    pub kind: String,
    pub num_descriptors: u32,
    pub base_register: u32,
    pub register_space: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RootParamInfo {
    pub slot: usize,
    pub kind: String,
    pub visibility: String,
    pub detail: String,
    pub ranges: Vec<RootRangeInfo>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DxbcMetadata {
    pub pdb_path: Option<String>,
    pub short_name: Option<String>,
    pub hash_hex: String,
    pub parts: Vec<String>,
    pub inputs: Vec<SignatureElement>,
    pub outputs: Vec<SignatureElement>,
    pub prim_outputs: Vec<SignatureElement>,
    pub root_params: Vec<RootParamInfo>,
    pub root_flags: u32,
}

impl DxbcMetadata {
    pub fn parse(container: &Container<'_>) -> Self {
        let mut meta = DxbcMetadata {
            hash_hex: hex_digest(&container.digest),
            parts: container
                .parts
                .iter()
                .map(|p| p.fourcc.to_string())
                .collect(),
            ..Default::default()
        };

        if let Some(ildn) = container.part(FourCC::ILDN) {
            meta.pdb_path = parse_ildn(ildn.data);
            if let Some(ref p) = meta.pdb_path {
                meta.short_name = p
                    .rsplit(['\\', '/'])
                    .next()
                    .map(|f| f.trim_end_matches(".pdb").to_owned());
            }
        }
        if meta.short_name.is_none() {
            // Fallback search for embedded `.pdb` paths inside trailer/STAT blobs
            for p in &container.parts {
                if let Some(pdb) = scan_pdb_string(p.data) {
                    meta.short_name = pdb
                        .rsplit(['\\', '/'])
                        .next()
                        .map(|f| f.trim_end_matches(".pdb").to_owned());
                    meta.pdb_path = Some(pdb);
                    break;
                }
            }
        }

        if let Some(isg1) = container.part(FourCC::ISG1) {
            meta.inputs = parse_sig1(isg1.data);
        }
        if let Some(osg1) = container.part(FourCC::OSG1) {
            meta.outputs = parse_sig1(osg1.data);
        }
        if let Some(psg1) = container.part(FourCC::PSG1) {
            meta.prim_outputs = parse_sig1(psg1.data);
        }
        if let Some(rts0) = container.part(FourCC::RTS0) {
            let (flags, params) = parse_rts0(rts0.data);
            meta.root_flags = flags;
            meta.root_params = params;
        }
        meta
    }
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn parse_ildn(data: &[u8]) -> Option<String> {
    if data.len() < 6 {
        return None;
    }
    let name_len = u16_at(data, 2).ok()? as usize;
    let slice = data.get(4..4 + name_len.min(data.len() - 4))?;
    let trimmed = slice.split(|&b| b == 0).next().unwrap_or(slice);
    (!trimmed.is_empty()).then(|| String::from_utf8_lossy(trimmed).into_owned())
}

fn scan_pdb_string(data: &[u8]) -> Option<String> {
    let needle = b".pdb";
    let pos = data.windows(needle.len()).position(|w| w == needle)?;
    let mut start = pos;
    while start > 0 {
        let b = data[start - 1];
        if b.is_ascii_alphanumeric() || matches!(b, b'\\' | b'/' | b':' | b'_' | b'-' | b'.') {
            start -= 1;
        } else {
            break;
        }
    }
    let end = (pos + needle.len()).min(data.len());
    (end > start + 4).then(|| String::from_utf8_lossy(&data[start..end]).into_owned())
}

fn read_cstr(data: &[u8], off: usize) -> String {
    let Some(tail) = data.get(off..) else {
        return "UNKNOWN".into();
    };
    let len = tail
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(tail.len().min(64));
    String::from_utf8_lossy(&tail[..len]).into_owned()
}

fn parse_sig1(data: &[u8]) -> Vec<SignatureElement> {
    let Ok(count) = u32_at(data, 0) else {
        return Vec::new();
    };
    let Ok(base) = u32_at(data, 4) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for i in 0..count.min(64) {
        let off = base as usize + (i as usize) * 32;
        if off + 32 > data.len() {
            break;
        }
        let stream = u32_at(data, off).unwrap_or(0);
        let name_off = u32_at(data, off + 4).unwrap_or(0) as usize;
        let semantic_index = u32_at(data, off + 8).unwrap_or(0);
        let system_value = u32_at(data, off + 12).unwrap_or(0);
        let comp_raw = u32_at(data, off + 16).unwrap_or(3);
        let register = u32_at(data, off + 20).unwrap_or(0);
        let mask = data[off + 24];
        let rw_mask = data[off + 25];
        let component_type = match comp_raw {
            1 => "u32",
            2 => "i32",
            3 => "f32",
            _ => "unk",
        }
        .to_owned();
        out.push(SignatureElement {
            stream,
            semantic_name: read_cstr(data, name_off),
            semantic_index,
            system_value,
            component_type,
            register,
            mask,
            rw_mask,
        });
    }
    out
}

fn parse_rts0(data: &[u8]) -> (u32, Vec<RootParamInfo>) {
    if data.len() < 24 {
        return (0, Vec::new());
    }
    let _version = u32_at(data, 0).unwrap_or(1);
    let num_params = u32_at(data, 4).unwrap_or(0).min(64);
    let params_off = u32_at(data, 8).unwrap_or(0) as usize;
    let flags = u32_at(data, 20).unwrap_or(0);

    let mut params = Vec::new();
    for i in 0..num_params as usize {
        let p_off = params_off + i * 12;
        if p_off + 12 > data.len() {
            break;
        }
        let ptype = u32_at(data, p_off).unwrap_or(0);
        let vis = match u32_at(data, p_off + 4).unwrap_or(0) {
            0 => "ALL",
            1 => "VS",
            2 => "HS",
            3 => "DS",
            4 => "GS",
            5 => "PS",
            6 => "AS",
            7 => "MS",
            _ => "OTHER",
        }
        .to_owned();
        let data_off = u32_at(data, p_off + 8).unwrap_or(0) as usize;

        let mut ranges = Vec::new();
        let (kind, detail) = match ptype {
            0 => {
                let n = u32_at(data, data_off).unwrap_or(0).min(64);
                let roff = u32_at(data, data_off + 4).unwrap_or(0) as usize;
                for r in 0..n as usize {
                    let e = roff + r * 20;
                    if e + 20 > data.len() {
                        break;
                    }
                    let rtype = match u32_at(data, e).unwrap_or(0) {
                        0 => "SRV",
                        1 => "UAV",
                        2 => "CBV",
                        3 => "SAMPLER",
                        _ => "UNK",
                    }
                    .to_owned();
                    let num_desc = u32_at(data, e + 4).unwrap_or(0);
                    let base_reg = u32_at(data, e + 8).unwrap_or(0);
                    let space = u32_at(data, e + 12).unwrap_or(0);
                    ranges.push(RootRangeInfo {
                        kind: rtype,
                        num_descriptors: num_desc,
                        base_register: base_reg,
                        register_space: space,
                    });
                }
                ("DescriptorTable", format!("{n} range(s)"))
            }
            1 => {
                let reg = u32_at(data, data_off).unwrap_or(0);
                let space = u32_at(data, data_off + 4).unwrap_or(0);
                let vals = u32_at(data, data_off + 8).unwrap_or(0);
                (
                    "32BitConstants",
                    format!("b{reg} space{space}, {vals} dwords"),
                )
            }
            2..=4 => {
                let reg = u32_at(data, data_off).unwrap_or(0);
                let space = u32_at(data, data_off + 4).unwrap_or(0);
                let label = match ptype {
                    2 => "CBV",
                    3 => "SRV",
                    _ => "UAV",
                };
                let prefix = match ptype {
                    2 => 'b',
                    3 => 't',
                    _ => 'u',
                };
                (label, format!("{prefix}{reg} space{space}"))
            }
            _ => ("Unknown", format!("type={ptype}")),
        };
        params.push(RootParamInfo {
            slot: i,
            kind: kind.to_owned(),
            visibility: vis,
            detail,
            ranges,
        });
    }
    (flags, params)
}
