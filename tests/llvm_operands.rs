//! Operand-level differential test against LLVM's GFX10 disassembler fixtures.
//!
//! `llvm_differential.rs` checks mnemonics and instruction widths. This test also compares the
//! operands: registers (number and width), inline constants, literals, modifiers and the common
//! instruction flags. Both texts are normalised first, so only meaning is compared, not the
//! differences between SP3 and LLVM syntax (`lit(0x..)`, zero-padded SMEM offsets, ...).
//!
//! Set SHADERLAB_LLVM_FIXTURES to llvm/test/MC/Disassembler/AMDGPU.

use gtavi_shader_decompiler::isa::{GfxTarget, decode_instruction_for};
use std::{collections::BTreeMap, fs, path::PathBuf};

/// Lowercase, separators unified, numbers in decimal, syntax-only differences removed.
fn normalize(text: &str) -> Vec<String> {
    let mut s = text.to_ascii_lowercase();
    for (from, to) in [
        ("_e32 ", " "),
        ("_e64 ", " "),
        ("_dpp ", " "),
        ("_sdwa ", " "),
        ("inst_offset:", "offset:"),
        ("lit(", "("),
        (" ,", ","),
    ] {
        s = s.replace(from, to);
    }
    for suffix in ["_e32", "_e64", "_dpp", "_sdwa"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.to_string();
        }
    }
    // LLVM writes |x| for SP3's abs(x).
    let mut out = String::new();
    let mut open = false;
    for c in s.chars() {
        if c == '|' {
            out.push_str(if open { ")" } else { "abs(" });
            open = !open;
        } else {
            out.push(c);
        }
    }
    let number = |t: &str| -> String {
        // Numbers compare by value whatever their base or padding.
        let (neg, body) = t.strip_prefix('-').map_or((false, t), |b| (true, b));
        let value = body
            .strip_prefix("0x")
            .and_then(|h| u64::from_str_radix(h, 16).ok())
            .or_else(|| body.parse::<u64>().ok());
        match value {
            Some(v) if neg => format!("-{v}"),
            Some(v) => v.to_string(),
            None => t.to_string(),
        }
    };
    out.split(|c: char| c == ',' || c.is_whitespace() || c == '(' || c == ')' || c == '&')
        .filter(|t| !t.is_empty() && *t != "[" && *t != "]")
        .map(|t| t.trim_start_matches('[').trim_end_matches(']').to_string())
        .map(|t| match t.split_once(':') {
            // key:value modifiers (not register ranges): the value compares as a number too.
            Some((key, value)) if !key.contains('[') => format!("{key}:{}", number(value)),
            _ => number(&t),
        })
        // Defaults LLVM prints and SP3 omits.
        .filter(|t| {
            !matches!(
                t.as_str(),
                "offset:0"
                    | "dmask:1"
                    | "dmask:0"
                    | "dst_sel:dword"
                    | "dst_unused:unused_pad"
                    | "src0_sel:dword"
                    | "src1_sel:dword"
                    | "row_mask:15"
                    | "bank_mask:15"
            )
        })
        .collect()
}

/// Where we decode differently from LLVM on purpose, following the RDNA2 ISA document:
/// - `lwe` adds a status dword to the returned data, as `tfe` does (LLVM sizes only `tfe`);
/// - `r128` selects a 128-bit (4 SGPR) resource descriptor (LLVM prints 8 SGPRs);
/// - image atomics size their data by `dmask` alone (LLVM keeps its first table match
///   when `dmask` is invalid for the opcode, such as `cmpswap` with one component);
/// - VOP3 `v_permlane*` opsel bits are written by meaning, `fi:1` / `bound_ctrl:1`
///   (LLVM writes `op_sel:[fi,bound_ctrl]`).
fn known_difference(llvm: &str, ours: &str) -> bool {
    let image = llvm.starts_with("image_");
    (image && (llvm.contains(" lwe") || llvm.contains(" r128")))
        || (llvm.starts_with("image_atomic_cmpswap") && llvm.contains("dmask:0x1 "))
        || (llvm.starts_with("v_permlane")
            && llvm.contains("op_sel:")
            && (ours.contains("fi:1") || ours.contains("bound_ctrl:1")))
}

#[test]
#[ignore = "set SHADERLAB_LLVM_FIXTURES to the LLVM AMDGPU disassembler test directory"]
fn compare_llvm_gfx10_operands() {
    let path = PathBuf::from(std::env::var_os("SHADERLAB_LLVM_FIXTURES").unwrap());
    let files = [
        "ds",
        "exp",
        "flat",
        "mimg",
        "mtbuf",
        "mubuf",
        "smem",
        "sop1",
        "sop2",
        "sopc",
        "sopk",
        "sopp",
        "vop1",
        "vop1_dpp16",
        "vop1_dpp8",
        "vop1_sdwa",
        "vop2",
        "vop2_dpp16",
        "vop2_dpp8",
        "vop2_sdwa",
        "vop3",
        "vop3c",
        "vop3p_literalv216",
        "vopc",
        "vopc_sdwa",
    ]
    .into_iter()
    .map(|n| (format!("gfx10_{n}.txt"), GfxTarget::Gfx101x))
    .chain([("gfx1030_new.txt".to_string(), GfxTarget::Gfx103x)]);
    let mut checked = 0usize;
    let mut problems: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, target) in files {
        let contents = fs::read_to_string(path.join(&name)).unwrap();
        for line in contents.lines() {
            let (wave64, rest) = if let Some(r) = line.strip_prefix("# GFX10: ") {
                (false, r)
            } else if let Some(r) = line.strip_prefix("# W32: ") {
                (false, r)
            } else if let Some(r) = line.strip_prefix("# W64: ") {
                (true, r)
            } else {
                continue;
            };
            let Some((asm, encoding)) = rest.split_once("; encoding: [") else {
                continue;
            };
            let Some(bytes) = encoding.strip_suffix(']').and_then(|s| {
                s.split(',')
                    .map(|b| u8::from_str_radix(b.trim().strip_prefix("0x")?, 16).ok())
                    .collect::<Option<Vec<_>>>()
            }) else {
                continue;
            };
            let Ok(inst) = decode_instruction_for(&bytes, 0, target) else {
                continue;
            };
            let mnemonic = asm.split_whitespace().next().unwrap_or("");
            // Branch targets: SP3 prints a label, LLVM the raw displacement.
            if mnemonic.starts_with("s_branch")
                || mnemonic.starts_with("s_cbranch")
                || mnemonic.starts_with("s_call")
                || mnemonic.starts_with("s_subvector_loop")
            {
                continue;
            }
            checked += 1;
            let ours = inst.text(wave64);
            let (a, b) = (normalize(asm.trim()), normalize(&ours));
            if a != b && !known_difference(asm, &ours) {
                let key = format!("{name}:{}", a.first().cloned().unwrap_or_default());
                problems
                    .entry(key)
                    .or_default()
                    .push(format!("llvm: {}\n      ours: {ours}", asm.trim()));
            }
        }
    }
    let total: usize = problems.values().map(Vec::len).sum();
    eprintln!(
        "checked {checked}, {total} mismatches in {} mnemonics",
        problems.len()
    );
    for (key, list) in &problems {
        eprintln!("{key} ({}):\n      {}", list.len(), list[0]);
    }
    assert!(checked > 0);
    assert!(problems.is_empty());
}
