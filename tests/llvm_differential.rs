use gtavi_shader_decompiler::isa::{GfxTarget, decode_instruction_for};
use std::{collections::BTreeMap, fs, path::PathBuf};

#[test]
#[ignore = "set SHADERLAB_LLVM_FIXTURES to the LLVM AMDGPU disassembler test directory"]
fn compare_llvm_gfx10_opcode_and_width() {
    let path = PathBuf::from(std::env::var_os("SHADERLAB_LLVM_FIXTURES").unwrap());
    let mut checked = 0;
    let mut problems = BTreeMap::<(String, String), usize>::new();
    let gfx101x = [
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
    .map(|name| (format!("gfx10_{name}.txt"), GfxTarget::Gfx101x));
    for (name, target) in gfx101x.chain([("gfx1030_new.txt".into(), GfxTarget::Gfx103x)]) {
        let contents = fs::read_to_string(path.join(&name))
            .unwrap_or_else(|error| panic!("LLVM fixture {name}: {error}"));
        for line in contents.lines().filter(|line| {
            ["# GFX10: ", "# W32: ", "# W64: "]
                .iter()
                .any(|p| line.starts_with(p))
        }) {
            let Some((asm, encoding)) = line
                .split_once(": ")
                .map_or("", |(_, r)| r)
                .split_once("; encoding: [")
            else {
                continue;
            };
            let Some(first) = asm.split_whitespace().next() else {
                continue;
            };
            if !first.starts_with(['s', 'v', 'b', 'i', 'd', 'g', 'f', 'e', 't']) {
                continue;
            }
            let Some(bytes) = encoding.strip_suffix(']').and_then(|s| {
                s.split(',')
                    .map(|b| u8::from_str_radix(b.trim().strip_prefix("0x")?, 16).ok())
                    .collect::<Option<Vec<_>>>()
            }) else {
                continue;
            };
            let normalize = |name: &str| {
                name.trim_end_matches("_e32")
                    .trim_end_matches("_e64")
                    .trim_end_matches("_dpp")
                    .trim_end_matches("_sdwa")
                    .to_string()
            };
            let expected = normalize(first);
            checked += 1;
            let result = decode_instruction_for(&bytes, 0, target);
            let actual = result
                .as_ref()
                .map(|inst| normalize(inst.name().unwrap_or("<unknown>")))
                .unwrap_or_else(|e| e.to_string());
            if actual != expected || result.is_ok_and(|inst| inst.words.len() * 4 != bytes.len()) {
                *problems.entry((expected, actual)).or_default() += 1;
            }
        }
    }
    eprintln!(
        "checked {checked}, {} mismatches in {} mnemonic pairs",
        problems.values().sum::<usize>(),
        problems.len()
    );
    for (names, count) in &problems {
        eprintln!("{count}: {names:?}");
    }
    assert!(checked > 0);
    assert!(problems.is_empty());
}
