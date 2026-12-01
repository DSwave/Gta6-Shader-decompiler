use gtavi_shader_decompiler::backend::*;
use gtavi_shader_decompiler::container::native::HwStage;
use gtavi_shader_decompiler::decompiler::DecompiledHlsl;
use std::sync::atomic::AtomicBool;

fn fixture() -> DecompiledHlsl {
    DecompiledHlsl {
        code: "RWStructuredBuffer<uint> output : register(u0);\n\
               [numthreads(1,1,1)] void CSMain(uint3 id : SV_DispatchThreadID) \
               { output[id.x] = 123; }"
            .into(),
        spans: vec![],
        unsupported_for_dxc: vec![],
        used_irreducible_fallback: false,
    }
}

#[test]
fn artifact_export_cache_and_cancellation() {
    if find_dxc_exe().is_none() {
        eprintln!("DXC unavailable; external compiler test skipped");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let options = CompileOptions {
        cache_directory: Some(dir.path().join("cache")),
        ..Default::default()
    };
    let compiled = compile_shader(&fixture(), HwStage::Cs, &options, None).unwrap();
    assert!(compiled.binary.starts_with(b"DXBC"));
    assert!(!compiled.cache_hit);
    assert_eq!(compiled.sha256.len(), 64);
    assert_eq!(compiled.validation, ArtifactValidation::DxcAcceptedDxil);
    let output = dir.path().join("test.dxil");
    compiled.save(&output).unwrap();
    assert_eq!(std::fs::read(output).unwrap(), compiled.binary);
    let cached = compile_shader(&fixture(), HwStage::Cs, &options, None).unwrap();
    assert!(cached.cache_hit);
    assert_eq!(cached.sha256, compiled.sha256);
    let cancelled = compile_shader(
        &fixture(),
        HwStage::Cs,
        &options,
        Some(&AtomicBool::new(true)),
    );
    assert!(matches!(cancelled, Err(CompileError::Cancelled)));
}

#[test]
fn unsupported_stage_is_not_rewritten() {
    assert!(matches!(
        compile_shader(&fixture(), HwStage::Gs, &CompileOptions::default(), None),
        Err(CompileError::UnsupportedStage(_))
    ));
}

#[test]
fn assembled_shader_exports_through_the_cli() {
    if find_dxc_exe().is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture.rdna2");
    let output = dir.path().join("fixture.dxil");
    std::fs::write(
        &path,
        gtavi_shader_decompiler::asm::assemble("s_endpgm")
            .unwrap()
            .bytes,
    )
    .unwrap();
    let command = std::process::Command::new(env!("CARGO_BIN_EXE_gtavi-shader-decompiler"))
        .arg("compile")
        .arg(&path)
        .args(["--target", "dxil", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        command.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&command.stdout),
        String::from_utf8_lossy(&command.stderr)
    );
    assert!(std::fs::read(output).unwrap().starts_with(b"DXBC"));
    let report: serde_json::Value = serde_json::from_slice(&command.stdout).unwrap();
    assert_eq!(report["target"], "dxil");
    assert_eq!(report["entry_point"], "CSMain");
}

#[test]
fn assembled_shader_exports_validated_spirv_when_configured() {
    if std::env::var_os("DXC_PATH").is_none() || find_spirv_val().is_none() {
        eprintln!("SPIR-V test requires explicitly configured DXC_PATH and spirv-val");
        return;
    }
    let options = CompileOptions {
        target: BinaryTarget::Spirv,
        require_external_spirv_validation: true,
        ..Default::default()
    };
    let compiled = compile_shader(&fixture(), HwStage::Cs, &options, None).unwrap();
    assert!(compiled.binary.starts_with(&[3, 2, 0x23, 7]));
    assert_eq!(compiled.validation, ArtifactValidation::SpirvToolsValidated);
}
