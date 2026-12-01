use serde::{Deserialize, Serialize};

use super::{Encoding, Instruction, name};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendSupportLevel {
    NativelySupported,
    SemanticLowering,
    SoftwareEmulation,
    PartiallySupported,
    Unsupported,
    Unknown,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Supported,
    Partial,
    Emulated,
    ImplementedUnverified,
    VerifiedByFixture,
    Unsupported,
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpcodeSemantics {
    pub mnemonic: String,
    pub encoding: String,
    #[serde(default)]
    pub opcode: u16,
    pub category: String,
    #[serde(default)]
    pub binary_decode: Capability,
    #[serde(default)]
    pub operand_decode: Capability,
    #[serde(default)]
    pub modifiers: Capability,
    #[serde(default)]
    pub ir_lifting: Capability,
    #[serde(default)]
    pub interpreter: Capability,
    pub hlsl_support: BackendSupportLevel,
    pub dxil_support: BackendSupportLevel,
    pub spirv_support: BackendSupportLevel,
    #[serde(default)]
    pub symbolic_execution: Capability,
    #[serde(default)]
    pub assembler: Capability,
    #[serde(default)]
    pub reference_validation: Capability,
    #[serde(default)]
    pub hardware_validation: Capability,
    pub summary: String,
}

pub fn describe_instruction(inst: &Instruction) -> OpcodeSemantics {
    describe_opcode(inst.encoding, inst.opcode, inst.name())
}

/// Enumerate the named entries in the actual GFX10 decoder, including VOP3 aliases.
/// An entry only indicates recognition. Semantic claims require separate evidence.
pub fn opcode_matrix() -> Vec<OpcodeSemantics> {
    [
        Encoding::Sop2,
        Encoding::Sopk,
        Encoding::Sop1,
        Encoding::Sopc,
        Encoding::Sopp,
        Encoding::Smem,
        Encoding::Vop2,
        Encoding::Vop1,
        Encoding::Vopc,
        Encoding::Vop3,
        Encoding::Vop3p,
        Encoding::Vintrp,
        Encoding::Ds,
        Encoding::Mubuf,
        Encoding::Mtbuf,
        Encoding::Mimg,
        Encoding::Exp,
        Encoding::Flat,
        Encoding::Global,
        Encoding::Scratch,
    ]
    .into_iter()
    .flat_map(|encoding| {
        let max = if encoding == Encoding::Exp { 0 } else { 0x3ff };
        (0..=max).filter_map(move |opcode| {
            name(encoding, opcode).map(|name| describe_opcode(encoding, opcode, Some(name)))
        })
    })
    .collect()
}

fn describe_opcode(encoding: Encoding, opcode: u16, mnemonic: Option<&str>) -> OpcodeSemantics {
    use BackendSupportLevel as Backend;
    use Capability::*;
    let encoding_label = format!("{encoding:?}");
    let Some(mnemonic) = mnemonic else {
        return OpcodeSemantics {
            mnemonic: format!("<unknown:{encoding_label}:{opcode:#x}>"),
            encoding: encoding_label,
            opcode,
            category: "Unknown".into(),
            binary_decode: Partial,
            operand_decode: Unsupported,
            modifiers: Unknown,
            ir_lifting: Unsupported,
            interpreter: Unsupported,
            hlsl_support: Backend::Unsupported,
            dxil_support: Backend::Unsupported,
            spirv_support: Backend::Unsupported,
            symbolic_execution: Unsupported,
            assembler: Unsupported,
            reference_validation: Unknown,
            hardware_validation: Unknown,
            summary: "The encoding is preserved, but the opcode is unrecognized.".into(),
        };
    };

    let mut row = OpcodeSemantics {
        mnemonic: mnemonic.into(),
        encoding: encoding_label.clone(),
        opcode,
        category: encoding_label,
        binary_decode: Supported,
        operand_decode: Unknown,
        modifiers: Unknown,
        ir_lifting: Unknown,
        interpreter: Unknown,
        hlsl_support: Backend::Unknown,
        dxil_support: Backend::Unknown,
        spirv_support: Backend::Unknown,
        symbolic_execution: Unknown,
        assembler: Unknown,
        reference_validation: Unknown,
        hardware_validation: Unknown,
        summary: "Opcode name recognized. Operand variants and backend semantics need independent evidence.".into(),
    };
    match (encoding, mnemonic) {
        (Encoding::Sopp, "s_nop" | "s_endpgm") => {
            row.operand_decode = Supported;
            row.interpreter = ImplementedUnverified;
            row.assembler = VerifiedByFixture;
            row.ir_lifting = ImplementedUnverified;
            row.hlsl_support = Backend::SemanticLowering;
            row.summary =
                "NOP is elided and ordinary program termination lowers to control flow.".into();
        }
        (Encoding::Sopp, "s_barrier") => {
            row.operand_decode = Supported;
            row.assembler = VerifiedByFixture;
            row.interpreter = Partial;
            row.ir_lifting = ImplementedUnverified;
            row.hlsl_support = Backend::PartiallySupported;
            row.reference_validation = VerifiedByFixture;
            row.summary = "Tested in the multi-wave LDS replay fixture. Standalone stepping has no workgroup scheduler.".into();
        }
        (Encoding::Vop1, "v_mov_b32") | (Encoding::Vop2, "v_add_nc_u32" | "v_lshlrev_b32") => {
            row.operand_decode = Partial;
            row.modifiers = Partial;
            row.interpreter = Partial;
            row.assembler = VerifiedByFixture;
            row.reference_validation = VerifiedByFixture;
            row.summary = "The unmodified form contributes to the dispatch fixture. DPP and SDWA are outside that evidence.".into();
        }
        (Encoding::Ds, "ds_add_u32" | "ds_read_b32") | (Encoding::Global, "global_store_dword") => {
            row.operand_decode = Partial;
            row.interpreter = Partial;
            row.reference_validation = VerifiedByFixture;
            row.summary = "Tested on aligned LDS dwords or an SGPR-based global address in the replay fixture.".into();
        }
        (Encoding::Mimg, "image_bvh_intersect_ray" | "image_bvh64_intersect_ray") => {
            row.category = "RayTracing".into();
            row.interpreter = Unsupported;
            row.hlsl_support = Backend::Unsupported;
            row.dxil_support = Backend::Unsupported;
            row.spirv_support = Backend::Unsupported;
            row.summary = "An Xbox BVH intersection instruction needs its traversal region and acceleration-structure layout before native lowering.".into();
        }
        (Encoding::Mimg, _)
        | (Encoding::Sopp, "s_sendmsg" | "s_sendmsghalt" | "s_endpgm_saved") => {
            row.interpreter = Unsupported;
            row.summary = "No matching interpreter semantics.".into();
        }
        _ => {}
    }
    row
}
