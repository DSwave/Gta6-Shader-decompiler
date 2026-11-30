use serde::{Deserialize, Serialize};

use super::{Encoding, Instruction};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendSupportLevel {
    NativelySupported,
    SemanticLowering,
    SoftwareEmulation,
    PartiallySupported,
    Unsupported,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpcodeSemantics {
    pub mnemonic: String,
    pub encoding: String,
    pub category: String,
    pub hlsl_support: BackendSupportLevel,
    pub dxil_support: BackendSupportLevel,
    pub spirv_support: BackendSupportLevel,
    pub summary: String,
}

/// Returns explicit reference semantics for an instruction, marking unknown opcodes explicitly
/// rather than fabricating behavior.
pub fn describe_instruction(inst: &Instruction) -> OpcodeSemantics {
    let enc = format!("{:?}", inst.encoding);
    let Some(name) = inst.name() else {
        return OpcodeSemantics {
            mnemonic: format!("<unknown:{enc}:{:#x}>", inst.opcode),
            encoding: enc,
            category: "Unknown".to_owned(),
            hlsl_support: BackendSupportLevel::Unsupported,
            dxil_support: BackendSupportLevel::Unsupported,
            spirv_support: BackendSupportLevel::Unsupported,
            summary: "Unrecognized GFX10/RDNA2 opcode; preserved explicitly as unsupported without fabrication.".to_owned(),
        };
    };

    if name.contains("bvh") {
        return OpcodeSemantics {
            mnemonic: name.to_owned(),
            encoding: enc,
            category: "RayTracing".to_owned(),
            hlsl_support: BackendSupportLevel::PartiallySupported,
            dxil_support: BackendSupportLevel::SemanticLowering,
            spirv_support: BackendSupportLevel::SemanticLowering,
            summary: "RDNA2/Xbox hardware BVH box/triangle intersection step (short-stack traversal); requires full loop/AS analysis before lifting to DXR/Vulkan RayQuery.".to_owned(),
        };
    }

    let (cat, hlsl, dxil, spirv, summary) = match inst.encoding {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vop3 => {
            if name.contains("permlane")
                || name.contains("readfirstlane")
                || name.contains("readlane")
                || name.contains("writelane")
            {
                (
                    "WaveShuffle",
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    "Cross-lane wave operation; sensitive to Wave64 vs Wave32 lane mapping.",
                )
            } else if name.contains("mbcnt") {
                (
                    "WaveMask",
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    "Thread active-bit prefix count; requires Wave32 mask handling when guest is Wave64.",
                )
            } else if name.contains("_f64") {
                (
                    "VALU64",
                    BackendSupportLevel::PartiallySupported,
                    BackendSupportLevel::PartiallySupported,
                    BackendSupportLevel::PartiallySupported,
                    "Double-precision vector ALU operation; target GPU shader model limits may require software lowering.",
                )
            } else {
                (
                    "VALU",
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    "Standard vector arithmetic, conversion, or compare operation.",
                )
            }
        }
        Encoding::Vop3p => (
            "PackedFP16/Int",
            BackendSupportLevel::SemanticLowering,
            BackendSupportLevel::SemanticLowering,
            BackendSupportLevel::SemanticLowering,
            "Packed 16-bit vector operation (VOP3P opsel/neg_hi semantics preserved via half2/unpack lowering).",
        ),
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => {
            if name == "s_setpc_b64" || name == "s_swappc_b64" || name == "s_call_b64" {
                (
                    "IndirectControlFlow",
                    BackendSupportLevel::PartiallySupported,
                    BackendSupportLevel::PartiallySupported,
                    BackendSupportLevel::PartiallySupported,
                    "Indirect or subroutine scalar jump; resolved statically only for far-jump pc-relative idioms.",
                )
            } else if name.contains("exec") {
                (
                    "ExecMask",
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    "Wave execution-mask manipulation lowered to structured per-lane control flow.",
                )
            } else {
                (
                    "SALU",
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    "Uniform wave scalar arithmetic, comparison, or constant move.",
                )
            }
        }
        Encoding::Sopp => {
            if name == "s_barrier" {
                (
                    "Sync",
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    "Workgroup barrier (GroupMemoryBarrierWithGroupSync); unsafe under non-uniform Wave64->Wave32 loops.",
                )
            } else if name == "s_sendmsg" || name == "s_sendmsghalt" {
                (
                    "ConsoleMessage",
                    BackendSupportLevel::PartiallySupported,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::Unsupported,
                    "Hardware wavefront/GS allocation message (s_sendmsg).",
                )
            } else if name.starts_with("s_branch")
                || name.starts_with("s_cbranch")
                || name.starts_with("s_endpgm")
            {
                (
                    "ControlFlow",
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    "Branch, conditional branch, or shader program termination.",
                )
            } else {
                (
                    "ScheduleHint",
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    "Waitcnt/sleep/nop hardware scheduling directive (elided cleanly in high-level HLSL).",
                )
            }
        }
        Encoding::Smem => (
            "ScalarMem",
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            "Scalar memory/constant load (including spilled user-data descriptor loads).",
        ),
        Encoding::Mubuf | Encoding::Mtbuf => {
            if name.contains("atomic") {
                (
                    "BufferAtomic",
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    "Typed/raw buffer atomic RMW operation.",
                )
            } else {
                (
                    "BufferMem",
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    "Structured/raw/formatted buffer load or store.",
                )
            }
        }
        Encoding::Mimg => (
            "ImageMem",
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            "Texture sampling, gather, image load/store, or resource info query.",
        ),
        Encoding::Flat | Encoding::Global | Encoding::Scratch => {
            if inst.encoding == Encoding::Global && name.contains("atomic") {
                (
                    "GlobalAtomic",
                    BackendSupportLevel::SoftwareEmulation,
                    BackendSupportLevel::SoftwareEmulation,
                    BackendSupportLevel::PartiallySupported,
                    "Raw 64-bit global VA atomic; requires PC address translation (SLOT_MEMORY / physical shadow) unless lifted.",
                )
            } else if matches!(inst.encoding, Encoding::Flat | Encoding::Global) {
                (
                    "RawGlobalMem",
                    BackendSupportLevel::SoftwareEmulation,
                    BackendSupportLevel::SoftwareEmulation,
                    BackendSupportLevel::PartiallySupported,
                    "Raw 64-bit pointer memory load/store (40-bit Xbox GPU VA assumptions apply).",
                )
            } else {
                (
                    "ScratchMem",
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    "Per-thread register spill/stack scratch access lowered to local thread array.",
                )
            }
        }
        Encoding::Ds => {
            if name.contains("swizzle") || name.contains("bpermute") || name.contains("permute") {
                (
                    "WaveShuffle",
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    BackendSupportLevel::SemanticLowering,
                    "LDS hardware cross-lane swizzle/permute instruction.",
                )
            } else {
                (
                    "SharedMem",
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    BackendSupportLevel::NativelySupported,
                    "Local Data Share (groupshared) memory load, store, or atomic.",
                )
            }
        }
        Encoding::Vintrp => (
            "Interpolation",
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            "Pixel shader barycentric attribute interpolation.",
        ),
        Encoding::Vopc => (
            "VectorCmp",
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            "Vector ALU comparison writing VCC or destination SGPR wave bitmask; wave-size sensitive.",
        ),
        Encoding::Exp => (
            "Export",
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            BackendSupportLevel::NativelySupported,
            "Stage output export (MRT color, depth, clip position, vertex/prim parameters).",
        ),
    };

    OpcodeSemantics {
        mnemonic: name.to_owned(),
        encoding: enc,
        category: cat.to_owned(),
        hlsl_support: hlsl,
        dxil_support: dxil,
        spirv_support: spirv,
        summary: summary.to_owned(),
    }
}
