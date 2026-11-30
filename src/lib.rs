//! GTA VI / RDNA2 ShaderLab reverse-engineering library API.
//! Independent of the GUI and CLI so external tools and compatibility layers
//! can embed shader decoding, SSA lifting, HLSL decompilation, auditing, and validation.

pub mod analysis;
pub mod audit;
pub mod backend;
pub mod container;
pub mod decompiler;
pub mod error;
pub mod export;
pub mod ir;
pub mod isa;
pub mod pipeline;
pub mod raytracing;
pub mod validation;
pub mod xbox;

pub use container::{LoadedShader, ShaderBackend, load_bytes, load_file};
pub use decompiler::{DecompileMode, DecompiledHlsl};
pub use error::ShaderError;
pub use export::{SCHEMA_VERSION, ShaderExportPackage, build_export_package};
pub use pipeline::{AuditSummaryRow, DecompiledShader};
pub use validation::VerificationStatus;
