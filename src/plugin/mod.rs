//! Phase 9 — Documented extensible plugin & architecture-independent trait system.
//!
//! Avoids coupling future GPU architectures, container formats, IR passes, decompilation
//! backends, validators, or exporters to the built-in RDNA2 pipeline.

pub mod example_arch;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::analysis::ShaderAnalysis;
use crate::ir::IrProgram;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginMeta {
    pub id: String,
    pub version: String,
    pub description: String,
    pub capability: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenericInst {
    pub offset: usize,
    pub mnemonic: String,
    pub operands: Vec<String>,
    pub raw_bytes: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenericSemantics {
    pub category: String,
    pub summary: String,
    pub portable: bool,
}

pub trait ContainerParserPlugin: Send + Sync {
    fn meta(&self) -> PluginMeta;
    fn can_parse(&self, bytes: &[u8]) -> bool;
    fn extract_code_sections(&self, bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String>;
}

pub trait IsaDecoderPlugin: Send + Sync {
    fn meta(&self) -> PluginMeta;
    fn arch_name(&self) -> &str;
    fn decode_stream(&self, bytes: &[u8]) -> Result<Vec<GenericInst>, String>;
    fn describe_opcode(&self, inst: &GenericInst) -> GenericSemantics;
}

pub trait IrAnalysisPassPlugin: Send + Sync {
    fn meta(&self) -> PluginMeta;
    fn run_analysis(&self, ir: &IrProgram) -> BTreeMap<String, String>;
}

pub trait IrOptPassPlugin: Send + Sync {
    fn meta(&self) -> PluginMeta;
    fn run_opt(&self, ir: &mut IrProgram) -> usize;
}

pub trait DecompilerBackendPlugin: Send + Sync {
    fn meta(&self) -> PluginMeta;
    fn target_name(&self) -> &str;
    fn emit_source(&self, ir: &IrProgram, analysis: &ShaderAnalysis) -> Result<String, String>;
}

pub trait ValidatorPlugin: Send + Sync {
    fn meta(&self) -> PluginMeta;
    fn validate(&self, source: &str) -> Result<String, String>;
}

pub trait ExporterPlugin: Send + Sync {
    fn meta(&self) -> PluginMeta;
    fn file_ext(&self) -> &str;
    fn export(&self, ir: &IrProgram, analysis: &ShaderAnalysis) -> Result<String, String>;
}

#[derive(Default)]
pub struct PluginRegistry {
    pub container_parsers: Vec<Box<dyn ContainerParserPlugin>>,
    pub isa_decoders: Vec<Box<dyn IsaDecoderPlugin>>,
    pub ir_analyses: Vec<Box<dyn IrAnalysisPassPlugin>>,
    pub ir_opts: Vec<Box<dyn IrOptPassPlugin>>,
    pub decompiler_backends: Vec<Box<dyn DecompilerBackendPlugin>>,
    pub validators: Vec<Box<dyn ValidatorPlugin>>,
    pub exporters: Vec<Box<dyn ExporterPlugin>>,
}

impl PluginRegistry {
    pub fn with_builtin_examples() -> Self {
        let mut reg = Self::default();
        reg.register_example_stack_gpu();
        reg
    }

    pub fn register_example_stack_gpu(&mut self) {
        self.container_parsers
            .push(Box::new(example_arch::ToyContainerPlugin));
        self.isa_decoders
            .push(Box::new(example_arch::ToyStackIsaPlugin));
        self.ir_analyses
            .push(Box::new(example_arch::IrComplexityMetricPlugin));
        self.ir_opts
            .push(Box::new(example_arch::NoopIdentityMarkerOpt));
        self.decompiler_backends
            .push(Box::new(example_arch::GlslLikeBackendPlugin));
        self.validators
            .push(Box::new(example_arch::BalancedBracesValidatorPlugin));
        self.exporters
            .push(Box::new(example_arch::CsvSummaryExporterPlugin));
    }

    pub fn list_plugins(&self) -> Vec<PluginMeta> {
        let mut out = Vec::new();
        out.extend(self.container_parsers.iter().map(|p| p.meta()));
        out.extend(self.isa_decoders.iter().map(|p| p.meta()));
        out.extend(self.ir_analyses.iter().map(|p| p.meta()));
        out.extend(self.ir_opts.iter().map(|p| p.meta()));
        out.extend(self.decompiler_backends.iter().map(|p| p.meta()));
        out.extend(self.validators.iter().map(|p| p.meta()));
        out.extend(self.exporters.iter().map(|p| p.meta()));
        out
    }

    pub fn run_all_ir_analyses(&self, ir: &IrProgram) -> Vec<(String, BTreeMap<String, String>)> {
        self.ir_analyses
            .iter()
            .map(|p| (p.meta().id, p.run_analysis(ir)))
            .collect()
    }
}
