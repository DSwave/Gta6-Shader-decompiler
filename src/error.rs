use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("I/O error: {0}")]
    Io(String),
    #[error("not a DXBC or supported shader container")]
    NotDxbc,
    #[error("malformed shader container: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    #[error("GFX10 code at {offset:#x}: unsupported {what}")]
    Unsupported { offset: usize, what: &'static str },
}

impl From<std::io::Error> for ShaderError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}
