use super::*;
use crate::ir::MemorySpace;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BufferFormat {
    #[default]
    Bytes,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Fp16,
    Fp32,
    Fp64,
}

impl BufferFormat {
    fn width(self) -> usize {
        match self {
            Self::Bytes | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 | Self::Fp16 => 2,
            Self::I32 | Self::U32 | Self::Fp32 => 4,
            Self::I64 | Self::U64 | Self::Fp64 => 8,
        }
    }

    fn float(self, bits: u64) -> Option<f64> {
        match self {
            Self::Fp16 => {
                let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
                let frac = (bits & 0x3ff) as f64;
                let exponent = ((bits >> 10) & 0x1f) as i32;
                Some(match exponent {
                    0 => sign * frac * 2f64.powi(-24),
                    31 if frac == 0.0 => sign * f64::INFINITY,
                    31 => f64::NAN,
                    exp => sign * (1.0 + frac / 1024.0) * 2f64.powi(exp - 15),
                })
            }
            Self::Fp32 => Some(f64::from(f32::from_bits(bits as u32))),
            Self::Fp64 => Some(f64::from_bits(bits)),
            _ => None,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NanPolicy {
    #[default]
    SameBits,
    AnyNan,
    NeverEqual,
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct ComparisonPolicy {
    pub format: BufferFormat,
    pub abs_tol: f64,
    pub rel_tol: f64,
    pub max_ulps: u64,
    pub nan: NanPolicy,
    pub distinguish_signed_zero: bool,
}

impl ComparisonPolicy {
    fn compare(self, expected: u64, actual: u64) -> (bool, f64) {
        let Some(expected_float) = self.format.float(expected) else {
            return (expected == actual, 0.0);
        };
        let actual_float = self.format.float(actual).unwrap();
        if expected_float.is_nan() || actual_float.is_nan() {
            let equal = match self.nan {
                NanPolicy::SameBits => expected == actual,
                NanPolicy::AnyNan => expected_float.is_nan() && actual_float.is_nan(),
                NanPolicy::NeverEqual => false,
            };
            return (equal, 0.0);
        }
        if expected_float == 0.0 && actual_float == 0.0 {
            return (!self.distinguish_signed_zero || expected == actual, 0.0);
        }
        if expected == actual {
            return (true, 0.0);
        }
        if !expected_float.is_finite() || !actual_float.is_finite() {
            return (false, 0.0);
        }

        let diff = (expected_float - actual_float).abs();
        let scale = expected_float.abs().max(actual_float.abs());
        // Normalize before subtraction to avoid an overflowing FP64 difference or tolerance.
        let relative = if diff.is_finite() {
            diff / scale
        } else {
            (expected_float / scale - actual_float / scale).abs()
        };
        let sign_bit = 1u64 << (self.format.width() * 8 - 1);
        let ordered = |bits: u64| {
            let magnitude = bits & (sign_bit - 1);
            if bits & sign_bit == 0 {
                sign_bit + magnitude
            } else {
                sign_bit - magnitude
            }
        };
        let equal = diff <= self.abs_tol
            || (self.rel_tol > 0.0 && relative <= self.rel_tol)
            || ordered(expected).abs_diff(ordered(actual)) <= self.max_ulps;
        (equal, if diff.is_finite() { diff } else { 0.0 })
    }
}

fn policy(options: &ReplayOptions, name: &str) -> ComparisonPolicy {
    options
        .buffer_comparisons
        .get(name)
        .copied()
        .unwrap_or(options.comparison)
}

pub(super) fn validate_outputs(
    capture: &ShaderCaptureBundle,
    options: &ReplayOptions,
) -> Result<(), ReplayError> {
    let mut elements = 0usize;
    for output in &capture.expected_outputs {
        let policy = policy(options, &output.name);
        let size = output.words_u32.len().checked_mul(4).ok_or((
            ReplayStatus::ResourceLimitExceeded,
            "expected output size overflow".into(),
        ))?;
        let width = policy.format.width();
        if !size.is_multiple_of(width) || output.base_va.checked_add(size as u64).is_none() {
            return Err((
                ReplayStatus::ExecutionFailed,
                format!(
                    "expected buffer '{}' has an invalid length or address for {:?}",
                    output.name, policy.format
                ),
            ));
        }
        if !policy.abs_tol.is_finite()
            || !policy.rel_tol.is_finite()
            || policy.abs_tol < 0.0
            || policy.rel_tol < 0.0
        {
            return Err((
                ReplayStatus::ExecutionFailed,
                format!(
                    "expected buffer '{}' has an invalid comparison tolerance",
                    output.name
                ),
            ));
        }
        elements = elements.saturating_add(size / width);
        if elements > 16 * 1024 * 1024 {
            return Err((
                ReplayStatus::ResourceLimitExceeded,
                "comparison exceeds 16 Mi elements".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn compare_outputs(
    memory: &VirtualGpuMemory,
    capture: &ShaderCaptureBundle,
    options: &ReplayOptions,
    started: Instant,
    report: &mut ReplayReport,
) -> Result<(), ReplayError> {
    if capture
        .expected_outputs
        .iter()
        .all(|output| output.words_u32.is_empty())
    {
        return Err((
            ReplayStatus::ValidationInconclusive,
            "capture contains no expected output data".into(),
        ));
    }
    for output in &capture.expected_outputs {
        let policy = policy(options, &output.name);
        let width = policy.format.width();
        let bytes = output.words_u32.len() * 4;
        for offset in (0..bytes).step_by(width) {
            if offset.is_multiple_of(4096)
                && started.elapsed() >= Duration::from_millis(options.timeout_ms)
            {
                return Err((
                    ReplayStatus::TimedOut,
                    "output comparison time budget reached".into(),
                ));
            }
            let word = output.words_u32[offset / 4];
            let address = output.base_va + offset as u64;
            let aligned = address - (offset % 4) as u64;
            let (expected, actual) = if width == 8 {
                let expected = u64::from(word) | u64::from(output.words_u32[offset / 4 + 1]) << 32;
                let actual = memory
                    .read_u32(MemorySpace::BufferSrvUav, address)
                    .and_then(|low| {
                        memory
                            .read_u32(MemorySpace::BufferSrvUav, address + 4)
                            .map(|high| u64::from(low) | u64::from(high) << 32)
                    });
                (expected, actual.ok())
            } else {
                let extract = |word: u32| {
                    let mask = (1u64 << (width * 8)) - 1;
                    u64::from(word >> ((offset % 4) * 8)) & mask
                };
                (
                    extract(word),
                    memory
                        .read_u32(MemorySpace::BufferSrvUav, aligned)
                        .ok()
                        .map(extract),
                )
            };
            let (equal, diff) =
                actual.map_or((false, 0.0), |value| policy.compare(expected, value));
            if equal {
                continue;
            }
            if report.mismatches.len() >= 65_536 {
                return Err((
                    ReplayStatus::ResourceLimitExceeded,
                    "mismatch report exceeds 65,536 entries".into(),
                ));
            }
            report.mismatches.push(ReplayMismatch {
                buffer_name: output.name.clone(),
                word_index: offset / 4,
                expected_u32: expected as u32,
                actual_u32: actual.unwrap_or(0) as u32,
                abs_float_diff: diff,
                format: policy.format,
                element_index: offset / width,
                byte_offset: offset,
                address,
                expected_bits: expected,
                actual_bits: actual,
                reason: if actual.is_none() {
                    "unmapped or out-of-bounds output"
                } else {
                    "value mismatch"
                }
                .into(),
            });
        }
    }
    report.status = if report.mismatches.is_empty() {
        ReplayStatus::CompletedValidated
    } else {
        ReplayStatus::CompletedWithMismatches
    };
    Ok(())
}
