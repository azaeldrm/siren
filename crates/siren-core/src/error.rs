// Adapted from Roar (MIT)

use std::fmt;

/// Public C ABI status codes matching `siren_status` in `include/siren.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SirenStatus {
    Ok = 0,
    InvalidUse = 1,
    OutOfMemory = 2,
    ModelInvalid = 3,
    HardwareFailed = 4,
    NpuBusy = 5,
    EngineBusy = 6,
    Cancelled = 7,
    Timeout = 8,
    Input = 9,
    InputTooLong = 10,
    Permission = 11,
    Internal = 12,
}

impl SirenStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::InvalidUse => "INVALID_USE",
            Self::OutOfMemory => "OUT_OF_MEMORY",
            Self::ModelInvalid => "MODEL_INVALID",
            Self::HardwareFailed => "HARDWARE_FAILED",
            Self::NpuBusy => "NPU_BUSY",
            Self::EngineBusy => "ENGINE_BUSY",
            Self::Cancelled => "CANCELLED",
            Self::Timeout => "TIMEOUT",
            Self::Input => "INPUT",
            Self::InputTooLong => "INPUT_TOO_LONG",
            Self::Permission => "PERMISSION",
            Self::Internal => "INTERNAL",
        }
    }

    pub const fn is_retryable(self) -> bool {
        matches!(self, Self::NpuBusy | Self::EngineBusy)
    }

    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Ok),
            1 => Some(Self::InvalidUse),
            2 => Some(Self::OutOfMemory),
            3 => Some(Self::ModelInvalid),
            4 => Some(Self::HardwareFailed),
            5 => Some(Self::NpuBusy),
            6 => Some(Self::EngineBusy),
            7 => Some(Self::Cancelled),
            8 => Some(Self::Timeout),
            9 => Some(Self::Input),
            10 => Some(Self::InputTooLong),
            11 => Some(Self::Permission),
            12 => Some(Self::Internal),
            _ => None,
        }
    }
}

/// Engine error carrying a public `SirenStatus` and a human-readable reason.
///
/// Messages must never contain spoken text or phonemes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SirenError {
    pub status: SirenStatus,
    pub message: String,
}

impl SirenError {
    pub fn new(status: SirenStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    pub fn invalid_use(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::InvalidUse, msg)
    }

    pub fn out_of_memory(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::OutOfMemory, msg)
    }

    pub fn model_invalid(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::ModelInvalid, msg)
    }

    pub fn file_not_found(msg: impl Into<String>) -> Self {
        Self::new(
            SirenStatus::ModelInvalid,
            format!("file not found: {}", msg.into()),
        )
    }

    pub fn bad_file(msg: impl Into<String>) -> Self {
        Self::new(
            SirenStatus::ModelInvalid,
            format!("bad file: {}", msg.into()),
        )
    }

    pub fn hardware_failed(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::HardwareFailed, msg)
    }

    pub fn npu_busy(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::NpuBusy, msg)
    }

    pub fn engine_busy(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::EngineBusy, msg)
    }

    pub fn cancelled() -> Self {
        Self::new(SirenStatus::Cancelled, "cancelled")
    }

    pub fn timeout(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::Timeout, msg)
    }

    pub fn input(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::Input, msg)
    }

    pub fn input_too_long(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::InputTooLong, msg)
    }

    pub fn permission(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::Permission, msg)
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self::new(SirenStatus::Internal, msg)
    }
}

impl fmt::Display for SirenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.status.as_str(), self.message)
    }
}

impl std::error::Error for SirenError {}

pub type SirenResult<T> = Result<T, SirenError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_codes_roundtrip_and_names() {
        let cases = [
            (SirenStatus::Ok, 0, "OK", false),
            (SirenStatus::InvalidUse, 1, "INVALID_USE", false),
            (SirenStatus::OutOfMemory, 2, "OUT_OF_MEMORY", false),
            (SirenStatus::ModelInvalid, 3, "MODEL_INVALID", false),
            (SirenStatus::HardwareFailed, 4, "HARDWARE_FAILED", false),
            (SirenStatus::NpuBusy, 5, "NPU_BUSY", true),
            (SirenStatus::EngineBusy, 6, "ENGINE_BUSY", true),
            (SirenStatus::Cancelled, 7, "CANCELLED", false),
            (SirenStatus::Timeout, 8, "TIMEOUT", false),
            (SirenStatus::Input, 9, "INPUT", false),
            (SirenStatus::InputTooLong, 10, "INPUT_TOO_LONG", false),
            (SirenStatus::Permission, 11, "PERMISSION", false),
            (SirenStatus::Internal, 12, "INTERNAL", false),
        ];
        for (st, code, name, retryable) in cases {
            assert_eq!(st as i32, code);
            assert_eq!(SirenStatus::from_i32(code), Some(st));
            assert_eq!(st.as_str(), name);
            assert_eq!(st.is_retryable(), retryable);
        }
        assert_eq!(SirenStatus::from_i32(-1), None);
        assert_eq!(SirenStatus::from_i32(13), None);
    }
}
