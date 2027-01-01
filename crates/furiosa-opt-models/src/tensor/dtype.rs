//! The element types of tensors.

use std::any::TypeId;
use std::{fmt, io};

use crate::Error;
use furiosa_opt_std::prelude::{Scalar, bf16, f8e4m3};

/// The type of a tensor's elements, displayed as a safetensors header spells it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    F16,
    Bf16,
    F32,
    F64,
}

impl Dtype {
    /// Bytes one element spans.
    pub const fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 | Self::F8E8M0 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Bytes elements of `shape` span, refused where a process could not address them.
    pub fn nbytes(self, shape: &[usize]) -> Result<usize, Error> {
        shape
            .iter()
            .try_fold(self.size(), |bytes, &axis| bytes.checked_mul(axis))
            .filter(|&bytes| isize::try_from(bytes).is_ok())
            .ok_or_else(|| Error::InvalidInput("tensor size overflows".into()))
    }

    /// Whether a load converts elements of this type to and from FP32.
    pub(crate) const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::Bf16 | Self::F16)
    }

    /// The element type a safetensors header declares; one this crate does not name is refused.
    pub(crate) fn from_safetensors(dtype: safetensors::Dtype) -> io::Result<Self> {
        Ok(match dtype {
            safetensors::Dtype::BOOL => Self::Bool,
            safetensors::Dtype::U8 => Self::U8,
            safetensors::Dtype::I8 => Self::I8,
            safetensors::Dtype::U16 => Self::U16,
            safetensors::Dtype::I16 => Self::I16,
            safetensors::Dtype::U32 => Self::U32,
            safetensors::Dtype::I32 => Self::I32,
            safetensors::Dtype::U64 => Self::U64,
            safetensors::Dtype::I64 => Self::I64,
            safetensors::Dtype::F8_E4M3 => Self::F8E4M3,
            safetensors::Dtype::F8_E5M2 => Self::F8E5M2,
            safetensors::Dtype::F8_E8M0 => Self::F8E8M0,
            safetensors::Dtype::F16 => Self::F16,
            safetensors::Dtype::BF16 => Self::Bf16,
            safetensors::Dtype::F32 => Self::F32,
            safetensors::Dtype::F64 => Self::F64,
            dtype => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported dtype {dtype:?}"),
                ));
            }
        })
    }

    /// Refuses `size` bytes that do not hold exactly `shape` elements of this type.
    pub(crate) fn check_bytes(self, shape: &[usize], size: usize) -> Result<(), Error> {
        if self.nbytes(shape).ok() != Some(size) {
            return Err(Error::InvalidInput(format!(
                "{size} bytes do not hold {self} elements of shape {shape:?}"
            )));
        }
        Ok(())
    }

    /// The type that stores the device scalar `D`; refused for one no type does.
    pub(crate) fn of<D: Scalar>() -> io::Result<Self> {
        [
            (Self::Bf16, TypeId::of::<bf16>()),
            (Self::F16, TypeId::of::<half::f16>()),
            (Self::F32, TypeId::of::<f32>()),
            (Self::I32, TypeId::of::<i32>()),
            (Self::I64, TypeId::of::<i64>()),
            (Self::U8, TypeId::of::<u8>()),
            (Self::F8E4M3, TypeId::of::<f8e4m3>()),
        ]
        .into_iter()
        .find_map(|(dtype, scalar)| (scalar == TypeId::of::<D>()).then_some(dtype))
        .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "unsupported tensor scalar"))
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::F8E8M0 => "F8_E8M0",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Dtype;
    use std::io;

    /// Every element type a safetensors header declares keeps its spelling and its width.
    #[test]
    fn reads_every_safetensors_dtype() -> io::Result<()> {
        use safetensors::Dtype::*;
        for stored in [
            BOOL, U8, I8, U16, I16, U32, I32, U64, I64, F8_E4M3, F8_E5M2, F8_E8M0, F16, BF16, F32,
            F64,
        ] {
            let dtype = Dtype::from_safetensors(stored)?;
            assert_eq!(dtype.to_string(), format!("{stored:?}"));
            assert_eq!(dtype.size() * 8, stored.bitsize());
        }
        Ok(())
    }
}
