//! Readers for OCP microscaling MXFP8 (`32x32` UE8M0) and MXFP4 (`1x32` UE8M0) parameters.

use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, TensorView};
use crate::tensor::Dtype;

const GROUP: usize = 32;

/// Converts one UE8M0 scale byte (IEEE-754 biased exponent, `0xFF` = NaN) into its exact FP32 value.
#[inline]
pub(crate) fn ue8m0_to_f32(byte: u8) -> f32 {
    debug_assert_ne!(byte, 0xFF, "UE8M0 NaN scale");
    f32::from_bits(u32::from(byte) << 23)
}

/// Converts one UE8M0 scale byte into its exact BF16 value (`(e as u16) << 7`).
#[inline]
pub(crate) fn ue8m0_to_bf16_bits(byte: u8) -> u16 {
    debug_assert_ne!(byte, 0xFF, "UE8M0 NaN scale");
    u16::from(byte) << 7
}

/// Validates and decodes raw UE8M0 scale bytes into packed little-endian BF16 bytes, refusing `0xFF`.
fn decode_ue8m0_bf16_bytes(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.contains(&0xFF) {
        return Err("UE8M0 block scale contains NaN (0xFF)".into());
    }
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.extend_from_slice(&ue8m0_to_bf16_bits(byte).to_le_bytes());
    }
    Ok(out)
}

/// Loads an MXFP8 weight (`F8_E4M3 [Out, In]` + `F8_E8M0 [Out/32, In/32]`) replicated to `Chips`.
impl<In: AxisName, Out: AxisName, Chips: M + 'static> Load
    for Scaled<
        Source<f8e4m3, Chips, m![Out, In]>,
        Source<bf16, Chips, m![Out / 32, In / 32]>,
        { Quantization::MXFP8 },
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let codes = children.ask(l.field("weight", |l| {
                l.leaf(|l| {
                    let shape = [Out::SIZE, In::SIZE];
                    l.reader(
                        |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
                            true => Ok(()),
                            false => Err(format!("expected F8_E4M3 {shape:?}")),
                        },
                        |view| {
                            let bytes = view.data().repeat(Chips::SIZE);
                            TensorView::packed::<f8e4m3, m![{ Chips }, Out, In]>(bytes)
                        },
                    )
                })
            }))?;
            let scales = children.ask(l.field("scale", |l| {
                l.leaf(|l| {
                    let shape = [Out::SIZE / GROUP, In::SIZE / GROUP];
                    l.reader(
                        |dtype, stored| match dtype == Dtype::F8E8M0 && stored == shape {
                            true => Ok(()),
                            false => Err(format!("expected F8_E8M0 {shape:?}")),
                        },
                        |view| {
                            let bytes = decode_ue8m0_bf16_bytes(view.data())?.repeat(Chips::SIZE);
                            TensorView::packed::<bf16, m![{ Chips }, Out / 32, In / 32]>(bytes)
                        },
                    )
                })
            }))?;
            let (codes, scales) = children.node(codes.zip(scales))?;
            Ok(Scaled {
                codes,
                scales,
                extra: (),
            })
        })
    }
}

/// Loads an MXFP4 weight (`I8 [Out, In/2]` packed E2M1 + `F8_E8M0 [Out, In/32]`) onto `Chips`.
impl<In: AxisName, Out: AxisName, Chips: M + 'static> Load
    for Scaled<
        Source<f4e2m1, Chips, m![Out, In]>,
        Source<bf16, Chips, m![Out, In / 32]>,
        { Quantization::MXFP4 },
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let codes = children.ask(l.field("weight", |l| {
                l.leaf(|l| {
                    let shape = [Out::SIZE, In::SIZE / 2];
                    l.reader(
                        |dtype, stored| match matches!(dtype, Dtype::I8 | Dtype::U8)
                            && stored == shape
                        {
                            true => Ok(()),
                            false => Err(format!("expected I8/U8 {shape:?} packed E2M1")),
                        },
                        |view| {
                            let bytes = view.data().repeat(Chips::SIZE);
                            TensorView::packed::<f4e2m1, m![{ Chips }, Out, In]>(bytes)
                        },
                    )
                })
            }))?;
            let scales = children.ask(l.field("scale", |l| {
                l.leaf(|l| {
                    let shape = [Out::SIZE, In::SIZE / GROUP];
                    l.reader(
                        |dtype, stored| match dtype == Dtype::F8E8M0 && stored == shape {
                            true => Ok(()),
                            false => Err(format!("expected F8_E8M0 {shape:?}")),
                        },
                        |view| {
                            let bytes = decode_ue8m0_bf16_bytes(view.data())?.repeat(Chips::SIZE);
                            TensorView::packed::<bf16, m![{ Chips }, Out, In / 32]>(bytes)
                        },
                    )
                })
            }))?;
            let (codes, scales) = children.node(codes.zip(scales))?;
            Ok(Scaled {
                codes,
                scales,
                extra: (),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// UE8M0 byte values decode to exact IEEE-754 FP32 and BF16 powers of two.
    #[test]
    fn decodes_ue8m0_powers_of_two() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert_eq!(ue8m0_to_f32(0), 0.0);
        assert_eq!(f32::from(bf16::from_bits(ue8m0_to_bf16_bits(127))), 1.0);
        assert_eq!(f32::from(bf16::from_bits(ue8m0_to_bf16_bits(128))), 2.0);
        assert_eq!(f32::from(bf16::from_bits(ue8m0_to_bf16_bits(126))), 0.5);
        assert!(decode_ue8m0_bf16_bytes(&[0, 127, 254]).is_ok());
        assert!(decode_ue8m0_bf16_bytes(&[127, 0xFF]).is_err());
    }
}
