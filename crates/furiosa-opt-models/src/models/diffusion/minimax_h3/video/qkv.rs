//! Per-head `[query, key, value]` checkpoint splitting and partial-RoPE pairing.

use core::borrow::Borrow;
use core::marker::PhantomData;

use super::parameters::rounded;
use super::{AttentionWidth, Chips, HeadWidth, Heads, Hidden, Major, Normalized, Rotated};
use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::modules::attention;
use crate::ops::linear::{Affine, PerHead};
use crate::ops::rotary::Rotary;
use crate::tensor::memory::residency::Residency;
use crate::tensor::memory::{Hbm, Memory};
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use safetensors::Dtype;

/// Three projections replicated on `C`, each retained in the memory selected by `X`.
pub type Projection<C = Chips, X = Hbm> = Fused<
    C,
    <X as Memory>::Tensor<bf16, C, WeightLayout>,
    <X as Memory>::Tensor<f32, C, BiasLayout>,
>;

/// Conversion owns no alternate numerical path: the children are public `PerHead` leaves.
/// Each source tensor updates its three retained parts together; weight and bias are independent.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(T, B))]
pub struct Fused<C: M, T, B> {
    pub projection: attention::Projection<Part<C, T, B>>,
}

impl<I, C: M, T, B> !Op<I> for Fused<C, T, B> {}

impl<C: M, T, B, E: Copy> Module<&Normalized<C>, E, &mut ()> for Fused<C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, WeightLayout>>,
    B: Borrow<HbmTensor<f32, C, BiasLayout>>,
{
    type Output = (Major<C>, Major<C>, Major<C>);

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        _: &mut (),
        input: &Normalized<C>,
    ) -> Self::Output {
        self.projection
            .forward(device, env, &mut ((), (), ()), input)
    }
}

impl<'a, C: M + 'static, T, B> Load<&'a Checkpoint> for Fused<C, T, B>
where
    T: Load<HostTensor<bf16, WeightLayout>>,
    B: Load<HostTensor<f32, BiasLayout>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let [query, key, value] = images(from, cx)?;
            let mut load =
                |name: &str, (weight, bias): Image| -> Result<Part<C, T, B>, LoadError> {
                    cx.field("projection", "", |cx| {
                        cx.field(name, "", |cx| {
                            let weight = cx.field("0.weight", "", |cx| T::load(cx, weight))?;
                            let bias = cx.field("0.bias", "", |cx| B::load(cx, bias))?;
                            Ok(PerHead(Affine::new(weight, bias), PhantomData))
                        })
                    })
                };
            let query = load("query", query)?;
            let key = load("key", key)?;
            let value = load("value", value)?;
            Ok(Self {
                projection: attention::Projection { query, key, value },
            })
        })
    }
}

impl<'t, 's, C: M + 'static, T, B> Load<(&'t mut Fused<C, T, B>, &'s Checkpoint)>
    for &'t mut Fused<C, T, B>
where
    for<'u> &'u mut T: Load<(&'u mut T, HostTensor<bf16, WeightLayout>)>,
    for<'u> &'u mut B: Load<(&'u mut B, HostTensor<f32, BiasLayout>)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Fused<C, T, B>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.field("weight", "", |cx| {
                cx.rule(
                    |cx| cx.field("source", "weight", |cx| weights(from, cx)),
                    |cx, images| {
                        let parts = [
                            &mut into.projection.query,
                            &mut into.projection.key,
                            &mut into.projection.value,
                        ];
                        for ((name, part), host) in
                            ["query", "key", "value"].into_iter().zip(parts).zip(images)
                        {
                            cx.field(name, "", |cx| {
                                <&mut T as Load<_>>::load(cx, (&mut part.0.weight, host)).map(drop)
                            })?;
                        }
                        Ok(())
                    },
                )
            })?;
            cx.field("bias", "", |cx| {
                cx.rule(
                    |cx| cx.field("source", "bias", |cx| biases(from, cx)),
                    |cx, images| {
                        let parts = [
                            &mut into.projection.query,
                            &mut into.projection.key,
                            &mut into.projection.value,
                        ];
                        for ((name, part), host) in
                            ["query", "key", "value"].into_iter().zip(parts).zip(images)
                        {
                            cx.field(name, "", |cx| {
                                <&mut B as Load<_>>::load(cx, (&mut part.0.bias, host)).map(drop)
                            })?;
                        }
                        Ok(())
                    },
                )
            })
            .map(drop)
        })?;
        Ok(into)
    }
}

type Part<C, T, B> = PerHead<Hidden, AttentionWidth, HeadWidth, C, T, B>;
type Image = (HostTensor<bf16, WeightLayout>, HostTensor<f32, BiasLayout>);

pub type WeightLayout = m![AttentionWidth, Hidden];
pub type BiasLayout = m![AttentionWidth];

/// Strict source shapes, shared source rounding, then each part's rows in head order.
fn images(source: &Checkpoint, context: &mut Context<'_>) -> Result<[Image; 3], LoadError> {
    let mut children = Children::default();
    let weight = children.ask(context.field("weight", "weight", |cx| weights(source, cx)))?;
    let bias = children.ask(context.field("bias", "bias", |cx| biases(source, cx)))?;
    let ([qw, kw, vw], [qb, kb, vb]) = children.node(weight.zip(bias))?;
    Ok([(qw, qb), (kw, kb), (vw, vb)])
}

fn weights(
    source: &Checkpoint,
    context: &mut Context<'_>,
) -> Result<[HostTensor<bf16, WeightLayout>; 3], LoadError> {
    let (name, view) = context.tensor(source)?;
    let invalid = |reason: String| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    let shape = [3 * AttentionWidth::SIZE, Hidden::SIZE];
    if view.shape() != shape {
        let stored = view.shape();
        return Err(invalid(format!(
            "shape {stored:?}, the leaf holds {shape:?}"
        )));
    }
    let dtype = view.dtype();
    if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
        return Err(invalid(format!("stored as {dtype:?}, the leaf holds BF16")));
    }
    let src = view.data();
    let (src_row, dst_row) = (
        Hidden::SIZE * dtype.size(),
        Hidden::SIZE * size_of::<bf16>(),
    );
    let mut parts: [Vec<u8>; 3] = core::array::from_fn(|_| vec![0; AttentionWidth::SIZE * dst_row]);
    parts.par_iter_mut().enumerate().for_each(|(part, dst)| {
        for (from, to) in row_map(part) {
            crate::load::tensor::convert(
                &mut dst[to * dst_row..][..dst_row],
                &src[from * src_row..][..src_row],
                dtype,
                Dtype::BF16,
            );
        }
    });
    let wrap = |buf| {
        HostTensor::try_from(HostBuffer::from_vec(buf)).map_err(|error| invalid(error.to_string()))
    };
    let [query, key, value] = parts;
    Ok([wrap(query)?, wrap(key)?, wrap(value)?])
}

fn biases(
    source: &Checkpoint,
    context: &mut Context<'_>,
) -> Result<[HostTensor<f32, BiasLayout>; 3], LoadError> {
    let bias = rounded(source, context, &[3 * AttentionWidth::SIZE])?;
    Ok(core::array::from_fn(|part| {
        HostTensor::from_vec(split(&bias, part))
    }))
}

/// Source row `(head * 3 + part) * 64 + d` becomes `head * 64 + paired(d)` for Q/K.
/// Pairing places original `(d, d + 24)` across the halves of a 64-wide head; V stays unchanged.
fn row_map(part: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..Heads::SIZE).flat_map(move |head| {
        (0..HeadWidth::SIZE).map(move |d| {
            let paired = if part == 2 {
                d
            } else {
                Rotary::<HeadWidth, Rotated>::paired(d)
            };
            (
                (head * 3 + part) * HeadWidth::SIZE + d,
                head * HeadWidth::SIZE + paired,
            )
        })
    })
}

fn split(source: &[f32], part: usize) -> Vec<f32> {
    let mut rows = vec![0.0; AttentionWidth::SIZE];
    for (from, to) in row_map(part) {
        rows[to] = source[from];
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// QKV weight loading pairs Q/K rotary dimensions, preserves V order, and rejects bad inputs.
    #[test]
    fn weights_split_rotary_pairs_and_refuse_invalid_inputs() {
        let total_rows = 3 * AttentionWidth::SIZE;
        let last = Hidden::SIZE - 1;
        let row_values = |row: usize| -> [(usize, f32); 4] {
            [
                (0, (row & 0x3f) as f32 + 0.5),
                (1, ((row >> 6) & 0x7f) as f32 - 64.0),
                (2, 0.1_f32),
                (last, 0.125 + ((row % 15) as f32) * 0.25),
            ]
        };
        assert_ne!(
            Rotary::<HeadWidth, Rotated>::paired(Rotated::SIZE / 2),
            Rotated::SIZE / 2
        );

        for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let width = dtype.size();
            let mut raw = vec![0_u8; total_rows * Hidden::SIZE * width];
            for row in 0..total_rows {
                for (col, value) in row_values(row) {
                    let at = (row * Hidden::SIZE + col) * width;
                    match dtype {
                        Dtype::F32 => raw[at..][..4].copy_from_slice(&value.to_le_bytes()),
                        Dtype::F16 => raw[at..][..2]
                            .copy_from_slice(&half::f16::from_f32(value).to_le_bytes()),
                        Dtype::BF16 => raw[at..][..2]
                            .copy_from_slice(&half::bf16::from_f32(value).to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
            let mut source = Checkpoint::default();
            source
                .insert("weight", dtype, &[total_rows, Hidden::SIZE], raw)
                .unwrap();
            let mut context = Context::new(None);
            let parts = context
                .checkpoint(&source, |cx| {
                    cx.field("weight", "weight", |cx| weights(&source, cx))
                })
                .unwrap();
            for (part, host) in parts.into_iter().enumerate() {
                let actual = host.into_vec();
                for head in 0..Heads::SIZE {
                    for d in 0..HeadWidth::SIZE {
                        let paired = if part == 2 {
                            d
                        } else {
                            Rotary::<HeadWidth, Rotated>::paired(d)
                        };
                        let from = (head * 3 + part) * HeadWidth::SIZE + d;
                        let to = head * HeadWidth::SIZE + paired;
                        for (col, value) in row_values(from) {
                            let expected = match dtype {
                                Dtype::F16 => bf16::from_f32(half::f16::from_f32(value).to_f32()),
                                _ => bf16::from_f32(value),
                            };
                            assert_eq!(
                                actual[to * Hidden::SIZE + col].to_bits(),
                                expected.to_bits()
                            );
                        }
                        assert_eq!(actual[to * Hidden::SIZE + 3].to_bits(), 0);
                    }
                }
            }
        }

        let mut bad_shape = Checkpoint::default();
        bad_shape
            .insert(
                "weight",
                Dtype::BF16,
                &[AttentionWidth::SIZE, Hidden::SIZE],
                vec![0; AttentionWidth::SIZE * Hidden::SIZE * 2],
            )
            .unwrap();
        let mut context = Context::new(None);
        let err = context
            .checkpoint(&bad_shape, |cx| {
                cx.field("weight", "weight", |cx| weights(&bad_shape, cx))
            })
            .unwrap_err();
        assert!(matches!(err, LoadError::InvalidData { .. }), "{err:?}");

        let mut bad_dtype = Checkpoint::default();
        bad_dtype
            .insert(
                "weight",
                Dtype::I32,
                &[total_rows, Hidden::SIZE],
                vec![0; total_rows * Hidden::SIZE * 4],
            )
            .unwrap();
        let mut context = Context::new(None);
        let err = context
            .checkpoint(&bad_dtype, |cx| {
                cx.field("weight", "weight", |cx| weights(&bad_dtype, cx))
            })
            .unwrap_err();
        assert!(
            matches!(
                &err,
                LoadError::InvalidData { reason, .. }
                    if reason.contains("BF16") && !reason.contains("FP32")
            ),
            "{err:?}"
        );
    }
}
