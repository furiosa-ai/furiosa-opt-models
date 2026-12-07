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
        return Err(invalid(format!(
            "stored as {dtype:?}, the leaf holds FP32 values"
        )));
    }
    let src = view.data();
    let (src_row, dst_row) = (
        Hidden::SIZE * dtype.size(),
        Hidden::SIZE * size_of::<bf16>(),
    );
    let mut parts: [Vec<u8>; 3] = core::array::from_fn(|_| vec![0; AttentionWidth::SIZE * dst_row]);
    let write_row = |dst: &mut [u8], src: &[u8]| match dtype {
        Dtype::BF16 => dst.copy_from_slice(src),
        Dtype::F32 => {
            for (out, &inp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                *out = bf16::from_f32(f32::from_le_bytes(inp))
                    .to_bits()
                    .to_le_bytes();
            }
        }
        Dtype::F16 => {
            for (out, &inp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                let value = half::f16::from_le_bytes(inp).to_f32();
                *out = bf16::from_f32(value).to_bits().to_le_bytes();
            }
        }
        _ => unreachable!("float dtype admitted above"),
    };
    std::thread::scope(|scope| {
        for (part, dst) in parts.iter_mut().enumerate() {
            scope.spawn(move || {
                for head in 0..Heads::SIZE {
                    for d in 0..HeadWidth::SIZE {
                        let paired = if part == 2 {
                            d
                        } else {
                            Rotary::<HeadWidth, Rotated>::paired(d)
                        };
                        let from = (head * 3 + part) * HeadWidth::SIZE + d;
                        let to = head * HeadWidth::SIZE + paired;
                        write_row(
                            &mut dst[to * dst_row..][..dst_row],
                            &src[from * src_row..][..src_row],
                        );
                    }
                }
            });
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
        HostTensor::from_vec(split(&bias, part, 1))
    }))
}

/// Source row `(head * 3 + part) * 64 + d` becomes `head * 64 + paired(d)` for Q/K.
/// Pairing places original `(d, d + 24)` across the halves of a 64-wide head; V stays unchanged.
fn split(source: &[f32], part: usize, columns: usize) -> Vec<f32> {
    let mut rows = vec![0.0; AttentionWidth::SIZE * columns];
    for head in 0..Heads::SIZE {
        for d in 0..HeadWidth::SIZE {
            let paired = if part == 2 {
                d
            } else {
                Rotary::<HeadWidth, Rotated>::paired(d)
            };
            let from = ((head * 3 + part) * HeadWidth::SIZE + d) * columns;
            let to = (head * HeadWidth::SIZE + paired) * columns;
            rows[to..][..columns].copy_from_slice(&source[from..][..columns]);
        }
    }
    rows
}
