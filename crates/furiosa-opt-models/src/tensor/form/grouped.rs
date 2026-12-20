//! K-grouped BF16 coefficients for the register-resident row projection.

use core::borrow::Borrow;
use core::marker::PhantomData;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::specialize::contraction::{OUTPUT_BLOCK, PACKED_ROWS, RowConfig};
use crate::tensor::form::Weight;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

/// Coefficients grouped as 32 outputs by one K group of the 256-row tile.
pub type Layout<In, Out> = m![
    Out / { OUTPUT_BLOCK },
    In / ({ Symbol<Chunk<In, Out>> }),
    Out % { OUTPUT_BLOCK },
    In % ({ Symbol<Chunk<In, Out>> })
];

/// Features of one K group in the packed 256-row projection's weight.
#[derive(Clone, Debug)]
pub struct Chunk<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for Chunk<In, Out> {
    const NAME: Ident = Ident::new("RowChunk");
    const SIZE: usize = In::SIZE / RowConfig::new(In::SIZE, Out::SIZE, PACKED_ROWS).parts;
}

/// BF16 coefficients packed by output block and K group, held as `T`, owned or borrowed.
/// Checkpoint matrices retain their logical [Out, In] shape; packing preserves every BF16 bit.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(T))]
pub struct Grouped<
    In: AxisName,
    Out: AxisName,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, Layout<In, Out>>,
> {
    #[load(rename = "")]
    #[residency(transparent)]
    weight: T,
    shape: PhantomData<fn() -> (In, Out, Chips)>,
}

impl<In: AxisName, Out: AxisName, Chips: M, T> Grouped<In, Out, Chips, T> {
    /// Retain an already packed matrix without copying it.
    pub fn new(weight: Weight<Layout<In, Out>, Chips, T>) -> Self {
        Self {
            weight: weight.into_tensor(),
            shape: PhantomData,
        }
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, T> Grouped<In, Out, Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    /// The packed coefficients of this projection.
    pub fn tensor(&self) -> &HbmTensor<bf16, Chips, Layout<In, Out>> {
        self.weight.borrow()
    }
}

/// Strictly read an ordinary checkpoint matrix directly into the grouped layout.
impl<'a, In: AxisName, Out: AxisName, Chips: M + 'static, T> Load<&'a Checkpoint>
    for Grouped<In, Out, Chips, T>
where
    T: Load<HostTensor<bf16, Layout<In, Out>>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            if Checkpoint::splits::<Chips, m![Out, In]>() {
                return Err(LoadError::Unsupported {
                    name: cx.name(),
                    reason: "grouped checkpoint load cannot split Out or In across chips".into(),
                });
            }
            cx.compare(from)?;
            let host = from.host::<bf16, m![Out, In], Layout<In, Out>>(cx)?;
            T::load(cx, host).map(|weight| Self {
                weight,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, T>
    Load<HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>> for Grouped<In, Out, Chips, T>
where
    T: Load<HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]>>,
{
    fn load(
        context: &mut Context<'_>,
        host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
    ) -> Result<Self, LoadError> {
        T::load(context, pack::<In, Out, Chips>(host)).map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, T> Load<HostTensor<bf16, m![Out, In]>>
    for Grouped<In, Out, Chips, T>
where
    T: Load<HostTensor<bf16, Layout<In, Out>>>,
{
    fn load(
        context: &mut Context<'_>,
        host: HostTensor<bf16, m![Out, In]>,
    ) -> Result<Self, LoadError> {
        T::load(context, pack_replicated::<In, Out>(host)).map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }
}

/// Pack a converted matrix and write the held tensor's existing storage.
impl<'t, In: AxisName, Out: AxisName, Chips: M + 'static, T>
    Load<(
        &'t mut Grouped<In, Out, Chips, T>,
        HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
    )> for &'t mut Grouped<In, Out, Chips, T>
where
    for<'u> &'u mut T: Load<(
        &'u mut T,
        HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]>,
    )>,
{
    fn load(
        context: &mut Context<'_>,
        (into, host): (
            &'t mut Grouped<In, Out, Chips, T>,
            HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
        ),
    ) -> Result<Self, LoadError> {
        <&mut T as Load<_>>::load(context, (&mut into.weight, pack::<In, Out, Chips>(host)))?;
        Ok(into)
    }
}

/// Pack a replicated matrix and write the held tensor's existing storage.
impl<'t, In: AxisName, Out: AxisName, Chips: M + 'static, T>
    Load<(
        &'t mut Grouped<In, Out, Chips, T>,
        HostTensor<bf16, m![Out, In]>,
    )> for &'t mut Grouped<In, Out, Chips, T>
where
    for<'u> &'u mut T: Load<(&'u mut T, HostTensor<bf16, Layout<In, Out>>)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, host): (
            &'t mut Grouped<In, Out, Chips, T>,
            HostTensor<bf16, m![Out, In]>,
        ),
    ) -> Result<Self, LoadError> {
        <&mut T as Load<_>>::load(
            context,
            (&mut into.weight, pack_replicated::<In, Out>(host)),
        )?;
        Ok(into)
    }
}

/// Read a checkpoint update into the grouped layout and write the existing allocation.
impl<'t, 's, In: AxisName, Out: AxisName, Chips: M + 'static, T>
    Load<(&'t mut Grouped<In, Out, Chips, T>, &'s Checkpoint)>
    for &'t mut Grouped<In, Out, Chips, T>
where
    for<'u> &'u mut T: Load<(&'u mut T, HostTensor<bf16, Layout<In, Out>>)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Grouped<In, Out, Chips, T>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            if Checkpoint::splits::<Chips, m![Out, In]>() {
                return Err(LoadError::Unsupported {
                    name: cx.name(),
                    reason: "grouped checkpoint load cannot split Out or In across chips".into(),
                });
            }
            cx.rule(
                |cx| {
                    cx.compare(from)?;
                    from.host::<bf16, m![Out, In], Layout<In, Out>>(cx)
                },
                |cx, host| <&mut T as Load<_>>::load(cx, (&mut into.weight, host)).map(drop),
            )
        })?;
        Ok(into)
    }
}

/// Only the storage layout changes: all BF16 bit patterns survive packing.
pub(crate) fn pack<In: AxisName, Out: AxisName, Chips: M>(
    host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]> {
    pack_host::<In, Out, _, _>(host, Chips::SIZE)
}

fn pack_replicated<In: AxisName, Out: AxisName>(
    host: HostTensor<bf16, m![Out, In]>,
) -> HostTensor<bf16, Layout<In, Out>> {
    pack_host::<In, Out, _, _>(host, 1)
}

fn pack_host<In: AxisName, Out: AxisName, S: M, E: M>(
    host: HostTensor<bf16, S>,
    chips: usize,
) -> HostTensor<bf16, E> {
    const {
        assert!(
            Out::SIZE > 0
                && Out::SIZE.is_multiple_of(OUTPUT_BLOCK)
                && Chunk::<In, Out>::SIZE > 0
                && In::SIZE.is_multiple_of(Chunk::<In, Out>::SIZE)
        );
    }
    let src = host.into_buffer();
    let chunk = Chunk::<In, Out>::SIZE;
    let parts = In::SIZE / chunk;
    let blocks = Out::SIZE / OUTPUT_BLOCK;
    let width = size_of::<bf16>();
    let run = chunk * width;
    let row = In::SIZE * width;
    let block_bytes = OUTPUT_BLOCK * row;
    let chip_bytes = Out::SIZE * row;
    assert_eq!(src.len(), chips * chip_bytes);

    let mut dst = vec![0_u8; src.len()];
    dst.par_chunks_exact_mut(block_bytes)
        .enumerate()
        .for_each(|(idx, target)| {
            let chip = idx / blocks;
            let block = idx % blocks;
            let chip_src = &src[chip * chip_bytes..][..chip_bytes];
            for part in 0..parts {
                for r in 0..OUTPUT_BLOCK {
                    let from = (block * OUTPUT_BLOCK + r) * row + part * run;
                    let to = (part * OUTPUT_BLOCK + r) * run;
                    target[to..][..run].copy_from_slice(&chip_src[from..][..run]);
                }
            }
        });
    HostTensor::try_from(HostBuffer::from_vec(dst)).expect("layout preserves byte length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_preserves_coefficients_on_each_chip() {
        axes![In = 128, Out = 2048];
        type Chips = m![2];
        let original: Vec<bf16> = (0..2 * In::SIZE * Out::SIZE)
            .map(|i| bf16::from_bits(i.wrapping_mul(40503) as u16))
            .collect();
        let packed = pack::<In, Out, Chips>(HostTensor::from_vec(original.clone()));
        let packed =
            Tensor::<bf16, m![{ Chips }, { Layout<In, Out> }]>::from_vec(packed.into_vec());
        let restored = packed
            .transpose::<m![{ Chips }, { m![Out, In] }]>(false)
            .into_vec();
        assert!(
            original
                .iter()
                .zip(restored)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    /// Replicated grouped loads emit one packed copy and refuse chip mappings that split Out or In.
    #[test]
    fn replicated_load_packs_once_and_refuses_split_chips() {
        use crate::tensor::parallel::Shard;
        use safetensors::Dtype;

        struct Capture<E: M>(HostTensor<bf16, E>);

        impl<E: M> Load<HostTensor<bf16, E>> for Capture<E> {
            fn load(_: &mut Context<'_>, host: HostTensor<bf16, E>) -> Result<Self, LoadError> {
                Ok(Self(host))
            }
        }

        impl<'t, E: M> Load<(&'t mut Capture<E>, HostTensor<bf16, E>)> for &'t mut Capture<E> {
            fn load(
                _: &mut Context<'_>,
                (into, host): (&'t mut Capture<E>, HostTensor<bf16, E>),
            ) -> Result<Self, LoadError> {
                into.0 = host;
                Ok(into)
            }
        }

        axes![In = 128, Out = 2048];
        type Replicated = m![{ Symbol<Shard<2>> }];
        type Split = m![Out / { OUTPUT_BLOCK }];

        let original: Vec<bf16> = (0..In::SIZE * Out::SIZE)
            .map(|i| bf16::from_bits(i.wrapping_mul(40503) as u16))
            .collect();
        let expected: Vec<u16> = pack::<In, Out, m![2]>(HostTensor::from_vec(
            original
                .iter()
                .copied()
                .chain(original.iter().copied())
                .collect::<Vec<_>>(),
        ))
        .into_vec()[..original.len()]
            .iter()
            .map(|v| v.to_bits())
            .collect();

        let mut source = Checkpoint::default();
        source
            .insert(
                "weight",
                Dtype::BF16,
                &[Out::SIZE, In::SIZE],
                original
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect(),
            )
            .unwrap();

        let mut context = Context::new(None);
        let from_ckpt = context
            .checkpoint(&source, |cx| {
                cx.field("weight", "weight", |cx| {
                    Grouped::<In, Out, Replicated, Capture<Layout<In, Out>>>::load(cx, &source)
                })
            })
            .unwrap();
        let bits = |host: HostTensor<bf16, Layout<In, Out>>| -> Vec<u16> {
            host.into_vec().into_iter().map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(from_ckpt.weight.0), expected);

        let from_host = Grouped::<In, Out, Replicated, Capture<Layout<In, Out>>>::load(
            &mut context,
            HostTensor::<bf16, m![Out, In]>::from_vec(original.clone()),
        )
        .unwrap();
        assert_eq!(bits(from_host.weight.0), expected);

        let updated: Vec<bf16> = original
            .iter()
            .map(|v| bf16::from_bits(v.to_bits() ^ 0x00ff))
            .collect();
        let expected_updated: Vec<u16> =
            pack::<In, Out, m![1]>(HostTensor::from_vec(updated.clone()))
                .into_vec()
                .into_iter()
                .map(|v| v.to_bits())
                .collect();
        let mut from_host = Grouped::<In, Out, Replicated, Capture<Layout<In, Out>>>::load(
            &mut context,
            HostTensor::<bf16, m![Out, In]>::from_vec(original),
        )
        .unwrap();
        <&mut Grouped<In, Out, Replicated, Capture<Layout<In, Out>>> as Load<_>>::load(
            &mut context,
            (
                &mut from_host,
                HostTensor::<bf16, m![Out, In]>::from_vec(updated),
            ),
        )
        .unwrap();
        assert_eq!(bits(from_host.weight.0), expected_updated);

        let mut split_context = Context::new(None);
        let rejected = split_context.checkpoint(&source, |cx| {
            cx.field("weight", "weight", |cx| {
                Grouped::<In, Out, Split, Capture<Layout<In, Out>>>::load(cx, &source)
            })
        });
        assert!(matches!(rejected, Err(LoadError::Unsupported { .. })));

        let mut split_grouped = Grouped::<In, Out, Split, Capture<Layout<In, Out>>> {
            weight: Capture(HostTensor::from_vec(vec![
                bf16::from_bits(0);
                In::SIZE * Out::SIZE
            ])),
            shape: PhantomData,
        };
        let mut split_update_context = Context::new(None);
        let rejected_update = split_update_context.checkpoint(&source, |cx| {
            cx.field("weight", "weight", |cx| {
                <&mut Grouped<In, Out, Split, Capture<Layout<In, Out>>> as Load<_>>::load(
                    cx,
                    (&mut split_grouped, &source),
                )
            })
        });
        assert!(matches!(
            rejected_update,
            Err(LoadError::Unsupported { .. })
        ));
    }
}
