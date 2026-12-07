//! K-grouped BF16 coefficients for the register-resident row projection.

use core::borrow::Borrow;
use core::marker::PhantomData;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::form::Weight;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

/// Coefficients grouped as 32 outputs by one K group of the 256-row tile.
pub type Layout<In, Out> = m![
    Out / 32,
    In / ({ Symbol<Chunk<In, Out>> }),
    Out % 32,
    In % ({ Symbol<Chunk<In, Out>> })
];

/// Features of one K group in the packed 256-row projection's weight.
#[derive(Clone, Debug)]
pub struct Chunk<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for Chunk<In, Out> {
    const NAME: Ident = Ident::new("RowChunk");
    const SIZE: usize =
        In::SIZE / crate::specialize::contraction::RowConfig::new(In::SIZE, Out::SIZE, 256).parts;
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
    T: Load<HostTensor<bf16, Layout<In, Out>>>
        + Load<HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.compare(from)?;
            let weight = match Checkpoint::splits::<Chips, m![Out, In]>() {
                true => {
                    let host =
                        from.host::<bf16, m![Out, In], m![{ Chips }, { Layout<In, Out> }]>(cx)?;
                    T::load(cx, host)?
                }
                false => {
                    let host = from.host::<bf16, m![Out, In], Layout<In, Out>>(cx)?;
                    T::load(cx, host)?
                }
            };
            Ok(Self {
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
        let packed =
            HostTensor::<bf16, Layout<In, Out>>::try_from(HostBuffer::from_vec(pack_bytes::<
                In,
                Out,
            >(
                &host.into_buffer(),
                1,
            )))
            .expect("layout preserves byte length");
        T::load(context, packed).map(|weight| Self {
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
        let packed =
            HostTensor::<bf16, Layout<In, Out>>::try_from(HostBuffer::from_vec(pack_bytes::<
                In,
                Out,
            >(
                &host.into_buffer(),
                1,
            )))
            .expect("layout preserves byte length");
        <&mut T as Load<_>>::load(context, (&mut into.weight, packed))?;
        Ok(into)
    }
}

/// Read a checkpoint update into the grouped layout and write the existing allocation.
impl<'t, 's, In: AxisName, Out: AxisName, Chips: M + 'static, T>
    Load<(&'t mut Grouped<In, Out, Chips, T>, &'s Checkpoint)>
    for &'t mut Grouped<In, Out, Chips, T>
where
    for<'u> &'u mut T: Load<(&'u mut T, HostTensor<bf16, Layout<In, Out>>)>
        + Load<(
            &'u mut T,
            HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]>,
        )>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Grouped<In, Out, Chips, T>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            match Checkpoint::splits::<Chips, m![Out, In]>() {
                true => cx.rule(
                    |cx| {
                        cx.compare(from)?;
                        from.host::<bf16, m![Out, In], m![{ Chips }, { Layout<In, Out> }]>(cx)
                    },
                    |cx, host| <&mut T as Load<_>>::load(cx, (&mut into.weight, host)).map(drop),
                ),
                false => cx.rule(
                    |cx| {
                        cx.compare(from)?;
                        from.host::<bf16, m![Out, In], Layout<In, Out>>(cx)
                    },
                    |cx, host| <&mut T as Load<_>>::load(cx, (&mut into.weight, host)).map(drop),
                ),
            }
        })?;
        Ok(into)
    }
}

/// Only the storage layout changes: all BF16 bit patterns survive packing.
pub(crate) fn pack<In: AxisName, Out: AxisName, Chips: M>(
    host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]> {
    HostTensor::try_from(HostBuffer::from_vec(pack_bytes::<In, Out>(
        &host.into_buffer(),
        Chips::SIZE,
    )))
    .expect("layout preserves byte length")
}

fn pack_bytes<In: AxisName, Out: AxisName>(src: &[u8], chips: usize) -> Vec<u8> {
    const {
        assert!(
            Out::SIZE > 0
                && Out::SIZE.is_multiple_of(32)
                && Chunk::<In, Out>::SIZE > 0
                && In::SIZE.is_multiple_of(Chunk::<In, Out>::SIZE)
        );
    }
    let chunk = Chunk::<In, Out>::SIZE;
    let parts = In::SIZE / chunk;
    let blocks = Out::SIZE / 32;
    let width = size_of::<bf16>();
    let run = chunk * width;
    let row = In::SIZE * width;
    let block_bytes = 32 * row;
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
                for r in 0..32 {
                    let from = (block * 32 + r) * row + part * run;
                    let to = (part * 32 + r) * run;
                    target[to..][..run].copy_from_slice(&chip_src[from..][..run]);
                }
            }
        });
    dst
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
}
