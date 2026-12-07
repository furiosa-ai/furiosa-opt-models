//! K-grouped BF16 coefficients for the register-resident row projection.

use core::borrow::Borrow;
use core::marker::PhantomData;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::form::Weight;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;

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
    let copy = move |start: usize, out: &mut [u8]| {
        for (offset, target) in out.chunks_exact_mut(block_bytes).enumerate() {
            let idx = start + offset;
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
        }
    };

    let total_blocks = chips * blocks;
    let threads = if src.len() >= 1 << 20 && total_blocks >= 2 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(16)
            .min(total_blocks)
    } else {
        1
    };
    if threads <= 1 {
        copy(0, &mut dst);
        return dst;
    }

    let per_thread = total_blocks.div_ceil(threads);
    std::thread::scope(|scope| {
        for (worker, slice) in dst.chunks_mut(per_thread * block_bytes).enumerate() {
            let start = worker * per_thread;
            scope.spawn(move || copy(start, slice));
        }
    });
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::parallel::Shard;
    use safetensors::Dtype;

    struct Captured {
        bytes: Vec<u8>,
        elements: usize,
    }

    impl<E: M> Load<HostTensor<bf16, E>> for Captured {
        fn load(_: &mut Context<'_>, host: HostTensor<bf16, E>) -> Result<Self, LoadError> {
            Ok(Self {
                bytes: host.into_buffer().to_vec(),
                elements: E::SIZE,
            })
        }
    }

    impl<'t, E: M> Load<(&'t mut Captured, HostTensor<bf16, E>)> for &'t mut Captured {
        fn load(
            _: &mut Context<'_>,
            (into, host): (&'t mut Captured, HostTensor<bf16, E>),
        ) -> Result<Self, LoadError> {
            into.bytes = host.into_buffer().to_vec();
            into.elements = E::SIZE;
            Ok(into)
        }
    }

    fn pattern(len: usize, seed: usize) -> Vec<bf16> {
        (0..len)
            .map(|i| bf16::from_bits(i.wrapping_mul(40503).wrapping_add(seed) as u16))
            .collect()
    }

    /// Packing and its inverse preserve every BF16 bit pattern on each chip.
    #[test]
    fn packing_preserves_coefficients_on_each_chip() {
        axes![In = 128, Out = 2048];
        type Chips = m![2];
        let original = pattern(2 * In::SIZE * Out::SIZE, 0);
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

    /// Packing matches `Tensor::transpose` bit-for-bit on both serial and parallel paths.
    #[test]
    fn pack_matches_transpose() {
        axes![In = 128, Small = 512, Large = 2048];

        let small = pattern(In::SIZE * Small::SIZE, 7);
        let packed = pack::<In, Small, m![1]>(HostTensor::from_vec(small.clone()));
        let reference = Tensor::<bf16, m![{ m![1] }, { m![Small, In] }]>::from_vec(small)
            .transpose::<m![{ m![1] }, { Layout<In, Small> }]>(false)
            .into_vec();
        assert_eq!(&*packed.into_buffer(), bf16::to_buf(&reference).as_slice());

        let large = pattern(2 * In::SIZE * Large::SIZE, 19);
        let packed = pack::<In, Large, m![2]>(HostTensor::from_vec(large.clone()));
        let reference = Tensor::<bf16, m![{ m![2] }, { m![Large, In] }]>::from_vec(large)
            .transpose::<m![{ m![2] }, { Layout<In, Large> }]>(false)
            .into_vec();
        assert_eq!(&*packed.into_buffer(), bf16::to_buf(&reference).as_slice());
    }

    /// Checkpoint and replicated host loads deliver one packed copy and reject split axes.
    #[test]
    fn loads_replicated_once() {
        axes![In = 128, Out = 512];
        type Replicated = m![{ Symbol<Shard<4>> }];

        let original = pattern(Out::SIZE * In::SIZE, 3);
        let expected = bf16::to_buf(
            &Tensor::<bf16, m![Out, In]>::from_vec(original.clone())
                .transpose::<Layout<In, Out>>(false)
                .into_vec(),
        );
        let mut source = Checkpoint::default();
        source
            .insert(
                "weight",
                Dtype::BF16,
                &[Out::SIZE, In::SIZE],
                bf16::to_buf(&original),
            )
            .unwrap();

        let mut multi = Context::new(None)
            .field("weight", "weight", |cx| {
                Grouped::<In, Out, Replicated, Captured>::load(cx, &source)
            })
            .unwrap();
        assert_eq!(multi.weight.elements, Out::SIZE * In::SIZE);
        assert_eq!(multi.weight.bytes, expected);

        let single = Context::new(None)
            .field("weight", "weight", |cx| {
                Grouped::<In, Out, m![1], Captured>::load(cx, &source)
            })
            .unwrap();
        assert_eq!(single.weight.elements, Out::SIZE * In::SIZE);
        assert_eq!(single.weight.bytes, expected);

        let updated = pattern(Out::SIZE * In::SIZE, 101);
        let next_bytes = bf16::to_buf(
            &Tensor::<bf16, m![Out, In]>::from_vec(updated.clone())
                .transpose::<Layout<In, Out>>(false)
                .into_vec(),
        );
        let mut next = Checkpoint::default();
        next.insert(
            "weight",
            Dtype::BF16,
            &[Out::SIZE, In::SIZE],
            bf16::to_buf(&updated),
        )
        .unwrap();
        Context::new(None)
            .field("weight", "weight", |cx| {
                <&mut Grouped<In, Out, Replicated, Captured> as Load<_>>::load(
                    cx,
                    (&mut multi, &next),
                )
            })
            .unwrap();
        assert_eq!(multi.weight.elements, Out::SIZE * In::SIZE);
        assert_eq!(multi.weight.bytes, next_bytes);

        let mut host = Grouped::<In, Out, Replicated, Captured>::load(
            &mut Context::new(None),
            HostTensor::<bf16, m![Out, In]>::from_vec(original),
        )
        .unwrap();
        assert_eq!(host.weight.elements, Out::SIZE * In::SIZE);
        assert_eq!(host.weight.bytes, expected);

        <&mut Grouped<In, Out, Replicated, Captured> as Load<_>>::load(
            &mut Context::new(None),
            (
                &mut host,
                HostTensor::<bf16, m![Out, In]>::from_vec(updated),
            ),
        )
        .unwrap();
        assert_eq!(host.weight.elements, Out::SIZE * In::SIZE);
        assert_eq!(host.weight.bytes, next_bytes);

        let sharded = Context::new(None).field("weight", "weight", |cx| {
            Grouped::<In, Out, m![Out / 2], Captured>::load(cx, &source)
        });
        assert!(matches!(sharded, Err(LoadError::Unsupported { .. })));
    }
}
