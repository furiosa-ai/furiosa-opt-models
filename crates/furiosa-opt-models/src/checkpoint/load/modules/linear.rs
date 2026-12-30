//! Weights of linear projections: ordinary ones, those packed in groups, and those split over chips.

use std::marker::PhantomData;

use furiosa_opt_kernels::kernels::linear::grouped::{self, Chunk, Grouped};
use furiosa_opt_kernels::kernels::linear::sharded::Sharded;
use furiosa_opt_kernels::modules::linear::{Affine, Linear};
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use crate::Error;
use crate::checkpoint::load::{HostReader, Layers, RawReader, Target};
use crate::checkpoint::{Load, Loader, Reader};
use crate::tensor::TensorView;

const GROUPED_OUTPUT_BLOCK: usize = 32;

impl<S: M, Chips: M, T: Target<RawReader<bf16>>> Target<RawReader<bf16>>
    for Parameter<S, Chips, T>
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<RawReader<bf16>>) -> Self {
        Self::new(T::fill(layers))
    }
}

impl<S: M, Chips: M, E: M + 'static, T: Target<HostReader<bf16, E>>> Target<HostReader<bf16, E>>
    for Parameter<S, Chips, T>
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<HostReader<bf16, E>>) -> Self {
        Self::new(T::fill(layers))
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, V, T: Target<V>> Target<V>
    for Linear<In, Out, Chips, T>
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<V>) -> Self {
        Self {
            affine: Affine::new(T::fill(layers), ()),
            shape: PhantomData,
        }
    }
}

// grouped

/// Packs a chip-major `[Out, In]` BF16 matrix into K-grouped output blocks, preserving every bit.
fn pack_grouped<In: AxisName, Out: AxisName, Chips: M>(
    host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]> {
    pack_host::<In, Out, _, _>(host, Chips::SIZE)
}

/// Packs a replicated `[Out, In]` BF16 matrix into K-grouped output blocks.
fn pack_replicated<In: AxisName, Out: AxisName>(
    host: HostTensor<bf16, m![Out, In]>,
) -> HostTensor<bf16, grouped::Layout<In, Out>> {
    pack_host::<In, Out, _, _>(host, 1)
}

fn pack_host<In: AxisName, Out: AxisName, S: M, E: M>(
    host: HostTensor<bf16, S>,
    chips: usize,
) -> HostTensor<bf16, E> {
    const {
        assert!(
            Out::SIZE > 0
                && Out::SIZE.is_multiple_of(GROUPED_OUTPUT_BLOCK)
                && Chunk::<In, Out>::SIZE > 0
                && In::SIZE.is_multiple_of(Chunk::<In, Out>::SIZE)
        );
    }
    let src = host.into_buffer();
    let chunk = Chunk::<In, Out>::SIZE;
    let parts = In::SIZE / chunk;
    let blocks = Out::SIZE / GROUPED_OUTPUT_BLOCK;
    let width = size_of::<bf16>();
    let run = chunk * width;
    let row = In::SIZE * width;
    let block_bytes = GROUPED_OUTPUT_BLOCK * row;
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
                for r in 0..GROUPED_OUTPUT_BLOCK {
                    let from = (block * GROUPED_OUTPUT_BLOCK + r) * row + part * run;
                    let to = (part * GROUPED_OUTPUT_BLOCK + r) * run;
                    target[to..][..run].copy_from_slice(&chip_src[from..][..run]);
                }
            }
        });
    HostTensor::try_from(HostBuffer::from_vec(dst)).expect("layout preserves byte length")
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory>
    Target<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>> for Grouped<In, Out, Chips, X>
where
    X::Tensor<bf16, Chips, grouped::Layout<In, Out>>:
        Target<HostReader<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<bf16, Chips, grouped::Layout<In, Out>> as Target<
            HostReader<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]>,
        >>::depth()
    }

    fn fill(layers: Layers<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>>) -> Self {
        let packed = layers.map(|host| host.map(pack_grouped::<In, Out, Chips>));
        Self {
            weight: <X::Tensor<bf16, Chips, grouped::Layout<In, Out>> as Target<_>>::fill(packed),
            shape: PhantomData,
        }
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory>
    Target<HostReader<bf16, m![Out, In]>> for Grouped<In, Out, Chips, X>
where
    X::Tensor<bf16, Chips, grouped::Layout<In, Out>>:
        Target<HostReader<bf16, grouped::Layout<In, Out>>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<bf16, Chips, grouped::Layout<In, Out>> as Target<
            HostReader<bf16, grouped::Layout<In, Out>>,
        >>::depth()
    }

    fn fill(layers: Layers<HostReader<bf16, m![Out, In]>>) -> Self {
        let packed = layers.map(|host| host.map(pack_replicated::<In, Out>));
        Self {
            weight: <X::Tensor<bf16, Chips, grouped::Layout<In, Out>> as Target<_>>::fill(packed),
            shape: PhantomData,
        }
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory> Load for Grouped<In, Out, Chips, X>
where
    X::Tensor<bf16, Chips, grouped::Layout<In, Out>>:
        Target<HostReader<bf16, grouped::Layout<In, Out>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            if TensorView::splits::<Chips, m![Out, In]>() {
                return Err(Error::Unsupported {
                    name: l.name(),
                    reason: "grouped checkpoint load cannot split Out or In across chips".into(),
                });
            }
            let weight = l.leaf(|l| l.host::<bf16, m![Out, In], grouped::Layout<In, Out>>())?;
            Ok(Self {
                weight,
                shape: PhantomData,
            })
        })
    }
}

// sharded

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static, X: Memory> Load
    for Sharded<In, Out, WI, WO, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Target<HostReader<bf16, m![{ C }, { m![Out, In] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const {
            assert!(C::SIZE > 0 && In::SIZE > 0 && Out::SIZE > 0);
            assert!(
                (WI::SIZE == In::SIZE && WO::SIZE == Out::SIZE * C::SIZE)
                    || (WO::SIZE == Out::SIZE && WI::SIZE == In::SIZE * C::SIZE)
            );
        }
        loader.strict(|l| {
            let tensor = l.leaf::<HostReader<bf16, m![{ C }, { m![Out, In] }]>, _>(|l| {
                let name = l.name();
                let layout = if const { WI::SIZE == In::SIZE } {
                    type ByOutput<WO, Out, WI> =
                        m![WO / ({ Symbol<Out> }), WO % ({ Symbol<Out> }), WI];
                    ByOutput::<WO, Out, WI>::to_value()
                } else {
                    type ByInput<WI, In, WO> = m![WI / ({ Symbol<In> }), WO, WI % ({ Symbol<In> })];
                    ByInput::<WI, In, WO>::to_value()
                };
                let image = l.image::<bf16>(<m![WO, WI]>::to_value(), layout)?;
                Ok(Reader::new(move || TensorView::typed(image.read()?, &name)))
            })?;
            Ok(Self {
                tensor,
                shape: PhantomData,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each chip's grouped blocks, transposed back by the tensor library, hold its stored bits.
    #[test]
    fn packing_preserves_coefficients_on_each_chip() {
        axes![In = 128, Out = 2048];
        type Chips = m![2];
        let original: Vec<bf16> = (0..2 * In::SIZE * Out::SIZE)
            .map(|i| bf16::from_bits(i.wrapping_mul(40503) as u16))
            .collect();
        let packed = pack_grouped::<In, Out, Chips>(HostTensor::from_vec(original.clone()));
        let packed = Tensor::<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]>::from_vec(
            packed.into_vec(),
        );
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
