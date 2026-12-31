//! Single-row BF16 projections that read the weight four output rows of each block at a time.

use super::Matrix;
use super::kernel::{Contraction, Tiling};
use crate::functional::linear::{Linear, linear};
use crate::primitives::order::Turned;
use crate::primitives::{Transport, contramap};
pub(super) use crate::tensor::layout::BroadcastClusters as Cluster;
use crate::tensor::{Chip, dm, prelude::*, view};
use std::marker::PhantomData;

pub(crate) type Vector<W, Chips = Chip> = HbmTensor<bf16, Chips, m![W]>;

pub(super) type Block<W> = m![W / 64];
pub(super) type Slices<I, O> = m![O / ({ Block<O> }), 1 # 2, I / (I / 2)];
pub(super) type Reduced<O> = m![O / ({ Block<O> }), 1 # 2, 1 # 2];
type Elements<O> = m![O % ({ Block<O> }) = 4];

/// The tiling of a one-row projection: each slice keeps half a row's inputs for four output rows
/// of its block; tile `at` is the four rows from row `at` of every block.
pub(super) struct OneRow<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> Tiling<I, O> for OneRow<I, O> {
    type Cluster = Cluster;
    type Slices = Slices<I, O>;
    type Rows = Elements<O>;
    type Inputs = m![I % (I / 2)];
    type Restorations = m![{ Elements<O> } / 4];
    type Restored = Elements<O>;

    fn stage<D: MaterializableScalar, X: M, K: M, E: M>(
        device: &mut Device,
        tensor: &HbmTensor<D, X, m![O, { K }]>,
        at: usize,
    ) -> DmTensor<D, X, Cluster, Slices<I, O>, E> {
        contramap::<DmTensor<D, X, Cluster, Slices<I, O>, E>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<
                m![O % ({ Block<O> })],
                4,
                m![O / ({ Block<O> }), { Elements<O> } # ({ Block<O> }), { K }],
                _,
            >(tensor.view(), at),
        )
    }
}

/// A row projects through its view, whatever the form of its weight.
impl<'x, 'w, 'b, I: AxisName, Chip: M, W, B> Linear for (&'x Vector<I, Chip>, &'w W, &'b B)
where
    (HbmTensorView<'x, bf16, Chip, m![I]>, &'w W, &'b B): Linear,
{
    type Output = <(HbmTensorView<'x, bf16, Chip, m![I]>, &'w W, &'b B) as Linear>::Output;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        linear(device, (input.view(), weight, bias))
    }
}

/// A row read as its heads in order.
impl<I, O, Heads, Head, Chip, W> Linear for (&HbmTensor<bf16, Chip, m![Heads, Head]>, &W, &())
where
    I: AxisName,
    O: AxisName,
    Heads: AxisName,
    Head: AxisName,
    Chip: M,
    W: Matrix<Chips = Chip, In = I, Out = O>,
{
    type Output = Vector<O, Chip>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Vector<O, Chip> {
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        let (input, weight, bias) = self;
        let input: HbmTensorView<'_, bf16, Chip, m![I]> = view::relabel(input.view());
        linear(device, (input, weight, bias))
    }
}

/// Project one contiguous BF16 input row; both widths must be positive multiples of 256.
impl<I: AxisName, O: AxisName, Chip: M, W: Matrix<Chips = Chip, In = I, Out = O>> Linear
    for (HbmTensorView<'_, bf16, Chip, m![I]>, &W, &())
{
    type Output = Vector<O, Chip>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Vector<O, Chip> {
        let (input, weight, ()) = self;
        const {
            assert!(
                I::SIZE > 0
                    && O::SIZE > 0
                    && I::SIZE.is_multiple_of(256)
                    && O::SIZE.is_multiple_of(256)
            )
        };
        let input = contramap::<
            DmTensor<bf16, Chip, Cluster, m![64, 1 # 2, I / (I / 2)], m![I % (I / 2)]>,
            { Transport::Tdma },
            (),
            _,
        >(device, input);
        let input: DmTensor<bf16, Chip, Cluster, Slices<I, O>, m![I % (I / 2)]> =
            view::relabel(input);
        let input: TrfTensor<bf16, Chip, Cluster, Slices<I, O>, m![1], m![1, I % (I / 2)]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                input.view(),
            );
        let mut output: DmTensor<bf16, Chip, Cluster, Reduced<O>, m![O % ({ Block<O> })]> = dm();
        for block in 0..(O::SIZE / 256) {
            let index = 4 * block;
            let tile = weight.tile::<OneRow<I, O>>(device, index);
            Contraction::<I, O>::contract_then::<
                Turned<m![1], Elements<O>>,
                Reduced<O>,
                m![1],
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
            >(
                &mut *device,
                (&tile, &input),
                |x| x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ Elements<O> }, 1]>(),
                view::tile::<m![O % ({ Block<O> })], 4, m![{ Elements<O> } #{!} ({ Block<O> })], _>(
                    output.view_mut(),
                    index,
                ),
            );
        }
        contramap::<Vector<O, Chip>, { Transport::Tdma }, (), _>(device, &output)
    }
}
