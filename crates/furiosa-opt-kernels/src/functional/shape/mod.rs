//! Tensors under other axes: reshaped, split into columns, or renamed where they hold copies.

use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, prelude::*, view};
use std::marker::PhantomData;

pub mod packed;

/// What holds the elements of `Out` under other axes: [`reshape`].
pub trait Reshape<Out> {
    fn forward(self, device: &mut Device) -> Out;
}

/// Rows of several tensors and where they go in one: [`cat`].
pub trait Cat {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// An axis of `A` then `B`.
#[derive(Clone, Debug)]
pub struct Sum<A, B>(PhantomData<(A, B)>);

impl<A: AxisName, B: AxisName> AxisName for Sum<A, B> {
    const NAME: Ident = Ident::new("Sum");
    const SIZE: usize = A::SIZE + B::SIZE;
}

/// How many `T`-row tiles `R` rows hold.
#[derive(Clone, Debug)]
pub struct Tiles<R, T>(PhantomData<(R, T)>);

impl<R: AxisName, T: AxisName> AxisName for Tiles<R, T> {
    const NAME: Ident = Ident::new("Tiles");
    const SIZE: usize = R::SIZE / T::SIZE;
}

/// `N` consecutive rows, as one copy moves them.
#[derive(Clone, Debug)]
pub struct Run<const N: usize>;

impl<const N: usize> AxisName for Run<N> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = N;
}

/// The same data-memory cells under other axis names.
impl<D, SP, SC, SS, SE, DP, DC, DS, DE> Reshape<DmTensor<D, DP, DC, DS, DE>>
    for DmTensor<D, SP, SC, SS, SE>
where
    D: Scalar,
    SP: M,
    SC: M,
    SS: Cells,
    SE: Cells,
    DP: M,
    DC: M,
    DS: Cells,
    DE: Cells,
{
    #[inline(always)]
    fn forward(self, _: &mut Device) -> DmTensor<D, DP, DC, DS, DE> {
        let input = self;
        view::relabel(input)
    }
}

/// The same HBM cells under other axis names.
impl<D: Scalar, P: M, Input: Cells, Output: Cells> Reshape<HbmTensor<D, P, Output>>
    for HbmTensor<D, P, Input>
{
    #[inline(always)]
    fn forward(self, _: &mut Device) -> HbmTensor<D, P, Output> {
        let input = self;
        view::relabel(input)
    }
}

/// A copy of `input` under other axis names.
impl<D: MaterializableScalar, P: M, Input: Cells, Output: Cells> Reshape<HbmTensor<D, P, Output>>
    for &HbmTensor<D, P, Input>
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<D, P, Output> {
        let input = self;
        let mut output = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<HbmTensorView<_, P, Output>, _>(input.view()),
                output.view_mut(),
            ),
        );
        output
    }
}

/// Split `[R, Total]` along columns into `([R, A], [R, B])` in `Unit`-wide tiles (`A + B == Total`).
impl<
    D: MaterializableScalar,
    C: M,
    R: AxisName,
    Total: AxisName,
    A: AxisName,
    B: AxisName,
    Unit: AxisName,
> Reshape<(HbmTensor<D, C, m![R, A]>, HbmTensor<D, C, m![R, B]>)>
    for (&HbmTensor<D, C, m![R, Total]>, PhantomData<Unit>)
{
    #[inline(always)]
    fn forward(
        self,
        device: &mut Device,
    ) -> (HbmTensor<D, C, m![R, A]>, HbmTensor<D, C, m![R, B]>) {
        const {
            assert!(A::SIZE + B::SIZE == Total::SIZE);
            assert!(
                Unit::SIZE > 0
                    && A::SIZE.is_multiple_of(Unit::SIZE)
                    && B::SIZE.is_multiple_of(Unit::SIZE)
            );
        };
        let (input, _) = self;
        let src = view::relabel::<
            HbmTensorView<'_, D, C, m![R, Total / ({ Symbol<Unit> }), Total % ({ Symbol<Unit> })]>,
            _,
        >(input.view());
        let mut left: HbmTensor<D, C, m![R, A / ({ Symbol<Unit> }), A % ({ Symbol<Unit> })]> =
            hbm();
        let mut right: HbmTensor<D, C, m![R, B / ({ Symbol<Unit> }), B % ({ Symbol<Unit> })]> =
            hbm();
        for tile in 0..A::SIZE / Unit::SIZE {
            let src_tile = view::tile::<
                m![Total / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })),
                    Total % ({ Symbol<Unit> })
                ],
                _,
            >(src.clone(), tile);
            let dst_tile = view::tile::<
                m![A / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    A / ({ Symbol<Unit> }) = 1 #{!} (A / ({ Symbol<Unit> })),
                    A % ({ Symbol<Unit> })
                ],
                _,
            >(left.view_mut(), tile);
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    view::relabel::<
                        HbmTensorView<
                            '_,
                            D,
                            C,
                            m![R, Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(src_tile),
                    view::relabel::<
                        HbmTensorViewMut<
                            '_,
                            D,
                            C,
                            m![R, A / ({ Symbol<Unit> }) = 1 #{!} (A / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(dst_tile),
                ),
            );
        }
        let offset = const { A::SIZE / Unit::SIZE };
        for tile in 0..B::SIZE / Unit::SIZE {
            let src_tile = view::tile::<
                m![Total / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })),
                    Total % ({ Symbol<Unit> })
                ],
                _,
            >(src.clone(), offset + tile);
            let dst_tile = view::tile::<
                m![B / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    B / ({ Symbol<Unit> }) = 1 #{!} (B / ({ Symbol<Unit> })),
                    B % ({ Symbol<Unit> })
                ],
                _,
            >(right.view_mut(), tile);
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    view::relabel::<
                        HbmTensorView<
                            '_,
                            D,
                            C,
                            m![R, Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(src_tile),
                    view::relabel::<
                        HbmTensorViewMut<
                            '_,
                            D,
                            C,
                            m![R, B / ({ Symbol<Unit> }) = 1 #{!} (B / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(dst_tile),
                ),
            );
        }
        (view::relabel(left), view::relabel(right))
    }
}

/// Extract scalar element `index` from a 1D tensor `[N]` into `[1]`.
impl<D: MaterializableScalar, C: M, N: AxisName> Reshape<HbmTensor<D, C, m![1]>>
    for (&HbmTensor<D, C, m![N]>, usize)
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<D, C, m![1]> {
        let (input, index) = self;
        let mut out: HbmTensor<D, C, m![1]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![N], 1, m![N = 1 # N], _>(input.view(), index),
                out.view_mut(),
            ),
        );
        out
    }
}

/// Split 1D `[Total]` into `([A], [B])` in `Unit`-wide tiles (`A + B == Total`).
impl<D: MaterializableScalar, C: M, Total: AxisName, A: AxisName, B: AxisName, Unit: AxisName>
    Reshape<(HbmTensor<D, C, m![A]>, HbmTensor<D, C, m![B]>)>
    for (&HbmTensor<D, C, m![Total]>, PhantomData<Unit>)
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> (HbmTensor<D, C, m![A]>, HbmTensor<D, C, m![B]>) {
        const {
            assert!(A::SIZE + B::SIZE == Total::SIZE);
            assert!(
                Unit::SIZE > 0
                    && A::SIZE.is_multiple_of(Unit::SIZE)
                    && B::SIZE.is_multiple_of(Unit::SIZE)
            );
        };
        let (input, _) = self;
        let src = view::relabel::<
            HbmTensorView<'_, D, C, m![Total / ({ Symbol<Unit> }), Total % ({ Symbol<Unit> })]>,
            _,
        >(input.view());
        let mut left: HbmTensor<D, C, m![A / ({ Symbol<Unit> }), A % ({ Symbol<Unit> })]> = hbm();
        let mut right: HbmTensor<D, C, m![B / ({ Symbol<Unit> }), B % ({ Symbol<Unit> })]> = hbm();
        for tile in 0..A::SIZE / Unit::SIZE {
            let src_tile = view::tile::<
                m![Total / ({ Symbol<Unit> })],
                1,
                m![
                    Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })),
                    Total % ({ Symbol<Unit> })
                ],
                _,
            >(src.clone(), tile);
            let dst_tile = view::tile::<
                m![A / ({ Symbol<Unit> })],
                1,
                m![
                    A / ({ Symbol<Unit> }) = 1 #{!} (A / ({ Symbol<Unit> })),
                    A % ({ Symbol<Unit> })
                ],
                _,
            >(left.view_mut(), tile);
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    view::relabel::<
                        HbmTensorView<
                            '_,
                            D,
                            C,
                            m![Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(src_tile),
                    view::relabel::<
                        HbmTensorViewMut<
                            '_,
                            D,
                            C,
                            m![A / ({ Symbol<Unit> }) = 1 #{!} (A / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(dst_tile),
                ),
            );
        }
        let offset = const { A::SIZE / Unit::SIZE };
        for tile in 0..B::SIZE / Unit::SIZE {
            let src_tile = view::tile::<
                m![Total / ({ Symbol<Unit> })],
                1,
                m![
                    Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })),
                    Total % ({ Symbol<Unit> })
                ],
                _,
            >(src.clone(), offset + tile);
            let dst_tile = view::tile::<
                m![B / ({ Symbol<Unit> })],
                1,
                m![
                    B / ({ Symbol<Unit> }) = 1 #{!} (B / ({ Symbol<Unit> })),
                    B % ({ Symbol<Unit> })
                ],
                _,
            >(right.view_mut(), tile);
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    view::relabel::<
                        HbmTensorView<
                            '_,
                            D,
                            C,
                            m![Total / ({ Symbol<Unit> }) = 1 # (Total / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(src_tile),
                    view::relabel::<
                        HbmTensorViewMut<
                            '_,
                            D,
                            C,
                            m![B / ({ Symbol<Unit> }) = 1 #{!} (B / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(dst_tile),
                ),
            );
        }
        (view::relabel(left), view::relabel(right))
    }
}

/// Concatenate `([R, A], [R, B])` along columns into `[R, Total]` in `Unit`-wide tiles.
impl<
    D: MaterializableScalar,
    C: M,
    R: AxisName,
    A: AxisName,
    B: AxisName,
    Total: AxisName,
    Unit: AxisName,
> Cat
    for (
        &HbmTensor<D, C, m![R, A]>,
        &HbmTensor<D, C, m![R, B]>,
        PhantomData<(Total, Unit)>,
    )
{
    type Output = HbmTensor<D, C, m![R, Total]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(A::SIZE + B::SIZE == Total::SIZE);
            assert!(
                Unit::SIZE > 0
                    && A::SIZE.is_multiple_of(Unit::SIZE)
                    && B::SIZE.is_multiple_of(Unit::SIZE)
            );
        };
        let (left, right, _) = self;
        let l = view::relabel::<
            HbmTensorView<'_, D, C, m![R, A / ({ Symbol<Unit> }), A % ({ Symbol<Unit> })]>,
            _,
        >(left.view());
        let r = view::relabel::<
            HbmTensorView<'_, D, C, m![R, B / ({ Symbol<Unit> }), B % ({ Symbol<Unit> })]>,
            _,
        >(right.view());
        let mut out: HbmTensor<
            D,
            C,
            m![R, Total / ({ Symbol<Unit> }), Total % ({ Symbol<Unit> })],
        > = hbm();
        for tile in 0..A::SIZE / Unit::SIZE {
            let src_tile = view::tile::<
                m![A / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    A / ({ Symbol<Unit> }) = 1 # (A / ({ Symbol<Unit> })),
                    A % ({ Symbol<Unit> })
                ],
                _,
            >(l.clone(), tile);
            let dst_tile = view::tile::<
                m![Total / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    Total / ({ Symbol<Unit> }) = 1 #{!} (Total / ({ Symbol<Unit> })),
                    Total % ({ Symbol<Unit> })
                ],
                _,
            >(out.view_mut(), tile);
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    view::relabel::<
                        HbmTensorView<
                            '_,
                            D,
                            C,
                            m![R, A / ({ Symbol<Unit> }) = 1 # (A / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(src_tile),
                    view::relabel::<
                        HbmTensorViewMut<
                            '_,
                            D,
                            C,
                            m![R, Total / ({ Symbol<Unit> }) = 1 #{!} (Total / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(dst_tile),
                ),
            );
        }
        let offset = const { A::SIZE / Unit::SIZE };
        for tile in 0..B::SIZE / Unit::SIZE {
            let src_tile = view::tile::<
                m![B / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    B / ({ Symbol<Unit> }) = 1 # (B / ({ Symbol<Unit> })),
                    B % ({ Symbol<Unit> })
                ],
                _,
            >(r.clone(), tile);
            let dst_tile = view::tile::<
                m![Total / ({ Symbol<Unit> })],
                1,
                m![
                    R,
                    Total / ({ Symbol<Unit> }) = 1 #{!} (Total / ({ Symbol<Unit> })),
                    Total % ({ Symbol<Unit> })
                ],
                _,
            >(out.view_mut(), offset + tile);
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    view::relabel::<
                        HbmTensorView<
                            '_,
                            D,
                            C,
                            m![R, B / ({ Symbol<Unit> }) = 1 # (B / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(src_tile),
                    view::relabel::<
                        HbmTensorViewMut<
                            '_,
                            D,
                            C,
                            m![R, Total / ({ Symbol<Unit> }) = 1 #{!} (Total / ({ Symbol<Unit> })), Unit],
                        >,
                        _,
                    >(dst_tile),
                ),
            );
        }
        view::relabel(out)
    }
}

/// The elements of a tensor under the axes of `Out`: its own cells where it is given away, a copy
/// where it is lent.
#[inline(always)]
pub fn reshape<Out, A: Reshape<Out>>(device: &mut Device, args: A) -> Out {
    args.forward(device)
}

/// The rows of several tensors, one after another.
#[inline(always)]
pub fn cat<A: Cat>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}
