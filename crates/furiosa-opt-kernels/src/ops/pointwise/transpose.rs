//! Pure-Main intra-slice 2D transpose leaf (`Transpose2d`, `[A, B] -> [B, A]`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::method::{Direct, Main, Sub};

/// Scalar types supported by intra-slice 2D transpose (`f32`, `i32`, `bf16`).
pub trait TransposeScalar: MaterializableScalar {}

impl TransposeScalar for f32 {}
impl TransposeScalar for i32 {}
impl TransposeScalar for bf16 {}

/// Pure-Main intra-slice 2D transpose `[A, B] -> [B, A]` over arbitrary DM layouts.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Transpose2d<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Transpose2d<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Debug)]
struct InnerFlat<B>(PhantomData<B>);

impl<B: M + 'static> AxisName for InnerFlat<B> {
    const NAME: Ident = Ident::new("InnerFlat");
    const SIZE: usize = B::SIZE;
}

#[derive(Clone, Debug)]
struct OuterFlat<A>(PhantomData<A>);

impl<A: M + 'static> AxisName for OuterFlat<A> {
    const NAME: Ident = Ident::new("OuterFlat");
    const SIZE: usize = A::SIZE;
}

impl<'a, D: TransposeScalar, X: M, C: M, S: M, A: M + 'static, B: M + 'static>
    Module<&'a DmTensor<D, X, C, S, Pair<A, B>>>
    for Transpose2d<DmTensor<D, X, C, S, Pair<B, A>>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Pair<B, A>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, X, C, S, Pair<A, B>>,
    ) -> Self::Output {
        type FA<A> = m![{ Symbol<OuterFlat<A>> }];
        type FB<B> = m![{ Symbol<InnerFlat<B>> }];
        type Mid16<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 16, { FA<A> } / 4, { FB<B> } % 16, { FA<A> } % 4]>;
        type Out16<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 16, { FB<B> } % 16, { FA<A> } / 4, { FA<A> } % 4]>;
        type Mid32<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 8, { FA<A> } / 2, { FB<B> } % 8, { FA<A> } % 2]>;
        type Out32<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 8, { FB<B> } % 8, { FA<A> } / 2, { FA<A> } % 2]>;
        // SAFETY: flattening outer and inner halves preserves `[A, B]` row-major order.
        let src: DmTensorView<'_, D, X, C, S, m![{ FA<A> }, { FB<B> }]> =
            unsafe { input.view().reshape() };
        if const { D::BITS == 16 } {
            const {
                assert!(
                    A::SIZE >= 4 && A::SIZE.is_multiple_of(4),
                    "Transpose2d<bf16> requires outer dimension A to be a positive multiple of 4"
                );
                assert!(
                    B::SIZE >= 16 && B::SIZE.is_multiple_of(16),
                    "Transpose2d<bf16> requires inner dimension B to be a positive multiple of 16"
                );
            }
            let mid: Mid16<D, X, C, S, A, B> = device
                .main
                .begin(src)
                .fetch::<m![{ FB<B> } / 16, { FA<A> } / 4, { FA<A> } % 4], m![{ FB<B> } % 16]>()
                .collect::<m![{ FB<B> } / 16, { FA<A> } / 4, { FA<A> } % 4], m![{ FB<B> } % 16]>()
                .transpose::<
                    m![{ FB<B> } / 16, { FA<A> } / 4, { FB<B> } % 16],
                    m![{ FA<A> } % 4 # 16],
                >()
                .commit_trim::<m![{ FA<A> } % 4]>()
                .commit();
            let out: Out16<D, X, C, S, A, B> = device
                .main
                .begin(mid.view())
                .fetch::<m![{ FB<B> } / 16, { FB<B> } % 16, { FA<A> } / 4], m![{ FA<A> } % 4]>()
                .collect::<
                    m![{ FB<B> } / 16, { FB<B> } % 16, { FA<A> } / 4],
                    m![{ FA<A> } % 4 # 16],
                >()
                .commit_trim::<m![{ FA<A> } % 4]>()
                .commit();
            // SAFETY: `(FB / 16, FB % 16, FA / 4, FA % 4)` has the same extent and order as `Pair<B, A>`.
            unsafe { out.reshape() }
        } else {
            const {
                assert!(
                    A::SIZE >= 2 && A::SIZE.is_multiple_of(2),
                    "Transpose2d requires outer dimension A to be a positive multiple of 2"
                );
                assert!(
                    B::SIZE >= 8 && B::SIZE.is_multiple_of(8),
                    "Transpose2d requires inner dimension B to be a positive multiple of 8"
                );
            }
            let mid: Mid32<D, X, C, S, A, B> = device
                .main
                .begin(src)
                .fetch::<m![{ FB<B> } / 8, { FA<A> } / 2, { FA<A> } % 2], m![{ FB<B> } % 8]>()
                .collect::<m![{ FB<B> } / 8, { FA<A> } / 2, { FA<A> } % 2], m![{ FB<B> } % 8]>()
                .transpose::<
                    m![{ FB<B> } / 8, { FA<A> } / 2, { FB<B> } % 8],
                    m![{ FA<A> } % 2 # 8],
                >()
                .commit_trim::<m![{ FA<A> } % 2]>()
                .commit();
            let out: Out32<D, X, C, S, A, B> = device
                .main
                .begin(mid.view())
                .fetch::<m![{ FB<B> } / 8, { FB<B> } % 8, { FA<A> } / 2], m![{ FA<A> } % 2]>()
                .collect::<m![{ FB<B> } / 8, { FB<B> } % 8, { FA<A> } / 2], m![{ FA<A> } % 2 # 8]>()
                .commit_trim::<m![{ FA<A> } % 2]>()
                .commit();
            // SAFETY: `(FB / 8, FB % 8, FA / 2, FA % 2)` has the same extent and order as `Pair<B, A>`.
            unsafe { out.reshape() }
        }
    }
}

impl<'a, D: VeScalar, X: M, C: M, S: M, Rows: M + 'static>
    Module<&'a DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>>
    for Transpose2d<DmTensor<D, X, C, S, Rows>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>,
    ) -> Self::Output {
        const {
            assert!(
                Rows::SIZE >= 2 && Rows::SIZE.is_multiple_of(2),
                "Transpose2d compact requires Rows to be a positive multiple of 2"
            );
        }
        device
            .main
            .begin(input.view())
            .fetch::<Rows, m![1 # 8]>()
            .collect::<Rows, m![1 # 8]>()
            .transpose::<m![{ Rows } / 2], m![{ Rows } % 2 # 8]>()
            .commit_trim::<m![{ Rows } % 2]>()
            .commit()
    }
}

impl<'a, D: VeScalar, X: M, C: M, S: M, Rows: M + 'static> Module<&'a DmTensor<D, X, C, S, Rows>>
    for Transpose2d<DmTensor<D, X, C, S, Pair<Rows, m![1 # 2]>>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Pair<Rows, m![1 # 2]>>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<D, X, C, S, Rows>) -> Self::Output {
        const {
            assert!(
                Rows::SIZE >= 2 && Rows::SIZE.is_multiple_of(2),
                "Transpose2d expand requires Rows to be a positive multiple of 2"
            );
        }
        if const { Rows::SIZE.is_multiple_of(8) } {
            device
                .main
                .begin(input.view())
                .fetch::<m![{ Rows } / 8], m![{ Rows } % 8]>()
                .collect::<m![{ Rows } / 8], m![{ Rows } % 8]>()
                .transpose::<Rows, m![1 # 8]>()
                .commit_trim::<m![1 # 2]>()
                .commit()
        } else {
            device
                .main
                .begin(input.view())
                .fetch::<m![{ Rows } / 2], m![{ Rows } % 2]>()
                .collect::<m![{ Rows } / 2], m![{ Rows } % 2 # 8]>()
                .transpose::<Rows, m![1 # 8]>()
                .commit_trim::<m![1 # 2]>()
                .commit()
        }
    }
}

impl<'a, D: VeScalar, X: M, C: M, S: M, Rows: M + 'static> Module<&'a DmTensor<D, X, C, S, Rows>>
    for Transpose2d<DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<D, X, C, S, Rows>) -> Self::Output {
        const {
            assert!(
                Rows::SIZE >= 2 && Rows::SIZE.is_multiple_of(2),
                "Transpose2d expand requires Rows to be a positive multiple of 2"
            );
        }
        if const { Rows::SIZE.is_multiple_of(8) } {
            device
                .main
                .begin(input.view())
                .fetch::<m![{ Rows } / 8], m![{ Rows } % 8]>()
                .collect::<m![{ Rows } / 8], m![{ Rows } % 8]>()
                .transpose::<Rows, m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit()
        } else {
            device
                .main
                .begin(input.view())
                .fetch::<m![{ Rows } / 2], m![{ Rows } % 2]>()
                .collect::<m![{ Rows } / 2], m![{ Rows } % 2 # 8]>()
                .transpose::<Rows, m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit()
        }
    }
}

impl<'a, X: M, C: M, S: M, KBlk: AxisName, Head: AxisName>
    Module<&'a DmTensor<bf16, X, C, S, m![KBlk, Head]>>
    for Transpose2d<DmTensor<bf16, X, C, S, m![Head, KBlk]>, Direct<Sub>>
{
    type Output = DmTensor<bf16, X, C, S, m![Head, KBlk]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, m![KBlk, Head]>,
    ) -> Self::Output {
        const {
            assert!(
                Head::SIZE >= 16 && Head::SIZE.is_multiple_of(16),
                "Sub Transpose2d requires Head divisible by 16"
            );
            assert!(
                KBlk::SIZE >= 4 && KBlk::SIZE.is_multiple_of(4),
                "Sub Transpose2d requires KBlk divisible by 4"
            );
        }
        device
            .sub
            .begin(input.view())
            .fetch::<m![Head / 16, KBlk], m![Head % 16]>()
            .collect::<m![Head / 16, KBlk], m![Head % 16]>()
            .transpose::<m![Head / 16, KBlk / 4, Head % 16], m![KBlk % 4 # 16]>()
            .commit_trim::<m![KBlk % 4]>()
            .commit()
    }
}

impl<
    'a,
    'b,
    X: M,
    C: M,
    S: M,
    KBlk: AxisName,
    Head: AxisName,
    Pad: Count + 'static,
    const KIND: PaddingKind,
>
    Module<(
        &'a DmTensor<bf16, X, C, S, m![KBlk, Head]>,
        DmTensorViewMut<'b, bf16, X, C, S, Pair<Padding<Symbol<Head>, Pad, KIND>, Symbol<KBlk>>>,
    )>
    for Transpose2d<
        DmTensor<bf16, X, C, S, Pair<Padding<Symbol<Head>, Pad, KIND>, Symbol<KBlk>>>,
        Direct<Sub>,
    >
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, dst): (
            &'a DmTensor<bf16, X, C, S, m![KBlk, Head]>,
            DmTensorViewMut<
                'b,
                bf16,
                X,
                C,
                S,
                Pair<Padding<Symbol<Head>, Pad, KIND>, Symbol<KBlk>>,
            >,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Head::SIZE >= 16 && Head::SIZE.is_multiple_of(16) && Pad::SIZE >= Head::SIZE,
                "Sub Transpose2d into padded Channel requires Head % 16 == 0 and Pad >= Head"
            );
            assert!(
                KBlk::SIZE >= 4 && KBlk::SIZE.is_multiple_of(4),
                "Sub Transpose2d requires KBlk divisible by 4"
            );
        }
        device
            .sub
            .begin(input.view())
            .fetch::<m![Head / 16, KBlk], m![Head % 16]>()
            .collect::<m![Head / 16, KBlk], m![Head % 16]>()
            .transpose::<m![Head / 16, KBlk / 4, Head % 16], m![KBlk % 4 # 16]>()
            .commit_trim::<m![KBlk % 4]>()
            .commit_view(dst);
    }
}
