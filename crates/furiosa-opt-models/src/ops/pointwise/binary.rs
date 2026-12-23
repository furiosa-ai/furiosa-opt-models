//! Atomic elementwise binary ops (`Multiply`, `Subtract`, `Divide`) with FP32 widening.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Float, add::Term};
use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::vector::Zip;

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Multiply<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Multiply<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Subtract<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Subtract<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Divide<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Divide<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

fn fp_dm<D: Float, X: M, C: M, S: M, E: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    lhs: &Dm<D, X, C, S, E>,
    rhs: &Dm<D, X, C, S, E>,
    op: FpBinaryOp,
) -> Dm<f32, X, C, S, E> {
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    main.begin_interleaved::<Term, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .vector_init()
        .vector_zip::<Term, m![{ E } / 8], m![{ E } / 4], m![{ E } % 4]>(op)
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn widen<X: M, C: M, S: M, E: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    src: &Dm<bf16, X, C, S, E>,
) -> Dm<f32, X, C, S, E> {
    main.begin(src.view())
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn fp_vrf<D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>(
    main: &mut TuContext<{ Tu::Main }>,
    lhs: &Dm<D, X, C, S, E>,
    rhs: &VrfTensor<f32, X, C, S, Y>,
    op: FpBinaryOp,
) -> Dm<f32, X, C, S, E> {
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    main.begin(lhs.view())
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
        .vector_fp_binary(op, rhs)
        .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<D, X, C, S, E>, &'b Dm<D, X, C, S, E>)>
    for Multiply<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<D, X, C, S, E>, &'b Dm<D, X, C, S, E>),
    ) -> Self::Output {
        fp_dm(&mut d.main, l, r, FpBinaryOp::MulF(FpMulAlu::Mul0))
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<bf16, X, C, S, E>, &'b Dm<f32, X, C, S, E>)>
    for Multiply<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<bf16, X, C, S, E>, &'b Dm<f32, X, C, S, E>),
    ) -> Self::Output {
        let w = widen(&mut d.main, l);
        fp_dm(&mut d.main, &w, r, FpBinaryOp::MulF(FpMulAlu::Mul0))
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<f32, X, C, S, E>, &'b Dm<bf16, X, C, S, E>)>
    for Multiply<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<f32, X, C, S, E>, &'b Dm<bf16, X, C, S, E>),
    ) -> Self::Output {
        let w = widen(&mut d.main, r);
        fp_dm(&mut d.main, l, &w, FpBinaryOp::MulF(FpMulAlu::Mul0))
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Op<(&'a Dm<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Multiply<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        fp_vrf(&mut d.main, l, r, FpBinaryOp::MulF(FpMulAlu::Mul0))
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<D, X, C, S, E>, &'b Dm<D, X, C, S, E>)>
    for Subtract<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<D, X, C, S, E>, &'b Dm<D, X, C, S, E>),
    ) -> Self::Output {
        fp_dm(&mut d.main, l, r, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<bf16, X, C, S, E>, &'b Dm<f32, X, C, S, E>)>
    for Subtract<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<bf16, X, C, S, E>, &'b Dm<f32, X, C, S, E>),
    ) -> Self::Output {
        let w = widen(&mut d.main, l);
        fp_dm(&mut d.main, &w, r, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<f32, X, C, S, E>, &'b Dm<bf16, X, C, S, E>)>
    for Subtract<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<f32, X, C, S, E>, &'b Dm<bf16, X, C, S, E>),
    ) -> Self::Output {
        let w = widen(&mut d.main, r);
        fp_dm(&mut d.main, l, &w, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Op<(&'a Dm<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Subtract<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        fp_vrf(&mut d.main, l, r, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<i32, X, C, S, E>, &'b Dm<i32, X, C, S, E>)>
    for Subtract<Dm<i32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<i32, X, C, S, E>, &'b Dm<i32, X, C, S, E>),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        d.main
            .begin_interleaved::<Term, _, _, _, _, _>(l.view(), r.view())
            .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
            .vector_fxp_zip(FxpBinaryOp::SubFxp)
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit()
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static, Y: M>
    Op<(&'a Dm<i32, X, C, S, E>, &'b VrfTensor<i32, X, C, S, Y>)>
    for Subtract<Dm<i32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<i32, X, C, S, E>, &'b VrfTensor<i32, X, C, S, Y>),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        d.main
            .begin(l.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, r)
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit()
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a Dm<D, X, C, S, E>, &'b Dm<D, X, C, S, E>)>
    for Divide<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<D, X, C, S, E>, &'b Dm<D, X, C, S, E>),
    ) -> Self::Output {
        fp_dm(&mut d.main, l, r, FpBinaryOp::DivF)
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Op<(&'a Dm<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Divide<Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;
    fn forward(
        &self,
        d: &mut Device,
        (l, r): (&'a Dm<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        d.main
            .begin(l.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
            .vector_fp_div(r)
            .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit()
    }
}
