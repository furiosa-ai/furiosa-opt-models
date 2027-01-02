//! Residual connections distinguished by normalization placement.

use crate::Module;
use crate::functional::{activation, elementwise, linear, normalization, shape};
use crate::tensor::{memory::Transfer, prelude::*, scalar::F32};
use std::marker::PhantomData;

/// `x + branch(norm(x))`; state belongs to the branch, weights to the modules.
#[derive(DeviceSend, Transfer)]
pub struct Residual<Norm, Branch, Add>(pub Norm, pub Branch, pub Add);

// --8<-- [start:residual]
impl<I, Y, Z, O, Norm, Branch, Add> Module<&I> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x I, Output = Y>,
    Branch: for<'y> Module<&'y Y, Output = Z>,
    Add: for<'x, 'z> Module<(&'x I, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &I) -> O {
        let normalized = self.0.forward(&mut *device, input);
        let branch = self.1.forward(&mut *device, &normalized);
        self.2.forward(device, (input, &branch))
    }
}
// --8<-- [end:residual]

impl<I, Y, Z, O, Ctx, Norm, Branch, Add> Module<(I, Ctx)> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x I, Output = Y>,
    Branch: for<'y> Module<(&'y Y, Ctx), Output = Z>,
    Add: for<'x, 'z> Module<(&'x I, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (I, Ctx)) -> O {
        let normalized = self.0.forward(&mut *device, &input);
        let branch = self.1.forward(&mut *device, (&normalized, ctx));
        self.2.forward(device, (&input, &branch))
    }
}

impl<I, Y, Z, O, Env, S, Norm, Branch, Add> Module<(I, Env, S)> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x I, Output = Y>,
    Branch: for<'y> Module<(&'y Y, Env, S), Output = Z>,
    Add: for<'x, 'z> Module<(&'x I, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (I, Env, S)) -> O {
        let normalized = self.0.forward(&mut *device, &input);
        let branch = self.1.forward(&mut *device, (&normalized, env, state));
        self.2.forward(device, (&input, &branch))
    }
}

/// Single-pass Hyper-Connection residual mixing weights over `hc_mult` parallel streams.
#[derive(DeviceSend, Transfer)]
pub struct HyperConnection<Projection, Base, Scale> {
    pub fn_weight: Projection,
    pub base: Base,
    pub scale: Scale,
}

impl<
    R: AxisName,
    Streams: AxisName,
    StreamCol: AxisName,
    Hidden: AxisName,
    StreamHidden: AxisName,
    MixWidth: AxisName,
    MixTail: AxisName,
    CombFlat: AxisName,
    MixScales: AxisName,
    C: M,
    const NORM_EPS: usize,
    const HC_EPS: usize,
    const SINKHORN_ITERS: usize,
>
    Module<(
        &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
        F32<NORM_EPS>,
        F32<HC_EPS>,
        [(); SINKHORN_ITERS],
        PhantomData<(StreamCol, MixTail, CombFlat)>,
    )>
    for HyperConnection<
        HbmTensor<f32, C, m![MixWidth, StreamHidden]>,
        HbmTensor<f32, C, m![MixWidth]>,
        HbmTensor<f32, C, m![MixScales]>,
    >
{
    type Output = (
        HbmTensor<f32, C, m![R, Streams]>,
        HbmTensor<f32, C, m![R, Streams]>,
        HbmTensor<f32, C, m![R, Streams, StreamCol]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (x, norm_eps, hc_eps, _, _): (
            &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
            F32<NORM_EPS>,
            F32<HC_EPS>,
            [(); SINKHORN_ITERS],
            PhantomData<(StreamCol, MixTail, CombFlat)>,
        ),
    ) -> Self::Output {
        const {
            assert!(StreamCol::SIZE == Streams::SIZE);
            assert!(StreamHidden::SIZE == Streams::SIZE * Hidden::SIZE);
            assert!(CombFlat::SIZE == Streams::SIZE * StreamCol::SIZE);
            assert!(MixTail::SIZE == Streams::SIZE + CombFlat::SIZE);
            assert!(MixWidth::SIZE == Streams::SIZE + MixTail::SIZE);
            assert!(MixScales::SIZE == 3);
        };
        let x_flat: HbmTensor<bf16, C, m![R, StreamHidden]> = shape::reshape(&mut *device, x);
        let x_f32: HbmTensor<f32, C, m![R, StreamHidden]> =
            elementwise::cast(&mut *device, &x_flat);
        let x_norm = normalization::rms_norm(&mut *device, (&x_f32, (), norm_eps));
        let mixes = linear::linear(&mut *device, (&x_norm, &self.fn_weight, &()));
        let (pre_raw, tail): (
            HbmTensor<f32, C, m![R, Streams]>,
            HbmTensor<f32, C, m![R, MixTail]>,
        ) = shape::reshape(&mut *device, (&mixes, PhantomData::<Streams>));
        let (post_raw, comb_raw): (
            HbmTensor<f32, C, m![R, Streams]>,
            HbmTensor<f32, C, m![R, CombFlat]>,
        ) = shape::reshape(&mut *device, (&tail, PhantomData::<Streams>));

        let (base_pre, base_tail): (
            HbmTensor<f32, C, m![Streams]>,
            HbmTensor<f32, C, m![MixTail]>,
        ) = shape::reshape(&mut *device, (&self.base, PhantomData::<Streams>));
        let (base_post, base_comb): (
            HbmTensor<f32, C, m![Streams]>,
            HbmTensor<f32, C, m![CombFlat]>,
        ) = shape::reshape(&mut *device, (&base_tail, PhantomData::<Streams>));
        let scale_pre: HbmTensor<f32, C, m![1]> = shape::reshape(&mut *device, (&self.scale, 0));
        let scale_post: HbmTensor<f32, C, m![1]> = shape::reshape(&mut *device, (&self.scale, 1));
        let scale_comb: HbmTensor<f32, C, m![1]> = shape::reshape(&mut *device, (&self.scale, 2));

        const TWO: usize = 2.0_f32.to_bits() as usize;
        let pre_logits = elementwise::addcmul(&mut *device, (&base_pre, &pre_raw, &scale_pre));
        let pre_sig = activation::sigmoid(&mut *device, &pre_logits);
        let pre = elementwise::add(&mut *device, (&pre_sig, hc_eps));

        let post_logits = elementwise::addcmul(&mut *device, (&base_post, &post_raw, &scale_post));
        let post_sig = activation::sigmoid(&mut *device, &post_logits);
        let post = elementwise::mul(&mut *device, (&post_sig, F32::<TWO>));

        let comb_logits = elementwise::addcmul(&mut *device, (&base_comb, &comb_raw, &scale_comb));
        let comb_2d: HbmTensor<f32, C, m![R, Streams, StreamCol]> =
            shape::reshape(&mut *device, comb_logits);
        let comb = normalization::sinkhorn::<R, Streams, StreamCol, C, HC_EPS>(
            device,
            &comb_2d,
            hc_eps,
            SINKHORN_ITERS,
        );
        (pre, post, comb)
    }
}

impl<Projection, Base, Scale> HyperConnection<Projection, Base, Scale> {
    pub fn collapse<R: AxisName, Streams: AxisName, Hidden: AxisName, C: M>(
        device: &mut Device,
        pre: &HbmTensor<f32, C, m![R, Streams]>,
        x: &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
    ) -> HbmTensor<bf16, C, m![R, Hidden]> {
        linear::linear(device, (pre, x, &()))
    }

    pub fn expand<R: AxisName, Streams: AxisName, StreamCol: AxisName, Hidden: AxisName, C: M>(
        device: &mut Device,
        comb: &HbmTensor<f32, C, m![R, Streams, StreamCol]>,
        residual: &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
        post: &HbmTensor<f32, C, m![R, Streams]>,
        branch: &HbmTensor<bf16, C, m![R, Hidden]>,
    ) -> HbmTensor<bf16, C, m![R, Streams, Hidden]> {
        linear::linear(device, (comb, residual, &(post, branch)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Scale<'t>(i32, &'t RefCell<Vec<i32>>);

    impl Module<&i32> for Scale<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            input * self.0
        }
    }

    struct Plus<'t>(&'t RefCell<Vec<i32>>);

    impl Module<(&i32, &i32)> for Plus<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, branch): (&i32, &i32)) -> i32 {
            self.0.borrow_mut().push(0);
            input + branch
        }
    }

    /// A pre-norm residual retains the original input and evaluates norm, branch, then sum.
    #[test]
    fn preserves_pre_norm_order() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let graph = Residual(Scale(2, trace), Scale(3, trace), Plus(trace));
        let output = graph.forward(device, &7);
        assert_eq!(output, 49);
        assert_eq!(*trace.borrow(), [2, 3, 0]);
    }
}
