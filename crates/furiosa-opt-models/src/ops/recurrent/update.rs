//! Atomic rank-one outer product (`Outer`) for recurrent state updates.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::add::Term;
use crate::ops::vector::Zip;

/// Outer product `k[W, Kp] * delta[W, J, V] -> [W, J, V, Kp]` in FP32 with key shared over `J`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Outer<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Outer<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

fn broadcast_delta<X: M, C: M, S: M, W: M, J: M, V: M, Kp: M>(
    main: &mut TuContext<{ Tu::Main }>,
    delta: DmTensorView<'_, f32, X, C, S, m![{ W }, { J }, { V }]>,
) -> DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]> {
    type Flat<W, J, V> = m![{ W }, { J }, { V }];
    const {
        assert!(Flat::<W, J, V>::SIZE > 0 && Flat::<W, J, V>::SIZE.is_multiple_of(8));
        assert!(Kp::SIZE > 0 && Kp::SIZE.is_multiple_of(8));
    }
    main.begin(delta)
        .fetch::<m![({ Flat<W, J, V> }) / 8, { Kp }], m![({ Flat<W, J, V> }) % 8]>()
        .collect::<m![({ Flat<W, J, V> }) / 8, { Kp }], m![({ Flat<W, J, V> }) % 8]>()
        .transpose::<
            m![({ Flat<W, J, V> }) / 8, { Kp } / 2, ({ Flat<W, J, V> }) % 8],
            m![{ Kp } % 2 # 8],
        >()
        .commit_trim::<m![{ Kp } % 2]>()
        .commit()
}

impl<'a, 'b, X: M, C: M, S: M, W: M, J: M, V: M, Kp: M>
    Op<(
        &'a DmTensor<bf16, X, C, S, m![{ W }, { Kp }]>,
        &'b DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]>,
    )> for Outer<DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]>;

    fn forward(
        &self,
        device: &mut Device,
        (key, delta): (
            &'a DmTensor<bf16, X, C, S, m![{ W }, { Kp }]>,
            &'b DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Kp::SIZE > 0 && Kp::SIZE.is_multiple_of(8));
        }
        let key_bc: DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]> = device
            .main
            .begin(key.view())
            .fetch::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![{ Kp } % 8]>()
            .commit();
        let delta_bc = broadcast_delta::<X, C, S, W, J, V, Kp>(&mut device.main, delta.view());
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(key_bc.view(), delta_bc.view())
            .fetch::<m![{ W }, { J }, { V }, { Kp } / 8, Term], m![{ Kp } % 8]>()
            .collect::<m![{ W }, { J }, { V }, { Kp } / 8, Term], m![{ Kp } % 8]>()
            .vector_init()
            .vector_zip::<
                Term,
                m![{ W }, { J }, { V }, { Kp } / 8],
                m![{ W }, { J }, { V }, { Kp } / 4],
                m![{ Kp } % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .commit_trim::<m![{ Kp } % 8]>()
            .commit()
    }
}

impl<'a, 'b, X: M, C: M, S: M, W: M, J: M, V: M, Kp: M, Y: M>
    Op<(
        &'a DmTensor<bf16, X, C, S, m![{ W }, { Kp }]>,
        &'b VrfTensor<f32, X, C, S, Y>,
    )> for Outer<DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]>;

    fn forward(
        &self,
        device: &mut Device,
        (key, delta): (
            &'a DmTensor<bf16, X, C, S, m![{ W }, { Kp }]>,
            &'b VrfTensor<f32, X, C, S, Y>,
        ),
    ) -> Self::Output {
        const {
            assert!(Kp::SIZE > 0 && Kp::SIZE.is_multiple_of(8));
        }
        device
            .main
            .begin(key.view())
            .fetch::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ W }, { J }, { V }, { Kp } / 4], m![{ Kp } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), delta)
            .vector_widen_concat::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Kp } % 8]>()
            .commit()
    }
}

impl<'a, 'b, X: M, C: M, S: M, W: M, J: M, V: M, Kp: M, Y: M>
    Op<(
        &'a VrfTensor<f32, X, C, S, Y>,
        &'b DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]>,
    )> for Outer<DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ W }, { J }, { V }, { Kp }]>;

    fn forward(
        &self,
        device: &mut Device,
        (key, delta): (
            &'a VrfTensor<f32, X, C, S, Y>,
            &'b DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]>,
        ),
    ) -> Self::Output {
        let delta_bc = broadcast_delta::<X, C, S, W, J, V, Kp>(&mut device.main, delta.view());
        device
            .main
            .begin(delta_bc.view())
            .fetch::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .collect::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ W }, { J }, { V }, { Kp } / 4], m![{ Kp } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), key)
            .vector_widen_concat::<m![{ W }, { J }, { V }, { Kp } / 8], m![{ Kp } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Kp } % 8]>()
            .commit()
    }
}
