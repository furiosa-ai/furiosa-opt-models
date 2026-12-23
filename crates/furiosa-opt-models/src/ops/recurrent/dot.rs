//! Single-lane contraction of key-innermost BF16 state against TRF unit vector (`StateDot`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};

/// Partial contraction over local key piece `Kp`, returning `[W, J, V]` in FP32.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StateDot<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> StateDot<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, X: M, C: M, S: M, W: M, J: M, V: M, Kp: M>
    Op<(
        &'a DmTensor<bf16, X, C, S, m![{ W }, { J }, { V }, { Kp }]>,
        &'b TrfTensor<bf16, X, C, S, m![1], m![{ W }, { Kp }]>,
    )> for StateDot<DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]>;

    fn forward(
        &self,
        device: &mut Device,
        (state, unit): (
            &'a DmTensor<bf16, X, C, S, m![{ W }, { J }, { V }, { Kp }]>,
            &'b TrfTensor<bf16, X, C, S, m![1], m![{ W }, { Kp }]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Kp::SIZE > 0 && Kp::SIZE.is_multiple_of(32));
            assert!(V::SIZE > 0 && V::SIZE.is_multiple_of(2));
        }
        let raw: DmTensor<f32, X, C, S, m![{ W }, { J }, { V } / 2, { V } % 2]> = device
            .main
            .begin(state.view())
            .fetch::<m![{ W }, { J }, { V }, { Kp } / 16], m![{ Kp } % 16]>()
            .collect::<m![{ W }, { J }, { V }, { Kp } / 16], m![{ Kp } % 16]>()
            .contract_outer::<m![{ W }, { J }, { V }, { Kp } / 32], m![{ Kp } % 32], _, _, _>(unit)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ W }, { J }, { V }]>()
            .contract_lane::<m![{ W }, { J }, { V }], m![1 # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![{ W }, { J }, { V } / 2], m![{ V } % 2 # 8]>()
            .commit_trim::<m![{ V } % 2]>()
            .commit();
        // SAFETY: splitting V by 2 preserves contiguous element order.
        unsafe { raw.reshape() }
    }
}
