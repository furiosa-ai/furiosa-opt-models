//! Atomic depthwise four-tap weighted dot (`CausalConv1d`) with pairwise FP32 sum then BF16.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::add::Term;

/// Depthwise four-tap dot over oldest-first window `[*, Tap, C]` and VRF weights `[Tap, C]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct CausalConv1d<Tap, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Tap, Dst, Exec)>);

impl<Tap, Dst, Exec> CausalConv1d<Tap, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

fn pair_sum_f32<Tap: AxisName, X: M, C: M, S: M, Lead: M, Chan: M>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, f32, X, C, S, m![Tap = 1, { Lead }, { Chan }]>,
    b: DmTensorView<'_, f32, X, C, S, m![Tap = 1, { Lead }, { Chan }]>,
) -> DmTensor<f32, X, C, S, m![{ Lead }, { Chan }]> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ Lead }, { Chan } / 8, Term], m![{ Chan } % 8]>()
        .collect::<m![{ Lead }, { Chan } / 8, Term], m![{ Chan } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Lead }, { Chan } / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![{ Chan } % 8]>()
        .commit()
}

fn convolve_nd<Tap: AxisName, X: M, C: M, S: M, Lead: M, Chan: M>(
    main: &mut TuContext<{ Tu::Main }>,
    window: DmTensorView<'_, bf16, X, C, S, m![{ Lead }, Tap, { Chan }]>,
    weights: &VrfTensor<f32, X, C, S, m![Tap, { Chan }]>,
) -> DmTensor<bf16, X, C, S, m![{ Lead }, { Chan }]> {
    const {
        assert!(
            Tap::SIZE == 4,
            "CausalConv1d requires four oldest-first taps"
        );
        assert!(Chan::SIZE > 0 && Chan::SIZE.is_multiple_of(8));
    }
    // Materialize products tap-major so slicing each tap unpads only the outer axis for any W >= 1.
    let prods: DmTensor<f32, X, C, S, m![Tap, { Lead }, { Chan }]> = main
        .begin(window)
        .fetch::<m![Tap, { Lead }, { Chan } / 8], m![{ Chan } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Tap, { Lead }, { Chan } / 8], m![{ Chan } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tap, { Lead }, { Chan } / 4], m![{ Chan } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weights)
        .vector_widen_concat::<m![Tap, { Lead }, { Chan } / 8], m![{ Chan } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Chan } % 8]>()
        .commit();
    let tap = |at: usize| -> DmTensorView<'_, f32, X, C, S, m![Tap = 1, { Lead }, { Chan }]> {
        prods
            .view()
            .tile::<m![Tap], 1, m![Tap = 1 # Tap, { Lead }, { Chan }]>(at)
            .unpad::<m![Tap = 1, { Lead }, { Chan }]>()
    };
    let far = pair_sum_f32::<Tap, _, _, _, _, _>(main, tap(0), tap(1));
    let near = pair_sum_f32::<Tap, _, _, _, _, _>(main, tap(2), tap(3));
    main.begin_interleaved::<Term, _, _, _, _, _>(far.view(), near.view())
        .fetch::<m![{ Lead }, { Chan } / 8, Term], m![{ Chan } % 8]>()
        .collect::<m![{ Lead }, { Chan } / 8, Term], m![{ Chan } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Lead }, { Chan } / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .cast::<bf16, m![{ Chan } % 8 # 16]>()
        .commit_trim::<m![{ Chan } % 8]>()
        .commit()
}

impl<'a, 'b, Tap: AxisName, X: M, C: M, S: M, Lead: M, Chan: M>
    Op<(
        &'a DmTensor<bf16, X, C, S, m![{ Lead }, Tap, { Chan }]>,
        &'b VrfTensor<f32, X, C, S, m![Tap, { Chan }]>,
    )> for CausalConv1d<Tap, DmTensor<bf16, X, C, S, m![{ Lead }, { Chan }]>, Direct<Main>>
{
    type Output = DmTensor<bf16, X, C, S, m![{ Lead }, { Chan }]>;

    fn forward(
        &self,
        device: &mut Device,
        (window, weights): (
            &'a DmTensor<bf16, X, C, S, m![{ Lead }, Tap, { Chan }]>,
            &'b VrfTensor<f32, X, C, S, m![Tap, { Chan }]>,
        ),
    ) -> Self::Output {
        convolve_nd(&mut device.main, window.view(), weights)
    }
}

impl<'a, 'b, Tap: AxisName, X: M, C: M, S: M, Chan: M>
    Op<(
        &'a DmTensor<bf16, X, C, S, m![Tap, { Chan }]>,
        &'b VrfTensor<f32, X, C, S, m![Tap, { Chan }]>,
    )> for CausalConv1d<Tap, DmTensor<bf16, X, C, S, Chan>, Direct<Main>>
{
    type Output = DmTensor<bf16, X, C, S, Chan>;

    fn forward(
        &self,
        device: &mut Device,
        (window, weights): (
            &'a DmTensor<bf16, X, C, S, m![Tap, { Chan }]>,
            &'b VrfTensor<f32, X, C, S, m![Tap, { Chan }]>,
        ),
    ) -> Self::Output {
        // SAFETY: prepending a unit leading axis preserves slice ownership and element order.
        let view = unsafe { window.view().reshape::<X, C, S, m![1, Tap, { Chan }]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            convolve_nd::<Tap, X, C, S, m![1], Chan>(&mut device.main, view, weights).reshape()
        }
    }
}
