//! Running sums kept in place, one tile of the leading element axis at a time.

use furiosa_opt_std::prelude::*;

use crate::Module;

axes![Term = 2];

type Tiled<Chips, C, S, Cap, I> = DmTensor<bf16, Chips, C, S, Pair<Symbol<Cap>, I>>;

/// Adds the same tile of one tensor, or of two, to tile `.1` of a running sum.
///
/// The terms are summed in FP32 and rounded once.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct AccumulateTile;

impl<Chips: M, C: M, S: M, Cap: AxisName, I: M>
    Module<(
        &mut Tiled<Chips, C, S, Cap, I>,
        usize,
        &Tiled<Chips, C, S, Cap, I>,
    )> for AccumulateTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (sum, at, x): (
            &mut Tiled<Chips, C, S, Cap, I>,
            usize,
            &Tiled<Chips, C, S, Cap, I>,
        ),
    ) -> Self::Output {
        let before = operand(device, sum, at);
        device
            .main
            .begin(x.view().tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at))
            .fetch::<m![{ I } / 16], m![{ I } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ I } / 8], m![{ I } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &before)
            .vector_final()
            .cast::<bf16, m![{ I } % 8 # 16]>()
            .commit_trim::<m![{ I } % 8]>()
            .commit_view(
                sum.view_mut()
                    .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { I }]>(at),
            );
    }
}

impl<Chips: M, C: M, S: M, Cap: AxisName, I: M>
    Module<(
        &mut Tiled<Chips, C, S, Cap, I>,
        usize,
        (&Tiled<Chips, C, S, Cap, I>, &Tiled<Chips, C, S, Cap, I>),
    )> for AccumulateTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (sum, at, (x, y)): (
            &mut Tiled<Chips, C, S, Cap, I>,
            usize,
            (&Tiled<Chips, C, S, Cap, I>, &Tiled<Chips, C, S, Cap, I>),
        ),
    ) -> Self::Output {
        let before = operand(device, sum, at);
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(
                x.view().tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at),
                y.view().tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at),
            )
            .fetch::<m![{ I } / 8, Term], m![{ I } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ I } / 8, Term], m![{ I } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ I } / 8]>()
            .vector_narrow_split::<m![{ I } / 4], m![{ I } % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ I } / 8], m![{ I } % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &before)
            .vector_final()
            .cast::<bf16, m![{ I } % 8 # 16]>()
            .commit_trim::<m![{ I } % 8]>()
            .commit_view(
                sum.view_mut()
                    .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { I }]>(at),
            );
    }
}

fn operand<Chips: M, C: M, S: M, Cap: AxisName, I: M>(
    device: &mut Device,
    sum: &Tiled<Chips, C, S, Cap, I>,
    at: usize,
) -> VrfTensor<f32, Chips, C, S, I> {
    device
        .sub
        .begin(sum.view().tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at))
        .fetch::<m![{ I } / 16], m![{ I } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ I } / 8], m![{ I } % 8]>()
        .to_vrf()
}
