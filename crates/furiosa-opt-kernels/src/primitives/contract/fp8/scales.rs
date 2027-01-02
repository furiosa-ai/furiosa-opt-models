//! The scales of an FP8 contraction, and the pass or two that multiply its sums by them.

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::ve::{Four, Lays};
use crate::tensor::layout::same_mapping;

/// The scales of a contraction's sums in registers: those of the weights, and those of the rows where
/// the weights' are not theirs too.
pub(super) struct Scales<'a, Chips: M, Cluster: M, Slice: M, Weight: M, Act: M> {
    pub(super) weight: &'a VrfTensor<f32, Chips, Cluster, Slice, Weight>,
    pub(super) act: Option<&'a VrfTensor<f32, Chips, Cluster, Slice, Act>>,
}

impl<Chips: M, Cluster: M, DstSlice: M, Weight: M, Act: M>
    Scales<'_, Chips, Cluster, DstSlice, Weight, Act>
{
    fn scale<'l, const T: Tu, Time: M, Lane: M>(
        self,
        tu: &'l mut TuContext<T>,
        raw: DmTensorView<'l, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
    ) -> VectorFinalTensor<'l, T, f32, Chips, Cluster, DstSlice, Time, Lane> {
        let narrow = tu
            .begin(raw)
            .fetch::<Time, Lane>()
            .collect::<Time, Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Time }, { Lane } / 4], m![{ Lane } % 4]>();
        self.mul_scales(narrow)
            .vector_widen_concat::<Time, Lane>()
            .vector_final()
    }

    fn scale_reduced<'l, Slice: M, Time: M, ReducedTime: M, Lane: M>(
        self,
        lane: ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chips, Cluster, DstSlice, ReducedTime, Lane> {
        let narrow = lane
            .vector_init()
            .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>();
        self.mul_scales(narrow)
            .vector_widen_concat::<ReducedTime, Lane>()
            .vector_final()
    }

    fn mul_scales<'l, const T: Tu, Time: M, Lane: M, const ORDER: stage::VeOrder>(
        self,
        stream: Four<'l, T, stage::Narrow, Chips, Cluster, DstSlice, Time, Lane, f32, Fresh, ORDER>,
    ) -> Four<'l, T, stage::Fp, Chips, Cluster, DstSlice, Time, Lane, f32, Fresh, ORDER> {
        let scaled = stream.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), self.weight);
        match self.act {
            Some(act) => scaled.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act),
            None => scaled,
        }
    }

    /// The sums that `lane` makes of the rows in registers and the weight, scaled and laid in `dst` as
    /// `Laid`. They leave in `Time`, or in `ReducedTime` once the slices that `DstSlice` does not tell
    /// apart combine theirs.
    pub(super) fn commit<
        Laid,
        Time: M,
        ReducedTime: M,
        DstD,
        Slice,
        Lane: M,
        TrfElem: M,
        WeightElem: M,
        DstElem: M,
    >(
        self,
        device: &mut Device,
        (act, weight): (
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, WeightElem>,
        ),
        lane: impl for<'l> FnOnce(
            &'l mut TuContext<{ Tu::Main }>,
            &'l TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            DmTensorView<'l, f8e4m3, Chips, Cluster, Slice, WeightElem>,
        ) -> ContractTensor<
            'l,
            { Tu::Main },
            f32,
            Chips,
            Cluster,
            Slice,
            Time,
            Lane,
        >,
        dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
    ) where
        Laid: Lays<DstD, Lane>,
        DstD: CommitScalar<Lane = f32>,
        Slice: M + 'static,
        DstSlice: 'static,
    {
        if const { same_mapping::<Slice, DstSlice>() } {
            let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]> =
                DmTensor::new();
            lane(&mut device.main, act, weight)
                .trim_as::<f32, Lane>()
                .commit_view(raw.view_mut());
            let scaled = self.scale(&mut device.main, raw.view());
            Laid::lay::<_, _, _, _, _, _, DstElem, _>(scaled, dst);
        } else {
            let sums = lane(&mut device.main, act, weight);
            let scaled = self.scale_reduced::<_, _, ReducedTime, _>(sums);
            Laid::lay::<_, _, _, _, _, _, DstElem, _>(scaled, dst);
        }
    }
}
