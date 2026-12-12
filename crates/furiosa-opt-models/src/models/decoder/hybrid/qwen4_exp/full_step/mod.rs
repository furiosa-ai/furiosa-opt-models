//! Full-step 4-chip Flash-Next serving kernels (`48L + 36x CausalConv1d(4) + Layer-2 PLE +
//! RowSelectedLmHead + ArgmaxSampler`) over verbatim scheduler-emitted schedules.

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{
    Chips, EPSILON, Hidden, LayerRows, PackedFp8Linear,
    hybrid::{
        FlashGdnGates, FlashGdnState, FlashIndexKeys, FlashIndexQuery, FlashIndexTable,
        FlashQsaCache, FlashStreams, GdnQkvzWidth, NpuGdnHybridLayer, NpuGdnPrefillLayer,
        NpuQsaHybridLayer, NpuQsaPrefillLayer, PrefillGdnGates, PrefillIndexQuery,
        PrefillIndexTable, PrefillRows, PrefillStreams,
    },
};
use crate::ops::{
    convolution::causal::{CausalConv1d, ConvState},
    embedding::HostPleResidual,
    linear::RowSelectedLmHead,
    normalization::RmsNorm,
    reduction::ArgmaxSampler,
};
use crate::tensor::scalar::Value;

#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod full_step_48l_prefill_schedule;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod full_step_48l_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_full_block_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_full_prefill_block_schedule;

axes![ConvTaps = 4, SelectedRows = 128, LocalVocabPad = 65536];

pub type FlashGdnConv = CausalConv1d<ConvTaps, GdnQkvzWidth, Chips>;
pub type FlashGdnConvState = ConvState<ConvTaps, GdnQkvzWidth, Chips>;
pub type FlashGdnFullState = (FlashGdnState, FlashGdnConvState);
pub type SelectedOffsets = HbmTensor<i32, Chips, m![SelectedRows]>;
pub type SelectedTokens = HbmTensor<i32, Chips, m![SelectedRows, 1 # 4]>;

#[derive(DeviceSend)]
pub struct NpuGdnFullLayer {
    pub base: NpuGdnHybridLayer,
    pub conv: FlashGdnConv,
}

impl<'a, Env: Copy>
    Module<(&'a FlashStreams, &'a FlashGdnGates, &'a Value<Chips>), Env, &mut FlashGdnFullState>
    for NpuGdnFullLayer
{
    type Output = FlashStreams;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut FlashGdnFullState,
        (streams, gates, live): (&'a FlashStreams, &'a FlashGdnGates, &'a Value<Chips>),
    ) -> FlashStreams {
        gdn_full_block_schedule::gdn_full_block(device, self, state, streams, gates, live)
    }
}

#[derive(DeviceSend)]
pub struct NpuFullStep48L {
    pub gdn: NpuGdnFullLayer,
    pub qsa: NpuQsaHybridLayer,
    pub ple: HostPleResidual<2>,
    pub final_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub lm_head: RowSelectedLmHead<PackedFp8Linear<Hidden, LocalVocabPad>>,
    pub sampler: ArgmaxSampler<LocalVocabPad, Chips>,
}

#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn flash_next_full_step_48l(
    device: &mut Device,
    model: &NpuFullStep48L,
    state: &mut FlashGdnFullState,
    input: &LayerRows,
    gates: &FlashGdnGates,
    index_query: &FlashIndexQuery,
    index_keys: &FlashIndexKeys,
    index_table: &FlashIndexTable,
    kv_cache: &FlashQsaCache,
    host_ple: &FlashStreams,
    live: &Value<Chips>,
    select_offsets: &SelectedOffsets,
    select_live: &Value<Chips>,
) -> SelectedTokens {
    full_step_48l_schedule::full_step_48l(
        device,
        model,
        state,
        input,
        gates,
        index_query,
        index_keys,
        index_table,
        kv_cache,
        host_ple,
        live,
        select_offsets,
        select_live,
    )
}

#[derive(DeviceSend)]
pub struct NpuGdnFullPrefillLayer {
    pub base: NpuGdnPrefillLayer,
    pub conv: FlashGdnConv,
}

impl<'a, Env: Copy>
    Module<(&'a PrefillStreams, &'a PrefillGdnGates, &'a Value<Chips>), Env, &mut FlashGdnFullState>
    for NpuGdnFullPrefillLayer
{
    type Output = PrefillStreams;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut FlashGdnFullState,
        (streams, gates, live): (&'a PrefillStreams, &'a PrefillGdnGates, &'a Value<Chips>),
    ) -> PrefillStreams {
        gdn_full_prefill_block_schedule::gdn_full_prefill_block(
            device, self, state, streams, gates, live,
        )
    }
}

#[derive(DeviceSend)]
pub struct NpuFullStep48LPrefill {
    pub gdn: NpuGdnFullPrefillLayer,
    pub qsa: NpuQsaPrefillLayer,
    pub ple: HostPleResidual<2>,
    pub final_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub lm_head: RowSelectedLmHead<PackedFp8Linear<Hidden, LocalVocabPad>>,
    pub sampler: ArgmaxSampler<LocalVocabPad, Chips>,
}

#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn flash_next_full_step_48l_prefill(
    device: &mut Device,
    model: &NpuFullStep48LPrefill,
    state: &mut FlashGdnFullState,
    input: &PrefillRows,
    gates: &PrefillGdnGates,
    index_query: &PrefillIndexQuery,
    index_keys: &FlashIndexKeys,
    index_table: &PrefillIndexTable,
    kv_cache: &FlashQsaCache,
    host_ple: &PrefillStreams,
    live: &Value<Chips>,
    select_offsets: &SelectedOffsets,
    select_live: &Value<Chips>,
) -> SelectedTokens {
    full_step_48l_prefill_schedule::full_step_48l_prefill(
        device,
        model,
        state,
        input,
        gates,
        index_query,
        index_keys,
        index_table,
        kv_cache,
        host_ple,
        live,
        select_offsets,
        select_live,
    )
}
