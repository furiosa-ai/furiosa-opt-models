//! Casts a span of cached keys and values to what the contractions read.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Casts a span's cached keys to BF16; keys never written read as zero.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecodeKeys;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<(
        &Landed<Chips, KvHeads, Head>,
        &mut Key<Chips, KvHeads, Head>,
    )> for DecodeKeys
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (landed, key): (
            &Landed<Chips, KvHeads, Head>,
            &mut Key<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        device
            .main
            .begin(tokens(landed, 0))
            .fetch::<m![KvHeads % 2, Keys % { SLICE_KEYS }, Head / 8], m![Head % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![KvHeads % 2, Keys % { SLICE_KEYS }, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(f32::INFINITY),
                Cmp::Greater(f32::NEG_INFINITY),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(
                LogicBinaryOpF32::BitAnd,
                Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32),
            )
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit_view(key.view_mut());
    }
}
/// Turns a span's cached values channel first.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct TransposeValues;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName> Module<&Landed<Chips, KvHeads, Head>>
    for TransposeValues
{
    type Output = Transposed<Chips, KvHeads, Head>;

    fn forward(&self, device: &mut Device, landed: &Landed<Chips, KvHeads, Head>) -> Self::Output {
        device
        .main
        .begin(tokens(landed, 1))
        .fetch::<m![KvHeads % 2, Head / 16, Keys % { SLICE_KEYS }], m![Head % 16]>()
        .collect::<m![KvHeads % 2, Head / 16, Keys % { SLICE_KEYS }], m![Head % 16 # 32]>()
        .transpose::<
            m![KvHeads % 2, Head / 16, Keys % { SLICE_KEYS } / 8, Head % 16],
            m![Keys % 8 # 32],
        >()
        .commit_trim::<m![Keys % 8]>()
        .commit()
    }
}
/// Casts a span's turned values to BF16, ahead of their ones channels.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecodeValues;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<(
        &Transposed<Chips, KvHeads, Head>,
        &mut Value<Chips, KvHeads, Head>,
    )> for DecodeValues
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (transposed, value): (
            &Transposed<Chips, KvHeads, Head>,
            &mut Value<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        // SAFETY: value channels precede the 16 ones channels.
        let channels = unsafe {
            value
                .view_mut()
                .reshape::<Chips, Cluster<KvHeads>, Slices, m![
                    KvHeads % 2,
                    Head #{!} ({ Ch<Head> }),
                    Keys % { SLICE_KEYS }
                ]>()
        };
        device
            .main
            .begin(transposed.view())
            .fetch::<m![KvHeads % 2, Head, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![KvHeads % 2, Head, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(f32::INFINITY),
                Cmp::Greater(f32::NEG_INFINITY),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(
                LogicBinaryOpF32::BitAnd,
                Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32),
            )
            .vector_final()
            .cast::<bf16, m![Keys % 8 # 16]>()
            .commit_trim::<m![Keys % 8]>()
            .commit_view(channels);
    }
}

fn tokens<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    landed: &Landed<Chips, KvHeads, Head>,
    kv: usize,
) -> DmTensorView<
    '_,
    f8e4m3,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Keys % { SLICE_KEYS }, KeyValue = 1 # 2, KvHeads % 2, Head],
> {
    // SAFETY: `Keys % SLICE_KEYS / Block * Block == Keys % SLICE_KEYS`.
    unsafe {
        landed
            .view()
            .reshape::<Chips, Cluster<KvHeads>, Slices, m![
                Keys % { SLICE_KEYS },
                KeyValue,
                KvHeads % 2,
                Head
            ]>()
    }
    .tile::<m![KeyValue], 1, m![Keys % { SLICE_KEYS }, KeyValue = 1 # 2, KvHeads % 2, Head]>(kv)
}
