//! Casts a span of cached keys and values to what the contractions read.

use crate::ops::primitives::method::Main;
use crate::ops::primitives::{Contramap, Turn, ZipWith};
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
        ZipWith::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Keys % { SLICE_KEYS }, Head]>>::eights(
            Main,
            |x, ()| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32))
            },
        )
        .forward(device, (tokens(landed, 0), (), key.view_mut()));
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
        Contramap::<_, Turn<m![KvHeads % 2], m![Head], m![Keys % { SLICE_KEYS }], Main>>::new()
            .forward(device, tokens(landed, 1))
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
        ZipWith::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Head, Keys % { SLICE_KEYS }]>>::eights(
            Main,
            |x, ()| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32))
            },
        )
        .forward(device, (transposed.view(), (), channels));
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
