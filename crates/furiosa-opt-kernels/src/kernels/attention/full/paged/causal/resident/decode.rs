//! Casts a span of cached keys and values to what the contractions read.

use crate::primitives::contramap::Columns;

use crate::primitives::{Transport, ZipWith, contramap, tag, zip_with};
use furiosa_opt_std::prelude::*;

use super::*;

/// Casts a span's cached keys to BF16; keys never written read as zero.
pub fn decode_keys<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    landed: &Landed<Chips, KvHeads, Head>,
    key: &mut Key<Chips, KvHeads, Head>,
) {
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Keys % { SLICE_KEYS }, Head]>>::eights(
            |x, ()| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((CLEARED, 0.0f32), (SECOND_CLEARED, 0.0f32)))
            },
        ),
        (tokens(landed, 0), (), key.view_mut()),
    );
}

/// Turns a span's cached values channel first.
pub fn transpose_values<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    landed: &Landed<Chips, KvHeads, Head>,
) -> Transposed<Chips, KvHeads, Head> {
    contramap::<
        _,
        { Transport::Te(Tu::Main) },
        Columns<f8e4m3, m![KvHeads % 2], m![Head], m![Keys % { SLICE_KEYS }]>,
        _,
    >(device, tokens(landed, 1))
}

/// Casts a span's turned values to BF16, ahead of their ones channels.
pub fn decode_values<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    transposed: &Transposed<Chips, KvHeads, Head>,
    value: &mut Value<Chips, KvHeads, Head>,
) {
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
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Head, Keys % { SLICE_KEYS }]>>::eights(
            |x, ()| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((CLEARED, 0.0f32), (SECOND_CLEARED, 0.0f32)))
            },
        ),
        (transposed.view(), (), channels),
    );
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
            .view().reshape::<Chips, Cluster<KvHeads>, Slices, m![
                Keys % { SLICE_KEYS },
                KeyValue,
                KvHeads % 2,
                Head
            ]>()
    }
    .tile::<m![KeyValue], 1, m![Keys % { SLICE_KEYS }, KeyValue = 1 # 2, KvHeads % 2, Head]>(kv)
}
