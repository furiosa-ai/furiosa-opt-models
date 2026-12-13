//! Runtime-count token embedding gather and 4-stream expansion for the 43-layer step.

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::types::{C4Hidden, C4LocalRows, C4Streams, HashVocab, StrictLive, StrictStreamsHbm};

axes![EmbTile = 64];

const EMBED_ROW_SHIFT: i32 = 13;

pub fn run_embed(
    device: &mut Device,
    table: &HbmTensor<bf16, Chips, m![HashVocab, C4Hidden]>,
    token_ids: &HbmTensor<i32, Chips, m![C4LocalRows]>,
    live_local: &StrictLive,
    streams: &mut StrictStreamsHbm,
) {
    let n_local = live_local.extent::<m![C4LocalRows]>();
    if n_local == 0 {
        return;
    }
    let tiles = (n_local + EmbTile::SIZE - 1) / EmbTile::SIZE;
    let tok_tiles = unsafe {
        token_ids
            .view()
            .reshape::<Chips, m![C4LocalRows / 64, EmbTile]>()
    };

    for t in 0..tiles {
        let ids_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![EmbTile]> = tok_tiles
            .clone()
            .tile::<
                m![C4LocalRows / 64],
                1,
                m![C4LocalRows / 64 = 1 # (C4LocalRows / 64), EmbTile],
            >(t)
            .to_dm(&mut device.tdma);
        let off_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![EmbTile]> = device
            .main
            .begin(ids_dm.view())
            .fetch::<m![EmbTile / 8], m![EmbTile % 8]>()
            .collect::<m![EmbTile / 8], m![EmbTile % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::LeftShift, EMBED_ROW_SHIFT)
            .vector_final()
            .commit_trim::<m![EmbTile % 8]>()
            .commit();
        drop(ids_dm);
        let off_hbm: HbmTensor<i32, Chips, m![EmbTile]> = off_dm.to_hbm(&mut device.tdma);
        drop(off_dm);

        let emb_dm: DmTensor<
            bf16,
            Chips,
            m![EmbTile / 32],
            m![EmbTile % 32, C4Hidden / 512],
            m![C4Hidden % 512],
        > = table
            .view()
            .gather::<m![HashVocab], m![C4Hidden]>()
            .by_byte_offsets::<m![EmbTile]>(&off_hbm)
            .to_dm(&mut device.tdma);
        drop(off_hbm);

        let exp_dm: DmTensor<
            bf16,
            Chips,
            m![EmbTile / 32],
            m![EmbTile % 32, C4Hidden / 512],
            m![C4Streams, C4Hidden % 512],
        > = device
            .main
            .begin(emb_dm.view())
            .fetch::<m![C4Streams, C4Hidden % 512 / 16], m![C4Hidden % 16]>()
            .collect::<m![C4Streams, C4Hidden % 512 / 16], m![C4Hidden % 16]>()
            .commit_trim::<m![C4Hidden % 16]>()
            .commit();
        drop(emb_dm);

        exp_dm.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                streams
                    .view_mut()
                    .reshape::<Chips, m![C4LocalRows / 64, EmbTile, C4Streams, C4Hidden]>()
            }
            .tile::<
                m![C4LocalRows / 64],
                1,
                m![C4LocalRows / 64 = 1 #{!} (C4LocalRows / 64), EmbTile, C4Streams, C4Hidden],
            >(t),
        );
        drop(exp_dm);
    }
}
