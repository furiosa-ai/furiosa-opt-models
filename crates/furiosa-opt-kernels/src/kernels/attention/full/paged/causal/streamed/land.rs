//! Moves queries and cached keys and values into the slices that multiply them.

use super::*;
use crate::primitives::{Entry, Map, Transport, ZipWith, contramap, flat_map, map, zip_with};
use crate::tensor::cache::{Block, Blocks, Layer};

/// Loads query block `.2` beside the blocks loaded before it.
pub fn land_queries<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    device: &mut Device,
    query: &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
    queries: &mut Queried<Chips, All, KvHeads, Groups, Head>,
    block: usize,
) {
    // SAFETY: a block is consecutive rows.
    let from = unsafe { query.view().reshape::<Chips, m![{ B<All, KvHeads> }, { Q<KvHeads> }, KvHeads, Groups, Head]>() }
        .tile::<m![{ B<All, KvHeads> }], 1, m![{ B<All, KvHeads> } = 1 # ({ B<All, KvHeads> }), { Q<KvHeads> }, KvHeads, Groups, Head]>(block);
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            from,
            queries
                .view_mut()
                .tile::<m![{ B<All, KvHeads> }], 1, BlockRowsSlot<All, KvHeads, Groups, Head>>(
                    block,
                ),
        ),
    );
}

/// Loads the keys and values of span `.2` from a layer's cache blocks.
pub fn land_span<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    W: AxisName,
>(
    device: &mut Device,
    (table, pool): (
        &BlockTable<W, Chips>,
        Layer<&Blocks<KvHeads, Head, Block, D, Chips>>,
    ),
    span: usize,
) -> Landed<D, Chips, KvHeads, Head> {
    // SAFETY: table offsets address whole blocks of this layer's cache.
    let landed: DmTensor<
        D,
        Chips,
        Cluster<KvHeads>,
        Landing<KvHeads>,
        m![Block % 4, KeyValue, Head],
    > = flat_map::<DmTensor<_, _, _, _, _>, (), _>(
        device,
        (
            unsafe { Entry::unchecked(&pool.blocks.tokens, pool.entry) },
            &entries::<Chips, KvHeads, W>(table, span),
        ),
    );
    // SAFETY: a block's 16 tokens are 4 slices x 4 tokens in `Spread`.
    unsafe { landed.reshape() }
}

/// Casts a span's cached keys to BF16.
pub fn decode_keys<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
>(
    device: &mut Device,
    key: &Landed<R, Chips, KvHeads, Head>,
    keys: &mut Key<Chips, KvHeads, Head>,
) {
    map(
        device,
        Map::<DmTensor<bf16, _, _, _, m![{ K<KvHeads> } % 4, Head]>>::cast(),
        (tokens(key, 0), keys.view_mut()),
    );
}

/// Casts a span's cached values to BF16, ahead of their ones channels.
pub fn decode_values<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
>(
    device: &mut Device,
    value: &Landed<R, Chips, KvHeads, Head>,
    values: &mut Values<Chips, KvHeads, Head>,
) {
    map(
        device,
        Map::<DmTensor<bf16, _, _, _, m![{ K<KvHeads> } % 4, Head]>>::cast(),
        (tokens(value, 1), channels(values)),
    );
}

/// As [`decode_values`], with the values of keys past the last live one zeroed.
pub fn decode_live_values<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
>(
    device: &mut Device,
    value: &Landed<R, Chips, KvHeads, Head>,
    values: &mut Values<Chips, KvHeads, Head>,
    dead: &Dead<Chips, KvHeads, Head>,
) {
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, _, _, _, m![{ K<KvHeads> } % 4, Head]>>::eights(|x, dead| {
            x.tagged(dead).and(Branched::imm(HIDDEN, 0.0f32))
        }),
        (tokens(value, 1), dead, channels(values)),
    );
}

fn channels<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    values: &mut Values<Chips, KvHeads, Head>,
) -> DmTensorViewMut<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Spread<KvHeads>,
    m![{ K<KvHeads> } % 4, Head #{!} ({ C<Head> })],
> {
    // SAFETY: value channels precede the 32 ones channels in `C<Head>`.
    unsafe {
        values
            .view_mut()
            .reshape::<Chips, Cluster<KvHeads>, Spread<KvHeads>, m![
                { K<KvHeads> } % 4,
                Head #{!} ({ C<Head> })
            ]>()
    }
}

fn entries<Chips: M + 'static, KvHeads: AxisName, W: AxisName>(
    table: &BlockTable<W, Chips>,
    span: usize,
) -> HbmTensor<i32, Chips, m![{ K<KvHeads> } / Block]> {
    type Span<KvHeads, W> = m![{ Symbol<Spans<KvHeads, W>> }];
    // SAFETY: span entries are contiguous in `table`.
    unsafe {
        table
            .view().reshape::<Chips, m![{ Span<KvHeads, W> }, { K<KvHeads> } / Block]>()
            .tile::<
                Span<KvHeads, W>,
                1,
                m![{ Span<KvHeads, W> } = 1 # ({ Span<KvHeads, W> }), { K<KvHeads> } / Block],
            >(span)
            .alias()
    }
}

fn tokens<R: Scalar, Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    landed: &Landed<R, Chips, KvHeads, Head>,
    kv: usize,
) -> DmTensorView<
    '_,
    R,
    Chips,
    Cluster<KvHeads>,
    Spread<KvHeads>,
    m![{ K<KvHeads> } % 4, KeyValue = 1 # 2, Head],
> {
    landed
        .view()
        .tile::<m![KeyValue], 1, m![{ K<KvHeads> } % 4, KeyValue = 1 # 2, Head]>(kv)
}
