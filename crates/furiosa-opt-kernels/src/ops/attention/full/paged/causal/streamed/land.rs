//! Moves queries and cached keys and values into the slices that multiply them.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::tensor::cache::{Blocks, Layer};

/// Loads query block `.2` beside the blocks loaded before it.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandQueries;

impl<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
        &mut Queried<Chips, All, KvHeads, Groups, Head>,
        usize,
    )> for LandQueries
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (query, queries, block): (
            &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
            &mut Queried<Chips, All, KvHeads, Groups, Head>,
            usize,
        ),
    ) -> Self::Output {
        // SAFETY: a block is consecutive rows.
        let from = unsafe {
            query.view().reshape::<Chips, m![{ B<All, KvHeads> }, { Q<KvHeads> }, KvHeads, Groups, Head]>()
        }
        .tile::<m![{ B<All, KvHeads> }], 1, m![{ B<All, KvHeads> } = 1 # ({ B<All, KvHeads> }), { Q<KvHeads> }, KvHeads, Groups, Head]>(block);
        from.to_dm_view(
            &mut device.tdma,
            queries
                .view_mut()
                .tile::<m![{ B<All, KvHeads> }], 1, BlockRowsSlot<All, KvHeads, Groups, Head>>(
                    block,
                ),
        );
    }
}

/// Loads the keys and values of span `.2` from a layer's cache blocks.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandSpan;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName, D: MaterializableScalar, W: AxisName>
    Module<(
        (
            &BlockTable<W, Chips>,
            Layer<&Blocks<KvHeads, Head, D, Chips>>,
        ),
        usize,
    )> for LandSpan
{
    type Output = Landed<D, Chips, KvHeads, Head>;

    fn forward(
        &self,
        device: &mut Device,
        ((table, pool), span): (
            (
                &BlockTable<W, Chips>,
                Layer<&Blocks<KvHeads, Head, D, Chips>>,
            ),
            usize,
        ),
    ) -> Self::Output {
        // SAFETY: table offsets address whole blocks of this layer's cache.
        let landed: DmTensor<
            D,
            Chips,
            Cluster<KvHeads>,
            Landing<KvHeads>,
            m![Block % 4, KeyValue, Head],
        > = unsafe {
            pool.blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries::<Chips, KvHeads, W>(table, span))
                .entry(pool.entry)
                .unchecked()
                .to_dm(&mut device.tdma)
        };
        // SAFETY: a block's 16 tokens are 4 slices x 4 tokens in `Spread`.
        unsafe { landed.reshape() }
    }
}
/// Casts a span's cached keys to BF16.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecodeKeys;

impl<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
>
    Module<(
        &Landed<R, Chips, KvHeads, Head>,
        &mut Key<Chips, KvHeads, Head>,
    )> for DecodeKeys
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (key, keys): (
            &Landed<R, Chips, KvHeads, Head>,
            &mut Key<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        device
            .main
            .begin(tokens(key, 0))
            .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit_view(keys.view_mut());
    }
}
/// Casts a span's cached values to BF16, ahead of their ones channels.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecodeValues;

impl<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
>
    Module<(
        &Landed<R, Chips, KvHeads, Head>,
        &mut Values<Chips, KvHeads, Head>,
    )> for DecodeValues
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (value, values): (
            &Landed<R, Chips, KvHeads, Head>,
            &mut Values<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        device
            .main
            .begin(tokens(value, 1))
            .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit_view(channels(values));
    }
}

/// As [`DecodeValues`], with the values of keys past the last live one zeroed.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecodeLiveValues;

impl<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
>
    Module<(
        &Landed<R, Chips, KvHeads, Head>,
        &mut Values<Chips, KvHeads, Head>,
        &Dead<Chips, KvHeads, Head>,
    )> for DecodeLiveValues
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (value, values, dead): (
            &Landed<R, Chips, KvHeads, Head>,
            &mut Values<Chips, KvHeads, Head>,
            &Dead<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        device
            .main
            .begin(tokens(value, 1))
            .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_tagged(dead)
            .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(HIDDEN, 0.0f32))
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit_view(channels(values));
    }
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
            .view()
            .reshape::<Chips, m![{ Span<KvHeads, W> }, { K<KvHeads> } / Block]>()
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
