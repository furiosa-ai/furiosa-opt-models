//! K-EXAONE tensor-parallel decoder. Each attention and feed-forward block
//! adds its four output shards just once. Wide prefill keeps one residual
//! band per chip and replicates normalized rows for the next projection.

use crate::Module;
use crate::models::decoder::exaone_moe::{Chips, *};
use crate::modules::feedforward::exaone::Routed;
use crate::ops::attention::Strategy;
use crate::ops::{
    attention::{self, gqa::PageSource},
    collective::AllReduce,
    embedding::{Embedding, Ids},
    index::{gather::Gather, scatter::Scatter},
    linear::{
        self, Matrix,
        kernel::{Contraction, InputBatch, Resident, Result, Source, output},
    },
    normalization::{InDm, RmsNorm, Spread},
    pointwise::{activation::Silu, multiply::Multiply},
    rotary::RotaryEmbedding,
};
use crate::tensor::{
    axis::Single,
    cache::{Blocks, KeyValue},
    live::Live,
    mapping::{BroadcastClusters, Rows as Layout},
    parallel::Parallel,
    scalar::F32,
};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

mod decode;
mod paired;
mod segmented;
mod verify;

type Rows<R, W = Hidden> = HbmTensor<bf16, Chips, m![R, W]>;
type QueryTile = Resident<Hidden, LocalQuery, Chips>;
type AttentionTiles<R> = (QueryTile, decode::KeyTile<R>);
type Pool = Blocks<LocalKvHeads, Head, bf16, Chips>;
type PerSlice<R> = m![{ linear::Groups<R> },Single];
type HeadLanes<R> = m![{ Layout<R>::Lanes } # 8, LocalKvHeads, 1 # 16];
type GroupLanes<R> = m![{ Layout<R>::Lanes } # 8, LocalKvHeads, Groups, 1 # 2];
type Heads<R, S> = DmTensor<bf16, Chips, BroadcastClusters, S, m![{ PerSlice<R> }, Head]>;
type Attend = attention::Attention<
    PhantomData<(LocalKvHeads, Groups, Head)>,
    F32<{ attention::geometry::scale(Head::SIZE) }>,
    { Strategy::Windows },
>;

impl<H> ForCausalLM<Routed<Hidden>, H> {
    /// Run a full launch, retaining exactly the rows the caller selected for the
    /// vocabulary projection. The cache advances for every input token.
    pub fn forward<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Cache,
    ) -> Tokens<K>
    where
        H: for<'a> Module<&'a Rows<K>, Output = Tokens<K>>,
    {
        let selected = self.model.forward(device, input, cache);
        self.lm_head.forward(device, &selected)
    }
}

impl<H, R: AxisName, K: AxisName> crate::Module<(&Input<R, K>, &mut Cache)>
    for ForCausalLM<Routed<Hidden>, H>
where
    H: for<'a> Module<&'a Rows<K>, Output = Tokens<K>>,
{
    type Output = Tokens<K>;
    fn forward(
        &self,
        device: &mut Device,
        (input, cache): (&Input<R, K>, &mut Cache),
    ) -> Tokens<K> {
        self.forward(device, input, cache)
    }
}

impl<V: AxisName> Embeddings<V> {
    /// Reassemble each selected embedding in checkpoint column order. This
    /// exchanges only the selected BF16 rows and performs no arithmetic.
    pub fn forward<R: AxisName>(&self, device: &mut Device, tokens: &Tokens<R>) -> Rows<R> {
        const {
            assert!(Hidden::SIZE == Chips::SIZE * LocalHidden::SIZE);
        }
        let mut ids = Ids::<R, Chips>::new();
        tokens.view().to_hbm_view(&mut device.tdma, ids.view_mut());
        let embedding = Embedding::<V, LocalHidden, Chips, _>::new(self.weight.tensor());
        let local: Rows<R, LocalHidden> = embedding.forward(device, &ids).to_hbm(&mut device.tdma);
        let mut rows: HbmTensor<bf16, m![4], m![R, { Chips }, LocalHidden]> = HbmTensor::new();
        local.view().to_hbm_view(&mut device.tdma, rows.view_mut());
        // SAFETY: the four consecutive column shards form one complete
        // Hidden vector for each row, replicated across all four chips.
        unsafe { rows.reshape() }
    }
}

impl Model<Routed<Hidden>> {
    pub fn forward<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Cache,
    ) -> Rows<K> {
        let rest = input.full.rest.extent::<m![Windows]>();
        let embedded = self.embed_tokens.forward(device, &input.ids);
        // Full-width continuations share one expert dispatch while
        // preserving the BF16 partitions and scaling used by decode.
        let mut rows = if const { matches!(R::SIZE, 32 | 64 | 128) && K::SIZE == R::SIZE } {
            self.layers
                .dense
                .verify(device, input, &mut cache[0], embedded, true)
        } else {
            self.layers
                .dense
                .forward(device, input, &mut cache[0], embedded, true, rest)
        };
        // The first three layers of each group rotate Q and K over a local window.
        // The fourth reads its full causal history without position rotation.
        if const { R::SIZE <= 16 } {
            // The final routed projection leaves the transfer engine free.
            // Carry the early projection weights into the next layer.
            let layers = &self.layers.sparse;
            let stage = |d: &mut Device, i: usize| layers[i].stage_query::<R>(d);
            // The valid KV prefix stays fixed for this entire decode step.
            let live = input.active();
            let mut tiles = stage(device, 0);
            for i in 1..DEPTH {
                let layer = &layers[i - 1];
                let residual = layer.attend(
                    device,
                    input,
                    &mut cache[i],
                    rows,
                    i % 4 != 3,
                    rest,
                    Some((tiles, live)),
                );
                // The final iteration has no consumer for these tiles.
                // Its empty buffers are dropped before any read.
                let next = |d: &mut Device| {
                    if i < DEPTH - 1 {
                        stage(d, i)
                    } else {
                        (DmTensor::new(), DmTensor::new())
                    }
                };
                (rows, tiles) = layer.mlp.with_prefetch(
                    device,
                    &residual,
                    &layer.post_attention_layernorm,
                    next,
                );
            }
        } else if const { matches!(R::SIZE, 32 | 64) && K::SIZE == R::SIZE } {
            let layers = &self.layers.sparse;
            let stage = |d: &mut Device, i: usize| load_weight(d, &layers[i].self_attn.q_proj);
            let mut query = stage(device, 0);
            for i in 1..DEPTH {
                let next = |d: &mut Device| {
                    if i < DEPTH - 1 {
                        stage(d, i)
                    } else {
                        QueryTile::new()
                    }
                };
                (rows, query) = layers[i - 1].grouped(
                    device,
                    input,
                    &mut cache[i],
                    rows,
                    i % 4 != 3,
                    query,
                    next,
                );
            }
        } else if const { R::SIZE == 128 && K::SIZE == R::SIZE } {
            for i in 1..DEPTH {
                rows = self.layers.sparse[i - 1].verify(
                    device,
                    input,
                    &mut cache[i],
                    rows,
                    i % 4 != 3,
                );
            }
        } else {
            for i in 1..DEPTH {
                rows = self.layers.sparse[i - 1].forward(
                    device,
                    input,
                    &mut cache[i],
                    rows,
                    i % 4 != 3,
                    rest,
                );
            }
        }
        let selected: Rows<K> = if const { R::SIZE == 1 && K::SIZE == 1 } {
            // SAFETY: the only valid byte offset into this one-row table is zero.
            // The output has the same chip and feature layout, including on a discarded step.
            unsafe { rows.reshape() }
        } else {
            Gather.forward(device, (&rows, &input.keep))
        };
        normalize(device, &self.norm, &selected)
    }
}

impl<R: AxisName, K: AxisName> Input<R, K> {
    fn active(&self) -> Live<(), R> {
        if const { R::SIZE == 1 } {
            Live::all()
        } else {
            Live::read(&self.live)
        }
    }
}

impl<F> Layer<F> {
    // At sixteen rows, stage all of Q and both copies of K during
    // the last routed projection. The eight-row schedule still
    // finishes the last quarter of Q during normalization.
    fn stage_query<R: AxisName>(&self, device: &mut Device) -> AttentionTiles<R> {
        let q = if const { R::SIZE <= 4 || R::SIZE == 16 } {
            load_weight(device, &self.self_attn.q_proj)
        } else {
            let mut tile = QueryTile::new();
            self.self_attn.load_query::<3>(device, &mut tile, 0);
            tile
        };
        let k = if const { matches!(R::SIZE, 4 | 16) } {
            self.self_attn
                .k_proj
                .weight
                .tensor()
                .to_dm(&mut device.tdma)
        } else {
            DmTensor::new()
        };
        (q, k)
    }

    pub fn forward<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        rows: Rows<R>,
        sliding: bool,
        rest: usize,
    ) -> Rows<R>
    where
        F: for<'a> Module<(&'a Rows<R>, &'a Norm<Hidden>), Output = Rows<R>>,
    {
        let residual = self.attend(device, input, cache, rows, sliding, rest, None);
        self.mlp
            .forward(device, (&residual, &self.post_attention_layernorm))
    }

    fn attend<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        rows: Rows<R>,
        sliding: bool,
        rest: usize,
        tiles: Option<(AttentionTiles<R>, Live<(), R>)>,
    ) -> Rows<R> {
        let attended = self.self_attn.forward(
            device,
            input,
            cache,
            &rows,
            &self.input_layernorm,
            tiles,
            sliding,
            rest,
        );
        add_shards(device, &rows, attended)
    }
}

fn add_shards<R: AxisName>(device: &mut Device, residual: &Rows<R>, partial: Rows<R>) -> Rows<R> {
    AllReduce::<Parallel<4>>::default().forward(device, (residual, partial))
}

type PackedSlices = m![Hidden/256 #32,1 #8];
type Packed<R> = DmTensor<bf16, Chips, m![2], PackedSlices, m![R, Hidden % 256]>;

/// Gather adjacent RMSNorm chunks in groups of eight before HBM writeback.
fn pack<R: AxisName>(device: &mut Device, normalized: &Spread<Hidden, R, Chips>) -> Packed<R> {
    device
        .main
        .begin(normalized.view())
        .fetch::<m![R], m![Hidden % 32]>()
        .switch::<PackedSlices, m![R, Hidden % 256 / 32]>(SwitchConfig::CustomBroadcast {
            ring_size: 8,
        })
        .collect::<m![R, Hidden % 256 / 16], m![Hidden % 16]>()
        .commit_trim::<m![Hidden % 16]>()
        .commit()
}

fn normalize<R: AxisName>(device: &mut Device, norm: &Norm<Hidden>, rows: &Rows<R>) -> Rows<R> {
    if const { R::SIZE >= 128 } {
        return normalize_prefill(device, norm, rows, |_| ())
            .0
            .to_hbm(&mut device.tdma);
    }
    let spread: Spread<Hidden, R, Chips> = rows.to_dm(&mut device.tdma);
    let normalized = norm.forward(device, &spread);
    pack::<R>(device, &normalized).to_hbm(&mut device.tdma)
}

type Half<R> = linear::rows::Half<R>;
type Clusters<R> = m![R / ({Symbol<Half<R>>})];
type NormTile<R> =
    DmTensor<bf16, Chips, Clusters<R>, PackedSlices, m![R % ({Symbol<Half<R>>}), Hidden % 256]>;

/// Issue the next weight transfer once the rows and RMS gain are in DM.
/// The contraction can consume those coefficients after normalization.
fn normalize_prefill<R: AxisName, T>(
    device: &mut Device,
    norm: &Norm<Hidden>,
    rows: &Rows<R>,
    prefetch: impl FnOnce(&mut Device) -> T,
) -> (NormTile<R>, T) {
    // Divide prefill rows between the two clusters. Each retains a
    // complete RMS reduction for its own rows, up to 128 per cluster.
    type Stripe<R> = DmTensor<
        bf16,
        Chips,
        Clusters<R>,
        m![Hidden / 32 # 256],
        m![R % ({Symbol<Half<R>>}), Hidden % 32],
    >;
    const {
        assert!(R::SIZE == 2 * Half::<R>::SIZE);
    }
    // Read 128 adjacent features per slice. Each ring of four slices
    // takes four row bands, then exchanges 32-feature strips so RMSNorm
    // sees the original feature order and reduction tree for every row.
    type Band<R> = m![{Symbol<Half<R>>} / 4];
    type Groups<R> = m![R % ({Symbol<Half<R>>}) / ({Band<R>})];
    type Input<R> = DmTensor<
        bf16,
        Chips,
        Clusters<R>,
        m![Hidden / 128 # 64, {Groups<R>}],
        m![R % ({Band<R>}), Hidden % 128],
    >;
    type Packets<R> = m![R % ({Band<R>}), Hidden % 32 / 16, {Groups<R>}];
    let input: Input<R> = rows.to_dm(&mut device.tdma);
    let stripe: Stripe<R> = device
        .main
        .begin(input.view())
        .fetch::<m![R % ({Band<R>}), Hidden % 128 / 32, Hidden % 32 / 16], m![Hidden % 16]>()
        .switch::<m![Hidden / 32 # 256], Packets<R>>(SwitchConfig::InterTranspose {
            slice1: 4,
            slice0: 1,
            time0: 2,
        })
        .collect::<Packets<R>, m![Hidden % 16]>()
        .commit_trim::<m![Hidden % 16]>()
        .commit();
    // SAFETY: the cluster coordinate is fixed and each slice holds
    // all of that cluster's rows in their original order.
    let spread: Spread<Hidden, Half<R>, Chips> = unsafe { stripe.reshape() };
    let gain: InDm<Hidden, Chips> = norm.weight().tensor().to_dm(&mut device.tdma);
    let norm = RmsNorm::<Hidden, EPSILON, Chips, _>::new(gain);
    let next = prefetch(device);
    let normalized = norm.forward(device, &spread);
    // SAFETY: restore the cluster coordinate after normalization.
    let out: NormTile<R> = unsafe { pack(device, &normalized).reshape() };
    (out, next)
}

impl Attention {
    // Name the four groups of 16 columns in each slice's 64-column
    // output block. Splitting on this axis keeps all slices receiving
    // data during both transfers, with no change to the dot products.
    fn load_query<const N: usize>(&self, device: &mut Device, target: &mut QueryTile, at: usize) {
        const {
            assert!(LocalQuery::SIZE == 2048 && Hidden::SIZE == 6144);
            assert!(Contraction::<Hidden, LocalQuery>::SIZE == 384);
            assert!(<linear::kernel::Block<Hidden, LocalQuery> as M>::SIZE == 64);
        }
        axes![Stripe = 4];
        // SAFETY: both views only split the 64 contiguous output rows
        // of each block. The 16 input parts and the two clusters retain
        // the normal projection layout.
        let source = unsafe {
            self.q_proj
                .weight
                .tensor()
                .view()
                .reshape::<Chips, m![LocalQuery / 64, Stripe, LocalQuery % 16, Hidden]>()
        };
        type Slices = m![LocalQuery % 1024 / 64, Hidden / 384];
        type Elements = m![Stripe, LocalQuery % 16, Hidden % 384];
        let dest = unsafe {
            target
                .view_mut()
                .reshape::<Chips, m![LocalQuery / 1024], Slices, Elements>()
        };
        source
            .tile::<m![Stripe], N, m![LocalQuery/64,Stripe={N}#4,LocalQuery%16,Hidden]>(at)
            .to_dm_view(
                &mut device.tdma,
                dest.tile::<m![Stripe], N, m![Stripe={N}#{!}4,LocalQuery%16,Hidden%384]>(at),
            );
    }

    // Keep every slice busy while transferring part of the output
    // matrix alongside the QKV projections.
    fn load_output<const N: usize>(
        &self,
        device: &mut Device,
        target: &mut Resident<LocalQuery, Hidden, Chips>,
        at: usize,
    ) {
        const {
            assert!(Hidden::SIZE == 6144 && LocalQuery::SIZE == 2048);
            assert!(Contraction::<LocalQuery, Hidden>::SIZE == 2048);
            assert!(<linear::kernel::Block<LocalQuery, Hidden> as M>::SIZE == 12);
        }
        axes![Stripe = 6];
        // SAFETY: split the 12 output rows on every slice into six
        // equal groups. Each row still holds one full 2048-column vector.
        // Both views keep the two clusters and the same slice order.
        let source = unsafe {
            self.o_proj
                .weight
                .tensor()
                .view()
                .reshape::<Chips, m![Hidden / 12, Stripe, Hidden % 2, LocalQuery]>()
        };
        type Slices = m![Hidden % 3072 / 12, LocalQuery / 2048];
        type Elements = m![Stripe, Hidden % 2, LocalQuery % 2048];
        let dest = unsafe {
            target
                .view_mut()
                .reshape::<Chips, m![Hidden / 3072], Slices, Elements>()
        };
        source
            .tile::<m![Stripe], N, m![Hidden/12,Stripe={N}#6,Hidden%2,LocalQuery]>(at)
            .to_dm_view(
                &mut device.tdma,
                dest.tile::<m![Stripe], N, m![Stripe={N}#{!}6,Hidden%2,LocalQuery%2048]>(at),
            );
    }

    fn scatter<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        sliding: bool,
        (query, key, value): (Rows<R, LocalQuery>, Rows<R, LocalKv>, Rows<R, LocalKv>),
    ) -> Queries<R> {
        self.scatter_from(
            device,
            input,
            cache,
            sliding,
            (query.view(), key.view(), value.view()),
            None,
        )
    }

    // Decode can supply views of the reduced projections in DM.
    // Other widths use contiguous rows in HBM. Both retain the KV
    // head order, with eight queries per key.
    fn scatter_from<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        sliding: bool,
        (q, k, v): (
            impl Source<Chips = Chips>,
            impl Source<Chips = Chips>,
            impl Source<Chips = Chips>,
        ),
        live: Option<Live<(), R>>,
    ) -> Queries<R> {
        const {
            assert!(Head::SIZE == 128 && Groups::SIZE == 8);
            assert!(LocalKv::SIZE == LocalKvHeads::SIZE * Head::SIZE);
            assert!(LocalQuery::SIZE == LocalKv::SIZE * Groups::SIZE);
        }
        if const { R::SIZE <= 16 || R::SIZE == 256 } {
            return self.paired(device, input, cache, sliding, (q, k, v), live);
        }
        let mut query: DmTensor<
            bf16,
            Chips,
            BroadcastClusters,
            m![{ Layout<R>::Lanes } # 8,LocalQuery/1024,LocalQuery%1024/128,1#2],
            m![{PerSlice<R>},LocalQuery%128],
        > = DmTensor::new();
        let mut key: DmTensor<
            bf16,
            Chips,
            BroadcastClusters,
            m![{ Layout<R>::Lanes } # 8,LocalKv/128,Groups,1#2],
            m![{PerSlice<R>},LocalKv%128],
        > = DmTensor::new();
        let mut pair: DmTensor<
            bf16,
            Chips,
            BroadcastClusters,
            m![LocalKv/128,1#128],
            m![R, KeyValue, LocalKv % 128],
        > = DmTensor::new();
        q.copy(device, query.view_mut());
        k.copy(device, key.view_mut());
        v.copy(
            device,
            pair.view_mut()
                .tile::<m![KeyValue], 1, m![R,KeyValue = 1 #{!} 2,LocalKv%128]>(1),
        );
        // SAFETY: each contiguous 128-column block is one whole head.
        let (query, key): (Heads<R, GroupLanes<R>>, Heads<R, GroupLanes<R>>) =
            unsafe { (query.reshape(), key.reshape()) };
        let mut pair: DmTensor<
            bf16,
            Chips,
            BroadcastClusters,
            m![LocalKvHeads,1#128],
            m![R, KeyValue, Head],
        > = unsafe { pair.reshape() };
        let live = Live::<(), R>::all();
        let query = self.q_norm.forward(device, &live.with(query)).into_value();
        let key = self.k_norm.forward(device, &live.with(key)).into_value();
        let (query, key) = if sliding {
            RotaryEmbedding::<Single, Single, R>::new().forward(
                device,
                (
                    &query,
                    &key,
                    &input.rotation.low,
                    &input.rotation.high,
                    live,
                ),
            )
        } else {
            (query, key)
        };
        // SAFETY: retain one copy of each key in its head lane.
        let key: Heads<R, HeadLanes<R>> = unsafe { key.reshape() };
        key.view().to_dm_view(
            &mut device.tdma,
            pair.view_mut()
                .tile::<m![KeyValue], 1, m![R,KeyValue = 1 #{!} 2, Head]>(0),
        );
        paired::scatter_rows(
            device,
            cache,
            &input.slots,
            &pair,
            Live::<(), R>::read(&input.live),
        );
        query.to_hbm(&mut device.tdma)
    }

    fn forward<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        residual: &Rows<R>,
        norm: &Norm<Hidden>,
        staged: Option<(AttentionTiles<R>, Live<(), R>)>,
        sliding: bool,
        rest: usize,
    ) -> Rows<R> {
        let mut output_weight = Resident::<LocalQuery, Hidden, Chips>::new();
        let query = if const { R::SIZE <= 16 } {
            let spread: Spread<Hidden, R, Chips> = residual.to_dm(&mut device.tdma);

            let gain: InDm<Hidden, Chips> = norm.weight().tensor().to_dm(&mut device.tdma);
            let norm = RmsNorm::<Hidden, EPSILON, Chips, _>::new(gain);
            let (weight, wk, live) = if let Some(((mut weight, key), live)) = staged {
                if const { R::SIZE > 4 && R::SIZE != 16 } {
                    self.load_query::<1>(device, &mut weight, 3);
                }
                let key = if const { matches!(R::SIZE, 4 | 16) } {
                    key
                } else {
                    self.k_proj.weight.tensor().to_dm(&mut device.tdma)
                };
                (weight, key, Some(live))
            } else {
                (
                    load_weight(device, &self.q_proj),
                    self.k_proj.weight.tensor().to_dm(&mut device.tdma),
                    None,
                )
            };
            if const { R::SIZE == 16 } {
                let (q, k, v) = self.split_projections::<R>(
                    device,
                    &norm,
                    &spread,
                    &weight,
                    wk,
                    &mut output_weight,
                );
                self.scatter_from(
                    device,
                    input,
                    cache,
                    sliding,
                    (q.view(), k.view(), v.view()),
                    live,
                )
            } else {
                const {
                    assert!(Contraction::<Hidden, LocalKv>::SIZE == 768);
                    assert!(<linear::kernel::Block<Hidden, LocalKv> as M>::SIZE == 4);
                }
                // SAFETY: one group of four-column blocks has exactly the
                // same cluster, slice, and feature order as the resident slab.
                let wk: Resident<Hidden, LocalKv, Chips> = unsafe { wk.reshape() };
                let wv = load_weight(device, &self.v_proj);
                if const { R::SIZE == 4 } {
                    self.load_output::<2>(device, &mut output_weight, 0);
                } else {
                    self.load_output::<1>(device, &mut output_weight, 0);
                }
                let normalized = norm.forward(device, &spread);
                let query =
                    InputBatch::<Hidden, LocalQuery, R, Chips>::normalized(device, &normalized);
                let result = query.project_one(device, &weight);
                let batch =
                    InputBatch::<Hidden, LocalKv, R, Chips>::normalized(device, &normalized);
                let key = batch.project_one(device, &wk);
                let value = batch.project_one(device, &wv);
                // One row is cheaper to deliver directly to the head lanes.
                // Larger batches benefit from packing 128 features at a time.
                if const { R::SIZE == 1 } {
                    self.scatter_from(
                        device,
                        input,
                        cache,
                        sliding,
                        (result.view(), key.view(), value.view()),
                        live,
                    )
                } else {
                    let projected = (
                        output::write::<Hidden, LocalQuery, R, Chips, 128>(device, &result),
                        output::write::<Hidden, LocalKv, R, Chips, 128>(device, &key),
                        output::write::<Hidden, LocalKv, R, Chips, 128>(device, &value),
                    );
                    self.scatter_from(
                        device,
                        input,
                        cache,
                        sliding,
                        (projected.0.view(), projected.1.view(), projected.2.view()),
                        live,
                    )
                }
            }
        } else {
            type Tile = crate::tensor::axis::Rows<128>;
            type Query = linear::rows::Chunked<Hidden, LocalQuery, Tile>;
            let (rows, weight) = normalize_prefill(device, norm, residual, |device| {
                self.q_proj.weight.tensor().tile::<Query>(device, 0)
            });
            let rows = rows.to_hbm(&mut device.tdma);
            let projected = linear::rows::qkv::<Hidden, LocalKv, LocalQuery, Tile, Chips, R>(
                device,
                &weight,
                self.k_proj.weight.tensor(),
                self.v_proj.weight.tensor(),
                &rows,
            );
            self.scatter(device, input, cache, sliding, projected)
        };
        if const { R::SIZE <= 16 } {
            type Out = Contraction<LocalQuery, Hidden>;
            let prefetch = |device: &mut Device| {
                if const { R::SIZE == 16 } {
                    self.load_output::<3>(device, &mut output_weight, 3);
                } else if const { R::SIZE == 4 } {
                    self.load_output::<4>(device, &mut output_weight, 2);
                } else {
                    self.load_output::<5>(device, &mut output_weight, 1);
                }
            };
            let attended = if sliding {
                Attend::default().prefetched(device, &query, cache, &input.sliding, 0, prefetch)
            } else {
                Attend::default().prefetched(device, &query, cache, &input.full, rest, prefetch)
            };
            // SAFETY: concatenate the local query heads in projection order.
            let attended: Rows<R, LocalQuery> = unsafe { attended.reshape() };
            let result = Out::prefetched::<R, _>(device, &output_weight, attended.view());
            return output::write_switched::<LocalQuery, Hidden, R, Chips, 384>(device, &result);
        }
        if const { R::SIZE >= 128 } {
            type Tile = crate::tensor::axis::Rows<128>;
            let mut weight = linear::rows::Weight::<LocalQuery, Hidden, Tile, Chips>::new();
            let attended =
                Self::attend_prefill(device, input, cache, query, sliding, rest, |device| {
                    self.o_proj
                        .weight
                        .tensor()
                        .view()
                        .to_dm_view(&mut device.tdma, weight.view_mut());
                });
            return linear::rows::prefetched::<LocalQuery, Hidden, Tile, Chips, R>(
                device, &weight, &attended,
            );
        }
        let attended = if sliding {
            attend(device, &query, cache, &input.sliding, 0)
        } else {
            attend(device, &query, cache, &input.full, rest)
        };
        project(device, &self.o_proj, &attended)
    }

    fn attend_prefill<R: AxisName, K: AxisName>(
        device: &mut Device,
        input: &Input<R, K>,
        cache: &Pool,
        query: Queries<R>,
        sliding: bool,
        rest: usize,
        prefetch: impl FnMut(&mut Device),
    ) -> Rows<R, LocalQuery> {
        let result = if sliding {
            Attend::default()
                .sliding_prefetched(
                    device,
                    &query,
                    cache,
                    &input.sliding,
                    input.shared_local_prefix.extent::<m![4]>(),
                    if const { R::SIZE == 256 } {
                        Some(&input.grouped_offsets)
                    } else {
                        None
                    },
                    prefetch,
                )
                .0
        } else {
            let prefix = input.shared_prefix.extent::<m![Windows, 2]>();
            if (const { R::SIZE == 256 })
                && prefix == 0
                && input.shared_local_prefix.extent::<m![4]>() >= 2
            {
                Attend::default().grouped_prefill(
                    device,
                    &query,
                    cache,
                    &input.full,
                    rest,
                    &input.grouped_offsets,
                    prefetch,
                )
            } else if (const { R::SIZE == 256 }) && prefix >= 2 {
                Attend::default().paired_prefill(
                    device,
                    &query,
                    cache,
                    &input.full,
                    rest,
                    prefix,
                    prefetch,
                )
            } else {
                Attend::default().global_prefetched(
                    device,
                    &query,
                    cache,
                    &input.full,
                    rest,
                    prefix != 0,
                    prefetch,
                )
            }
        };
        // SAFETY: concatenate the local query heads in projection order.
        unsafe { result.reshape() }
    }
}

type Queries<R> = HbmTensor<bf16, Chips, m![R, LocalKvHeads, Groups, Head]>;

fn attend<R: AxisName>(
    device: &mut Device,
    query: &Queries<R>,
    cache: &Pool,
    pages: &impl PageSource<R, Chips>,
    rest: usize,
) -> Rows<R, LocalQuery> {
    let result = Attend::default().forward(device, (query, cache, pages, rest));
    // SAFETY: concatenate the local query heads in projection order.
    unsafe { result.reshape() }
}

impl<W: AxisName, L: AxisName, R: AxisName> Module<&Rows<R>> for Mlp<W, L> {
    type Output = Rows<R>;
    fn forward(&self, device: &mut Device, rows: &Rows<R>) -> Rows<R> {
        let weight = self.gate_proj.weight.tensor();
        if const { R::SIZE <= 16 } {
            let batch = InputBatch::<Hidden, L, R, Chips>::stage(device, rows.view());
            let (gate, up) = batch.gate_up(device, weight, self.up_proj.weight.tensor());
            if const { L::SIZE == LocalShared::SIZE } {
                // The shared down matrix fits in one slab. Stage it while the
                // gate and up results are multiplied, packed and written.
                let down = load_weight(device, &self.down_proj);
                let product = output::product::<Hidden, L, R, Chips>(device, &gate, &up);
                return shared_decode::<L, R>(device, &product, &down);
            }
            // The first dense layer packs eight 36-column blocks at a time.
            let product = output::product::<Hidden, L, R, Chips>(device, &gate, &up);
            let hidden = output::write::<Hidden, L, R, Chips, 288>(device, &product);
            return project(device, &self.down_proj, &hidden);
        }
        if const { (L::SIZE == LocalShared::SIZE || L::SIZE == DenseLocal::SIZE) && R::SIZE >= 128 }
        {
            type Tile = crate::tensor::axis::Rows<128>;
            return linear::rows::gated_down::<Hidden, L, Tile, Chips, R>(
                device,
                weight,
                self.up_proj.weight.tensor(),
                self.down_proj.weight.tensor(),
                rows,
            );
        }
        let gate: Rows<R, L> = if const { R::SIZE <= 64 } {
            Contraction::<Hidden, L>::silu::<R, _, _>(device, weight, rows.view())
                .to_hbm(&mut device.tdma)
        } else {
            prefill(device, weight, &Silu, rows)
        };
        let up = project(device, &self.up_proj, rows);
        let hidden = Multiply.forward(device, (&gate, &up));
        project(device, &self.down_proj, &hidden)
    }
}

impl<W: AxisName, L: AxisName, R: AxisName> Module<(&Rows<R>, &Norm<Hidden>)> for Mlp<W, L> {
    type Output = Rows<R>;
    fn forward(&self, device: &mut Device, (residual, norm): (&Rows<R>, &Norm<Hidden>)) -> Rows<R> {
        let normalized = normalize(device, norm, residual);
        let update = self.forward(device, &normalized);
        add_shards(device, residual, update)
    }
}

fn load_weight<I: AxisName, O: AxisName, WI: AxisName, WO: AxisName>(
    device: &mut Device,
    projection: &Projection<I, O, WI, WO>,
) -> Resident<I, O, Chips> {
    projection
        .weight
        .tensor()
        .tile::<Contraction<I, O>>(device, 0)
}

fn shared_decode<L: AxisName, R: AxisName>(
    device: &mut Device,
    product: &Result<Hidden, L, R, Chips>,
    down: &Resident<L, Hidden, Chips>,
) -> Rows<R> {
    let hidden = output::write::<Hidden, L, R, Chips, 128>(device, product);
    let result = Contraction::<L, Hidden>::prefetched::<R, _>(device, down, hidden.view());
    output::write_switched::<L, Hidden, R, Chips, 384>(device, &result)
}

impl<R: AxisName> Module<(&Rows<R>, &Norm<Hidden>)> for Moe<Routed<Hidden>> {
    type Output = Rows<R>;
    fn forward(&self, device: &mut Device, (residual, norm): (&Rows<R>, &Norm<Hidden>)) -> Rows<R> {
        self.with_prefetch(device, residual, norm, |_| ()).0
    }
}

impl Moe<Routed<Hidden>> {
    fn with_prefetch<R: AxisName, T>(
        &self,
        device: &mut Device,
        residual: &Rows<R>,
        norm: &Norm<Hidden>,
        next: impl FnOnce(&mut Device) -> T,
    ) -> (Rows<R>, T) {
        let expert = &self.shared_experts;
        let (routed, shared, staged) = if const { R::SIZE <= 16 } {
            // Transfer the router and shared gate during normalization
            // and the router projection. Both reuse the normalized rows.
            let spread: Spread<Hidden, R, Chips> = residual.to_dm(&mut device.tdma);
            let gain: InDm<Hidden, Chips> = norm.weight().tensor().to_dm(&mut device.tdma);
            let norm = RmsNorm::<Hidden, EPSILON, Chips, _>::new(gain);
            let weight = self.routed.router.stage(device);
            let gate = load_weight(device, &expert.gate_proj);
            let x = norm.forward(device, &spread);
            let rows = pack::<R>(device, &x).to_hbm(&mut device.tdma);
            let logits = self.routed.router.normalized(device, &weight, &x);
            // Read the remaining two matrices during router selection.
            // Stage the shared activation while the first routed weights load.
            // For direct decode, do the shared down projection during the next
            // query transfer. Its output stays on chip until the routed sum.
            let activate = |device: &mut Device| {
                let up = load_weight(device, &expert.up_proj);
                let down = load_weight(device, &expert.down_proj);
                move |device: &mut Device| {
                    let batch = InputBatch::<Hidden, LocalShared, R, Chips>::normalized(device, &x);
                    let (gate, up) = batch.gate_up_prefetched(device, &gate, &up);
                    let product =
                        output::product::<Hidden, LocalShared, R, Chips>(device, &gate, &up);
                    let rows = product.to_dm(&mut device.tdma);
                    move |device: &mut Device| {
                        let batch =
                            InputBatch::<LocalShared, Hidden, R, Chips>::from_ring(device, rows);
                        let result = batch.project_one(device, &down);
                        output::coalesced::<LocalShared, Hidden, R, Chips, 384>(device, &result)
                    }
                }
            };
            if const { R::SIZE <= 4 } {
                // The direct path can add both local shards and exchange
                // their sum without writing either branch to HBM.
                let (ids, weights, shared) =
                    self.routed
                        .router
                        .route(device, &rows, Some(logits), activate);
                let (local, shared, staged) = self
                    .routed
                    .experts
                    .weighted(device, &rows, &ids, &weights, shared, next);
                let updated = AllReduce::<Parallel<4>>::default()
                    .add_expert_shards(device, residual, local, shared);
                return (updated, staged);
            }
            let (routed, completed, staged) =
                self.routed
                    .with_prefetch(device, &rows, Some(logits), activate, next);
            (routed, completed.to_hbm(&mut device.tdma), staged)
        } else {
            let rows = normalize(device, norm, residual);
            (
                self.routed.forward(device, &rows),
                expert.forward(device, &rows),
                next(device),
            )
        };
        (
            AllReduce::<Parallel<4>>::default().forward(device, (residual, (&routed, &shared))),
            staged,
        )
    }
}

/// Decode steps retain weight slabs while projecting every row. Prompt chunks
/// use register-resident row tiles over the same coefficients.
fn project<I: AxisName, O: AxisName, WI: AxisName, WO: AxisName, R: AxisName>(
    device: &mut Device,
    projection: &Projection<I, O, WI, WO>,
    rows: &Rows<R, I>,
) -> Rows<R, O> {
    if const { R::SIZE <= 64 } {
        decode_project(device, projection, rows)
    } else {
        prefill(device, projection.weight.tensor(), &(), rows)
    }
}

fn decode_project<I: AxisName, O: AxisName, WI: AxisName, WO: AxisName, R: AxisName>(
    device: &mut Device,
    projection: &Projection<I, O, WI, WO>,
    rows: &Rows<R, I>,
) -> Rows<R, O> {
    let weight = projection.weight.tensor();
    // During verification, spread each input over all 256 slices with
    // the same contraction order as decode. Two sets of eight lanes
    // fill the Q and O rings, while shared down needs eight row groups.
    let result = if const { R::SIZE == 128 && I::SIZE == Hidden::SIZE && O::SIZE == LocalQuery::SIZE }
    {
        Contraction::<I, O>::interleaved::<R, _, _, 48, 16, 1>(device, weight, rows.view())
    } else if const { R::SIZE == 128 && I::SIZE == LocalQuery::SIZE && O::SIZE == Hidden::SIZE } {
        Contraction::<I, O>::interleaved::<R, _, _, 16, 16, 1>(device, weight, rows.view())
    } else if const { R::SIZE == 128 && I::SIZE == LocalShared::SIZE && O::SIZE == Hidden::SIZE } {
        Contraction::<I, O>::interleaved::<R, _, _, 16, 32, 2>(device, weight, rows.view())
    } else {
        Contraction::<I, O>::rounded::<R, _, _>(device, weight, rows.view())
    };
    if const { O::SIZE == Hidden::SIZE } {
        // These two projections emit 12 columns per slice. A local ring
        // assembles adjacent columns before the full 128-row write.
        if const { R::SIZE == 128 && (I::SIZE == 2048 || I::SIZE == 512) } {
            return output::write_switched::<I, O, R, Chips, 384>(device, &result);
        }
        output::write::<I, O, R, Chips, 384>(device, &result)
    } else if const { O::SIZE == DenseLocal::SIZE } {
        output::write::<I, O, R, Chips, 288>(device, &result)
    } else {
        output::write::<I, O, R, Chips, 128>(device, &result)
    }
}

/// Keep the same FP32 dot-product tree as the 128-row schedule. Otherwise
/// doubling a prefill chunk also doubles the number of input partials.
fn prefill<I: AxisName, O: AxisName, R: AxisName, B>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    bias: &B,
    rows: &Rows<R, I>,
) -> Rows<R, O>
where
    B: linear::rows::Offset<I, O, crate::tensor::axis::Rows<128>, Chips>,
{
    type Tile = crate::tensor::axis::Rows<128>;
    const {
        assert!(R::SIZE.is_multiple_of(128));
    }
    let projection = linear::Projection::<I, O, Tile, Chips, B>::new(weight, bias);
    let mut output = Rows::<R, O>::new();
    projection.forward(device, (rows, &mut output));
    output
}
