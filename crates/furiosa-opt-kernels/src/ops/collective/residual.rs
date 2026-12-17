//! Four-chip BF16 residual update. Each active slice owns a contiguous
//! region of each input and writes the corresponding output directly.

use super::{AllReduce, ChipMap, OutputScalar};
use crate::ops::pointwise::add::{Add, Term};
use crate::{Op, specialize::collective, tensor::parallel::Parallel};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type Chips = ChipMap<4>;
type Rows<R, W> = HbmTensor<bf16, Chips, m![R, W]>;

#[derive(Clone, Debug)]
struct Lanes<T, W>(PhantomData<(T, W)>);
impl<T: AxisName, W: AxisName> AxisName for Lanes<T, W> {
    const NAME: Ident = Ident::new("Lanes");
    const SIZE: usize = stripes(T::SIZE, W::SIZE);
}

// The two clusters handle disjoint halves of the rows, preserving each
// feature's chip reduction tree. Small decode steps use a single cluster.
#[derive(Clone, Debug)]
struct RowsPerCluster<T>(PhantomData<T>);
impl<T: AxisName> AxisName for RowsPerCluster<T> {
    const NAME: Ident = Ident::new("RowsPerCluster");
    const SIZE: usize = if T::SIZE >= 16 && T::SIZE.is_multiple_of(2) {
        T::SIZE / 2
    } else {
        T::SIZE
    };
}
type Cluster<T> = m![T / ({Symbol<RowsPerCluster<T>>}) # 2];
axes![Packet = 16];
type Slices<S> = m![S # 256];
type Local<D, R, S, C> = DmTensor<D, Chips, C, Slices<S>, m![R, Packet]>;
type Stripe<T, W> = Local<bf16, Packets<T, W>, Lanes<T, W>, Cluster<T>>;
// Name every HBM dimension so the transfer preserves the physical order.
type Shape<T, W> =
    m![T / ({Symbol<RowsPerCluster<T>>}), {Symbol<Lanes<T,W>>}, {Symbol<Packets<T,W>>}, Packet];

#[derive(Clone, Debug)]
struct Packets<T, W>(PhantomData<(T, W)>);
impl<T: AxisName, W: AxisName> AxisName for Packets<T, W> {
    const NAME: Ident = Ident::new("Packets");
    const SIZE: usize = RowsPerCluster::<T>::SIZE * W::SIZE / Lanes::<T, W>::SIZE / Packet::SIZE;
}
type Pass<R, T> = m![R / ({Symbol<T>})];
type Stacked<R, T, W> = m![{Pass<R,T>},{Shape<T,W>}];

#[derive(Clone, Debug)]
struct Tile<R, W, const SPLIT: bool>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName, const SPLIT: bool> AxisName for Tile<R, W, SPLIT> {
    const NAME: Ident = Ident::new("ReduceRows");
    const SIZE: usize = collective::residual_rows(R::SIZE, SPLIT, W::SIZE / stripes(512, W::SIZE));
}

axes![Four = 4];
/// Row i maps destination d to source i XOR d.
const PEERS: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]];
type Gathered<R, S, C> = DmTensor<bf16, Chips, C, Slices<S>, m![Four, R, Packet]>;
type Parts<R, S, C> = Gathered<Quarter<R>, S, C>;
#[derive(Clone, Debug)]
struct Quarter<R>(PhantomData<R>);
impl<R: AxisName> AxisName for Quarter<R> {
    const NAME: Ident = Ident::new("QuarterBatch");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(4));
        R::SIZE / 4
    };
}

/// A chip-local update already in HBM or the sum of two BF16 branches.
/// Combine branches in the tile used by the reduction to avoid a round trip.
trait Partial<R: AxisName, W: AxisName> {
    fn stripe<T: AxisName>(&self, device: &mut Device, pass: usize) -> Stripe<T, W>;
}

impl<R: AxisName, W: AxisName> Partial<R, W> for Rows<R, W> {
    fn stripe<T: AxisName>(&self, device: &mut Device, pass: usize) -> Stripe<T, W> {
        // SAFETY: partition the contiguous rows into tiles, then flatten
        // each cluster's rows into adjacent stripes of complete packets.
        unsafe { self.view().reshape::<Chips, Stacked<R, T, W>>() }
            .tile::<Pass<R, T>, 1, m![{Pass<R,T>} = 1 # ({Pass<R,T>}), {Shape<T,W>}]>(pass)
            .to_dm(&mut device.tdma)
    }
}

impl<R: AxisName, W: AxisName> Partial<R, W> for (&Rows<R, W>, &Rows<R, W>) {
    fn stripe<T: AxisName>(&self, device: &mut Device, pass: usize) -> Stripe<T, W> {
        let routed = self.0.stripe::<T>(device, pass);
        let shared = self.1.stripe::<T>(device, pass);
        // Add in FP32 and round the local shard before exchanging it.
        Add::of::<m![{Symbol<Packets<T,W>>}], m![Packet / 8], m![Packet % 8], Term, _, _, _, _>(
            device,
            (&routed, &shared),
        )
        .commit()
    }
}

/// Add the BF16-rounded chip sum to a replicated BF16 residual.
/// All transfers preserve BF16 bits. Every addition uses FP32.
impl<R: AxisName, W: AxisName, P: Partial<R, W>> Op<(&Rows<R, W>, P)> for AllReduce<Parallel<4>> {
    type Output = Rows<R, W>;

    fn forward(&self, device: &mut Device, (residual, input): (&Rows<R, W>, P)) -> Self::Output {
        const {
            assert!(W::SIZE.is_multiple_of(64) && W::SIZE <= 64 * 256);
        }
        if const { R::SIZE >= 16 } {
            tiled::<R, Tile<R, W, true>, W>(device, input, residual, |device, tile, prior| {
                self.quarters::<Packets<Tile<R, W, true>, W>, Lanes<Tile<R, W, true>, W>, _>(
                    device, tile, prior,
                )
            })
        } else {
            tiled::<R, Tile<R, W, false>, W>(device, input, residual, |device, tile, prior| {
                self.whole::<Packets<Tile<R, W, false>, W>, Lanes<Tile<R, W, false>, W>, _>(
                    device, tile, prior,
                )
            })
        }
    }
}

impl AllReduce<Parallel<4>> {
    fn whole<R: AxisName, S: AxisName, C: M>(
        &self,
        device: &mut Device,
        tile: Local<bf16, R, S, C>,
        prior: Local<bf16, R, S, C>,
    ) -> Local<bf16, R, S, C> {
        // XOR 1 exchanges (0,1) and (2,3) in BF16. XOR 2 exchanges
        // their FP32 sums. All replicas keep the same pairwise tree
        // and round only after combining the two pairs.
        let other = tile
            .chip_shuffle(PEERS[1])
            .to_dm::<m![R, Packet]>(&mut device.tdma);
        let pair = add::<R, S, bf16, _>(device, tile, other);
        let peer = pair
            .chip_shuffle(PEERS[2])
            .to_dm::<m![R, Packet]>(&mut device.tdma);
        let update = rounded::<R, S, f32, _>(device, pair, peer);
        rounded::<R, S, bf16, _>(device, prior, update)
    }

    fn quarters<R: AxisName, S: AxisName, C: M>(
        &self,
        device: &mut Device,
        tile: Local<bf16, R, S, C>,
        prior: Local<bf16, R, S, C>,
    ) -> Local<bf16, R, S, C> {
        // Chip d receives quarter d from every chip. The four operands
        // arrive in XOR order, which preserves the (0,1) and (2,3) FP32 pairs.
        // SAFETY: both quarter axes partition consecutive packets.
        let parts: Parts<R, S, C> = unsafe { tile.reshape() };
        let prior: Parts<R, S, C> = unsafe { prior.reshape() };
        let quarter = |device: &mut Device, peers: [usize; 4]| {
            parts
                .chip_shuffle(peers)
                .chip_slice::<m![Four], m![{Symbol<Quarter<R>>}, Packet]>(PEERS[0])
                .to_dm::<m![{Symbol<Quarter<R>>}, Packet]>(&mut device.tdma)
        };
        let first = quarter(device, PEERS[1]);
        let local = quarter(device, PEERS[0]);
        let second = quarter(device, PEERS[2]);
        let third = quarter(device, PEERS[3]);
        let pair = add::<Quarter<R>, S, bf16, _>(device, local, first);
        let peer = add::<Quarter<R>, S, bf16, _>(device, second, third);
        let part = rounded::<Quarter<R>, S, f32, _>(device, pair, peer);
        let owned = prior
            .chip_slice::<m![Four], m![{Symbol<Quarter<R>>},Packet]>(PEERS[0])
            .to_dm::<m![{Symbol<Quarter<R>>},Packet]>(&mut device.tdma);
        let part = rounded::<Quarter<R>, S, bf16, _>(device, owned, part);
        self.gather::<R, S, _>(device, part)
    }

    fn gather<R: AxisName, S: AxisName, C: M>(
        &self,
        device: &mut Device,
        input: Local<bf16, Quarter<R>, S, C>,
    ) -> Local<bf16, R, S, C> {
        // Chip d receives quarter i XOR d at slot i. The same XOR map
        // orders the slots back into their original contiguous row order.
        let parts = peers::<Quarter<R>, S, _>(device, &input);
        let mut ordered = Parts::<R, S, C>::new();
        #[unroll]
        for i in 0..4 {
            parts
                .chip_slice::<m![Four], m![{Symbol<Quarter<R>>}, Packet]>(PEERS[i])
                .to_dm_view(
                    &mut device.tdma,
                    ordered
                        .view_mut()
                        .tile::<m![Four], 1, m![Four = 1 #{!} 4,{Symbol<Quarter<R>>},Packet]>(i),
                );
        }
        // SAFETY: concatenate the four adjacent quarters in canonical order.
        unsafe { ordered.reshape() }
    }
}

type Sum<'a, R, S, C> = VectorFinalTensor<
    'a,
    { Tu::Main },
    f32,
    Chips,
    C,
    Slices<S>,
    m![R, Packet / 8],
    m![Packet % 8],
>;

// Direct K-EXAONE dispatch places 32 stripes of 96 features on each
// cluster for each row. The weighted sum is already in this layout.
axes![ExpertPackets = 6];
type ExpertRows<R, H> = DmTensor<bf16, Chips, m![H / 3072], m![R #8,H%3072/96], m![H % 96]>;

#[derive(Clone, Debug)]
struct ExpertSlices<R>(PhantomData<R>);
impl<R: AxisName> AxisName for ExpertSlices<R> {
    const NAME: Ident = Ident::new("ExpertSlices");
    const SIZE: usize = 32 * R::SIZE;
}
impl AllReduce<Parallel<4>> {
    /// Add the two rounded expert outputs and run the usual TP4
    /// pairwise exchange, keeping both branches in DM throughout.
    pub(crate) fn add_expert_shards<R: AxisName, H: AxisName, C: M, S: M, W: M>(
        &self,
        device: &mut Device,
        residual: &Rows<R, H>,
        routed: ExpertRows<R, H>,
        shared: DmTensor<bf16, Chips, C, S, W>,
    ) -> Rows<R, H> {
        const {
            assert!(matches!(R::SIZE, 1 | 2 | 4) && H::SIZE == 6144);
        }
        type Slice<R, H> = Local<bf16, ExpertPackets, ExpertSlices<R>, m![H / 3072]>;
        let prior: ExpertRows<R, H> = residual.to_dm(&mut device.tdma);
        let shared: ExpertRows<R, H> = shared.to_dm(&mut device.tdma);
        // SAFETY: the first 32 * R slices are active in each cluster.
        // Each holds one stripe of six consecutive 16-element packets.
        let prior: Slice<R, H> = unsafe { prior.reshape() };
        let routed: Slice<R, H> = unsafe { routed.reshape() };
        let shared: Slice<R, H> = unsafe { shared.reshape() };
        let tile: Slice<R, H> =
            Add::of::<m![ExpertPackets], m![Packet / 8], m![Packet % 8], Term, _, _, _, _>(
                device,
                (&routed, &shared),
            )
            .commit();
        let output = self.whole::<ExpertPackets, ExpertSlices<R>, _>(device, tile, prior);
        // SAFETY: restore the same row and feature labels for writeback.
        let out: ExpertRows<R, H> = unsafe { output.reshape() };
        out.to_hbm(&mut device.tdma)
    }
}

// Divide each cluster's flat buffer into contiguous stripes. Using twice
// as many slices on long inputs shortens local transfers. Keep a multiple
// of four 16-element packets per stripe for the four-way exchange.
const fn stripes(rows: usize, width: usize) -> usize {
    if rows >= 128 && rows.is_multiple_of(4) && width <= 32 * crate::specialize::SLICES {
        width / 32
    } else {
        width / 64
    }
}

fn tiled<R: AxisName, T: AxisName, W: AxisName>(
    device: &mut Device,
    input: impl Partial<R, W>,
    residual: &Rows<R, W>,
    compute: impl Fn(&mut Device, Stripe<T, W>, Stripe<T, W>) -> Stripe<T, W>,
) -> Rows<R, W> {
    // Short decode uses a single whole-stripe exchange. Queue the
    // replicated input first, without a pass loop or tiled writeback.
    if const { R::SIZE <= 4 && R::SIZE == T::SIZE } {
        let prior = residual.stripe::<T>(device, 0);
        let tile = input.stripe::<T>(device, 0);
        let full = compute(device, tile, prior);
        let mut output = Rows::<R, W>::new();
        // SAFETY: there is exactly one tile in the flat row buffer.
        let target = unsafe { output.view_mut().reshape::<Chips, Shape<T, W>>() };
        full.view().to_hbm_view(&mut device.tdma, target);
        return output;
    }
    let mut output = Rows::<R, W>::new();
    for pass in 0..<Pass<R, T> as M>::SIZE {
        let tile = input.stripe::<T>(device, pass);
        let prior = residual.stripe::<T>(device, pass);
        let full = compute(device, tile, prior);
        // SAFETY: each pass writes the same contiguous partition it read.
        let target = unsafe { output.view_mut().reshape::<Chips, Stacked<R, T, W>>() };
        let target =
            target.tile::<Pass<R, T>, 1, m![{Pass<R,T>} = 1 #{!} ({Pass<R,T>}),{Shape<T,W>}]>(pass);
        full.view().to_hbm_view(&mut device.tdma, target);
    }
    output
}

/// Each destination d receives the input of chip d XOR i in slot i.
fn peers<R: AxisName, S: AxisName, C: M>(
    device: &mut Device,
    input: &Local<bf16, R, S, C>,
) -> Gathered<R, S, C> {
    let mut parts = Gathered::<R, S, C>::new();
    #[unroll]
    for i in 0..4 {
        input.chip_shuffle(PEERS[i]).to_dm_view(
            &mut device.tdma,
            parts
                .view_mut()
                .tile::<m![Four], 1, m![Four=1 #{!} 4,R,Packet]>(i),
        );
    }
    parts
}

fn add<R: AxisName, S: AxisName, D: OutputScalar, C: M>(
    device: &mut Device,
    low: Local<D, R, S, C>,
    high: Local<D, R, S, C>,
) -> Local<f32, R, S, C> {
    combine::<R, S, D, _, _>(device, low, high, |sum| {
        sum.commit_trim::<m![Packet % 8]>().commit()
    })
}

fn rounded<R: AxisName, S: AxisName, D: OutputScalar, C: M>(
    device: &mut Device,
    low: Local<D, R, S, C>,
    high: Local<D, R, S, C>,
) -> Local<bf16, R, S, C> {
    combine::<R, S, D, _, _>(device, low, high, |sum| {
        sum.cast::<bf16, m![Packet%8 # 16]>()
            .commit_trim::<m![Packet % 8]>()
            .commit()
    })
}

fn combine<R: AxisName, S: AxisName, D: OutputScalar, O: MaterializableScalar, C: M>(
    device: &mut Device,
    low: Local<D, R, S, C>,
    high: Local<D, R, S, C>,
    write: impl FnOnce(Sum<'_, R, S, C>) -> Local<O, R, S, C>,
) -> Local<O, R, S, C> {
    let high: VrfTensor<f32, Chips, C, Slices<S>, m![R, Packet]> = device
        .sub
        .begin(high.view())
        .fetch::<m![R, Packet / 8], m![Packet % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R, Packet / 8], m![Packet % 8]>()
        .to_vrf();
    write(
        device
            .main
            .begin(low.view())
            .fetch::<m![R, Packet / 8], m![Packet % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R, Packet / 8], m![Packet % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R, Packet / 4], m![Packet % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &high)
            .vector_widen_concat::<m![R, Packet / 8], m![Packet % 8]>()
            .vector_final(),
    )
}
