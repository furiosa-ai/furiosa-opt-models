//! Low-rank gated hyper-connection residual ops without Sinkhorn iterations.
//!
//! - [`GatedResidualRead`] computes per-stream RMS normalization, low-rank SiLU gating
//!   `sigmoid(up(silu(down(norm(x)) / S)))`, and the stream mean `[Rows, Hidden]` in DM on a
//!   unified slice layout (`ReadSl`) with hoisted FP8 weights and 256-byte-aligned HBM bursts.
//! - [`GatedResidualWrite`] projects per-stream normalized streams into per-stream injection gates
//!   `2 * sigmoid(inject(norm(x)) / S)` and updates `x + gate * branch` with 256-byte-aligned
//!   burst HBM stores.

use super::{Dest, EPSILON, Joined, PrefixRows, RowsHbm, StreamsHbm, decode_eps};
use crate::Op;
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![Lane = 2];

const MAX_BLOCK_ROWS: usize = 128;

#[derive(Clone, Debug)]
struct StreamParts<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for StreamParts<Streams, Hidden> {
    const NAME: Ident = Ident::new("GatedStreamParts");
    const SIZE: usize = {
        assert!(Streams::SIZE > 0 && 64usize.is_multiple_of(Streams::SIZE));
        assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(32));
        let max_parts = 64 / Streams::SIZE;
        let units = Hidden::SIZE / 32;
        let mut p = 1;
        while p * 2 <= max_parts && units.is_multiple_of(p * 2) {
            p *= 2;
        }
        p
    };
}

#[derive(Clone, Debug)]
struct StreamChunk<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for StreamChunk<Streams, Hidden> {
    const NAME: Ident = Ident::new("GatedStreamChunk");
    const SIZE: usize = Hidden::SIZE / StreamParts::<Streams, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct KGroups<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for KGroups<Streams, Hidden> {
    const NAME: Ident = Ident::new("GatedKGroups");
    const SIZE: usize = Streams::SIZE * StreamParts::<Streams, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct OutGroups<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for OutGroups<Streams, Hidden> {
    const NAME: Ident = Ident::new("GatedOutGroups");
    const SIZE: usize = 256 / KGroups::<Streams, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct ReadParts<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
    for ReadParts<Streams, LowRank, Hidden>
{
    const NAME: Ident = Ident::new("GatedReadParts");
    const SIZE: usize = {
        assert!(Streams::SIZE > 0 && 256usize.is_multiple_of(Streams::SIZE));
        assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(16));
        assert!(LowRank::SIZE > 0 && LowRank::SIZE.is_multiple_of(32));
        let max_parts = 256 / Streams::SIZE;
        let units = Hidden::SIZE / 16;
        let mut p = 1;
        while p < max_parts && (Hidden::SIZE / p) * LowRank::SIZE * 2 > crate::specialize::TRF {
            p *= 2;
        }
        assert!(p <= max_parts && units.is_multiple_of(p));
        p
    };
}

#[derive(Clone, Debug)]
pub struct ReadChunk<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
    for ReadChunk<Streams, LowRank, Hidden>
{
    const NAME: Ident = Ident::new("GatedReadChunk");
    const SIZE: usize = Hidden::SIZE / ReadParts::<Streams, LowRank, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct ReadKGroups<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
    for ReadKGroups<Streams, LowRank, Hidden>
{
    const NAME: Ident = Ident::new("GatedReadKGroups");
    const SIZE: usize = Streams::SIZE * ReadParts::<Streams, LowRank, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct ReadOutGroups<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
    for ReadOutGroups<Streams, LowRank, Hidden>
{
    const NAME: Ident = Ident::new("GatedReadOutGroups");
    const SIZE: usize = 256 / ReadKGroups::<Streams, LowRank, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct BurstParts<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for BurstParts<Hidden> {
    const NAME: Ident = Ident::new("GatedBurstParts");
    const SIZE: usize = {
        assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(128));
        let mut p = 4;
        while p > 1
            && (!Hidden::SIZE.is_multiple_of(p) || !((Hidden::SIZE / p) * 2).is_multiple_of(256))
        {
            p /= 2;
        }
        p
    };
}

#[derive(Clone, Debug)]
struct BurstChunk<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for BurstChunk<Hidden> {
    const NAME: Ident = Ident::new("GatedBurstChunk");
    const SIZE: usize = Hidden::SIZE / BurstParts::<Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct BlockRows<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BlockRows<Rows> {
    const NAME: Ident = Ident::new("GatedBlockRows");
    const SIZE: usize = if Rows::SIZE <= MAX_BLOCK_ROWS {
        Rows::SIZE
    } else {
        assert!(Rows::SIZE.is_multiple_of(MAX_BLOCK_ROWS));
        MAX_BLOCK_ROWS
    };
}

#[derive(Clone, Debug)]
struct ClusterRows<R>(PhantomData<R>);

impl<R: AxisName> AxisName for ClusterRows<R> {
    const NAME: Ident = Ident::new("GatedClusterRows");
    const SIZE: usize = if R::SIZE >= 2 && R::SIZE.is_multiple_of(2) {
        R::SIZE / 2
    } else {
        R::SIZE
    };
}

#[derive(Clone, Debug)]
struct RowGroups<R, Streams, Hidden>(PhantomData<(R, Streams, Hidden)>);

impl<R: AxisName, Streams: AxisName, Hidden: AxisName> AxisName for RowGroups<R, Streams, Hidden> {
    const NAME: Ident = Ident::new("GatedRowGroups");
    const SIZE: usize = {
        let cr = ClusterRows::<R>::SIZE;
        let max_g = OutGroups::<Streams, Hidden>::SIZE;
        let mut g = if cr < max_g { cr } else { max_g };
        while g > 1 && !cr.is_multiple_of(g) {
            g -= 1;
        }
        g
    };
}

#[derive(Clone, Debug)]
struct LocalWriteRows<R, Streams, Hidden>(PhantomData<(R, Streams, Hidden)>);

impl<R: AxisName, Streams: AxisName, Hidden: AxisName> AxisName
    for LocalWriteRows<R, Streams, Hidden>
{
    const NAME: Ident = Ident::new("GatedLocalWriteRows");
    const SIZE: usize = ClusterRows::<R>::SIZE / RowGroups::<R, Streams, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct BurstOutRowSlots<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for BurstOutRowSlots<Hidden> {
    const NAME: Ident = Ident::new("GatedBurstOutRowSlots");
    const SIZE: usize = 256 / BurstParts::<Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct BurstOutRows<R, Hidden>(PhantomData<(R, Hidden)>);

impl<R: AxisName, Hidden: AxisName> AxisName for BurstOutRows<R, Hidden> {
    const NAME: Ident = Ident::new("GatedBurstOutRows");
    const SIZE: usize = {
        let cr = ClusterRows::<R>::SIZE;
        let slots = BurstOutRowSlots::<Hidden>::SIZE;
        let mut r = cr.div_ceil(slots);
        while !cr.is_multiple_of(r) {
            r += 1;
        }
        r
    };
}

#[derive(Clone, Debug)]
struct BurstWriteRowSlots<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for BurstWriteRowSlots<Streams, Hidden> {
    const NAME: Ident = Ident::new("GatedBurstWriteRowSlots");
    const SIZE: usize = 256 / (Streams::SIZE * BurstParts::<Hidden>::SIZE);
}

#[derive(Clone, Debug)]
struct BurstWriteRows<R, Streams, Hidden>(PhantomData<(R, Streams, Hidden)>);

impl<R: AxisName, Streams: AxisName, Hidden: AxisName> AxisName
    for BurstWriteRows<R, Streams, Hidden>
{
    const NAME: Ident = Ident::new("GatedBurstWriteRows");
    const SIZE: usize = {
        let cr = ClusterRows::<R>::SIZE;
        let slots = BurstWriteRowSlots::<Streams, Hidden>::SIZE;
        let mut r = cr.div_ceil(slots);
        while !cr.is_multiple_of(r) {
            r += 1;
        }
        r
    };
}

#[derive(Clone, Debug)]
struct ReadRowGroups<R, Streams, LowRank, Hidden>(PhantomData<(R, Streams, LowRank, Hidden)>);

impl<R: AxisName, Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
    for ReadRowGroups<R, Streams, LowRank, Hidden>
{
    const NAME: Ident = Ident::new("GatedReadRowGroups");
    const SIZE: usize = {
        let cr = ClusterRows::<R>::SIZE;
        let max_g = ReadOutGroups::<Streams, LowRank, Hidden>::SIZE;
        let mut g = if cr < max_g { cr } else { max_g };
        while g > 1 && !cr.is_multiple_of(g) {
            g -= 1;
        }
        g
    };
}

#[derive(Clone, Debug)]
struct LocalReadRows<R, Streams, LowRank, Hidden>(PhantomData<(R, Streams, LowRank, Hidden)>);

impl<R: AxisName, Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
    for LocalReadRows<R, Streams, LowRank, Hidden>
{
    const NAME: Ident = Ident::new("GatedLocalReadRows");
    const SIZE: usize = ClusterRows::<R>::SIZE / ReadRowGroups::<R, Streams, LowRank, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct ReadGateChunk<R, Streams, LowRank, Hidden>(PhantomData<(R, Streams, LowRank, Hidden)>);

impl<R: AxisName, Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
    for ReadGateChunk<R, Streams, LowRank, Hidden>
{
    const NAME: Ident = Ident::new("GatedReadGateChunk");
    const SIZE: usize = {
        let rr = LocalReadRows::<R, Streams, LowRank, Hidden>::SIZE;
        let rc = ReadChunk::<Streams, LowRank, Hidden>::SIZE;
        let mut c = rr;
        while c > 1 && c * rc * 4 + 1024 > crate::specialize::VRF {
            assert!(c.is_multiple_of(2));
            c /= 2;
        }
        c
    };
}

#[derive(Clone, Debug)]
struct WriteChunk<R, Streams, Hidden>(PhantomData<(R, Streams, Hidden)>);

impl<R: AxisName, Streams: AxisName, Hidden: AxisName> AxisName for WriteChunk<R, Streams, Hidden> {
    const NAME: Ident = Ident::new("GatedWriteChunk");
    const SIZE: usize = {
        let wr = LocalWriteRows::<R, Streams, Hidden>::SIZE;
        if wr <= 4 {
            wr
        } else {
            assert!(wr.is_multiple_of(4));
            4
        }
    };
}

#[derive(Clone, Debug)]
struct GateSlots<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for GateSlots<Streams> {
    const NAME: Ident = Ident::new("GatedInjectSlots");
    const SIZE: usize = Streams::SIZE * Lane::SIZE;
}

type Sp<S, H> = Symbol<StreamParts<S, H>>;
type Sc<S, H> = Symbol<StreamChunk<S, H>>;
type Og<S, H> = Symbol<OutGroups<S, H>>;
type Rp<S, L, H> = Symbol<ReadParts<S, L, H>>;
type Rc<S, L, H> = Symbol<ReadChunk<S, L, H>>;
type Rkg<S, L, H> = Symbol<ReadKGroups<S, L, H>>;
type Rog<S, L, H> = Symbol<ReadOutGroups<S, L, H>>;
type Bc<H> = Symbol<BurstChunk<H>>;
type Br<R> = Symbol<BlockRows<R>>;
type Cr<R> = Symbol<ClusterRows<R>>;
type Wr<R, S, H> = Symbol<LocalWriteRows<R, S, H>>;
type Rr<R, S, L, H> = Symbol<LocalReadRows<R, S, L, H>>;
type Rgc<R, S, L, H> = Symbol<ReadGateChunk<R, S, L, H>>;
type Bos<H> = Symbol<BurstOutRowSlots<H>>;
type Bor<R, H> = Symbol<BurstOutRows<R, H>>;
type Bws<S, H> = Symbol<BurstWriteRowSlots<S, H>>;
type Bwr<R, S, H> = Symbol<BurstWriteRows<R, S, H>>;
type Wc<R, S, H> = Symbol<WriteChunk<R, S, H>>;
type Gs<S> = Symbol<GateSlots<S>>;
type D<S> = Symbol<Dest<S>>;
type J<S, H> = Symbol<Joined<S, H>>;

type Cl<R> = m![R / ({ Cr<R> }) # 2];
type ReadSl<R, S, L, H> = m![
    R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
    S,
    H / ({ Rc<S, L, H> })
];
type ReadRmsSl<R, S, L, H> = m![
    R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
    S,
    { Rp<S, L, H> }
];
type ReadBcastSl<R, S, L, H> = m![
    R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
    { Rkg<S, L, H> }
];
type ReadMeanInSl<R, S, L, H> = m![
    R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
    H / ({ Rc<S, L, H> }),
    S
];
type ReadMeanOutSl<R, S, L, H> = m![
    R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
    H / ({ Rc<S, L, H> }),
    1 # S
];
type BurstOutSl<R, H> = m![
    R % ({ Cr<R> }) / ({ Bor<R, H> }) # ({ Bos<H> }),
    H / ({ Bc<H> })
];
type BurstWriteSl<R, S, H> = m![
    R % ({ Cr<R> }) / ({ Bwr<R, S, H> }) # ({ Bws<S, H> }),
    S,
    H / ({ Bc<H> })
];
type WriteSl<R, S, H> = m![
    R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
    S,
    H / ({ Sc<S, H> })
];
type WriteNormRedSl<R, S, H> = m![
    R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
    S,
    1 # ({ Sp<S, H> })
];
type WriteRedSl<R, S, H> = m![
    R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
    1 # S,
    1 # ({ Sp<S, H> })
];

/// Contiguous slice-packed layout for `down` (`[Streams, ReadParts, LowRank, ReadChunk]`).
pub type GatedDownLayout<S, L, H> = m![S, H / ({ Rc<S, L, H> }), L, H % ({ Rc<S, L, H> })];
/// Contiguous slice-packed layout for `up` (`[Streams, ReadParts, ReadChunk, LowRank]`).
pub type GatedUpLayout<S, L, H> = m![S, H / ({ Rc<S, L, H> }), H % ({ Rc<S, L, H> }), L];

type NormWeightHbm<Chips, S, H> = HbmTensor<bf16, Chips, m![S, H]>;
type DownWeightHbm<Chips, S, L, H> = HbmTensor<f8e4m3, Chips, GatedDownLayout<S, L, H>>;
type UpWeightHbm<Chips, S, L, H> = HbmTensor<f8e4m3, Chips, GatedUpLayout<S, L, H>>;
type InjectWeightHbm<Chips, S, H> = HbmTensor<bf16, Chips, m![{ D<S> }, { J<S, H> }]>;

/// Low-rank gated hyper-connection read: per-stream RMS norm, FP8 low-rank SiLU gate, and stream mean.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Norm, Down, Up))]
pub struct GatedResidualRead<
    Streams: AxisName,
    LowRank: AxisName,
    Hidden: AxisName,
    const EPS: usize = EPSILON,
    Chips: M = m![1],
    Norm = NormWeightHbm<Chips, Streams, Hidden>,
    Down = bf16_read::DownWeightHbm<Chips, Streams, LowRank, Hidden>,
    Up = bf16_read::UpWeightHbm<Chips, Streams, LowRank, Hidden>,
    const DOWN_SCALE: usize = { 1.0_f32.to_bits() as usize },
    const UP_SCALE: usize = { 1.0_f32.to_bits() as usize },
> {
    pub norm: Norm,
    pub down: Down,
    pub up: Up,
    shape: PhantomData<fn() -> (Streams, LowRank, Hidden, Chips)>,
}

impl<
    Streams: AxisName,
    LowRank: AxisName,
    Hidden: AxisName,
    const EPS: usize,
    Chips: M,
    Norm,
    Down,
    Up,
    const DOWN_SCALE: usize,
    const UP_SCALE: usize,
> GatedResidualRead<Streams, LowRank, Hidden, EPS, Chips, Norm, Down, Up, DOWN_SCALE, UP_SCALE>
{
    pub const fn new(norm: Norm, down: Down, up: Up) -> Self {
        Self {
            norm,
            down,
            up,
            shape: PhantomData,
        }
    }
}

impl<
    Streams: AxisName,
    LowRank: AxisName,
    Hidden: AxisName,
    const EPS: usize,
    Chips: M,
    Norm,
    Down,
    Up,
    const DOWN_SCALE: usize,
    const UP_SCALE: usize,
> GatedResidualRead<Streams, LowRank, Hidden, EPS, Chips, Norm, Down, Up, DOWN_SCALE, UP_SCALE>
where
    Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
    Down: Borrow<DownWeightHbm<Chips, Streams, LowRank, Hidden>>,
    Up: Borrow<UpWeightHbm<Chips, Streams, LowRank, Hidden>>,
{
    fn run_read_norm<Rows: AxisName>(
        device: &mut Device,
        x_dm: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        >,
        gain_vrf: &VrfTensor<
            f32,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        >,
    ) -> DmTensor<
        bf16,
        Chips,
        Cl<BlockRows<Rows>>,
        ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
        m![
            { Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }),
            Hidden % ({ Rc<Streams, LowRank, Hidden> })
        ],
    > {
        type B<R> = BlockRows<R>;
        let eps_part =
            const { decode_eps::<EPS>() / ReadParts::<Streams, LowRank, Hidden>::SIZE as f32 };
        let inv_h = const { Hidden::SIZE as f32 };

        let mean_sq: DmTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadRmsSl<B<Rows>, Streams, LowRank, Hidden>,
            m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), 1 # 8],
        > = device
            .main
            .begin(x_dm.view())
            .fetch::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 4
            ], m![Hidden % 4]>()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0_f32,
            )
            .vector_intra_slice_reduce::<
                Hidden,
                m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })],
                m![1 # 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_fp_div(inv_h)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps_part)
            .vector_inter_slice_reduce::<
                ReadRmsSl<B<Rows>, Streams, LowRank, Hidden>,
                m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        // SAFETY: inter-slice add broadcasts each stream's full-`Hidden` mean square across `ReadParts`.
        let mean_sq_bc: DmTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), 1 # 8],
        > = unsafe { mean_sq.reshape() };

        let inv_rms: VrfTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), 1 # 8],
        > = device
            .sub
            .begin(mean_sq_bc.view())
            .fetch::<m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })], m![1 # 8]>()
            .collect::<m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();

        device
            .main
            .begin(x_dm.view())
            .fetch::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 4
            ], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain_vrf)
            .vector_widen_concat::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit()
    }

    fn run_read_down_proj<Rows: AxisName>(
        device: &mut Device,
        normed: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        >,
        down_dm: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        >,
    ) -> DmTensor<
        bf16,
        Chips,
        Cl<BlockRows<Rows>>,
        ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
        m![{ Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }), LowRank],
    > {
        type B<R> = BlockRows<R>;
        let down_mul = const { decode_eps::<DOWN_SCALE>() / Streams::SIZE as f32 };

        let down_trf: TrfTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![LowRank % 8],
            m![LowRank / 8, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        > = device
            .sub
            .begin(down_dm.view())
            .fetch::<m![
                LowRank % 8,
                LowRank / 8,
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .collect::<m![
                LowRank % 8,
                LowRank / 8,
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .to_trf();

        let act_bcast: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadBcastSl<B<Rows>, Streams, LowRank, Hidden>,
            m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank],
        > = device
            .main
            .begin(normed.view())
            .fetch::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .collect::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .contract_outer::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16,
                LowRank / 8
            ], m![Hidden % 16], _, _, _>(&down_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 8
            ]>()
            .contract_lane::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 8
            ], m![LowRank % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<ReadBcastSl<B<Rows>, Streams, LowRank, Hidden>, m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 8
            ]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 8,
                LowRank % 8 / 4
            ], m![LowRank % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), down_mul)
            .vector_stash()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 8
            ], m![LowRank % 8]>()
            .vector_final()
            .cast::<bf16, m![LowRank % 8 # 16]>()
            .commit_trim::<m![LowRank % 8]>()
            .commit();

        // SAFETY: inter-slice add leaves every slice in each row group holding identical `act`.
        unsafe { act_bcast.reshape() }
    }

    fn run_read_down<Rows: AxisName>(
        device: &mut Device,
        x_dm: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        >,
        gain_vrf: &VrfTensor<
            f32,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        >,
        down_dm: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        >,
    ) -> (
        DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        >,
        DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![{ Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }), LowRank],
        >,
    ) {
        let normed = Self::run_read_norm::<Rows>(device, x_dm, gain_vrf);
        let act_dm = Self::run_read_down_proj::<Rows>(device, &normed, down_dm);
        (normed, act_dm)
    }

    fn run_read_up_burst<Rows: AxisName>(
        device: &mut Device,
        normed: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        >,
        act_dm: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![{ Br<Rows> } % ({ Rr<BlockRows<Rows>, Streams, LowRank, Hidden> }), LowRank],
        >,
        up_dm: &DmTensor<
            bf16,
            Chips,
            Cl<BlockRows<Rows>>,
            ReadSl<BlockRows<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank],
        >,
    ) -> DmTensor<
        bf16,
        Chips,
        Cl<BlockRows<Rows>>,
        BurstOutSl<BlockRows<Rows>, Hidden>,
        m![{ Br<Rows> } % ({ Bor<BlockRows<Rows>, Hidden> }), Hidden % ({ Bc<Hidden> })],
    > {
        type B<R> = BlockRows<R>;
        let inv_s = const { 1.0_f32 / Streams::SIZE as f32 };
        let up_mul = const { decode_eps::<UP_SCALE>() };

        let up_trf: TrfTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % 8],
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8, LowRank],
        > = device
            .sub
            .begin(up_dm.view())
            .fetch::<m![
                Hidden % 8,
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8,
                LowRank / 16
            ], m![LowRank % 16]>()
            .collect::<m![
                Hidden % 8,
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8,
                LowRank / 16
            ], m![LowRank % 16]>()
            .to_trf();

        let gates_dm: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        > = device
            .main
            .begin(act_dm.view())
            .fetch::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 16
            ], m![LowRank % 16]>()
            .collect::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 16
            ], m![LowRank % 16]>()
            .contract_outer::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                LowRank / 32,
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![LowRank % 32], _, _, _>(&up_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ]>()
            .contract_lane::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![Hidden % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8,
                Hidden % 8 / 4
            ], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), up_mul)
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();

        let chunks = LocalReadRows::<B<Rows>, Streams, LowRank, Hidden>::SIZE
            / ReadGateChunk::<B<Rows>, Streams, LowRank, Hidden>::SIZE;
        let mut prod_dm: DmTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                    / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        > = DmTensor::new();
        for c in 0..chunks {
            let g_tile = gates_dm.view().tile::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                    / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> })
            ], 1, m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                    / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }) = 1
                    # ({ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                        / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> })),
                { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ]>(c);
            let n_tile = normed.view().tile::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                    / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> })
            ], 1, m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                    / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }) = 1
                    # ({ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                        / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> })),
                { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ]>(c);
            let gates_vrf: VrfTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> })
                ],
            > = device
                .sub
                .begin(g_tile)
                .fetch::<m![
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                ], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                ], m![Hidden % 8]>()
                .to_vrf();

            device
                .main
                .begin(n_tile)
                .fetch::<m![
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                ], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                ], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gates_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_s)
                .vector_widen_concat::<m![
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                ], m![Hidden % 8]>()
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit_view(prod_dm.view_mut().tile::<m![
                    { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                        / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> })
                ], 1, m![
                    { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                        / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }) = 1
                        #{!} ({ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })
                            / ({ Rgc<B<Rows>, Streams, LowRank, Hidden> })),
                    { Br<Rows> } % ({ Rgc<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> })
                ]>(c));
        }

        // SAFETY: chunked row axes flatten back to `Br % Rr`.
        let prod_flat: DmTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        > = unsafe { prod_dm.reshape() };

        let prod_s: DmTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadMeanInSl<B<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        > = prod_flat.to_dm(&mut device.tdma);

        let out_dm: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadMeanOutSl<B<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        > = device
            .main
            .begin(prod_s.view())
            .fetch::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![Hidden % 8]>()
            .collect::<m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ], m![Hidden % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<ReadMeanOutSl<B<Rows>, Streams, LowRank, Hidden>, m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
            ]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();

        out_dm.to_dm(&mut device.tdma)
    }

    fn run_blocks<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
        active_blocks: usize,
        mut store_out: impl FnMut(
            &mut Device,
            usize,
            DmTensorView<
                '_,
                bf16,
                Chips,
                Cl<BlockRows<Rows>>,
                BurstOutSl<BlockRows<Rows>, Hidden>,
                m![{ Br<Rows> } % ({ Bor<BlockRows<Rows>, Hidden> }), Hidden % ({ Bc<Hidden> })],
            >,
        ),
    ) {
        type B<R> = BlockRows<R>;
        const {
            assert!(ReadChunk::<Streams, LowRank, Hidden>::SIZE.is_multiple_of(16));
            assert!(LowRank::SIZE.is_multiple_of(32));
            assert!((BurstChunk::<Hidden>::SIZE * 2).is_multiple_of(256));
            assert!(
                LowRank::SIZE * ReadChunk::<Streams, LowRank, Hidden>::SIZE * 2
                    <= crate::specialize::TRF
            );
            assert!(
                ReadGateChunk::<B<Rows>, Streams, LowRank, Hidden>::SIZE
                    * ReadChunk::<Streams, LowRank, Hidden>::SIZE
                    * 4
                    + 1024
                    <= crate::specialize::VRF
            );
        }

        // SAFETY: `Rows == Blocks * BlockRows` splits outer rows contiguously.
        let streams_blk = unsafe {
            streams.reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
        };

        if const { Rows::SIZE <= MAX_BLOCK_ROWS } {
            let gain_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
            > = self.norm.borrow().to_dm(&mut device.tdma);

            let x_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![
                    { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> })
                ],
            > = streams_blk
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Streams,
                    Hidden
                ]>(0)
                .to_dm(&mut device.tdma);

            let down_f8: DmTensor<
                f8e4m3,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
            > = self.down.borrow().to_dm(&mut device.tdma);

            let gain_vrf: VrfTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
            > = device
                .sub
                .begin(gain_dm.view())
                .fetch::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8], m![Hidden % 8]>()
                .to_vrf();
            drop(gain_dm);

            let normed = Self::run_read_norm::<Rows>(device, &x_dm, &gain_vrf);
            drop(x_dm);

            let up_f8: DmTensor<
                f8e4m3,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank],
            > = self.up.borrow().to_dm(&mut device.tdma);

            let down_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
            > = device
                .main
                .begin(down_f8.view())
                .fetch::<m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16], m![
                    Hidden % 16
                ]>()
                .fetch_table_lookup::<bf16>()
                .collect::<m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16], m![
                    Hidden % 16
                ]>()
                .commit_trim::<m![Hidden % 16]>()
                .commit();
            drop(down_f8);

            let act_dm = Self::run_read_down_proj::<Rows>(device, &normed, &down_dm);
            drop(down_dm);

            let up_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank],
            > = device
                .main
                .begin(up_f8.view())
                .fetch::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank / 16], m![
                    LowRank % 16
                ]>()
                .fetch_table_lookup::<bf16>()
                .collect::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank / 16], m![
                    LowRank % 16
                ]>()
                .commit_trim::<m![LowRank % 16]>()
                .commit();
            drop(up_f8);

            let burst = Self::run_read_up_burst::<Rows>(device, &normed, &act_dm, &up_dm);
            store_out(device, 0, burst.view());
            return;
        }

        let gain_dm: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        > = self.norm.borrow().to_dm(&mut device.tdma);

        let down_f8: DmTensor<
            f8e4m3,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        > = self.down.borrow().to_dm(&mut device.tdma);

        let up_f8: DmTensor<
            f8e4m3,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank],
        > = self.up.borrow().to_dm(&mut device.tdma);

        let gain_vrf: VrfTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        > = device
            .sub
            .begin(gain_dm.view())
            .fetch::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8], m![Hidden % 8]>()
            .to_vrf();

        let down_dm: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        > = device
            .main
            .begin(down_f8.view())
            .fetch::<m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16], m![Hidden % 16]>(
            )
            .fetch_table_lookup::<bf16>()
            .collect::<m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16], m![
                Hidden % 16
            ]>()
            .commit_trim::<m![Hidden % 16]>()
            .commit();
        drop(down_f8);

        let up_dm: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank],
        > = device
            .main
            .begin(up_f8.view())
            .fetch::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank / 16], m![
                LowRank % 16
            ]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank / 16], m![
                LowRank % 16
            ]>()
            .commit_trim::<m![LowRank % 16]>()
            .commit();
        drop(up_f8);

        if active_blocks == 0 {
            return;
        }
        let mut x_cur: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![
                { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                Hidden % ({ Rc<Streams, LowRank, Hidden> })
            ],
        > = DmTensor::new();
        streams_blk
            .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                { Br<Rows> },
                Streams,
                Hidden
            ]>(0)
            .to_dm_view(&mut device.tdma, x_cur.view_mut());

        for blk in 0..active_blocks {
            let mut x_next: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![
                    { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> })
                ],
            > = DmTensor::new();
            if blk + 1 < active_blocks {
                streams_blk
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Streams,
                        Hidden
                    ]>(blk + 1)
                    .to_dm_view(&mut device.tdma, x_next.view_mut());
            }

            let (normed, act_dm) = Self::run_read_down::<Rows>(device, &x_cur, &gain_vrf, &down_dm);
            let burst = Self::run_read_up_burst::<Rows>(device, &normed, &act_dm, &up_dm);
            store_out(device, blk, burst.view());
            x_cur = x_next;
        }
    }

    fn run_prefix<Rows: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
    ) -> RowsHbm<Chips, Rows, Hidden> {
        type Pr<const P: usize> = Symbol<PrefixRows<P>>;
        // SAFETY: aliasing outer `Rows` as `P # Rows` then `P` views the first `P` contiguous rows.
        let compact: StreamsHbm<Chips, PrefixRows<P>, Streams, Hidden> = unsafe {
            let pad: HbmTensor<bf16, Chips, m![{ Pr<P> } # Rows, Streams, Hidden]> =
                streams.view().alias();
            pad.view().alias()
        };
        let mut out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
        self.run_blocks::<PrefixRows<P>>(device, compact.view(), 1, |device, _blk, dm| {
            dm.to_hbm_view(&mut device.tdma, unsafe {
                out.view_mut()
                    .reshape::<Chips, m![{ Br<PrefixRows<P>> } # Rows, Hidden]>()
            });
        });
        out
    }

    /// Fast 512-slice RMS-normalized stream collapse directly into FP8 (`2,048-B` bursts, `0` DM-to-DM).
    pub fn forward_into_fp8<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        count: &Value<Chips>,
        inv_scale: f32,
        out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>,
    ) {
        type B<R> = BlockRows<R>;
        type FastCl<R> = Cl<B<R>>;
        type FastSl<R, H> = m![{ Br<R> } % 64 / 4, H / (H / 16)];
        type FastRedSl<R, S> = m![{ Br<R> } % 64 / 4, { Br<R> } % 4, S];
        const {
            assert!(B::<Rows>::SIZE == 128);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(Streams::SIZE == 4);
        }
        let live = count.extent::<m![Rows]>();
        let active_blocks = (live + B::<Rows>::SIZE - 1) / B::<Rows>::SIZE;
        if active_blocks == 0 {
            return;
        }
        let eps = const { decode_eps::<EPS>() };
        let inv_h = const { 1.0f32 / Hidden::SIZE as f32 };
        let inv_s = const { 1.0f32 / Streams::SIZE as f32 };

        let gain_dm: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 16)],
        > = self.norm.borrow().to_dm(&mut device.tdma);
        let gain_vrf: VrfTensor<
            f32,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 16)],
        > = device
            .sub
            .begin(gain_dm.view())
            .fetch::<m![Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .to_vrf();
        drop(gain_dm);

        let streams_blk = unsafe {
            streams
                .view()
                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
        };
        let mut x_a: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let load_x = |dev: &mut Device,
                      blk_idx: usize,
                      dst: &mut DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        >| {
            streams_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Streams,
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_x = |dev: &mut Device,
                     blk_idx: usize,
                     src: &DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        >,
                     out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>| {
            let part_sq: DmTensor<
                f32,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Streams, 1 # 8],
            > = dev
                .main
                .begin(src.view())
                .fetch::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0f32,
                )
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
                .vector_intra_slice_reduce::<Hidden, m![{ Br<Rows> } % 4, Streams], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let inv_rms_red: DmTensor<
                f32,
                Chips,
                FastCl<Rows>,
                FastRedSl<Rows, Streams>,
                m![1 # 8],
            > = dev
                .main
                .begin(part_sq.view())
                .fetch::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                .collect::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<FastRedSl<Rows, Streams>, m![1]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, eps)
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_s * inv_scale)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let inv_rms_vrf: VrfTensor<
                f32,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Streams, 1 # 8],
            > = dev
                .sub
                .begin(inv_rms_red.view())
                .fetch::<m![1], m![1 # 8]>()
                .switch::<FastSl<Rows, Hidden>, m![{ Br<Rows> } % 4, Streams]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 16,
                        slice0: 1,
                    },
                )
                .collect::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                .to_vrf();

            let out_dm: DmTensor<
                f8e4m3,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
            > = dev
                .main
                .begin(src.view())
                .fetch::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams],
                    m![Hidden % 16],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 8],
                    m![Hidden % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &inv_rms_vrf)
                .vector_intra_slice_reduce::<
                    Streams,
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 8],
                    m![Hidden % 8],
                >()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

            out_dm.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    out_fp8
                        .view_mut()
                        .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
                }
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Hidden
                ]>(blk_idx),
            );
        };

        load_x(device, 0, &mut x_a);
        let pairs = active_blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_x(device, b1, &mut x_b);
            run_x(device, b0, &x_a, out_fp8);
            if b1 + 1 < active_blocks {
                load_x(device, b1 + 1, &mut x_a);
            }
            run_x(device, b1, &x_b, out_fp8);
        }
        if active_blocks % 2 == 1 {
            run_x(device, active_blocks - 1, &x_a, out_fp8);
        }
    }

    /// Executes gated residual read over a runtime block prefix (`1..=Rows/128`), writing into `out`.
    pub fn forward_into<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        count: &Value<Chips>,
        out: &mut RowsHbm<Chips, Rows, Hidden>,
    ) {
        let live = count.extent::<m![Rows]>();
        let active_blocks = (live + BlockRows::<Rows>::SIZE - 1) / BlockRows::<Rows>::SIZE;
        self.run_blocks::<Rows>(device, streams.view(), active_blocks, |device, blk, dm| {
            dm.to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out.view_mut()
                        .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
                }
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Hidden
                ]>(blk),
            );
        });
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    LowRank: AxisName,
    Hidden: AxisName,
    const EPS: usize,
    Norm,
    const DOWN_SCALE: usize,
    const UP_SCALE: usize,
> Op<(&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>)>
    for GatedResidualRead<
        Streams,
        LowRank,
        Hidden,
        EPS,
        Chips,
        Norm,
        DownWeightHbm<Chips, Streams, LowRank, Hidden>,
        UpWeightHbm<Chips, Streams, LowRank, Hidden>,
        DOWN_SCALE,
        UP_SCALE,
    >
where
    Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, count): (&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>),
    ) -> Self::Output {
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 1 } && live <= 1 {
            self.run_prefix::<Rows, 1>(device, streams)
        } else if const { Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) }
            && live <= 8
        {
            self.run_prefix::<Rows, 8>(device, streams)
        } else if const {
            Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16)
        } && live <= 16
        {
            self.run_prefix::<Rows, 16>(device, streams)
        } else if const {
            Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64)
        } && live <= 64
        {
            self.run_prefix::<Rows, 64>(device, streams)
        } else {
            let mut out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
            let active_blocks = (live + BlockRows::<Rows>::SIZE - 1) / BlockRows::<Rows>::SIZE;
            self.run_blocks::<Rows>(device, streams.view(), active_blocks, |device, blk, dm| {
                dm.to_hbm_view(
                    &mut device.tdma,
                    unsafe {
                        out.view_mut()
                            .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
                    }
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Hidden
                    ]>(blk),
                );
            });
            out
        }
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    LowRank: AxisName,
    Hidden: AxisName,
    const EPS: usize,
    Norm,
    const DOWN_SCALE: usize,
    const UP_SCALE: usize,
>
    Op<(
        &crate::tensor::live::Small<StreamsHbm<Chips, Rows, Streams, Hidden>>,
        &Value<Chips>,
    )>
    for GatedResidualRead<
        Streams,
        LowRank,
        Hidden,
        EPS,
        Chips,
        Norm,
        DownWeightHbm<Chips, Streams, LowRank, Hidden>,
        UpWeightHbm<Chips, Streams, LowRank, Hidden>,
        DOWN_SCALE,
        UP_SCALE,
    >
where
    Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
{
    type Output = crate::tensor::live::Small<RowsHbm<Chips, Rows, Hidden>>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, count): (
            &crate::tensor::live::Small<StreamsHbm<Chips, Rows, Streams, Hidden>>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        crate::tensor::live::Small(self.forward(device, (&streams.0, count)))
    }
}

impl<
    Chips: M,
    P: AxisName,
    Rows: AxisName,
    Streams: AxisName,
    LowRank: AxisName,
    Hidden: AxisName,
    const EPS: usize,
    Norm,
    Down,
    Up,
    const DOWN_SCALE: usize,
    const UP_SCALE: usize,
>
    Op<(
        &crate::tensor::live::Small<StreamsHbm<Chips, P, Streams, Hidden>>,
        &Value<Chips>,
        PhantomData<Rows>,
    )>
    for GatedResidualRead<
        Streams,
        LowRank,
        Hidden,
        EPS,
        Chips,
        Norm,
        Down,
        Up,
        DOWN_SCALE,
        UP_SCALE,
    >
where
    Self: for<'a> Op<
            (&'a StreamsHbm<Chips, P, Streams, Hidden>, &'a Value<Chips>),
            Output = RowsHbm<Chips, P, Hidden>,
        >,
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, count, _): (
            &crate::tensor::live::Small<StreamsHbm<Chips, P, Streams, Hidden>>,
            &Value<Chips>,
            PhantomData<Rows>,
        ),
    ) -> Self::Output {
        const {
            assert!(P::SIZE <= Rows::SIZE);
        }
        let small_out = Op::forward(self, device, (&streams.0, count));
        let out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
        let mut dst: HbmTensor<bf16, Chips, m![P # Rows, Hidden]> = unsafe { out.reshape() };
        small_out
            .view()
            .to_hbm_view(&mut device.tdma, dst.view_mut());
        unsafe { dst.reshape() }
    }
}

/// Low-rank gated hyper-connection write: per-stream RMS norm, injection gate `2 * sigmoid(/S)`,
/// and fused `streams + gate * branch` residual update with 256-byte-aligned burst HBM stores.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Norm, Inject))]
pub struct GatedResidualWrite<
    Streams: AxisName,
    Hidden: AxisName,
    const EPS: usize = EPSILON,
    Chips: M = m![1],
    Norm = NormWeightHbm<Chips, Streams, Hidden>,
    Inject = InjectWeightHbm<Chips, Streams, Hidden>,
> {
    pub norm: Norm,
    pub inject: Inject,
    shape: PhantomData<fn() -> (Streams, Hidden, Chips)>,
}

impl<Streams: AxisName, Hidden: AxisName, const EPS: usize, Chips: M, Norm, Inject>
    GatedResidualWrite<Streams, Hidden, EPS, Chips, Norm, Inject>
{
    pub const fn new(norm: Norm, inject: Inject) -> Self {
        Self {
            norm,
            inject,
            shape: PhantomData,
        }
    }
}

impl<Streams: AxisName, Hidden: AxisName, const EPS: usize, Chips: M, Norm, Inject>
    GatedResidualWrite<Streams, Hidden, EPS, Chips, Norm, Inject>
where
    Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
    Inject: Borrow<InjectWeightHbm<Chips, Streams, Hidden>>,
{
    fn run_blocks<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
        branch: HbmTensorView<'_, bf16, Chips, m![Rows, Hidden]>,
        active_blocks: usize,
        mut store_out: impl FnMut(
            &mut Device,
            usize,
            DmTensorView<
                '_,
                bf16,
                Chips,
                Cl<BlockRows<Rows>>,
                BurstWriteSl<BlockRows<Rows>, Streams, Hidden>,
                m![
                    { Br<Rows> } % ({ Bwr<BlockRows<Rows>, Streams, Hidden> }),
                    Hidden % ({ Bc<Hidden> })
                ],
            >,
        ),
    ) {
        type B<R> = BlockRows<R>;
        const {
            assert!(KGroups::<Streams, Hidden>::SIZE == 64);
            assert!(OutGroups::<Streams, Hidden>::SIZE == 4);
            assert!(GateSlots::<Streams>::SIZE == 8);
            assert!(StreamChunk::<Streams, Hidden>::SIZE.is_multiple_of(32));
            assert!((BurstChunk::<Hidden>::SIZE * 2).is_multiple_of(256));
            assert!(
                GateSlots::<Streams>::SIZE * StreamChunk::<Streams, Hidden>::SIZE * 2
                    <= crate::specialize::TRF
            );
            assert!(
                WriteChunk::<B<Rows>, Streams, Hidden>::SIZE
                    * StreamChunk::<Streams, Hidden>::SIZE
                    * 4
                    + WriteChunk::<B<Rows>, Streams, Hidden>::SIZE * 32
                    + 512
                    <= crate::specialize::VRF
            );
        }

        let eps_part = const { decode_eps::<EPS>() / StreamParts::<Streams, Hidden>::SIZE as f32 };
        let inv_h = const { Hidden::SIZE as f32 };
        let inv_s = const { 1.0_f32 / Streams::SIZE as f32 };

        let gain_dm: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            WriteSl<B<Rows>, Streams, Hidden>,
            m![Hidden % ({ Sc<Streams, Hidden> })],
        > = self.norm.borrow().to_dm(&mut device.tdma);
        let gain_vrf: VrfTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            WriteSl<B<Rows>, Streams, Hidden>,
            m![Hidden % ({ Sc<Streams, Hidden> })],
        > = device
            .sub
            .begin(gain_dm.view())
            .fetch::<m![Hidden % ({ Sc<Streams, Hidden> }) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Sc<Streams, Hidden> }) / 8], m![Hidden % 8]>()
            .to_vrf();

        let mut inj_dm: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            WriteSl<B<Rows>, Streams, Hidden>,
            m![{ D<Streams> }, Lane, Hidden % ({ Sc<Streams, Hidden> })],
        > = DmTensor::new();
        // SAFETY: `Joined == Streams * Hidden` in contiguous row-major order.
        let inj_3d = unsafe {
            self.inject
                .borrow()
                .view()
                .reshape::<Chips, m![{ D<Streams> }, Streams, Hidden]>()
        };
        inj_3d.clone().to_dm_view(
            &mut device.tdma,
            inj_dm.view_mut().tile::<m![Lane], 1, m![
                { D<Streams> },
                Lane = 1 #{!} 2,
                Hidden % ({ Sc<Streams, Hidden> })
            ]>(0),
        );
        inj_3d.to_dm_view(
            &mut device.tdma,
            inj_dm.view_mut().tile::<m![Lane], 1, m![
                { D<Streams> },
                Lane = 1 #{!} 2,
                Hidden % ({ Sc<Streams, Hidden> })
            ]>(1),
        );
        // SAFETY: `Dest<Streams> * Lane == GateSlots<Streams>` (= 8).
        let inj_flat = unsafe {
            inj_dm.view().reshape::<
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Gs<Streams> }, Hidden % ({ Sc<Streams, Hidden> })],
            >()
        };
        let inj_trf: TrfTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            WriteSl<B<Rows>, Streams, Hidden>,
            m![{ Gs<Streams> } % 8],
            m![{ Gs<Streams> } / 8, Hidden % ({ Sc<Streams, Hidden> })],
        > = device
            .sub
            .begin(inj_flat)
            .fetch::<m![
                { Gs<Streams> } % 8,
                { Gs<Streams> } / 8,
                Hidden % ({ Sc<Streams, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .collect::<m![
                { Gs<Streams> } % 8,
                { Gs<Streams> } / 8,
                Hidden % ({ Sc<Streams, Hidden> }) / 16
            ], m![Hidden % 16]>()
            .to_trf();

        let streams_blk = unsafe {
            streams.reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
        };
        let branch_blk =
            unsafe { branch.reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>() };

        if active_blocks == 0 {
            return;
        }
        let mut x_cur: DmTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            WriteSl<B<Rows>, Streams, Hidden>,
            m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), Hidden % ({ Sc<Streams, Hidden> })],
        > = DmTensor::new();
        streams_blk
            .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                { Br<Rows> },
                Streams,
                Hidden
            ]>(0)
            .to_dm_view(&mut device.tdma, x_cur.view_mut());

        for blk in 0..active_blocks {
            let mut x_next: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), Hidden % ({ Sc<Streams, Hidden> })],
            > = DmTensor::new();
            if blk + 1 < active_blocks {
                streams_blk
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Streams,
                        Hidden
                    ]>(blk + 1)
                    .to_dm_view(&mut device.tdma, x_next.view_mut());
            }
            let x_dm = x_cur;
            x_cur = x_next;

            let mean_sq: DmTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                WriteNormRedSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), 1 # 8],
            > = device
                .main
                .begin(x_dm.view())
                .fetch::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 16
                ], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 8
                ], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0_f32,
                )
                .vector_intra_slice_reduce::<
                    Hidden,
                    m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> })],
                    m![1 # 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_fp_div(inv_h)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, eps_part)
                .vector_inter_slice_reduce::<
                    WriteNormRedSl<B<Rows>, Streams, Hidden>,
                    m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> })],
                >(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();

            // SAFETY: inter-slice add leaves every stream's statistic broadcast across its feature slices.
            let mean_sq_bc: DmTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), 1 # 8],
            > = unsafe { mean_sq.reshape() };

            let inv_rms: VrfTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), 1 # 8],
            > = device
                .sub
                .begin(mean_sq_bc.view())
                .fetch::<m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> })], m![1 # 8]>()
                .collect::<m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> })], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf();

            let normed: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), Hidden % ({ Sc<Streams, Hidden> })],
            > = device
                .main
                .begin(x_dm.view())
                .fetch::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 16
                ], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 8
                ], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain_vrf)
                .vector_widen_concat::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 8
                ], m![Hidden % 8]>()
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

            let gates_raw: DmTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                WriteRedSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), { Gs<Streams> }],
            > = device
                .main
                .begin(normed.view())
                .fetch::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 16
                ], m![Hidden % 16]>()
                .collect::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 16
                ], m![Hidden % 16]>()
                .contract_outer::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> }) / 32,
                    { Gs<Streams> } / 8
                ], m![Hidden % 32], _, _, _>(&inj_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    { Gs<Streams> } / 8
                ]>()
                .contract_lane::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    { Gs<Streams> } / 8
                ], m![{ Gs<Streams> } % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<WriteRedSl<B<Rows>, Streams, Hidden>, m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    { Gs<Streams> } / 8
                ]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    { Gs<Streams> } / 8,
                    { Gs<Streams> } % 8 / 4
                ], m![{ Gs<Streams> } % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_s)
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 2.0_f32)
                .vector_widen_concat::<m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                    { Gs<Streams> } / 8
                ], m![{ Gs<Streams> } % 8]>()
                .vector_final()
                .commit_trim::<m![{ Gs<Streams> } % 8]>()
                .commit();

            // SAFETY: `GateSlots == Streams * Lane`; renaming destination axis to `Streams` demuxes onto each stream's slices.
            let gates_by_stream: DmTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), Lane],
            > = unsafe {
                gates_raw.reshape::<
                    Chips,
                    Cl<B<Rows>>,
                    WriteRedSl<B<Rows>, Streams, Hidden>,
                    m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), Streams, Lane],
                >()
            }
            .to_dm(&mut device.tdma);

            let b_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), Hidden % ({ Sc<Streams, Hidden> })],
            > = branch_blk
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Hidden
                ]>(blk)
                .to_dm(&mut device.tdma);

            // SAFETY: lane 0 of `Lane` holds each stream's scalar gate.
            let gates_pad = unsafe {
                gates_by_stream.view().reshape::<
                    Chips,
                    Cl<B<Rows>>,
                    WriteSl<B<Rows>, Streams, Hidden>,
                    m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), 1 # 2],
                >()
            };

            let wchunks = LocalWriteRows::<B<Rows>, Streams, Hidden>::SIZE
                / WriteChunk::<B<Rows>, Streams, Hidden>::SIZE;
            let mut next_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![
                    { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> }),
                    { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                    Hidden % ({ Sc<Streams, Hidden> })
                ],
            > = DmTensor::new();
            for wc in 0..wchunks {
                let g_tile = gates_pad.tile::<
                    m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })],
                    1,
                    m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> }) = 1
                            # ({ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })),
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        1 # 2
                    ],
                >(wc);
                let gates_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cl<B<Rows>>,
                    WriteSl<B<Rows>, Streams, Hidden>,
                    m![{ Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }), 1 # 8],
                > = device
                    .sub
                    .begin(g_tile)
                    .fetch::<m![{ Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> })], m![1 # 2]>()
                    .collect::<m![{ Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> })], m![1 # 8]>()
                    .to_vrf();

                let x_tile = x_dm.view().tile::<
                    m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })],
                    1,
                    m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> }) = 1
                            # ({ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })),
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> })
                    ],
                >(wc);
                let x_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cl<B<Rows>>,
                    WriteSl<B<Rows>, Streams, Hidden>,
                    m![{ Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }), Hidden % ({ Sc<Streams, Hidden> })],
                > = device
                    .sub
                    .begin(x_tile)
                    .fetch::<m![
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 16
                    ], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .to_vrf();

                let b_tile = b_dm.view().tile::<
                    m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })],
                    1,
                    m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> }) = 1
                            # ({ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })),
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> })
                    ],
                >(wc);
                device
                    .main
                    .begin(b_tile)
                    .fetch::<m![
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 16
                    ], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gates_vrf)
                    .vector_fp_binary(FpBinaryOp::AddF, &x_vrf)
                    .vector_widen_concat::<m![
                        { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit_view(next_dm.view_mut().tile::<
                        m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })],
                        1,
                        m![
                            { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> }) = 1
                                #{!} ({ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }) / ({ Wc<B<Rows>, Streams, Hidden> })),
                            { Br<Rows> } % ({ Wc<B<Rows>, Streams, Hidden> }),
                            Hidden % ({ Sc<Streams, Hidden> })
                        ],
                    >(wc));
            }
            // SAFETY: chunked write-row axes flatten back to `Br % Wr`.
            let flat: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                WriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }), Hidden % ({ Sc<Streams, Hidden> })],
            > = unsafe { next_dm.reshape() };
            // Stage into 256-byte-aligned burst slices before writing HBM.
            let burst: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                BurstWriteSl<B<Rows>, Streams, Hidden>,
                m![{ Br<Rows> } % ({ Bwr<B<Rows>, Streams, Hidden> }), Hidden % ({ Bc<Hidden> })],
            > = flat.to_dm(&mut device.tdma);
            store_out(device, blk, burst.view());
        }
    }

    fn run_prefix<Rows: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch: &RowsHbm<Chips, Rows, Hidden>,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        type Pr<const P: usize> = Symbol<PrefixRows<P>>;
        let s_compact: StreamsHbm<Chips, PrefixRows<P>, Streams, Hidden> = unsafe {
            let pad: HbmTensor<bf16, Chips, m![{ Pr<P> } # Rows, Streams, Hidden]> =
                streams.view().alias();
            pad.view().alias()
        };
        let b_compact: RowsHbm<Chips, PrefixRows<P>, Hidden> = unsafe {
            let pad: HbmTensor<bf16, Chips, m![{ Pr<P> } # Rows, Hidden]> = branch.view().alias();
            pad.view().alias()
        };
        let mut out: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
        self.run_blocks::<PrefixRows<P>>(
            device,
            s_compact.view(),
            b_compact.view(),
            1,
            |device, _blk, dm| {
                dm.to_hbm_view(&mut device.tdma, unsafe {
                    out.view_mut()
                        .reshape::<Chips, m![{ Br<PrefixRows<P>> } # Rows, Streams, Hidden]>()
                });
            },
        );
        out
    }

    /// Fast 512-slice gated residual write (`2,048-B` bursts, double-buffered, `0` DM-to-DM).
    pub fn forward_into_fast<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch: &RowsHbm<Chips, Rows, Hidden>,
        count: &Value<Chips>,
        out: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
    ) {
        type B<R> = BlockRows<R>;
        type FastCl<R> = Cl<B<R>>;
        type FastSl<R, H> = m![{ Br<R> } % 64, H / (H / 4)];
        const {
            assert!(B::<Rows>::SIZE == 128);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(Streams::SIZE == 4);
        }
        let live = count.extent::<m![Rows]>();
        let active_blocks = (live + B::<Rows>::SIZE - 1) / B::<Rows>::SIZE;
        if active_blocks == 0 {
            return;
        }
        let streams_blk = unsafe {
            streams
                .view()
                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
        };
        let branch_blk = unsafe {
            branch
                .view()
                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
        };

        let mut x_a: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut b_a: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut b_b: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let load_xb = |dev: &mut Device,
                       blk_idx: usize,
                       xd: &mut DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 4)],
        >,
                       bd: &mut DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Hidden % (Hidden / 4)],
        >| {
            streams_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Streams,
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
            branch_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, bd.view_mut());
        };
        let run_xb = |dev: &mut Device,
                      blk_idx: usize,
                      xs: &DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 4)],
        >,
                      bs: &DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Hidden % (Hidden / 4)],
        >,
                      out: &mut StreamsHbm<Chips, Rows, Streams, Hidden>| {
            let b_vrf: VrfTensor<
                f32,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![Hidden % (Hidden / 4)],
            > = dev
                .sub
                .begin(bs.view())
                .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .to_vrf();
            let next_dm: DmTensor<
                bf16,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![Streams, Hidden % (Hidden / 4)],
            > = dev
                .main
                .begin(xs.view())
                .fetch::<m![Streams, Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Streams, Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

            next_dm.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    out.view_mut()
                        .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>(
                        )
                }
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Streams,
                    Hidden
                ]>(blk_idx),
            );
        };

        load_xb(device, 0, &mut x_a, &mut b_a);
        let pairs = active_blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_xb(device, b1, &mut x_b, &mut b_b);
            run_xb(device, b0, &x_a, &b_a, out);
            if b1 + 1 < active_blocks {
                load_xb(device, b1 + 1, &mut x_a, &mut b_a);
            }
            run_xb(device, b1, &x_b, &b_b, out);
        }
        if active_blocks % 2 == 1 {
            run_xb(device, active_blocks - 1, &x_a, &b_a, out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_write_and_read_fp8_dm<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch_dm: &crate::ops::linear::fp8::WideOutDm<Hidden, Rows, Chips>,
        read_norm: &HbmTensor<bf16, Chips, m![Streams, Hidden]>,
        count: &Value<Chips>,
        inv_scale: f32,
        out_streams: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
        out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>,
    ) {
        use crate::ops::linear::fp8::batched::{WideCl, WideOutSl, WideRb};
        const {
            assert!(Rows::SIZE == 1024);
            assert!(Hidden::SIZE == 4096);
            assert!(Streams::SIZE == 4);
        }
        let live = count.extent::<m![Rows]>();
        let blocks = (live + WideRb::SIZE - 1) / WideRb::SIZE;
        if blocks == 0 {
            return;
        }
        let eps = const { decode_eps::<EPS>() };
        let inv_h = const { 1.0f32 / Hidden::SIZE as f32 };
        let inv_s = const { 1.0f32 / Streams::SIZE as f32 };

        let gain_dm: DmTensor<
            bf16,
            Chips,
            WideCl,
            WideOutSl<Hidden>,
            m![Streams, Hidden % (Hidden / 16)],
        > = read_norm.view().to_dm(&mut device.tdma);

        let streams_blk = unsafe {
            streams
                .view()
                .reshape::<Chips, m![Rows / 256, WideRb, Streams, Hidden]>()
        };
        let mut x_a: DmTensor<
            bf16,
            Chips,
            WideCl,
            WideOutSl<Hidden>,
            m![WideRb % 8, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            bf16,
            Chips,
            WideCl,
            WideOutSl<Hidden>,
            m![WideRb % 8, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let load_x = |dev: &mut Device,
                      blk_idx: usize,
                      xd: &mut DmTensor<
            bf16,
            Chips,
            WideCl,
            WideOutSl<Hidden>,
            m![WideRb % 8, Streams, Hidden % (Hidden / 16)],
        >| {
            streams_blk
                .clone()
                .tile::<m![Rows / 256], 1, m![
                    Rows / 256 = 1 # (Rows / 256),
                    WideRb,
                    Streams,
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
        };
        let run_blk =
            |dev: &mut Device,
             blk_idx: usize,
             xs: &DmTensor<
                bf16,
                Chips,
                WideCl,
                WideOutSl<Hidden>,
                m![WideRb % 8, Streams, Hidden % (Hidden / 16)],
            >,
             out_streams: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
             out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>| {
                let b_vrf: VrfTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideOutSl<Hidden>,
                    m![WideRb % 8, Hidden % (Hidden / 16)],
                > = dev
                    .sub
                    .begin(branch_dm.view().tile::<
                        m![Rows / 256],
                        1,
                        m![Rows / 256 = 1 # (Rows / 256), WideRb % 8, Hidden % (Hidden / 16)],
                    >(blk_idx))
                    .fetch::<m![WideRb % 8, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![WideRb % 8, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let next_dm: DmTensor<
                    bf16,
                    Chips,
                    WideCl,
                    WideOutSl<Hidden>,
                    m![WideRb % 8, Streams, Hidden % (Hidden / 16)],
                > = dev
                    .main
                    .begin(xs.view())
                    .fetch::<m![WideRb % 8, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>(
                    )
                    .fetch_cast::<f32>()
                    .collect::<m![WideRb % 8, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>(
                    )
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                drop(b_vrf);

                next_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_streams
                            .view_mut()
                            .reshape::<Chips, m![Rows / 256, WideRb, Streams, Hidden]>()
                    }
                    .tile::<m![Rows / 256], 1, m![
                        Rows / 256 = 1 #{!} (Rows / 256),
                        WideRb,
                        Streams,
                        Hidden
                    ]>(blk_idx),
                );

                let part_sq: DmTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideOutSl<Hidden>,
                    m![WideRb % 8, Streams],
                > = dev
                    .main
                    .begin(next_dm.view())
                    .fetch::<m![WideRb % 8, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![WideRb % 8, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![WideRb % 8, Streams, Hidden % (Hidden / 16) / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary_with_mode(
                        FpBinaryOp::MulF(FpMulAlu::Mul0),
                        BinaryArgMode::Mode00,
                        0.0f32,
                    )
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
                    .vector_intra_slice_reduce::<Hidden, m![WideRb % 8, Streams], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .transpose::<m![WideRb % 8, Streams / 2], m![Streams % 2 # 8]>()
                    .commit_trim::<m![Streams % 2]>()
                    .commit();
                type WideBcSl = m![16, WideRb % 32 / 8, WideRb % 128 / 32];
                let part_all: DmTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideBcSl,
                    m![WideRb % 8 / 2, Hidden / (Hidden / 16), WideRb % 2, Streams],
                > = dev
                    .sub
                    .begin(part_sq.view())
                    .fetch::<m![WideRb % 8 / 2], m![WideRb % 2, Streams]>()
                    .switch::<WideBcSl, m![WideRb % 8 / 2, Hidden / (Hidden / 16)]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 16,
                            slice0: 16,
                        },
                    )
                    .collect::<m![WideRb % 8 / 2, Hidden / (Hidden / 16)], m![WideRb % 2, Streams]>(
                    )
                    .commit_trim::<m![WideRb % 2, Streams]>()
                    .commit();
                drop(part_sq);
                let sum_sq_dm: DmTensor<f32, Chips, WideCl, WideBcSl, m![WideRb % 8, Streams]> =
                    dev.main
                        .begin(part_all.view())
                        .fetch::<m![WideRb % 8 / 2, Hidden / (Hidden / 16)], m![WideRb % 2, Streams]>(
                        )
                        .collect::<m![WideRb % 8 / 2, Hidden / (Hidden / 16)], m![WideRb % 2, Streams]>(
                        )
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![WideRb % 8 / 2, Hidden / (Hidden / 16), WideRb % 2],
                            m![Streams],
                        >()
                        .vector_intra_slice_reduce::<Hidden, m![WideRb % 8], m![Streams]>(
                            IntraSliceReduceOpF32::Add,
                        )
                        .vector_widen_concat::<m![WideRb % 8 / 2], m![WideRb % 2, Streams]>()
                        .vector_final()
                        .commit_trim::<m![WideRb % 2, Streams]>()
                        .commit();
                drop(part_all);
                let inv_rms_dm: DmTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideBcSl,
                    m![WideRb % 8, Streams, 1 # 8],
                > = dev
                    .main
                    .begin(sum_sq_dm.view())
                    .fetch::<m![WideRb % 8 / 2], m![WideRb % 2, Streams]>()
                    .collect::<m![WideRb % 8 / 2], m![WideRb % 2, Streams]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![WideRb % 8], m![Streams]>()
                    .vector_fp_binary(FpBinaryOp::AddF, eps)
                    .vector_fp_unary(FpUnaryOp::Sqrt)
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_s * inv_scale)
                    .vector_widen_concat::<m![WideRb % 8 / 2, 1], m![WideRb % 2, Streams]>()
                    .vector_final()
                    .transpose::<m![WideRb % 8 / 2, WideRb % 2, Streams], m![1 # 8]>()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                drop(sum_sq_dm);
                let gain_vrf: VrfTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideOutSl<Hidden>,
                    m![Streams, Hidden % (Hidden / 16)],
                > = dev
                    .sub
                    .begin(gain_dm.view())
                    .fetch::<m![Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let inv_rms_vrf: VrfTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideOutSl<Hidden>,
                    m![WideRb % 8, Streams, 1 # 8],
                > = dev
                    .sub
                    .begin(unsafe {
                        inv_rms_dm.view().reshape::<
                            Chips,
                            WideCl,
                            WideOutSl<Hidden>,
                            m![WideRb % 8, Streams, 1 # 8],
                        >()
                    })
                    .fetch::<m![WideRb % 8, Streams], m![1 # 8]>()
                    .collect::<m![WideRb % 8, Streams], m![1 # 8]>()
                    .to_vrf();
                drop(inv_rms_dm);
                let out_dm: DmTensor<
                    f8e4m3,
                    Chips,
                    WideCl,
                    WideOutSl<Hidden>,
                    m![WideRb % 8, Hidden % (Hidden / 16)],
                > = dev
                    .main
                    .begin(next_dm.view())
                    .fetch::<
                        m![WideRb % 8, Hidden % (Hidden / 16) / 16, Streams],
                        m![Hidden % 16],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![WideRb % 8, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 8],
                        m![Hidden % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![WideRb % 8, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain_vrf)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &inv_rms_vrf)
                    .vector_intra_slice_reduce::<
                        Streams,
                        m![WideRb % 8, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<
                        m![WideRb % 8, Hidden % (Hidden / 16) / 8],
                        m![Hidden % 8],
                    >()
                    .vector_final()
                    .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                drop(inv_rms_vrf);
                drop(gain_vrf);
                drop(next_dm);

                out_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_fp8
                            .view_mut()
                            .reshape::<Chips, m![Rows / 256, WideRb, Hidden]>()
                    }
                    .tile::<m![Rows / 256], 1, m![
                        Rows / 256 = 1 #{!} (Rows / 256),
                        WideRb,
                        Hidden
                    ]>(blk_idx),
                );
            };

        load_x(device, 0, &mut x_a);
        if blocks == 2 {
            load_x(device, 1, &mut x_b);
            run_blk(device, 0, &x_a, out_streams, out_fp8);
            run_blk(device, 1, &x_b, out_streams, out_fp8);
        } else if blocks == 4 {
            load_x(device, 1, &mut x_b);
            run_blk(device, 0, &x_a, out_streams, out_fp8);
            load_x(device, 2, &mut x_a);
            run_blk(device, 1, &x_b, out_streams, out_fp8);
            load_x(device, 3, &mut x_b);
            run_blk(device, 2, &x_a, out_streams, out_fp8);
            run_blk(device, 3, &x_b, out_streams, out_fp8);
        } else {
            let pairs = blocks / 2;
            for pair in 0..pairs {
                let b0 = pair * 2;
                let b1 = b0 + 1;
                load_x(device, b1, &mut x_b);
                run_blk(device, b0, &x_a, out_streams, out_fp8);
                if b1 + 1 < blocks {
                    load_x(device, b1 + 1, &mut x_a);
                }
                run_blk(device, b1, &x_b, out_streams, out_fp8);
            }
            if blocks % 2 == 1 {
                run_blk(device, blocks - 1, &x_a, out_streams, out_fp8);
            }
        }
    }

    pub fn forward_write_and_read_fp8<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch: &RowsHbm<Chips, Rows, Hidden>,
        read_norm: &HbmTensor<bf16, Chips, m![Streams, Hidden]>,
        count: &Value<Chips>,
        inv_scale: f32,
        out_streams: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
        out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>,
    ) {
        type B<R> = BlockRows<R>;
        type FastCl<R> = Cl<B<R>>;
        type FastSl<R, H> = m![{ Br<R> } % 64 / 4, H / (H / 16)];
        type FastRedSl<R, S> = m![{ Br<R> } % 64 / 4, { Br<R> } % 4, S];
        const {
            assert!(B::<Rows>::SIZE == 128);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(Streams::SIZE == 4);
        }
        let live = count.extent::<m![Rows]>();
        let active_blocks = (live + B::<Rows>::SIZE - 1) / B::<Rows>::SIZE;
        if active_blocks == 0 {
            return;
        }
        let eps = const { decode_eps::<EPS>() };
        let inv_h = const { 1.0f32 / Hidden::SIZE as f32 };
        let inv_s = const { 1.0f32 / Streams::SIZE as f32 };

        let gain_dm: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 16)],
        > = read_norm.view().to_dm(&mut device.tdma);
        let gain_vrf: VrfTensor<
            f32,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 16)],
        > = device
            .sub
            .begin(gain_dm.view())
            .fetch::<m![Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .to_vrf();
        drop(gain_dm);

        let streams_blk = unsafe {
            streams
                .view()
                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
        };
        let branch_blk = unsafe {
            branch
                .view()
                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
        };
        let mut x_a: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut b_a: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut b_b: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let load_xb = |dev: &mut Device,
                       blk_idx: usize,
                       xd: &mut DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        >,
                       bd: &mut DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
        >| {
            streams_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Streams,
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
            branch_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, bd.view_mut());
        };
        let run_xb =
            |dev: &mut Device,
             blk_idx: usize,
             xs: &DmTensor<
                bf16,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
            >,
             bs: &DmTensor<
                bf16,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
            >,
             out_streams: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
             out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>| {
                let b_vrf: VrfTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
                > = dev
                    .sub
                    .begin(bs.view())
                    .fetch::<m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let next_dm: DmTensor<
                bf16,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
            > = dev
                .main
                .begin(xs.view())
                .fetch::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
                drop(b_vrf);

                next_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_streams
                        .view_mut()
                        .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>(
                        )
                    }
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Streams,
                        Hidden
                    ]>(blk_idx),
                );

                let part_sq: DmTensor<
                f32,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Streams, 1 # 8],
            > = dev
                .main
                .begin(next_dm.view())
                .fetch::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0f32,
                )
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
                .vector_intra_slice_reduce::<Hidden, m![{ Br<Rows> } % 4, Streams], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
                let inv_rms_red: DmTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    FastRedSl<Rows, Streams>,
                    m![1 # 8],
                > = dev
                    .main
                    .begin(part_sq.view())
                    .fetch::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                    .collect::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                    .vector_init()
                    .vector_inter_slice_reduce::<FastRedSl<Rows, Streams>, m![1]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, eps)
                    .vector_fp_unary(FpUnaryOp::Sqrt)
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_s * inv_scale)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let inv_rms_vrf: VrfTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![{ Br<Rows> } % 4, Streams, 1 # 8],
                > = dev
                    .sub
                    .begin(inv_rms_red.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .switch::<FastSl<Rows, Hidden>, m![{ Br<Rows> } % 4, Streams]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 16,
                            slice0: 1,
                        },
                    )
                    .collect::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                    .to_vrf();
                let out_dm: DmTensor<
                f8e4m3,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
            > = dev
                .main
                .begin(next_dm.view())
                .fetch::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams],
                    m![Hidden % 16],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 8],
                    m![Hidden % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &inv_rms_vrf)
                .vector_intra_slice_reduce::<
                    Streams,
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 8],
                    m![Hidden % 8],
                >()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
                drop(inv_rms_vrf);
                drop(next_dm);

                out_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_fp8
                            .view_mut()
                            .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
                    }
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Hidden
                    ]>(blk_idx),
                );
            };

        load_xb(device, 0, &mut x_a, &mut b_a);
        if active_blocks == 4 {
            load_xb(device, 1, &mut x_b, &mut b_b);
            run_xb(device, 0, &x_a, &b_a, out_streams, out_fp8);
            load_xb(device, 2, &mut x_a, &mut b_a);
            run_xb(device, 1, &x_b, &b_b, out_streams, out_fp8);
            load_xb(device, 3, &mut x_b, &mut b_b);
            run_xb(device, 2, &x_a, &b_a, out_streams, out_fp8);
            run_xb(device, 3, &x_b, &b_b, out_streams, out_fp8);
        } else if active_blocks == 8 {
            load_xb(device, 1, &mut x_b, &mut b_b);
            run_xb(device, 0, &x_a, &b_a, out_streams, out_fp8);
            load_xb(device, 2, &mut x_a, &mut b_a);
            run_xb(device, 1, &x_b, &b_b, out_streams, out_fp8);
            load_xb(device, 3, &mut x_b, &mut b_b);
            run_xb(device, 2, &x_a, &b_a, out_streams, out_fp8);
            load_xb(device, 4, &mut x_a, &mut b_a);
            run_xb(device, 3, &x_b, &b_b, out_streams, out_fp8);
            load_xb(device, 5, &mut x_b, &mut b_b);
            run_xb(device, 4, &x_a, &b_a, out_streams, out_fp8);
            load_xb(device, 6, &mut x_a, &mut b_a);
            run_xb(device, 5, &x_b, &b_b, out_streams, out_fp8);
            load_xb(device, 7, &mut x_b, &mut b_b);
            run_xb(device, 6, &x_a, &b_a, out_streams, out_fp8);
            run_xb(device, 7, &x_b, &b_b, out_streams, out_fp8);
        } else {
            let pairs = active_blocks / 2;
            for pair in 0..pairs {
                let b0 = pair * 2;
                let b1 = b0 + 1;
                load_xb(device, b1, &mut x_b, &mut b_b);
                run_xb(device, b0, &x_a, &b_a, out_streams, out_fp8);
                if b1 + 1 < active_blocks {
                    load_xb(device, b1 + 1, &mut x_a, &mut b_a);
                }
                run_xb(device, b1, &x_b, &b_b, out_streams, out_fp8);
            }
            if active_blocks % 2 == 1 {
                run_xb(device, active_blocks - 1, &x_a, &b_a, out_streams, out_fp8);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_exchanged_bridge<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        exchanged_4: &HbmTensor<
            i8,
            m![{ crate::ops::collective::O4 }],
            m![{ Symbol<crate::tensor::parallel::Shard<4>> }, Rows, Hidden / 2],
        >,
        shared_bf16: &RowsHbm<Chips, Rows, Hidden>,
        read_norm: &HbmTensor<bf16, Chips, m![Streams, Hidden]>,
        count: &Value<Chips>,
        fp8_scale: f32,
        inv_scale: f32,
        out_streams: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
        out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>,
    ) {
        type B<R> = BlockRows<R>;
        type FastCl<R> = Cl<B<R>>;
        type FastSl<R, H> = m![{ Br<R> } % 64 / 4, H / (H / 16)];
        type Sl4<R, H> = m![{ Br<R> } % 64 / 4, H / (H / 4), { Br<R> } % 4];
        type FastRedSl<R, S> = m![{ Br<R> } % 64 / 4, { Br<R> } % 4, S];
        axes![ExPeers4 = 4];
        const {
            assert!(B::<Rows>::SIZE == 128);
            assert!(Hidden::SIZE == 4096);
            assert!(Streams::SIZE == 4);
        }
        let live = count.extent::<m![Rows]>();
        let active_blocks = (live + B::<Rows>::SIZE - 1) / B::<Rows>::SIZE;
        if active_blocks == 0 {
            return;
        }
        let eps = const { decode_eps::<EPS>() };
        let inv_h = const { 1.0f32 / Hidden::SIZE as f32 };
        let inv_s = const { 1.0f32 / Streams::SIZE as f32 };

        let gain_dm: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 16)],
        > = read_norm.view().to_dm(&mut device.tdma);
        let gain_vrf: VrfTensor<
            f32,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![Streams, Hidden % (Hidden / 16)],
        > = device
            .sub
            .begin(gain_dm.view())
            .fetch::<m![Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .to_vrf();
        drop(gain_dm);

        let streams_blk = unsafe {
            streams
                .view()
                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
        };
        let ex_blk = unsafe {
            exchanged_4
                .view()
                .reshape::<Chips, m![ExPeers4, Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden / 2]>()
        };
        let sh_blk = unsafe {
            shared_bf16
                .view()
                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
        };

        let mut x_a: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut p_a: DmTensor<
            i8,
            Chips,
            FastCl<Rows>,
            Sl4<Rows, Hidden>,
            m![ExPeers4, Hidden % (Hidden / 4) / 2],
        > = DmTensor::new();
        let mut p_b: DmTensor<
            i8,
            Chips,
            FastCl<Rows>,
            Sl4<Rows, Hidden>,
            m![ExPeers4, Hidden % (Hidden / 4) / 2],
        > = DmTensor::new();
        let mut s_a: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            Sl4<Rows, Hidden>,
            m![Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut s_b: DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            Sl4<Rows, Hidden>,
            m![Hidden % (Hidden / 4)],
        > = DmTensor::new();

        let load_xps = |dev: &mut Device,
                        blk_idx: usize,
                        xd: &mut DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            FastSl<Rows, Hidden>,
            m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
        >,
                        pd: &mut DmTensor<
            i8,
            Chips,
            FastCl<Rows>,
            Sl4<Rows, Hidden>,
            m![ExPeers4, Hidden % (Hidden / 4) / 2],
        >,
                        sd: &mut DmTensor<
            bf16,
            Chips,
            FastCl<Rows>,
            Sl4<Rows, Hidden>,
            m![Hidden % (Hidden / 4)],
        >| {
            streams_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Streams,
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
            ex_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    ExPeers4,
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Hidden / 2
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, pd.view_mut());
            sh_blk
                .clone()
                .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                    Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                    { Br<Rows> },
                    Hidden
                ]>(blk_idx)
                .to_dm_view(&mut dev.tdma, sd.view_mut());
        };

        let run_xps =
            |dev: &mut Device,
             blk_idx: usize,
             xs: &DmTensor<
                bf16,
                Chips,
                FastCl<Rows>,
                FastSl<Rows, Hidden>,
                m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
            >,
             ps: &DmTensor<
                i8,
                Chips,
                FastCl<Rows>,
                Sl4<Rows, Hidden>,
                m![ExPeers4, Hidden % (Hidden / 4) / 2],
            >,
             ss: &DmTensor<
                bf16,
                Chips,
                FastCl<Rows>,
                Sl4<Rows, Hidden>,
                m![Hidden % (Hidden / 4)],
            >,
             out_streams: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
             out_fp8: &mut HbmTensor<f8e4m3, Chips, m![Rows, Hidden]>| {
                let sh_vrf: VrfTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    Sl4<Rows, Hidden>,
                    m![Hidden % (Hidden / 4)],
                > = dev
                    .sub
                    .begin(ss.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let f4_v = unsafe {
                    ps.view()
                        .reinterpret::<f4e2m1, m![ExPeers4, Hidden % (Hidden / 4)]>()
                };
                let peers_dm: DmTensor<
                    f8e4m3,
                    Chips,
                    FastCl<Rows>,
                    Sl4<Rows, Hidden>,
                    m![ExPeers4, Hidden % (Hidden / 4)],
                > = dev
                    .main
                    .begin(f4_v)
                    .fetch::<m![ExPeers4, Hidden % (Hidden / 4) / 32], m![Hidden % 32]>()
                    .fetch_table_lookup::<f8e4m3>()
                    .collect::<m![ExPeers4, Hidden % (Hidden / 4) / 32], m![Hidden % 32]>()
                    .commit_trim::<m![Hidden % 32]>()
                    .commit();
                let sum_dm: DmTensor<
                    bf16,
                    Chips,
                    FastCl<Rows>,
                    Sl4<Rows, Hidden>,
                    m![Hidden % (Hidden / 4)],
                > = dev
                    .main
                    .begin(peers_dm.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 32, ExPeers4], m![Hidden % 32]>()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![Hidden % (Hidden / 4) / 32, ExPeers4, Hidden % 32 / 8],
                        m![Hidden % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Hidden % (Hidden / 4) / 32, ExPeers4, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), fp8_scale)
                    .vector_intra_slice_reduce::<
                        ExPeers4,
                        m![Hidden % (Hidden / 4) / 32, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .vector_clip(ClipBinaryOpF32::Add, &sh_vrf)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                drop(sh_vrf);
                drop(peers_dm);
                let b_fast: DmTensor<
                    bf16,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![Hidden % (Hidden / 16) / 16, { Br<Rows> } % 4, Hidden % 16],
                > = dev
                    .sub
                    .begin(sum_dm.view())
                    .fetch::<
                        m![Hidden % (Hidden / 16) / 16, Hidden % (Hidden / 4) / (Hidden / 16)],
                        m![Hidden % 16],
                    >()
                    .switch::<
                        FastSl<Rows, Hidden>,
                        m![Hidden % (Hidden / 16) / 16, { Br<Rows> } % 4],
                    >(SwitchConfig::InterTranspose {
                        slice1: 4,
                        slice0: 1,
                        time0: 1,
                    })
                    .collect::<m![Hidden % (Hidden / 16) / 16, { Br<Rows> } % 4], m![Hidden % 16]>()
                    .commit_trim::<m![Hidden % 16]>()
                    .commit();
                drop(sum_dm);
                let b_vrf: VrfTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
                > = dev
                    .sub
                    .begin(b_fast.view())
                    .fetch::<m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .to_vrf();
                drop(b_fast);

                let next_dm: DmTensor<
                    bf16,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16)],
                > = dev
                    .main
                    .begin(xs.view())
                    .fetch::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                drop(b_vrf);

                next_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_streams
                            .view_mut()
                            .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
                    }
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Streams,
                        Hidden
                    ]>(blk_idx),
                );

                let part_sq: DmTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![{ Br<Rows> } % 4, Streams, 1 # 8],
                > = dev
                    .main
                    .begin(next_dm.view())
                    .fetch::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ Br<Rows> } % 4, Streams, Hidden % (Hidden / 16) / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary_with_mode(
                        FpBinaryOp::MulF(FpMulAlu::Mul0),
                        BinaryArgMode::Mode00,
                        0.0f32,
                    )
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
                    .vector_intra_slice_reduce::<Hidden, m![{ Br<Rows> } % 4, Streams], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let inv_rms_red: DmTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    FastRedSl<Rows, Streams>,
                    m![1 # 8],
                > = dev
                    .main
                    .begin(part_sq.view())
                    .fetch::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                    .collect::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                    .vector_init()
                    .vector_inter_slice_reduce::<FastRedSl<Rows, Streams>, m![1]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, eps)
                    .vector_fp_unary(FpUnaryOp::Sqrt)
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_s * inv_scale)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let inv_rms_vrf: VrfTensor<
                    f32,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![{ Br<Rows> } % 4, Streams, 1 # 8],
                > = dev
                    .sub
                    .begin(inv_rms_red.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .switch::<FastSl<Rows, Hidden>, m![{ Br<Rows> } % 4, Streams]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 16,
                            slice0: 1,
                        },
                    )
                    .collect::<m![{ Br<Rows> } % 4, Streams], m![1 # 8]>()
                    .to_vrf();
                let out_dm: DmTensor<
                    f8e4m3,
                    Chips,
                    FastCl<Rows>,
                    FastSl<Rows, Hidden>,
                    m![{ Br<Rows> } % 4, Hidden % (Hidden / 16)],
                > = dev
                    .main
                    .begin(next_dm.view())
                    .fetch::<
                        m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams],
                        m![Hidden % 16],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 8],
                        m![Hidden % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain_vrf)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &inv_rms_vrf)
                    .vector_intra_slice_reduce::<
                        Streams,
                        m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<
                        m![{ Br<Rows> } % 4, Hidden % (Hidden / 16) / 8],
                        m![Hidden % 8],
                    >()
                    .vector_final()
                    .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                drop(inv_rms_vrf);
                drop(next_dm);

                out_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_fp8
                            .view_mut()
                            .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
                    }
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Hidden
                    ]>(blk_idx),
                );
            };

        load_xps(device, 0, &mut x_a, &mut p_a, &mut s_a);
        if active_blocks == 4 {
            load_xps(device, 1, &mut x_b, &mut p_b, &mut s_b);
            run_xps(device, 0, &x_a, &p_a, &s_a, out_streams, out_fp8);
            load_xps(device, 2, &mut x_a, &mut p_a, &mut s_a);
            run_xps(device, 1, &x_b, &p_b, &s_b, out_streams, out_fp8);
            load_xps(device, 3, &mut x_b, &mut p_b, &mut s_b);
            run_xps(device, 2, &x_a, &p_a, &s_a, out_streams, out_fp8);
            run_xps(device, 3, &x_b, &p_b, &s_b, out_streams, out_fp8);
        } else if active_blocks == 8 {
            load_xps(device, 1, &mut x_b, &mut p_b, &mut s_b);
            run_xps(device, 0, &x_a, &p_a, &s_a, out_streams, out_fp8);
            load_xps(device, 2, &mut x_a, &mut p_a, &mut s_a);
            run_xps(device, 1, &x_b, &p_b, &s_b, out_streams, out_fp8);
            load_xps(device, 3, &mut x_b, &mut p_b, &mut s_b);
            run_xps(device, 2, &x_a, &p_a, &s_a, out_streams, out_fp8);
            load_xps(device, 4, &mut x_a, &mut p_a, &mut s_a);
            run_xps(device, 3, &x_b, &p_b, &s_b, out_streams, out_fp8);
            load_xps(device, 5, &mut x_b, &mut p_b, &mut s_b);
            run_xps(device, 4, &x_a, &p_a, &s_a, out_streams, out_fp8);
            load_xps(device, 6, &mut x_a, &mut p_a, &mut s_a);
            run_xps(device, 5, &x_b, &p_b, &s_b, out_streams, out_fp8);
            load_xps(device, 7, &mut x_b, &mut p_b, &mut s_b);
            run_xps(device, 6, &x_a, &p_a, &s_a, out_streams, out_fp8);
            run_xps(device, 7, &x_b, &p_b, &s_b, out_streams, out_fp8);
        } else {
            let pairs = active_blocks / 2;
            for pair in 0..pairs {
                let b0 = pair * 2;
                let b1 = b0 + 1;
                load_xps(device, b1, &mut x_b, &mut p_b, &mut s_b);
                run_xps(device, b0, &x_a, &p_a, &s_a, out_streams, out_fp8);
                if b1 + 1 < active_blocks {
                    load_xps(device, b1 + 1, &mut x_a, &mut p_a, &mut s_a);
                }
                run_xps(device, b1, &x_b, &p_b, &s_b, out_streams, out_fp8);
            }
            if active_blocks % 2 == 1 {
                run_xps(
                    device,
                    active_blocks - 1,
                    &x_a,
                    &p_a,
                    &s_a,
                    out_streams,
                    out_fp8,
                );
            }
        }
    }

    pub fn forward_into<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch: &RowsHbm<Chips, Rows, Hidden>,
        count: &Value<Chips>,
        out: &mut StreamsHbm<Chips, Rows, Streams, Hidden>,
    ) {
        let live = count.extent::<m![Rows]>();
        let active_blocks = (live + BlockRows::<Rows>::SIZE - 1) / BlockRows::<Rows>::SIZE;
        self.run_blocks::<Rows>(
            device,
            streams.view(),
            branch.view(),
            active_blocks,
            |device, blk, dm| {
                dm.to_hbm_view(
                    &mut device.tdma,
                    unsafe {
                        out.view_mut().reshape::<
                            Chips,
                            m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden],
                        >()
                    }
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Streams,
                        Hidden
                    ]>(blk),
                );
            },
        );
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, const EPS: usize, Norm, Inject>
    Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowsHbm<Chips, Rows, Hidden>,
        &Value<Chips>,
    )> for GatedResidualWrite<Streams, Hidden, EPS, Chips, Norm, Inject>
where
    Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
    Inject: Borrow<InjectWeightHbm<Chips, Streams, Hidden>>,
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, branch, count): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 1 } && live <= 1 {
            self.run_prefix::<Rows, 1>(device, streams, branch)
        } else if const { Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) }
            && live <= 8
        {
            self.run_prefix::<Rows, 8>(device, streams, branch)
        } else if const {
            Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16)
        } && live <= 16
        {
            self.run_prefix::<Rows, 16>(device, streams, branch)
        } else if const {
            Rows::SIZE <= MAX_BLOCK_ROWS && Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64)
        } && live <= 64
        {
            self.run_prefix::<Rows, 64>(device, streams, branch)
        } else {
            let mut out: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
            let active_blocks = (live + BlockRows::<Rows>::SIZE - 1) / BlockRows::<Rows>::SIZE;
            self.run_blocks::<Rows>(
                device,
                streams.view(),
                branch.view(),
                active_blocks,
                |device, blk, dm| {
                    dm.to_hbm_view(
                        &mut device.tdma,
                        unsafe {
                            out.view_mut()
                                .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>(
                                )
                        }
                        .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                            Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                            { Br<Rows> },
                            Streams,
                            Hidden
                        ]>(blk),
                    );
                },
            );
            out
        }
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, const EPS: usize, Norm, Inject>
    Op<(
        &crate::tensor::live::Small<StreamsHbm<Chips, Rows, Streams, Hidden>>,
        &crate::tensor::live::Small<RowsHbm<Chips, Rows, Hidden>>,
        &Value<Chips>,
    )> for GatedResidualWrite<Streams, Hidden, EPS, Chips, Norm, Inject>
where
    Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
    Inject: Borrow<InjectWeightHbm<Chips, Streams, Hidden>>,
{
    type Output = crate::tensor::live::Small<StreamsHbm<Chips, Rows, Streams, Hidden>>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, branch, count): (
            &crate::tensor::live::Small<StreamsHbm<Chips, Rows, Streams, Hidden>>,
            &crate::tensor::live::Small<RowsHbm<Chips, Rows, Hidden>>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        crate::tensor::live::Small(self.forward(device, (&streams.0, &branch.0, count)))
    }
}

pub use bf16_read::DownWeightLayout;

mod bf16_read {
    use super::super::{Dest, Joined, RowsHbm, StreamsHbm};
    use super::{PrefixRows, decode_eps};
    use crate::Op;
    use crate::ops::vector::Silu as _;
    use crate::tensor::scalar::Value;
    use core::borrow::Borrow;
    use core::marker::PhantomData;
    use furiosa_opt_std::prelude::*;

    axes![Lane = 2];

    const MAX_BLOCK_ROWS: usize = 64;

    #[derive(Clone, Debug)]
    struct StreamParts<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

    impl<Streams: AxisName, Hidden: AxisName> AxisName for StreamParts<Streams, Hidden> {
        const NAME: Ident = Ident::new("GatedStreamParts");
        const SIZE: usize = {
            assert!(Streams::SIZE > 0 && 64usize.is_multiple_of(Streams::SIZE));
            assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(32));
            let max_parts = 64 / Streams::SIZE;
            let units = Hidden::SIZE / 32;
            let mut p = 1;
            while p * 2 <= max_parts && units.is_multiple_of(p * 2) {
                p *= 2;
            }
            p
        };
    }

    #[derive(Clone, Debug)]
    struct StreamChunk<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

    impl<Streams: AxisName, Hidden: AxisName> AxisName for StreamChunk<Streams, Hidden> {
        const NAME: Ident = Ident::new("GatedStreamChunk");
        const SIZE: usize = Hidden::SIZE / StreamParts::<Streams, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct KGroups<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

    impl<Streams: AxisName, Hidden: AxisName> AxisName for KGroups<Streams, Hidden> {
        const NAME: Ident = Ident::new("GatedKGroups");
        const SIZE: usize = Streams::SIZE * StreamParts::<Streams, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct OutGroups<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

    impl<Streams: AxisName, Hidden: AxisName> AxisName for OutGroups<Streams, Hidden> {
        const NAME: Ident = Ident::new("GatedOutGroups");
        const SIZE: usize = 256 / KGroups::<Streams, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct ReadParts<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

    impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
        for ReadParts<Streams, LowRank, Hidden>
    {
        const NAME: Ident = Ident::new("GatedReadParts");
        const SIZE: usize = {
            assert!(Streams::SIZE > 0 && 256usize.is_multiple_of(Streams::SIZE));
            assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(32));
            assert!(LowRank::SIZE > 0 && LowRank::SIZE.is_multiple_of(32));
            let half_trf = crate::specialize::TRF / 2;
            let max_parts = 256 / Streams::SIZE;
            let units = Hidden::SIZE / 32;
            let mut p = 1;
            while p < max_parts && (Hidden::SIZE / p) * LowRank::SIZE * 2 > half_trf {
                p *= 2;
            }
            assert!(p <= max_parts && units.is_multiple_of(p));
            p
        };
    }

    #[derive(Clone, Debug)]
    pub struct Bf16ReadChunk<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

    impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
        for Bf16ReadChunk<Streams, LowRank, Hidden>
    {
        const NAME: Ident = Ident::new("GatedReadChunk");
        const SIZE: usize = Hidden::SIZE / ReadParts::<Streams, LowRank, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct ReadKGroups<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

    impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
        for ReadKGroups<Streams, LowRank, Hidden>
    {
        const NAME: Ident = Ident::new("GatedReadKGroups");
        const SIZE: usize = Streams::SIZE * ReadParts::<Streams, LowRank, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct ReadOutGroups<Streams, LowRank, Hidden>(PhantomData<(Streams, LowRank, Hidden)>);

    impl<Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
        for ReadOutGroups<Streams, LowRank, Hidden>
    {
        const NAME: Ident = Ident::new("GatedReadOutGroups");
        const SIZE: usize = 256 / ReadKGroups::<Streams, LowRank, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct BlockRows<Rows>(PhantomData<Rows>);

    impl<Rows: AxisName> AxisName for BlockRows<Rows> {
        const NAME: Ident = Ident::new("GatedBlockRows");
        const SIZE: usize = if Rows::SIZE <= MAX_BLOCK_ROWS {
            Rows::SIZE
        } else {
            assert!(Rows::SIZE.is_multiple_of(MAX_BLOCK_ROWS));
            MAX_BLOCK_ROWS
        };
    }

    #[derive(Clone, Debug)]
    struct ClusterRows<R>(PhantomData<R>);

    impl<R: AxisName> AxisName for ClusterRows<R> {
        const NAME: Ident = Ident::new("GatedClusterRows");
        const SIZE: usize = if R::SIZE >= 2 && R::SIZE.is_multiple_of(2) {
            R::SIZE / 2
        } else {
            R::SIZE
        };
    }

    #[derive(Clone, Debug)]
    struct RowGroups<R, Streams, Hidden>(PhantomData<(R, Streams, Hidden)>);

    impl<R: AxisName, Streams: AxisName, Hidden: AxisName> AxisName for RowGroups<R, Streams, Hidden> {
        const NAME: Ident = Ident::new("GatedRowGroups");
        const SIZE: usize = {
            let cr = ClusterRows::<R>::SIZE;
            let max_g = OutGroups::<Streams, Hidden>::SIZE;
            let mut g = if cr < max_g { cr } else { max_g };
            while g > 1 && !cr.is_multiple_of(g) {
                g -= 1;
            }
            g
        };
    }

    #[derive(Clone, Debug)]
    struct LocalWriteRows<R, Streams, Hidden>(PhantomData<(R, Streams, Hidden)>);

    impl<R: AxisName, Streams: AxisName, Hidden: AxisName> AxisName
        for LocalWriteRows<R, Streams, Hidden>
    {
        const NAME: Ident = Ident::new("GatedLocalWriteRows");
        const SIZE: usize = ClusterRows::<R>::SIZE / RowGroups::<R, Streams, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct ReadRowGroups<R, Streams, LowRank, Hidden>(PhantomData<(R, Streams, LowRank, Hidden)>);

    impl<R: AxisName, Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
        for ReadRowGroups<R, Streams, LowRank, Hidden>
    {
        const NAME: Ident = Ident::new("GatedReadRowGroups");
        const SIZE: usize = {
            let cr = ClusterRows::<R>::SIZE;
            let max_g = ReadOutGroups::<Streams, LowRank, Hidden>::SIZE;
            let mut g = if cr < max_g { cr } else { max_g };
            while g > 1 && !cr.is_multiple_of(g) {
                g -= 1;
            }
            g
        };
    }

    #[derive(Clone, Debug)]
    struct LocalReadRows<R, Streams, LowRank, Hidden>(PhantomData<(R, Streams, LowRank, Hidden)>);

    impl<R: AxisName, Streams: AxisName, LowRank: AxisName, Hidden: AxisName> AxisName
        for LocalReadRows<R, Streams, LowRank, Hidden>
    {
        const NAME: Ident = Ident::new("GatedLocalReadRows");
        const SIZE: usize =
            ClusterRows::<R>::SIZE / ReadRowGroups::<R, Streams, LowRank, Hidden>::SIZE;
    }

    #[derive(Clone, Debug)]
    struct GateSlots<Streams>(PhantomData<Streams>);

    impl<Streams: AxisName> AxisName for GateSlots<Streams> {
        const NAME: Ident = Ident::new("GatedInjectSlots");
        const SIZE: usize = Streams::SIZE * Lane::SIZE;
    }

    type Sp<S, H> = Symbol<StreamParts<S, H>>;
    type Sc<S, H> = Symbol<StreamChunk<S, H>>;
    type Kg<S, H> = Symbol<KGroups<S, H>>;
    type Og<S, H> = Symbol<OutGroups<S, H>>;
    type Rp<S, L, H> = Symbol<ReadParts<S, L, H>>;
    type Rc<S, L, H> = Symbol<Bf16ReadChunk<S, L, H>>;
    type Rkg<S, L, H> = Symbol<ReadKGroups<S, L, H>>;
    type Rog<S, L, H> = Symbol<ReadOutGroups<S, L, H>>;
    type Br<R> = Symbol<BlockRows<R>>;
    type Cr<R> = Symbol<ClusterRows<R>>;
    type Wr<R, S, H> = Symbol<LocalWriteRows<R, S, H>>;
    type Rr<R, S, L, H> = Symbol<LocalReadRows<R, S, L, H>>;
    type Gs<S> = Symbol<GateSlots<S>>;
    type D<S> = Symbol<Dest<S>>;
    type J<S, H> = Symbol<Joined<S, H>>;

    type Cl<R> = m![R / ({ Cr<R> }) # 2];
    type ReadSl<R, S, L, H> = m![
        R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
        S,
        H / ({ Rc<S, L, H> })
    ];
    type ReadRmsSl<R, S, L, H> = m![
        R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
        S,
        { Rp<S, L, H> }
    ];
    type ReadBcastSl<R, S, L, H> = m![
        R % ({ Cr<R> }) / ({ Rr<R, S, L, H> }) # ({ Rog<S, L, H> }),
        { Rkg<S, L, H> }
    ];
    type OutInSl<R, S, H> = m![
        R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
        H / ({ Sc<S, H> }),
        S
    ];
    type OutSl<R, S, H> = m![
        R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
        H / ({ Sc<S, H> }),
        1 # S
    ];
    type WriteSl<R, S, H> = m![
        R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
        S,
        H / ({ Sc<S, H> })
    ];
    type WriteRmsSl<R, S, H> = m![
        R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
        S,
        { Sp<S, H> }
    ];
    type WriteRedSl<R, S, H> = m![
        R % ({ Cr<R> }) / ({ Wr<R, S, H> }) # ({ Og<S, H> }),
        1 # ({ Kg<S, H> })
    ];

    pub type DownWeightLayout<S, L, H> = m![S, H / ({ Rc<S, L, H> }), L, H % ({ Rc<S, L, H> })];

    type NormWeightHbm<Chips, S, H> = HbmTensor<bf16, Chips, m![S, H]>;
    pub(super) type DownWeightHbm<Chips, S, L, H> =
        HbmTensor<bf16, Chips, DownWeightLayout<S, L, H>>;
    pub(super) type UpWeightHbm<Chips, S, L, H> = HbmTensor<bf16, Chips, m![S, H, L]>;
    type InjectWeightHbm<Chips, S, H> = HbmTensor<bf16, Chips, m![{ D<S> }, { J<S, H> }]>;

    impl<
        Streams: AxisName,
        LowRank: AxisName,
        Hidden: AxisName,
        const EPS: usize,
        Chips: M,
        Norm,
        Down,
        Up,
        const DOWN_SCALE: usize,
        const UP_SCALE: usize,
    >
        super::GatedResidualRead<
            Streams,
            LowRank,
            Hidden,
            EPS,
            Chips,
            Norm,
            Down,
            Up,
            DOWN_SCALE,
            UP_SCALE,
        >
    where
        Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
        Down: Borrow<DownWeightHbm<Chips, Streams, LowRank, Hidden>>,
        Up: Borrow<UpWeightHbm<Chips, Streams, LowRank, Hidden>>,
    {
        fn run_blocks_bf16<Rows: AxisName, OutE: M>(
            &self,
            device: &mut Device,
            streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
            out: &mut HbmTensor<bf16, Chips, OutE>,
            live_rows: usize,
        ) {
            type B<R> = BlockRows<R>;
            const {
                assert!(KGroups::<Streams, Hidden>::SIZE == 64);
                assert!(OutGroups::<Streams, Hidden>::SIZE == 4);
                assert!(StreamChunk::<Streams, Hidden>::SIZE.is_multiple_of(32));
                assert!(Bf16ReadChunk::<Streams, LowRank, Hidden>::SIZE.is_multiple_of(32));
                assert!(LowRank::SIZE.is_multiple_of(32));
                assert!(
                    LowRank::SIZE * Bf16ReadChunk::<Streams, LowRank, Hidden>::SIZE * 2
                        <= crate::specialize::TRF / 2
                );
                assert!(
                    LocalReadRows::<B<Rows>, Streams, LowRank, Hidden>::SIZE
                        * Bf16ReadChunk::<Streams, LowRank, Hidden>::SIZE
                        * 4
                        + Bf16ReadChunk::<Streams, LowRank, Hidden>::SIZE * 4
                        + 512
                        <= crate::specialize::VRF
                );
            }

            let eps_part =
                const { decode_eps::<EPS>() / ReadParts::<Streams, LowRank, Hidden>::SIZE as f32 };
            let inv_h = const { Hidden::SIZE as f32 };
            let inv_s = const { 1.0_f32 / Streams::SIZE as f32 };

            let gain_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
            > = self.norm.borrow().to_dm(&mut device.tdma);
            let gain_vrf: VrfTensor<
            f32,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        > = device
            .sub
            .begin(gain_dm.view())
            .fetch::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_s)
            .vector_widen_concat::<
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8],
                m![Hidden % 8],
            >()
            .vector_final()
            .to_vrf();

            let down_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![LowRank, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
            > = self.down.borrow().to_dm(&mut device.tdma);
            let down_trf: TrfTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![LowRank % 8],
            m![LowRank / 8, Hidden % ({ Rc<Streams, LowRank, Hidden> })],
        > = device
            .sub
            .begin(down_dm.view())
            .fetch::<
                m![LowRank % 8, LowRank / 8, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16],
                m![Hidden % 16],
            >()
            .collect::<
                m![LowRank % 8, LowRank / 8, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16],
                m![Hidden % 16],
            >()
            .to_trf();

            let up_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![Hidden % ({ Rc<Streams, LowRank, Hidden> }), LowRank],
            > = self.up.borrow().to_dm(&mut device.tdma);
            let up_trf: TrfTensor<
            bf16,
            Chips,
            Cl<B<Rows>>,
            ReadSl<B<Rows>, Streams, LowRank, Hidden>,
            m![Hidden % 8],
            m![Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8, LowRank],
        > = device
            .sub
            .begin(up_dm.view())
            .fetch::<
                m![Hidden % 8, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8, LowRank / 16],
                m![LowRank % 16],
            >()
            .collect::<
                m![Hidden % 8, Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8, LowRank / 16],
                m![LowRank % 16],
            >()
            .to_trf();

            let max_blocks = Rows::SIZE / B::<Rows>::SIZE;
            let blocks = if const { Rows::SIZE > MAX_BLOCK_ROWS } {
                let n = live_rows.div_ceil(B::<Rows>::SIZE);
                if n == 0 {
                    1
                } else if n > max_blocks {
                    max_blocks
                } else {
                    n
                }
            } else {
                max_blocks
            };
            // SAFETY: `Rows == Blocks * BlockRows` splits outer rows contiguously.
            let streams_blk = unsafe {
                streams.reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Streams, Hidden]>()
            };

            for blk in 0..blocks {
                let x_dm: DmTensor<
                    bf16,
                    Chips,
                    Cl<B<Rows>>,
                    ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> })
                    ],
                > = streams_blk
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 # (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Streams,
                        Hidden
                    ]>(blk)
                    .to_dm(&mut device.tdma);

                let mean_sq: DmTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                ReadRmsSl<B<Rows>, Streams, LowRank, Hidden>,
                m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), 1 # 8],
            > = device
                .main
                .begin(x_dm.view())
                .fetch::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                    ],
                    m![Hidden % 16],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ],
                    m![Hidden % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 4
                    ],
                    m![Hidden % 4],
                >()
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0_f32,
                )
                .vector_intra_slice_reduce::<
                    Hidden,
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })],
                    m![1 # 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_fp_div(inv_h)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, eps_part)
                .vector_inter_slice_reduce::<
                    ReadRmsSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })],
                >(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();

                // SAFETY: inter-slice add broadcasts every stream's full-`Hidden` mean square across all `ReadParts` slices.
                let mean_sq: DmTensor<
                    f32,
                    Chips,
                    Cl<B<Rows>>,
                    ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), 1 # 8],
                > = unsafe { mean_sq.reshape() };

                let inv_rms: VrfTensor<
                f32,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), 1 # 8],
            > = device
                .sub
                .begin(mean_sq.view())
                .fetch::<m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })], m![1 # 8]>()
                .collect::<m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> })], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf();

                let normed: DmTensor<
                    bf16,
                    Chips,
                    Cl<B<Rows>>,
                    ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> })
                    ],
                > = device
                    .main
                    .begin(x_dm.view())
                    .fetch::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                    ], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain_vrf)
                    .vector_widen_concat::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();

                let act_bcast: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadBcastSl<B<Rows>, Streams, LowRank, Hidden>,
                m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank],
            > = device
                .main
                .begin(normed.view())
                .fetch::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                    ],
                    m![Hidden % 16],
                >()
                .collect::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                    ],
                    m![Hidden % 16],
                >()
                .contract_outer::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 32,
                        LowRank / 8
                    ],
                    m![Hidden % 32],
                    _,
                    _,
                    _,
                >(&down_trf)
                .contract_packet::<m![1]>()
                .contract_time::<
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank / 8],
                >()
                .contract_lane::<
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank / 8],
                    m![LowRank % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    ReadBcastSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        LowRank / 8,
                        LowRank % 8 / 4
                    ],
                    m![LowRank % 4],
                >()
                .vector_silu()
                .vector_widen_concat::<
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank / 8],
                    m![LowRank % 8],
                >()
                .vector_final()
                .cast::<bf16, m![LowRank % 8 # 16]>()
                .commit_trim::<m![LowRank % 8]>()
                .commit();

                // SAFETY: inter-slice add leaves every slice in each row group holding identical `act`.
                let act_dm: DmTensor<
                    bf16,
                    Chips,
                    Cl<B<Rows>>,
                    ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank],
                > = unsafe { act_bcast.reshape() };

                let gates_dm: DmTensor<
                bf16,
                Chips,
                Cl<B<Rows>>,
                ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                m![
                    { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                    Hidden % ({ Rc<Streams, LowRank, Hidden> })
                ],
            > = device
                .main
                .begin(act_dm.view())
                .fetch::<
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank / 16],
                    m![LowRank % 16],
                >()
                .collect::<
                    m![{ Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }), LowRank / 16],
                    m![LowRank % 16],
                >()
                .contract_outer::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        LowRank / 32,
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ],
                    m![LowRank % 32],
                    _,
                    _,
                    _,
                >(&up_trf)
                .contract_packet::<m![1]>()
                .contract_time::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ],
                >()
                .contract_lane::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ],
                    m![Hidden % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8,
                        Hidden % 8 / 4
                    ],
                    m![Hidden % 4],
                >()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_widen_concat::<
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ],
                    m![Hidden % 8],
                >()
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

                let gates_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cl<B<Rows>>,
                    ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> })
                    ],
                > = device
                    .sub
                    .begin(gates_dm.view())
                    .fetch::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                    ], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .to_vrf();

                let prod_dm: DmTensor<
                    f32,
                    Chips,
                    Cl<B<Rows>>,
                    ReadSl<B<Rows>, Streams, LowRank, Hidden>,
                    m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> })
                    ],
                > = device
                    .main
                    .begin(normed.view())
                    .fetch::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 16
                    ], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gates_vrf)
                    .vector_widen_concat::<m![
                        { Br<Rows> } % ({ Rr<B<Rows>, Streams, LowRank, Hidden> }),
                        Hidden % ({ Rc<Streams, LowRank, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();

                // Place `Streams` innermost for VRU reduction and widen chunks to 256-B HBM bursts.
                let prod_s: DmTensor<
                    f32,
                    Chips,
                    Cl<B<Rows>>,
                    OutInSl<B<Rows>, Streams, Hidden>,
                    m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> })
                    ],
                > = prod_dm.to_dm(&mut device.tdma);

                let out_dm: DmTensor<
                    bf16,
                    Chips,
                    Cl<B<Rows>>,
                    OutSl<B<Rows>, Streams, Hidden>,
                    m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> })
                    ],
                > = device
                    .main
                    .begin(prod_s.view())
                    .fetch::<m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .collect::<m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_init()
                    .vector_inter_slice_reduce::<OutSl<B<Rows>, Streams, Hidden>, m![
                        { Br<Rows> } % ({ Wr<B<Rows>, Streams, Hidden> }),
                        Hidden % ({ Sc<Streams, Hidden> }) / 8
                    ]>(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();

                out_dm.view().to_hbm_view(
                    &mut device.tdma,
                    unsafe {
                        out.view_mut()
                            .reshape::<Chips, m![Rows / ({ Br<Rows> }), { Br<Rows> }, Hidden]>()
                    }
                    .tile::<m![Rows / ({ Br<Rows> })], 1, m![
                        Rows / ({ Br<Rows> }) = 1 #{!} (Rows / ({ Br<Rows> })),
                        { Br<Rows> },
                        Hidden
                    ]>(blk),
                );
            }
        }

        fn run_prefix_bf16<Rows: AxisName, const P: usize>(
            &self,
            device: &mut Device,
            streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        ) -> RowsHbm<Chips, Rows, Hidden> {
            type Pr<const P: usize> = Symbol<PrefixRows<P>>;
            // SAFETY: aliasing outer `Rows` as `P # Rows` then `P` views the first `P` contiguous rows.
            let compact: StreamsHbm<Chips, PrefixRows<P>, Streams, Hidden> = unsafe {
                let pad: HbmTensor<bf16, Chips, m![{ Pr<P> } # Rows, Streams, Hidden]> =
                    streams.view().alias();
                pad.view().alias()
            };
            let mut prefix_out: RowsHbm<Chips, PrefixRows<P>, Hidden> = HbmTensor::new();
            self.run_blocks_bf16::<PrefixRows<P>, _>(device, compact.view(), &mut prefix_out, P);
            let mut out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
            if const { ClusterRows::<Rows>::SIZE <= 256 } {
                let mut zeros: DmTensor<
                    bf16,
                    Chips,
                    Cl<Rows>,
                    m![Rows % ({ Cr<Rows> }) # 256],
                    m![Hidden],
                > = DmTensor::new();
                zeros
                    .view_mut()
                    .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
                zeros.view().to_hbm_view(&mut device.tdma, out.view_mut());
            }
            let mut dst: HbmTensor<bf16, Chips, m![{ Pr<P> } # Rows, Hidden]> =
                unsafe { out.reshape() };
            prefix_out
                .view()
                .to_hbm_view(&mut device.tdma, dst.view_mut());
            unsafe { dst.reshape() }
        }
    }

    impl<
        Chips: M,
        Rows: AxisName,
        Streams: AxisName,
        LowRank: AxisName,
        Hidden: AxisName,
        const EPS: usize,
        Norm,
        const DOWN_SCALE: usize,
        const UP_SCALE: usize,
    > Op<(&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>)>
        for super::GatedResidualRead<
            Streams,
            LowRank,
            Hidden,
            EPS,
            Chips,
            Norm,
            DownWeightHbm<Chips, Streams, LowRank, Hidden>,
            UpWeightHbm<Chips, Streams, LowRank, Hidden>,
            DOWN_SCALE,
            UP_SCALE,
        >
    where
        Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
    {
        type Output = RowsHbm<Chips, Rows, Hidden>;

        fn forward(
            &self,
            device: &mut Device,
            (streams, count): (&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>),
        ) -> Self::Output {
            let live = count.extent::<m![Rows]>();
            if const { Rows::SIZE > 1 } && live <= 1 {
                self.run_prefix_bf16::<Rows, 1>(device, streams)
            } else if const { Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) } && live <= 8 {
                self.run_prefix_bf16::<Rows, 8>(device, streams)
            } else if const { Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16) } && live <= 16 {
                self.run_prefix_bf16::<Rows, 16>(device, streams)
            } else if const { Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64) } && live <= 64 {
                self.run_prefix_bf16::<Rows, 64>(device, streams)
            } else {
                let mut out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
                self.run_blocks_bf16::<Rows, _>(device, streams.view(), &mut out, live);
                out
            }
        }
    }

    impl<
        Chips: M,
        Rows: AxisName,
        Streams: AxisName,
        LowRank: AxisName,
        Hidden: AxisName,
        const EPS: usize,
        Norm,
        const DOWN_SCALE: usize,
        const UP_SCALE: usize,
    >
        Op<(
            &crate::tensor::live::Small<StreamsHbm<Chips, Rows, Streams, Hidden>>,
            &Value<Chips>,
        )>
        for super::GatedResidualRead<
            Streams,
            LowRank,
            Hidden,
            EPS,
            Chips,
            Norm,
            DownWeightHbm<Chips, Streams, LowRank, Hidden>,
            UpWeightHbm<Chips, Streams, LowRank, Hidden>,
            DOWN_SCALE,
            UP_SCALE,
        >
    where
        Norm: Borrow<NormWeightHbm<Chips, Streams, Hidden>>,
    {
        type Output = crate::tensor::live::Small<RowsHbm<Chips, Rows, Hidden>>;

        fn forward(
            &self,
            device: &mut Device,
            (streams, count): (
                &crate::tensor::live::Small<StreamsHbm<Chips, Rows, Streams, Hidden>>,
                &Value<Chips>,
            ),
        ) -> Self::Output {
            crate::tensor::live::Small(self.forward(device, (&streams.0, count)))
        }
    }
}
