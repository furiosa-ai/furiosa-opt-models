//! Per-row normalization with learned feature scales and FP32 statistics: the rows' operand
//! types, beside one file per norm.

use crate::primitives::contramap::Fill;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::{Along, Down};
use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};
use crate::tensor::layout::BroadcastClusters;
use crate::tensor::{Ones, hbm, prelude::*, scalar::F32, view};
pub use adaptive::Shift;
use core::marker::PhantomData;
pub use gain::Epsilon;
pub use rms_norm::EPSILON;

pub(crate) mod adaptive;
pub(crate) mod gain;
pub(crate) mod layer_norm;
pub(crate) mod rms_norm;

/// Rows, their gain and an epsilon, by where the rows lie: [`rms_norm`].
pub trait RmsNorm {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// Rows, their scale and shift and an epsilon, by where the rows lie: [`layer_norm`].
pub trait LayerNorm {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// A gain of ones is read as the parameter that holds them.
impl<'p, I, P, const EPSILON: usize> RmsNorm for (I, &'p Ones<P>, F32<EPSILON>)
where
    (I, &'p P, F32<EPSILON>): RmsNorm,
{
    type Output = <(I, &'p P, F32<EPSILON>) as RmsNorm>::Output;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (rows, Ones(gain), epsilon) = self;
        rms_norm(device, (rows, gain, epsilon))
    }
}

/// VRF bytes of one row's scalar: eight FP32 lanes.
const ROW: usize = 8 * 4;

/// VRF bytes a pass with register operands keeps for its register cache.
const CACHE: usize = 1024;

/// Feature slices retain every row in both clusters for the projections that consume them.
pub type Cluster = m![2];

/// Smallest multiple of 16 dividing Width into at most 256 hardware slices.
#[derive(Clone, Debug)]
pub struct Chunk<Width>(PhantomData<Width>);

impl<Width: AxisName> AxisName for Chunk<Width> {
    const NAME: Ident = Ident::new("Chunk");

    const SIZE: usize = {
        assert!(Width::SIZE > 0 && Width::SIZE.is_multiple_of(16));
        let mut chunk = 16;
        while Width::SIZE / chunk > 256 || Width::SIZE % chunk != 0 {
            chunk += 16;
        }
        chunk
    };
}

/// Feature chunks broadcast across the 256 hardware slices.
pub type FeatureSlices<Width> = m![Width / ({ Symbol<Chunk<Width>> }) # 256];

/// The chunk of a row's features one feature slice holds, and a feature's place in it.
pub(crate) type Part<Width> = m![Width / ({ Symbol<Chunk<Width>> })];
pub(crate) type Offset<Width> = m![Width % ({ Symbol<Chunk<Width>> })];

/// Each row's contiguous features within one chunk.
pub type Element<Width, R> = m![R, Width % ({ Symbol<Chunk<Width>> })];

/// Launch buffers keep each hidden row contiguous.
pub type RowMajor<Width, R> = m![R, Width];

/// Launch rows stored a feature chunk at a time: each block holds those features of every row.
pub(crate) type Blocked<Width, R> = m![{ Part<Width> }, R, { Offset<Width> }];

/// Hidden rows share the feature placement of the following projections.
pub type Spread<Width, R, P = m![1]> =
    DmTensor<bf16, P, Cluster, FeatureSlices<Width>, Element<Width, R>>;

/// Slices a row of `W` features spans when a norm over HBM rows keeps `V` FP32 vectors of the
/// features in its registers.
#[derive(Clone, Debug)]
pub(crate) struct TileParts<W, const V: usize>(PhantomData<W>);

impl<W: AxisName, const V: usize> AxisName for TileParts<W, V> {
    const NAME: Ident = Ident::new("TileParts");
    const SIZE: usize = {
        let mut parts = 4;
        while !W::SIZE.is_multiple_of(16 * parts) || V * W::SIZE / parts * 4 + 2 * ROW + CACHE > VRF
        {
            parts *= 2;
            assert!(parts <= 64, "no part of the row fits the vector registers");
        }
        parts
    };
}

/// Rows of a tile: one a group of [`TileParts`] slices of either cluster.
#[derive(Clone, Debug)]
pub(crate) struct TileRows<W, const V: usize>(PhantomData<W>);

impl<W: AxisName, const V: usize> AxisName for TileRows<W, V> {
    const NAME: Ident = Ident::new("TileRows");
    const SIZE: usize = 2 * crate::primitives::hardware::engine::SLICES / TileParts::<W, V>::SIZE;
}

/// Rows of a tile a cluster holds.
pub(crate) type Lines<W, const V: usize> = m![{ Symbol<TileRows<W, V>> } / 2];

/// One slice's part of a row.
pub(crate) type TilePart<W, const V: usize> = m![W % (W / ({ Symbol<TileParts<W, V>> }))];

/// A tile of rows of `R`, every row a group of [`TileParts`] slices of a cluster, each slice one
/// contiguous part of the row's features, so every transfer moves kilobyte runs.
pub(crate) type Tile<D, R, W, const V: usize, P, E = TilePart<W, V>> = DmTensor<
    D,
    P,
    m![R % ({ Symbol<TileRows<W, V>> }) / ({ Lines<W, V> })],
    m![R % ({ Lines<W, V> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    E,
>;

/// A [`Tile`]'s values in the registers of its slices.
pub(crate) type Operand<D, R, W, const V: usize, P, E = TilePart<W, V>> = VrfTensor<
    D,
    P,
    m![R % ({ Symbol<TileRows<W, V>> }) / ({ Lines<W, V> })],
    m![R % ({ Lines<W, V> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    E,
>;

/// `x / sqrt(mean(x²) + epsilon) * gain` per row, FP32 inside and rounded once.
#[inline(always)]
pub fn rms_norm<A: RmsNorm>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// `(x - mean(x)) / sqrt(var(x) + epsilon) * weight + bias` per row, FP32 inside and rounded once.
#[inline(always)]
pub fn layer_norm<A: LayerNorm>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// Doubly-stochastic Sinkhorn projection over each row's `[HcRow, HcCol]` matrix: row-wise
/// `softmax + eps`, column normalization, then `iters - 1` alternating row/column steps.
#[inline(always)]
pub fn sinkhorn<R: AxisName, HcRow: AxisName, HcCol: AxisName, C: M, const EPS: usize>(
    device: &mut Device,
    logits: &HbmTensor<f32, C, m![R, HcRow, HcCol]>,
    eps: F32<EPS>,
    iters: usize,
) -> HbmTensor<f32, C, m![R, HcRow, HcCol]> {
    axes![Pad8 = 8];
    const NEG_INF: u32 = f32::NEG_INFINITY.to_bits();
    const {
        assert!(
            R::SIZE <= 256 && HcRow::SIZE > 0 && HcRow::SIZE == HcCol::SIZE && HcCol::SIZE <= 8
        );
    };
    type Tile<R, HcRow, C> = DmTensor<f32, C, BroadcastClusters, m![R # 256], m![HcRow, Pad8]>;
    type PerRow<R, HcRow, C> = DmTensor<f32, C, BroadcastClusters, m![R # 256], m![HcRow, 1 # 8]>;
    type PerCol<R, C> = DmTensor<f32, C, BroadcastClusters, m![R # 256], m![1, Pad8]>;
    type RowReg<R, HcRow, C> = VrfTensor<f32, C, BroadcastClusters, m![R # 256], m![HcRow, 1 # 8]>;
    type ColReg<R, C> = VrfTensor<f32, C, BroadcastClusters, m![R # 256], m![1, Pad8]>;
    type Order<HcRow> = Packets<m![HcRow], m![Pad8]>;

    let e = f32::from(eps);
    // Start with `-inf` in every lane, then overwrite lanes `0..HcCol` (the first 4-float half of
    // each 8-float `Pad8` packet) so lanes `4..8` stay `-inf` for row-max and become `0.0` after `exp`.
    let mut padded: DmTensor<
        f32,
        C,
        BroadcastClusters,
        m![R # 256],
        m![HcRow, Pad8 / 4, Pad8 % 4],
    > = contramap::<_, { Transport::Direct(Tu::Sub) }, (), _>(&mut *device, Fill::<NEG_INF>);
    #[unroll]
    for row in 0..HcRow::SIZE {
        let row_dm = contramap::<
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![HcCol]>,
            { Transport::Tdma },
            (),
            _,
        >(
            &mut *device,
            view::tile::<m![HcRow], 1, m![R, HcRow = 1 # HcRow, HcCol], _>(logits.view(), row),
        );
        let row_mut = view::tile::<m![HcRow], 1, m![HcRow = 1 #{!} HcRow, Pad8 / 4, Pad8 % 4], _>(
            padded.view_mut(),
            row,
        );
        let half0 = view::tile::<
            m![Pad8 / 4],
            1,
            m![HcRow = 1 #{!} HcRow, Pad8 / 4 = 1 #{!} 2, Pad8 % 4],
            _,
        >(row_mut, 0);
        contramap::<_, { Transport::Tdma }, (), _>(
            &mut *device,
            (
                view::relabel::<
                    DmTensorView<'_, f32, C, BroadcastClusters, m![R # 256], m![Pad8 % 4]>,
                    _,
                >(row_dm.view()),
                half0,
            ),
        );
    }
    let mut matrix: Tile<R, HcRow, C> = view::relabel(padded);

    let row_max = reduce(
        &mut *device,
        Reduce::<{ ReduceOp::Max }, PerRow<R, HcRow, C>, Along<Pad8, Order<HcRow>, m![HcRow]>>::on(
            |x| x.fours(),
            |m| m.pad(),
        ),
        matrix.view(),
    );
    let row_max = contramap::<RowReg<R, HcRow, C>, { Transport::Direct(Tu::Sub) }, (), _>(
        &mut *device,
        row_max.view(),
    );
    matrix = zip_with(
        &mut *device,
        ZipWith::<Tile<R, HcRow, C>>::on(|x, m| x.sub(m).exp()),
        (matrix.view(), &row_max),
    );
    let row_sum = reduce(
        &mut *device,
        Reduce::<{ ReduceOp::Sum }, PerRow<R, HcRow, C>, Along<Pad8, Order<HcRow>, m![HcRow]>>::on(
            |x| x.fours(),
            |s| s.pad(),
        ),
        matrix.view(),
    );
    let row_sum = contramap::<RowReg<R, HcRow, C>, { Transport::Direct(Tu::Sub) }, (), _>(
        &mut *device,
        row_sum.view(),
    );
    matrix = zip_with(
        &mut *device,
        ZipWith::<Tile<R, HcRow, C>>::on(|x, s| x.div(s)),
        (matrix.view(), &row_sum),
    );
    // Add `eps` only to real lanes `0..4`, keeping lanes `4..8` at exact `0.0`.
    let added: Tile<R, HcRow, C> = map(
        &mut *device,
        Map::<Tile<R, HcRow, C>, Order<HcRow>>::on(|x| x.fp(|x| x.add(e))),
        matrix.view(),
    );
    let added_halves: DmTensor<
        f32,
        C,
        BroadcastClusters,
        m![R # 256],
        m![HcRow, Pad8 / 4, Pad8 % 4],
    > = view::relabel(added);
    let mut zeroed: DmTensor<
        f32,
        C,
        BroadcastClusters,
        m![R # 256],
        m![HcRow, Pad8 / 4, Pad8 % 4],
    > = contramap::<_, { Transport::Direct(Tu::Sub) }, (), _>(&mut *device, Fill::<0>);
    #[unroll]
    for row in 0..HcRow::SIZE {
        let src_row = view::tile::<m![HcRow], 1, m![HcRow = 1 # HcRow, Pad8 / 4, Pad8 % 4], _>(
            added_halves.view(),
            row,
        );
        let src_half0 =
            view::tile::<m![Pad8 / 4], 1, m![HcRow = 1 # HcRow, Pad8 / 4 = 1 # 2, Pad8 % 4], _>(
                src_row, 0,
            );
        let dst_row = view::tile::<m![HcRow], 1, m![HcRow = 1 #{!} HcRow, Pad8 / 4, Pad8 % 4], _>(
            zeroed.view_mut(),
            row,
        );
        let dst_half0 = view::tile::<
            m![Pad8 / 4],
            1,
            m![HcRow = 1 #{!} HcRow, Pad8 / 4 = 1 #{!} 2, Pad8 % 4],
            _,
        >(dst_row, 0);
        contramap::<_, { Transport::Tdma }, (), _>(&mut *device, (src_half0, dst_half0));
    }
    matrix = view::relabel(zeroed);

    let col_norm = |device: &mut Device, m: &mut Tile<R, HcRow, C>| {
        let sum = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Sum }, PerCol<R, C>, Down<HcRow, Order<HcRow>, m![1], m![Pad8]>>::on(
                |x| x.fours(),
                |s| s.eights(),
            ),
            m.view(),
        );
        let sum = map(
            &mut *device,
            Map::<PerCol<R, C>, Packets<m![1], m![Pad8]>>::on(|s| s.fp(|s| s.add(e))),
            sum.view(),
        );
        let sum = contramap::<ColReg<R, C>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            sum.view(),
        );
        let next = zip_with(
            &mut *device,
            ZipWith::<Tile<R, HcRow, C>>::on(|x, s| x.div(s)),
            (m.view(), &sum),
        );
        map(
            device,
            Map::<Tile<R, HcRow, C>, Order<HcRow>>::on(|x| x),
            (next.view(), m.view_mut()),
        );
    };

    let row_norm = |device: &mut Device, m: &mut Tile<R, HcRow, C>| {
        let sum =
            reduce(
                &mut *device,
                Reduce::<
                    { ReduceOp::Sum },
                    PerRow<R, HcRow, C>,
                    Along<Pad8, Order<HcRow>, m![HcRow]>,
                >::on(|x| x.fours(), |s| s.pad()),
                m.view(),
            );
        let sum = map(
            &mut *device,
            Map::<PerRow<R, HcRow, C>, Packets<m![HcRow], m![1 # 8]>>::on(|s| s.fp(|s| s.add(e))),
            sum.view(),
        );
        let sum = contramap::<RowReg<R, HcRow, C>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            sum.view(),
        );
        let next = zip_with(
            &mut *device,
            ZipWith::<Tile<R, HcRow, C>>::on(|x, s| x.div(s)),
            (m.view(), &sum),
        );
        map(
            device,
            Map::<Tile<R, HcRow, C>, Order<HcRow>>::on(|x| x),
            (next.view(), m.view_mut()),
        );
    };

    col_norm(&mut *device, &mut matrix);
    for _ in 1..iters {
        row_norm(&mut *device, &mut matrix);
        col_norm(&mut *device, &mut matrix);
    }
    let out_pad: DmTensor<f32, C, BroadcastClusters, m![R # 256], m![HcRow, HcCol # 8]> =
        view::relabel(matrix);
    let mut res: HbmTensor<f32, C, m![R, HcRow, HcCol]> = hbm();
    #[unroll]
    for row in 0..HcRow::SIZE {
        let row_view =
            view::tile::<m![HcRow], 1, m![HcRow = 1 # HcRow, HcCol # 8], _>(out_pad.view(), row)
                .unpad::<m![HcCol # 8]>()
                .unpad::<m![HcCol]>();
        contramap::<_, { Transport::Tdma }, (), _>(
            &mut *device,
            (
                row_view,
                view::tile::<m![HcRow], 1, m![R, HcRow = 1 #{!} HcRow, HcCol], _>(
                    res.view_mut(),
                    row,
                ),
            ),
        );
    }
    res
}

#[cfg(test)]
pub(crate) mod tests {
    use furiosa_opt_std::prelude::*;

    /// Pseudo-random values in `[-1, 1)`, rounded to what the device reads.
    pub(crate) fn random(count: usize, mut state: u64) -> Vec<bf16> {
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bf16::from_f32((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
            })
            .collect()
    }

    /// FP32 rows of `width` features whose magnitudes differ by up to 2^6 from row to row, with
    /// values off the BF16 grid.
    pub(crate) fn residual(rows: usize, width: usize) -> Vec<f32> {
        let (high, low) = (
            random(rows * width, 0x2545_f491_4f6c_dd1d),
            random(rows * width, 0x0123_4567_89ab_cdef),
        );
        high.iter()
            .zip(&low)
            .enumerate()
            .map(|(index, (h, l))| {
                (h.to_f32() + l.to_f32() / 512.0) * (1 << (index / width % 7)) as f32
            })
            .collect()
    }

    /// Row-major `[rows, width]` values into `[width / block, rows, width % block]`, the layout
    /// the functions move rows in, and back.
    pub(crate) fn blocked<T: Copy>(rows: &[T], width: usize, block: usize) -> Vec<T> {
        let count = rows.len() / width;
        let mut output = Vec::with_capacity(rows.len());
        for chunk in 0..width / block {
            for row in 0..count {
                output.extend_from_slice(&rows[row * width + chunk * block..][..block]);
            }
        }
        output
    }
}
