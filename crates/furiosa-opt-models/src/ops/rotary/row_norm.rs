//! Rotate the rounded RMS tile while its complete rows are still in SRAM.

use crate::Op;
use crate::ops::normalization::{Lines, RmsNorm, Tile, TilePart, TileParts, TileRows};
use crate::specialize::normalization::RowNorm;
use crate::tensor::form::Weight;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

use super::{CoefficientRows, Half, OutputHalf, RotateRows, Rotation, Row};

const FEATURES: usize = 1;

type Rows<W> = Symbol<TileRows<W, FEATURES>>;
type Clusters<R, W> = m![R % ({ Rows<W> }) / ({ Symbol<Lines<W, FEATURES>> })];
type Slices<R, W> =
    m![R % ({ Symbol<Lines<W, FEATURES>> }), W / (W / ({ Symbol<TileParts<W, FEATURES>> }))];
type Halves<W, H> = m![{ TilePart<W, FEATURES> } / H, Half, { Symbol<Row<H>> }];
type Rotated<W, H> = m![{ TilePart<W, FEATURES> } / H, OutputHalf, { Symbol<Row<H>> }];
type Heads<W, H> = m![{ TilePart<W, FEATURES> } / H];
type Table<R, W, H, C> = Tile<bf16, R, W, FEATURES, C, m![OutputHalf, { Symbol<Row<H>> }]>;

/// Eight rows per slice. The four slices of a row retain their original
/// feature runs, so widening the strip leaves both reductions in row order.
mod wide {
    use super::{
        CoefficientRows, FEATURES, Halves, Heads, OutputHalf, RmsNorm, RotateRows, Rotated,
        Rotation, Row, TilePart, TileParts, Weight,
    };
    use crate::Op;
    use crate::ops::normalization::{Lanes, Root, Scale, Squares};
    use furiosa_opt_std::prelude::*;
    use std::marker::PhantomData;

    axes![Band = 2, Position = 4];

    type Clusters<R> = m![R % 1024 / 512];
    type Parts<W> = m![W / (W / ({ Symbol<TileParts<W, FEATURES>> }))];
    type Slices<R, W> = m![R % 512 / 8, { Parts<W> }];
    type Groups<R, W> = m![R % 512 / 8, { Symbol<TileParts<W, FEATURES>> }];
    type Features<W> = TilePart<W, FEATURES>;
    type Strip<R, W, C> = DmTensor<bf16, C, Clusters<R>, Slices<R, W>, m![R % 8, { Features<W> }]>;
    type Gain<R, W, C> = DmTensor<bf16, C, Clusters<R>, Slices<R, W>, Features<W>>;
    type Table<R, W, H, C> = DmTensor<bf16, C, Clusters<R>, Slices<R, W>, m![R % 8, H]>;
    type Tables<R, W, H, C> = (Table<R, W, H, C>, Table<R, W, H, C>);
    type Landing<R, W, H, C> = (Strip<R, W, C>, Tables<R, W, H, C>);
    type Statistics<R> = m![R % 8, 1 # 8];
    type RowLanes<R, W> = Lanes<
        m![R % 8, { Features<W> } / 8],
        m![W % 8],
        m![R % 8, { Features<W> } / 8, W % 8 / 4 % 2],
        m![W % 4],
    >;

    fn normalize<R: AxisName, W: AxisName, C: M, const EPSILON: usize>(
        device: &mut Device,
        rows: &Strip<R, W, C>,
        gain: &Gain<R, W, C>,
        normalized: &mut Strip<R, W, C>,
    ) {
        let mean: DmTensor<f32, C, Clusters<R>, Groups<R, W>, Statistics<R>> =
            Squares::<RowLanes<R, W>, W, m![R % 8], Parts<W>, EPSILON>::of(
                &mut device.main,
                rows.view(),
            )
            .vector_inter_slice_reduce::<Groups<R, W>, m![R % 8]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: the inter-slice sum is replicated on all four feature slices.
        let mean: DmTensor<f32, C, Clusters<R>, Slices<R, W>, Statistics<R>> =
            unsafe { mean.reshape() };
        // Land the gain in DM once. Sub can refill its FP32 operand while
        // Main reduces the rows, then release the registers before rotation.
        let weight = device
            .sub
            .begin(gain.view())
            .fetch::<m![{ Features<W> } / 16], m![W % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Features<W> } / 8], m![W % 8]>()
            .to_vrf::<Features<W>>();
        let inverse = Root::<m![R % 8], m![1 # 8]>::of(&mut device.sub, mean.view(), |x| x)
            .to_vrf::<Statistics<R>>();
        Scale::<RowLanes<R, W>>::of(&mut device.main, rows.view(), &inverse, &weight)
            .commit_view(normalized.view_mut());
    }

    /// Each position reuses its coefficient tables across all heads in the slice.
    fn rotate<R: AxisName, W: AxisName, H: AxisName, C: M>(
        device: &mut Device,
        normalized: &Strip<R, W, C>,
        tables: &Tables<R, W, H, C>,
        rotated: &mut Strip<R, W, C>,
    ) {
        for band in 0..Band::SIZE {
            let coefficients = |device: &mut Device, table: &Table<R, W, H, C>| {
                // SAFETY: the rows split in order into bands, each head into two halves.
                let rows = unsafe {
                    table.view().reshape::<C, Clusters<R>, Slices<R, W>, m![
                        Band, Position, OutputHalf, { Symbol<Row<H>> }
                    ]>()
                }
                .tile::<m![Band], 1, m![
                    Band = 1 # Band, Position, OutputHalf, { Symbol<Row<H>> }
                ]>(band);
                device
                    .sub
                    .begin(rows)
                    .fetch::<m![Position, OutputHalf, { Symbol<Row<H>> } / 16], m![{ Symbol<Row<H>> } % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Position, OutputHalf, { Symbol<Row<H>> } / 8], m![{ Symbol<Row<H>> } % 8]>()
                    .to_vrf()
            };
            let low = coefficients(device, &tables.0);
            let high = coefficients(device, &tables.1);
            // SAFETY: the row and head splits preserve the order of the BF16 elements.
            let heads = unsafe {
                normalized
                    .view()
                    .reshape::<C, Clusters<R>, Slices<R, W>, m![
                        Band, Position, { Halves<W, H> }
                    ]>()
            }
            .tile::<m![Band], 1, m![Band = 1 # Band, Position, { Halves<W, H> }]>(band);
            // SAFETY: each band writes the same ordered rows into its own output range.
            let result = unsafe {
                rotated
                    .view_mut()
                    .reshape::<C, Clusters<R>, Slices<R, W>, m![
                        Band, Position, { Rotated<W, H> }
                    ]>()
            }
            .tile::<m![Band], 1, m![Band = 1 #{!} Band, Position, { Rotated<W, H> }]>(band);
            RotateRows::<m![Position], Heads<W, H>, Row<H>>(PhantomData)
                .forward(device, (heads, result, &low, &high));
        }
    }

    pub(super) fn forward<W: AxisName, H: AxisName, R: AxisName, C: M, const EPSILON: usize>(
        device: &mut Device,
        norm: &RmsNorm<W, EPSILON, C, Weight<m![W], C>>,
        input: &HbmTensor<bf16, C, m![R, W]>,
        rotation: &Rotation<H, C, R>,
    ) -> HbmTensor<bf16, C, m![R, W]> {
        let count = const {
            assert!(R::SIZE >= 2048 && R::SIZE.is_multiple_of(2048));
            assert!(TileParts::<W, FEATURES>::SIZE == 4);
            assert!(Band::SIZE * Position::SIZE == 8);
            // Both FP32 coefficient tables for one band are live during rotation.
            assert!(2 * Position::SIZE * H::SIZE * size_of::<f32>() <= crate::specialize::VRF);
            R::SIZE / 1024
        };
        let gain: Gain<R, W, C> = norm.weight().tensor().view().to_dm(&mut device.tdma);
        let table = |device: &mut Device,
                     at: usize,
                     src: &CoefficientRows<R, H, C>,
                     dst: &mut Table<R, W, H, C>| {
            src.view()
                .tile::<m![R / 1024], 1, m![R / 1024 = 1 # (R / 1024), R % 1024, H]>(at)
                .to_dm_view(&mut device.tdma, dst.view_mut());
        };
        let land = |device: &mut Device, at: usize, dst: &mut Landing<R, W, H, C>| {
            let (rows, (low, high)) = dst;
            input
                .view()
                .tile::<m![R / 1024], 1, m![R / 1024 = 1 # (R / 1024), R % 1024, W]>(at)
                .to_dm_view(&mut device.tdma, rows.view_mut());
            table(device, at, &rotation.low, low);
            table(device, at, &rotation.high, high);
        };
        let mut normalized = Strip::<R, W, C>::new();
        let mut apply =
            |device: &mut Device, src: &Landing<R, W, H, C>, dst: &mut Strip<R, W, C>| {
                normalize::<R, W, C, EPSILON>(device, &src.0, &gain, &mut normalized);
                rotate::<R, W, H, C>(device, &normalized, &src.1, dst);
            };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device, at: usize, src: &Strip<R, W, C>| {
            src.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / 1024], 1, m![R / 1024 = 1 #{!} (R / 1024), R % 1024, W]>(at),
            );
        };
        let mut first: Landing<R, W, H, C> = (DmTensor::new(), (DmTensor::new(), DmTensor::new()));
        let mut second: Landing<R, W, H, C> = (DmTensor::new(), (DmTensor::new(), DmTensor::new()));
        let (mut kept, mut held) = (DmTensor::new(), DmTensor::new());
        land(device, 0, &mut first);
        land(device, 1, &mut second);
        apply(device, &first, &mut kept);
        // While one strip runs, reuse the preceding strip's input storage
        // for the next landing and send its rounded output back to local HBM.
        for pair in 0..count / 2 - 1 {
            let at = 2 * pair;
            land(device, at + 2, &mut first);
            store(device, at, &kept);
            apply(device, &second, &mut held);
            land(device, at + 3, &mut second);
            store(device, at + 1, &held);
            apply(device, &first, &mut kept);
        }
        store(device, count - 2, &kept);
        apply(device, &second, &mut held);
        store(device, count - 1, &held);
        output
    }
}

/// Normalize each row, round to BF16, then rotate its heads with FP32 arithmetic.
pub(crate) fn forward<
    const TILING: RowNorm,
    W: AxisName,
    H: AxisName,
    R: AxisName,
    C: M,
    const EPSILON: usize,
>(
    device: &mut Device,
    norm: &RmsNorm<W, EPSILON, C, Weight<m![W], C>>,
    input: &HbmTensor<bf16, C, m![R, W]>,
    rotation: &Rotation<H, C, R>,
) -> HbmTensor<bf16, C, m![R, W]> {
    const {
        assert!(H::SIZE.is_multiple_of(Half::SIZE * 16));
        assert!(<TilePart<W, FEATURES> as M>::SIZE.is_multiple_of(H::SIZE));
    }
    if const { matches!(TILING, RowNorm::Wide) } {
        return wide::forward(device, norm, input, rotation);
    }
    let mut output = HbmTensor::new();
    let mut rotated: Tile<bf16, R, W, FEATURES, C> = DmTensor::new();
    norm.for_each_hbm_tile(device, input, |device, normalized, at| {
        let coefficients = |device: &mut Device, table: &CoefficientRows<R, H, C>| {
            // SAFETY: each coefficient row holds its two ordered halves.
            let landed: Table<R, W, H, C> = unsafe {
                table.view().reshape::<C, m![R / ({ Rows<W> }), R % ({ Rows<W> }), OutputHalf, { Symbol<Row<H>> }]>()
            }
            .tile::<m![R / ({ Rows<W> })], 1, m![R / ({ Rows<W> }) = 1 # (R / ({ Rows<W> })), R % ({ Rows<W> }), OutputHalf, { Symbol<Row<H>> }]>(at)
            .to_dm(&mut device.tdma);
            device.sub.begin(landed.view())
                .fetch::<m![1, OutputHalf, { Symbol<Row<H>> } / 16], m![{ Symbol<Row<H>> } % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![1, OutputHalf, { Symbol<Row<H>> } / 8], m![{ Symbol<Row<H>> } % 8]>()
                .to_vrf()
        };
        let (low, high) = (coefficients(device, &rotation.low), coefficients(device, &rotation.high));
        // SAFETY: each slice holds whole heads with consecutive halves.
        let heads = unsafe { normalized.view().reshape::<C, Clusters<R, W>, Slices<R, W>, Halves<W, H>>() };
        let result = unsafe { rotated.view_mut().reshape::<C, Clusters<R, W>, Slices<R, W>, Rotated<W, H>>() };
        RotateRows::<m![1], Heads<W, H>, Row<H>>(PhantomData)
            .forward(device, (heads, result, &low, &high));
        rotated.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut()
                .tile::<m![R / ({ Rows<W> })], 1, m![R / ({ Rows<W> }) = 1 #{!} (R / ({ Rows<W> })), R % ({ Rows<W> }), W]>(at),
        );
    });
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::attention::tests::Head;
    use crate::ops::normalization::{EPSILON, tests::random};
    use crate::tensor::parallel::{Chip, Shard};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Count = 256, Width = 1024, VideoRows = 8192, Hidden = 5120];
    type Data<R, W, C> = HbmTensor<bf16, C, m![R, W]>;

    #[derive(DeviceSend)]
    struct TiledNorm<const TILING: RowNorm, W: AxisName, C: M>(RmsNorm<W, EPSILON, C>);

    #[device(chip = C::SIZE)]
    fn rotated<const TILING: RowNorm, R: AxisName, W: AxisName, C: M>(
        device: &mut Device,
        norm: &TiledNorm<TILING, W, C>,
        input: &Data<R, W, C>,
        rotation: &Rotation<Head, C, R>,
    ) -> Data<R, W, C> {
        forward::<TILING, _, _, _, _, _>(device, &norm.0, input, rotation)
    }

    async fn check<const TILING: RowNorm, R: AxisName, W: AxisName, C: M>() {
        const STRIP: usize = 1024;

        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology {
            chips: C::SIZE as u8,
            pes: 8,
        });
        let gain = random(C::SIZE * W::SIZE, 0x9e37_79b9_7f4a_7c15);
        let weight = HostTensor::<bf16, m![{ C }, W]>::from_vec(gain.iter().copied())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let norm = TiledNorm::<TILING, W, C>(RmsNorm::new(Weight::new(weight)));

        // Alternate small rows that exercise epsilon with full-scale rows.
        let scale = |row: usize| [1.0, 1.0 / 4096.0][row % 2];
        let sample = |at: usize| {
            let head = at % W::SIZE / Head::SIZE;
            let x = (head + 1) as f32 * scale(at / W::SIZE);
            if at % 7 < 3 { -x } else { x }
        };
        let input: Data<R, W, C> = HostTensor::<bf16, m![{ C }, R, W]>::from_vec(
            (0..C::SIZE * R::SIZE * W::SIZE).map(|at| bf16::from_f32(sample(at))),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        // A period coprime to the strip length distinguishes successive landings.
        let (low, high): (Vec<_>, Vec<_>) = (0..257)
            .map(|row| Rotation::<Head>::coefficients(row, 10_000.))
            .unzip();
        let table = |rows: &[Vec<bf16>]| {
            let elements = C::SIZE * R::SIZE * Head::SIZE;
            HostTensor::<bf16, m![{ C }, R, Head]>::from_vec(
                rows.iter().flatten().copied().cycle().take(elements),
            )
        };
        let rotation = Rotation::<Head, C, R> {
            low: table(&low).to_hbm(&mut device.pdma).await.unwrap(),
            high: table(&high).to_hbm(&mut device.pdma).await.unwrap(),
        };
        let actual = launch(rotated, (&mut device, &norm, &input, &rotation))
            .await
            .unwrap()
            .into_buffer();

        let heads = W::SIZE / Head::SIZE;
        let mean = (1..=heads).map(|h| (h * h) as f64).sum::<f64>() / heads as f64;
        let half = Head::SIZE / 2;
        // Check all narrow rows and both four-position bands on either side
        // of each wide strip boundary, including the first and final rows.
        let stride = W::SIZE * size_of::<bf16>();
        let edge = if R::SIZE <= STRIP { R::SIZE } else { 8 };
        for boundary in (0..=R::SIZE).step_by(STRIP) {
            let first = boundary.saturating_sub(edge);
            let end = (boundary + edge).min(R::SIZE);
            let bytes = actual
                .slice(.., first * stride..end * stride)
                .unwrap()
                .to_host(&mut device.pdma)
                .await
                .unwrap();
            assert_eq!(bytes.len(), C::SIZE * (end - first) * stride);
            for (at, values) in bytes.chunks_exact(stride).enumerate() {
                let chip = at / (end - first);
                let row = first + at % (end - first);
                let global = chip * R::SIZE + row;
                let phase = global % low.len();
                let rms = (mean * f64::from(scale(global)).powi(2) + 1e-6).sqrt();
                let normalized = |col: usize| {
                    let x = f64::from(sample(global * W::SIZE + col));
                    let weight = f64::from(gain[chip * W::SIZE + col].to_f32());
                    bf16::from_f32((x * weight / rms) as f32).to_f32()
                };
                for col in 0..W::SIZE {
                    let lane = col % Head::SIZE;
                    let pair = col - lane + lane % half;
                    let expected = normalized(pair) * low[phase][lane].to_f32()
                        + normalized(pair + half) * high[phase][lane].to_f32();
                    let got = bf16::load(values, col);
                    assert_eq!(
                        got,
                        bf16::from_f32(expected),
                        "chip {chip} row {row} column {col}"
                    );
                }
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rotates_heads_after_full_row_rms_normalization() {
        check::<{ RowNorm::Standard }, Count, Width, Chip>().await;
        check::<{ RowNorm::Wide }, VideoRows, Hidden, m![{ Symbol<Shard<4>> }]>().await;
    }
}
