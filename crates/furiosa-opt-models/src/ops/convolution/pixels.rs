//! What an image decoder does to an image's pixels between its convolutions: the norm and
//! activation before one, the sum after one, the frame one reads, and the pixels an upsampling one
//! computes as channels.
//!
//! - A band of rows is computed at once, half of it on each cluster. A slice holds whole pixels,
//!   so nothing crosses slices.
//! - Every kernel leaves the frame of its result unwritten; [`frame`] fills it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::planar::{Band, FramedColumns, FramedRows, Half, Image, LEAD, Wide, window, window_mut};
use crate::ops::normalization::rms_norm::{Lanes, Root, Squares};
use crate::ops::vector::Silu;
use crate::tensor::parallel::Shard;

/// Rows computed at once: a divisor of every framed height.
const BAND: usize = 32;

/// Rows a band becomes when its pixels are doubled.
const DOUBLED: usize = 2 * BAND;

/// The epsilon added to a pixel's mean square, as FP32 bits: a zero pixel stays zero, and any other
/// is unchanged.
const EPSILON: usize = 1e-24_f32.to_bits() as usize;

/// What the frame holds beside an image.
const ZERO: bf16 = bf16::from_f32(0.0);

/// Two chips, each half of an image's rows.
type TwoChips = m![{ Symbol<Shard<2>> }];

/// Columns a slice holds.
#[derive(Clone, Debug)]
pub struct Across<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Across<W> {
    const NAME: Ident = Ident::new("Across");
    const SIZE: usize = if W::SIZE > 256 { W::SIZE / 256 } else { 1 };
}

/// Rows a slice holds of a cluster's half band: with [`Across`], what fills a cluster's slices.
#[derive(Clone, Debug)]
pub struct Down<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Down<W> {
    const NAME: Ident = Ident::new("Down");
    const SIZE: usize = {
        let columns = W::SIZE / Across::<W>::SIZE;
        assert!(256 % columns == 0 && (BAND / 2).is_multiple_of(256 / columns));
        BAND / 2 / (256 / columns)
    };
}

type B = Symbol<Band<BAND>>;
type H2 = Symbol<Half<Band<BAND>>>;
type Cluster = m![{ B } / ({ H2 })];
type Slices<W> = m![{ B } % ({ H2 }) / ({ Symbol<Down<W>> }), W / ({ Symbol<Across<W>> })];
/// The pixels of a slice.
type Pixels<W> = m![{ B } % ({ Symbol<Down<W>> }), W % ({ Symbol<Across<W>> })];
/// A band of pixels, each whole on its slice.
type Held<D, C, W, X> = DmTensor<D, X, Cluster, Slices<W>, m![{ Pixels<W> }, C]>;
type Statistic<W, X> = DmTensor<f32, X, Cluster, Slices<W>, m![{ Pixels<W> }, 1 # 8]>;
/// One value a channel, on every slice.
type Gain<C, W, X> = VrfTensor<f32, X, Cluster, Slices<W>, m![C]>;
type Values<C, W> = Lanes<
    m![{ Pixels<W> }, C / 8],
    m![C % 8],
    m![{ Pixels<W> }, C / 4],
    m![C % 4],
    m![{ Pixels<W> }, C / 16],
    m![C % 16],
>;

axes![Choice = 2, Term = 2];

/// Columns of a row a slice holds, 128 slices sharing it.
#[derive(Clone, Debug)]
pub struct Eighth<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Eighth<W> {
    const NAME: Ident = Ident::new("Eighth");
    const SIZE: usize = W::SIZE / 128;
}

/// Twice an extent.
#[derive(Clone, Debug)]
pub struct Twice<E>(PhantomData<E>);

impl<E: AxisName> AxisName for Twice<E> {
    const NAME: Ident = Ident::new("Twice");
    const SIZE: usize = 2 * E::SIZE;
}

/// The channels of the four pixels an upsampled pixel becomes: row, column, then channel.
#[derive(Clone, Debug)]
pub struct Quad<Out>(PhantomData<Out>);

impl<Out: AxisName> AxisName for Quad<Out> {
    const NAME: Ident = Ident::new("Quad");
    const SIZE: usize = 4 * Out::SIZE;
}

/// The band from row `from` on.
fn land<C: AxisName, H: AxisName, X: M, const WIDE: usize>(
    device: &mut Device,
    image: &Image<C, H, Wide<WIDE>, X>,
    from: usize,
) -> Held<bf16, C, Wide<WIDE>, X> {
    window::<_, _, _, BAND, WIDE, WIDE>(image, from + LEAD, 1).to_dm(&mut device.tdma)
}

fn store<C: AxisName, H: AxisName, X: M, const WIDE: usize>(
    device: &mut Device,
    held: &Held<bf16, C, Wide<WIDE>, X>,
    image: &mut Image<C, H, Wide<WIDE>, X>,
    from: usize,
) {
    let window = window_mut::<_, _, _, BAND, WIDE, WIDE>(image, from + LEAD, 1);
    held.view().to_hbm_view(&mut device.tdma, window);
}

/// `silu(gain[c] x[c] / sqrt(mean_c x[c]²))` of each pixel, its norm FP32, rounded once to BF16;
/// without `SILU`, the norm alone.
pub fn normalize<C: AxisName, H: AxisName, X: M, const WIDE: usize, const SILU: bool>(
    device: &mut Device,
    image: &Image<C, H, Wide<WIDE>, X>,
    gain: &HbmTensor<bf16, X, m![C]>,
) -> Image<C, H, Wide<WIDE>, X> {
    let gain: DmTensor<bf16, X, Cluster, Slices<Wide<WIDE>>, m![C]> = gain.to_dm(&mut device.tdma);
    let gain: Gain<C, Wide<WIDE>, X> = device
        .sub
        .begin(gain.view())
        .fetch::<m![C / 16], m![C % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![C / 8], m![C % 8]>()
        .to_vrf();
    let mut output: Image<C, H, Wide<WIDE>, X> = HbmTensor::new();
    for band in 0..const { bands::<H>() } {
        let held = land::<C, H, X, WIDE>(device, image, band * BAND);
        let square: Statistic<Wide<WIDE>, X> =
            Squares::<Values<C, Wide<WIDE>>, C, Pixels<Wide<WIDE>>, m![1], EPSILON>::of(
                &mut device.main,
                held.view(),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let inverse: VrfTensor<
            f32,
            X,
            Cluster,
            Slices<Wide<WIDE>>,
            m![{ Pixels<Wide<WIDE>> }, 1 # 8],
        > = Root::<Pixels<Wide<WIDE>>, m![1 # 8]>::of(&mut device.sub, square.view(), |square| {
            square
        })
        .to_vrf();
        let normed: Held<f32, C, Wide<WIDE>, X> = device
            .main
            .begin(held.view())
            .fetch::<m![{ Pixels<Wide<WIDE>> }, C / 16], m![C % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Pixels<Wide<WIDE>> }, C / 8], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Pixels<Wide<WIDE>> }, C / 4], m![C % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain)
            .vector_widen_concat::<m![{ Pixels<Wide<WIDE>> }, C / 8], m![C % 8]>()
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        let rows = device
            .main
            .begin(normed.view())
            .fetch::<m![{ Pixels<Wide<WIDE>> }, C / 8], m![C % 8]>()
            .collect::<m![{ Pixels<Wide<WIDE>> }, C / 8], m![C % 8]>();
        let active: Held<bf16, C, Wide<WIDE>, X> = if const { SILU } {
            rows.vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Pixels<Wide<WIDE>> }, C / 4], m![C % 4]>()
                .vector_silu()
                .vector_widen_concat::<m![{ Pixels<Wide<WIDE>> }, C / 8], m![C % 8]>()
                .vector_final()
                .cast::<bf16, m![C % 8 # 16]>()
                .commit_trim::<m![C % 8]>()
                .commit()
        } else {
            rows.cast::<bf16, m![C % 8 # 16]>()
                .commit_trim::<m![C % 8]>()
                .commit()
        };
        store::<C, H, X, WIDE>(device, &active, &mut output, band * BAND);
    }
    output
}

const fn bands<H: AxisName>() -> usize {
    assert!(H::SIZE.is_multiple_of(BAND));
    H::SIZE / BAND
}

/// `left + right` of every pixel in FP32, rounded once to BF16.
pub fn add<C: AxisName, H: AxisName, X: M, const WIDE: usize>(
    device: &mut Device,
    left: &Image<C, H, Wide<WIDE>, X>,
    right: &Image<C, H, Wide<WIDE>, X>,
) -> Image<C, H, Wide<WIDE>, X> {
    let mut output: Image<C, H, Wide<WIDE>, X> = HbmTensor::new();
    for band in 0..const { bands::<H>() } {
        let left = land::<C, H, X, WIDE>(device, left, band * BAND);
        let right = land::<C, H, X, WIDE>(device, right, band * BAND);
        let sum: Held<bf16, C, Wide<WIDE>, X> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(left.view(), right.view())
            .fetch::<m![{ Pixels<Wide<WIDE>> }, C / 8, Term], m![C % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Pixels<Wide<WIDE>> }, C / 8, Term], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ Pixels<Wide<WIDE>> }, C / 8]>()
            .vector_narrow_split::<m![{ Pixels<Wide<WIDE>> }, C / 4], m![C % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ Pixels<Wide<WIDE>> }, C / 8], m![C % 8]>()
            .vector_final()
            .cast::<bf16, m![C % 8 # 16]>()
            .commit_trim::<m![C % 8]>()
            .commit();
        store::<C, H, X, WIDE>(device, &sum, &mut output, band * BAND);
    }
    output
}

/// Fills what a convolution reads of the frame: zeros beside the image, and above and below it the
/// other chip's nearest row where the image goes on there, zeros where it ends.
pub fn frame<C: AxisName, H: AxisName, const WIDE: usize>(
    device: &mut Device,
    image: &mut Image<C, H, Wide<WIDE>, TwoChips>,
) {
    /// A row of the image, spread by its columns.
    type Row<C, const WIDE: usize, E> = DmTensor<
        bf16,
        TwoChips,
        m![1 # 2],
        m![{ Symbol<Wide<WIDE>> } / ({ Symbol<Eighth<Wide<WIDE>>> }) # 256],
        m![{ E }, { Symbol<Wide<WIDE>> } % ({ Symbol<Eighth<Wide<WIDE>>> }), C],
    >;
    // The row each chip gives the other, the row it fills, and which chip has a neighbour there.
    let edges = const {
        [
            (LEAD + H::SIZE - 1, LEAD - 1, [0, 1]),
            (LEAD, LEAD + H::SIZE, [1, 0]),
        ]
    };
    #[unroll]
    for edge in 0..2 {
        let (given, filled, neighbour) = edges[edge];
        let row = image
            .view()
            .tile::<m![{ Symbol<FramedRows<H>> }], 1, m![
                1 # ({ Symbol<FramedRows<H>> }),
                { Symbol<FramedColumns<Wide<WIDE>>> },
                C
            ]>(given)
            .tile::<m![{ Symbol<FramedColumns<Wide<WIDE>>> }], WIDE, m![
                1 # ({ Symbol<FramedRows<H>> }),
                { Symbol<FramedColumns<Wide<WIDE>>> } = { WIDE } # ({ Symbol<FramedColumns<Wide<WIDE>>> }),
                C
            ]>(1);
        // SAFETY: the live columns are the image's; only the axis is renamed.
        let row = unsafe {
            row.reshape::<TwoChips, m![
                1 # ({ Symbol<FramedRows<H>> }),
                { Symbol<Wide<WIDE>> } # ({ Symbol<FramedColumns<Wide<WIDE>>> }),
                C
            ]>()
        };
        let row: Row<C, WIDE, m![1]> = row.to_dm(&mut device.tdma);
        let mut choice: Row<C, WIDE, m![Choice]> = DmTensor::new();
        choice.view_mut().memset(ZERO, &mut device.sub);
        row.chip_shuffle([1, 0]).to_dm_view(
            &mut device.tdma,
            choice.view_mut().tile::<m![Choice], 1, m![
                Choice = 1 #{!} Choice,
                { Symbol<Wide<WIDE>> } % ({ Symbol<Eighth<Wide<WIDE>>> }),
                C
            ]>(1),
        );
        let row: Row<C, WIDE, m![1]> = choice
            .chip_slice::<m![Choice], m![
                { Symbol<Wide<WIDE>> } % ({ Symbol<Eighth<Wide<WIDE>>> }),
                C
            ]>(neighbour)
            .to_dm(&mut device.tdma);
        let target = image
            .view_mut()
            .tile::<m![{ Symbol<FramedRows<H>> }], 1, m![
                1 #{!} ({ Symbol<FramedRows<H>> }),
                { Symbol<FramedColumns<Wide<WIDE>>> },
                C
            ]>(filled)
            .tile::<m![{ Symbol<FramedColumns<Wide<WIDE>>> }], WIDE, m![
                1 #{!} ({ Symbol<FramedRows<H>> }),
                { Symbol<FramedColumns<Wide<WIDE>>> } = { WIDE } #{!} ({ Symbol<FramedColumns<Wide<WIDE>>> }),
                C
            ]>(1);
        // SAFETY: as above.
        let target = unsafe {
            target.reshape::<TwoChips, m![
                1 #{!} ({ Symbol<FramedRows<H>> }),
                { Symbol<Wide<WIDE>> } #{!} ({ Symbol<FramedColumns<Wide<WIDE>>> }),
                C
            ]>()
        };
        row.view().to_hbm_view(&mut device.tdma, target);
    }
    let mut zeros: DmTensor<
        bf16,
        TwoChips,
        m![1 # 2],
        m![1 # 256],
        m![{ Symbol<FramedRows<H>> }, C],
    > = DmTensor::new();
    zeros.view_mut().memset(ZERO, &mut device.sub);
    #[unroll]
    for column in 0..2 {
        zeros.view().to_hbm_view(
            &mut device.tdma,
            image
                .view_mut()
                .tile::<m![{ Symbol<FramedColumns<Wide<WIDE>>> }], 1, m![
                    { Symbol<FramedRows<H>> },
                    1 #{!} ({ Symbol<FramedColumns<Wide<WIDE>>> }),
                    C
                ]>(column * (WIDE + 1)),
        );
    }
}

/// The coefficients, in [`Quad`] output, tap, input order, that compute from an image what
/// `weight`, in output, tap, input order over `inputs` channels, computes from the image with every
/// pixel doubled in rows and columns: taps that read the same pixel add.
pub fn upsampling(weight: &[f32], inputs: usize) -> Vec<f32> {
    let filter = 9 * inputs;
    assert!(weight.len().is_multiple_of(filter));
    let mut merged = vec![0.0; 4 * weight.len()];
    for (phase, merged) in merged.chunks_exact_mut(weight.len()).enumerate() {
        for (merged, weight) in merged
            .chunks_exact_mut(filter)
            .zip(weight.chunks_exact(filter))
        {
            for (tap, weight) in weight.chunks_exact(inputs).enumerate() {
                let (row, column) = (
                    (phase / 2 + tap / 3).div_ceil(2),
                    (phase % 2 + tap % 3).div_ceil(2),
                );
                let to = (3 * row + column) * inputs;
                for (merged, weight) in merged[to..to + inputs].iter_mut().zip(weight) {
                    *merged += weight;
                }
            }
        }
    }
    merged
}

/// Each pixel's four groups of channels as the four pixels of an image twice as tall and wide.
pub fn unfold<Out: AxisName, H: AxisName, X: M, const WIDE: usize, const DOUBLE: usize>(
    device: &mut Device,
    image: &Image<Quad<Out>, H, Wide<WIDE>, X>,
) -> Image<Out, Twice<H>, Wide<DOUBLE>, X> {
    type Q<Out> = Symbol<Quad<Out>>;
    type R = Symbol<Band<DOUBLED>>;
    type C<const DOUBLE: usize> = Symbol<Wide<DOUBLE>>;
    const { assert!(DOUBLE == 2 * WIDE) };
    let mut output: Image<Out, Twice<H>, Wide<DOUBLE>, X> = HbmTensor::new();
    for band in 0..const { bands::<H>() } {
        let source = window::<_, _, _, BAND, WIDE, WIDE>(image, LEAD + band * BAND, 1);
        // SAFETY: a pixel's channels are its four pixels' in row, column, channel order.
        let source = unsafe {
            source.reshape::<X, m![
                { R } / 2 # ({ Symbol<FramedRows<H>> }),
                { C<DOUBLE> } / 2 # ({ Symbol<FramedColumns<Wide<WIDE>>> }),
                { R } % 2,
                { C<DOUBLE> } % 2,
                Out
            ]>()
        };
        let target =
            window_mut::<_, _, _, DOUBLED, DOUBLE, DOUBLE>(&mut output, LEAD + band * DOUBLED, 1);
        source.to_hbm_view(&mut device.tdma, target);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::convolution::Produced;
    use crate::ops::convolution::planar::{Kernel, Square, convolve};
    use crate::ops::normalization::tests::random;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Fine = 96, Tall = 512, Deep = 384, Low = 64, Out = 192];

    type Host<C, H, const WIDE: usize> =
        m![{ TwoChips }, { Symbol<FramedRows<H>> }, { Symbol<FramedColumns<Wide<WIDE>>> }, C];

    /// Norm, activation, sum and frame at one size, against FP64 on pixels across the image.
    macro_rules! prepares {
        ($name:ident, $entry:ident, $sum:ident, $c:ident, $h:ident, $w:literal) => {
            #[device(chip = 2)]
            fn $entry(
                device: &mut Device,
                image: &Image<$c, $h, Wide<$w>, TwoChips>,
                gain: &HbmTensor<bf16, TwoChips, m![$c]>,
            ) -> Image<$c, $h, Wide<$w>, TwoChips> {
                let mut output = normalize::<_, _, _, $w, true>(device, image, gain);
                frame(device, &mut output);
                output
            }

            #[device(chip = 2)]
            fn $sum(
                device: &mut Device,
                left: &Image<$c, $h, Wide<$w>, TwoChips>,
                right: &Image<$c, $h, Wide<$w>, TwoChips>,
            ) -> Image<$c, $h, Wide<$w>, TwoChips> {
                add(device, left, right)
            }

            #[tokio::test(flavor = "current_thread")]
            async fn $name() {
                let _lease = DEVICE.lock().await;
                let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
                let (c, h, w) = ($c::SIZE, $h::SIZE, $w);
                let at = |chip, row, column| at(chip, row, column, h, w, c);
                let mut pixels = random(at(2, 0, 0), 0x9e37_79b9_7f4a_7c15);
                // A zero pixel norms to zero.
                pixels[at(1, LEAD + 3, 5)..][..c].fill(bf16::from_f32(0.0));
                let gains = random(c, 0x2545_f491_4f6c_dd1d);
    type Dev = m![{ Symbol<FramedRows<$h>> }, { Symbol<FramedColumns<Wide<$w>>> }, $c];
                let image = upload::<Host<$c, $h, $w>, Dev>(&mut device, pixels.clone()).await;
                let gain = upload::<m![$c], m![$c]>(&mut device, gains.clone()).await;
                let normed = launch($entry, (&mut device, &image, &gain)).await.unwrap();
                let sum = launch($sum, (&mut device, &image, &normed)).await.unwrap();
                let normed = normed
                    .to_host::<Host<$c, $h, $w>>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let sum = sum
                    .to_host::<Host<$c, $h, $w>>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let want = |from: usize| -> Vec<f64> {
                    let row: Vec<f64> = pixels[from..from + c]
                        .iter()
                        .map(|x| f64::from(x.to_f32()))
                        .collect();
                    let root = (row.iter().map(|x| x * x).sum::<f64>() / c as f64)
                        .sqrt()
                        .max(1e-12);
                    row.iter()
                        .zip(&gains)
                        .map(|(x, g)| {
                            let y = x * f64::from(g.to_f32()) / root;
                            y / (1.0 + (-y).exp())
                        })
                        .collect()
                };
                let near = |got: bf16, want: f64, what: &str| {
                    let got = f64::from(got.to_f32());
                    assert!(
                        (got - want).abs() <= want.abs() / 200.0 + 1e-6,
                        "{what}: {got} vs {want}"
                    );
                };
                for chip in 0..2 {
                    for k in 0..4000 {
                        let (row, column) = (k * 37 % h, k * 101 % w);
                        let from = at(chip, row + LEAD, column + 1);
                        for (i, want) in want(from).into_iter().enumerate() {
                            near(
                                normed[from + i],
                                want,
                                &format!("norm chip {chip} row {row} column {column} channel {i}"),
                            );
                            let term = f64::from(pixels[from + i].to_f32())
                                + f64::from(normed[from + i].to_f32());
                            near(
                                sum[from + i],
                                term,
                                &format!("sum chip {chip} row {row} column {column} channel {i}"),
                            );
                        }
                    }
                }
                let zero = bf16::from_f32(0.0);
                assert!(normed[at(1, LEAD + 3, 5)..][..c].iter().all(|&x| x == zero));
                // The frame: the neighbour's row between the chips, zeros around the image.
                for column in 0..w + 2 {
                    let inside = (1..=w).contains(&column);
                    let upper = &normed[at(0, LEAD + h, column)..][..c];
                    let lower = &normed[at(1, LEAD - 1, column)..][..c];
                    if inside {
                        assert_eq!(
                            upper,
                            &normed[at(1, LEAD, column)..][..c],
                            "below chip 0, column {column}"
                        );
                        assert_eq!(
                            lower,
                            &normed[at(0, LEAD + h - 1, column)..][..c],
                            "above chip 1, column {column}"
                        );
                    } else {
                        assert!(
                            upper.iter().chain(lower).all(|&x| x == zero),
                            "corner {column}"
                        );
                    }
                    for from in [at(0, LEAD - 1, column), at(1, LEAD + h, column)] {
                        assert!(
                            normed[from..from + c].iter().all(|&x| x == zero),
                            "outside, column {column}"
                        );
                    }
                }
                for (chip, row) in
                    (0..2).flat_map(|chip| (LEAD - 1..=LEAD + h).map(move |row| (chip, row)))
                {
                    for column in [0, w + 1] {
                        assert!(
                            normed[at(chip, row, column)..][..c]
                                .iter()
                                .all(|&x| x == zero),
                            "side, row {row}"
                        );
                    }
                }
            }
        };
    }

    /// Where a pixel of a two-chip image lies in its host copy.
    fn at(chip: usize, row: usize, column: usize, high: usize, wide: usize, c: usize) -> usize {
        ((chip * (high + 2 * LEAD) + row) * (wide + 2) + column) * c
    }

    async fn upload<E: M, F: M>(
        device: &mut Device,
        values: Vec<bf16>,
    ) -> HbmTensor<bf16, TwoChips, F> {
        HostTensor::<bf16, E>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    prepares!(prepares_the_finest_image, fine, fine_sum, Fine, Tall, 1024);
    prepares!(prepares_the_deepest_image, deep, deep_sum, Deep, Low, 128);

    #[device(chip = 2)]
    fn doubled(
        device: &mut Device,
        image: &Image<Deep, Low, Wide<128>, TwoChips>,
        weight: &Kernel<Deep, Quad<Out>, 3, TwoChips>,
        bias: &HbmTensor<f32, TwoChips, m![{ Symbol<Quad<Out>> }]>,
    ) -> Image<Out, Twice<Low>, Wide<256>, TwoChips> {
        let quads: Image<Quad<Out>, _, _, _> =
            convolve::<_, _, _, _, 3, 8, 128>(device, image, weight, bias);
        unfold::<_, _, _, 128, 256>(device, &quads)
    }

    /// The upsampling convolution is the convolution of the image with its pixels doubled.
    #[tokio::test(flavor = "current_thread")]
    async fn doubles_the_deepest_image() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let (c, h, w, o) = (Deep::SIZE, Low::SIZE, 128, Out::SIZE);
        let pixels = random(at(2, 0, 0, h, w, c), 0x9e37_79b9_7f4a_7c15);
        // Eighths, so the merged coefficients are exact in BF16.
        let weights: Vec<f32> = random(o * 9 * c, 0x2545_f491_4f6c_dd1d)
            .iter()
            .map(|x| (x.to_f32() * 8.0).round() / 8.0)
            .collect();
        let bias: Vec<f32> = random(o, 0x1405_7b7e_f767_814f)
            .iter()
            .map(|x| x.to_f32())
            .collect();
        type Dev = m![{ Symbol<FramedRows<Low>> }, { Symbol<FramedColumns<Wide<128>>> }, Deep];
        type Merged = m![{ Symbol<Produced<Quad<Out>>> }, { Symbol<Square<3>> }, Deep];
        let image = upload::<Host<Deep, Low, 128>, Dev>(&mut device, pixels.clone()).await;
        let merged = upsampling(&weights, c)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let weight = upload::<Merged, Merged>(&mut device, merged).await;
        let offset = HostTensor::<f32, m![{ Symbol<Quad<Out>> }]>::from_vec(bias.repeat(4))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(doubled, (&mut device, &image, &weight, &offset))
            .await
            .unwrap()
            .to_host::<Host<Out, Twice<Low>, 256>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (chip, k) in (0..2).flat_map(|chip| (0..64).map(move |k| (chip, k))) {
            let (row, column) = (k * 37 % (2 * h), k * 101 % (2 * w));
            for out in (0..o).step_by(5) {
                let (mut sum, mut size) = (f64::from(bias[out]), 0.0);
                for tap in 0..9 {
                    // The doubled image's pixel, one row and column of frame doubled around it.
                    let from = at(
                        chip,
                        LEAD - 1 + (row + 1 + tap / 3) / 2,
                        (column + 1 + tap % 3) / 2,
                        h,
                        w,
                        c,
                    );
                    for i in 0..c {
                        let term =
                            f64::from(pixels[from + i].to_f32() * weights[(out * 9 + tap) * c + i]);
                        sum += term;
                        size += term.abs();
                    }
                }
                let got = f64::from(
                    output[at(chip, row + LEAD, column + 1, 2 * h, 2 * w, o) + out].to_f32(),
                );
                assert!(
                    (got - sum).abs() <= sum.abs() / 256.0 + size * 1e-6,
                    "chip {chip} row {row} column {column} output {out}: {got} vs {sum}"
                );
            }
        }
    }
}
