//! Two-dimensional convolution over channel-last images, one square kernel at stride one.
//!
//! - An image lies in HBM as rows, columns, then channels, with a frame of [`LEAD`] rows and one
//!   column on every side. The caller fills that frame: zeros at the image's edge, the
//!   neighbour's pixels where chips share an image.
//! - A band of rows is computed at once, half of it on each cluster. A cluster's slices split the
//!   columns, the blocks of output channels and the parts of the input channels.
//! - Each tap's input is one window of the frame, landed as that tap's rows; a slice keeps its
//!   block's weights for its part, every tap, in its tensor register file for all bands.
//! - Input channels reduce in the packet, taps in time, parts across slices, all in FP32; the bias
//!   is added and the sum rounds to BF16 once.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Produced;
use crate::specialize::convolution::{Narrow, Outputs};

/// Rows of the frame above an image, and below it: only the nearest is read, the others keep the
/// frame a whole number of bands.
pub const LEAD: usize = 16;

/// An image's rows `H` with the frame's.
#[derive(Clone, Debug)]
pub struct FramedRows<H>(PhantomData<H>);

impl<H: AxisName> AxisName for FramedRows<H> {
    const NAME: Ident = Ident::new("FramedRows");
    const SIZE: usize = LEAD + H::SIZE + LEAD;
}

/// An image's columns `W` with the frame's, one on each side.
#[derive(Clone, Debug)]
pub struct FramedColumns<W>(PhantomData<W>);

impl<W: AxisName> AxisName for FramedColumns<W> {
    const NAME: Ident = Ident::new("FramedColumns");
    const SIZE: usize = 1 + W::SIZE + 1;
}

/// The taps of a square kernel `K` wide, row by row.
#[derive(Clone, Debug)]
pub struct Square<const K: usize>;

impl<const K: usize> AxisName for Square<K> {
    const NAME: Ident = Ident::new("Tap");
    const SIZE: usize = {
        assert!(K == 1 || K == 3);
        K * K
    };
}

/// A BF16 image of `H` rows a chip and `W` columns, in its frame.
pub type Image<C, H, W, X> =
    HbmTensor<bf16, X, m![{ Symbol<FramedRows<H>> }, { Symbol<FramedColumns<W>> }, C]>;

/// Coefficients in output, tap, input order.
pub type Kernel<In, Out, const K: usize, X> =
    HbmTensor<bf16, X, m![{ Symbol<Produced<Out>> }, { Symbol<Square<K>> }, In]>;

/// The columns of an image, `N` of them.
#[derive(Clone, Debug)]
pub struct Wide<const N: usize>;

impl<const N: usize> AxisName for Wide<N> {
    const NAME: Ident = Ident::new("Wide");
    const SIZE: usize = N;
}

/// Rows computed at once, half on each cluster.
#[derive(Clone, Debug)]
pub struct Band<const N: usize>;

impl<const N: usize> AxisName for Band<N> {
    const NAME: Ident = Ident::new("Band");
    const SIZE: usize = {
        assert!(N.is_multiple_of(2));
        N
    };
}

/// Rows of a band a cluster computes.
#[derive(Clone, Debug)]
pub struct Half<B>(PhantomData<B>);

impl<B: AxisName> AxisName for Half<B> {
    const NAME: Ident = Ident::new("Half");
    const SIZE: usize = B::SIZE / 2;
}

/// Slices the parts of the input channels take: a power of two, the last ones idle, so that a
/// cluster's slices are split evenly. A mapping padded as a whole, `[..] # 256`, lands the first
/// slices' pixels on every slice.
#[derive(Clone, Debug)]
pub struct Parts<In>(PhantomData<In>);

impl<In: AxisName> AxisName for Parts<In> {
    const NAME: Ident = Ident::new("Parts");
    const SIZE: usize = (In::SIZE / Narrow::<In>::SIZE).next_power_of_two();
}

/// Columns a slice computes: the fewest, in a power of two of slice groups, that the slices left by
/// the output blocks and input parts cover.
#[derive(Clone, Debug)]
pub struct Columns<In, Out, T, W>(PhantomData<(In, Out, T, W)>);

impl<In: AxisName, Out: AxisName, T: AxisName, W: AxisName> AxisName for Columns<In, Out, T, W> {
    const NAME: Ident = Ident::new("Columns");
    const SIZE: usize = {
        let others = Out::SIZE / Outputs::<Out, T>::SIZE * Parts::<In>::SIZE;
        assert!(
            others <= 256,
            "the output blocks and input parts take more than a cluster"
        );
        let mut groups = 1;
        while 2 * groups * others <= 256 && W::SIZE.is_multiple_of(2 * groups) {
            groups *= 2;
        }
        W::SIZE / groups
    };
}

/// `ROWS` rows and `COLUMNS` columns of an image, the rest of it skipped.
pub type Window<C, H, const ROWS: usize, const COLUMNS: usize, const WIDE: usize> = m![
    { Symbol<Band<ROWS>> } # ({ Symbol<FramedRows<H>> }),
    { Symbol<Wide<COLUMNS>> } # ({ Symbol<FramedColumns<Wide<WIDE>>> }),
    C
];
/// [`Window`], the rest of the image kept as it is.
pub type WindowMut<C, H, const ROWS: usize, const COLUMNS: usize, const WIDE: usize> = m![
    { Symbol<Band<ROWS>> } #{!} ({ Symbol<FramedRows<H>> }),
    { Symbol<Wide<COLUMNS>> } #{!} ({ Symbol<FramedColumns<Wide<WIDE>>> }),
    C
];

type Tap<const K: usize> = Symbol<Square<K>>;
type Cs<In, Out, const K: usize, W> = Symbol<Columns<In, Out, Square<K>, W>>;
type Part<In> = Symbol<Narrow<In>>;
type Block<Out, const K: usize> = Symbol<Outputs<Out, Square<K>>>;

/// The half of a band a cluster computes.
type Cluster<B> = m![B / ({ Symbol<Half<B>> })];
/// Column group, output block, input part.
type Slices<In, Out, const K: usize, W> = m![[
    W / ({ Cs<In, Out, K, W> }),
    Out / ({ Block<Out, K> }),
    In / ({ Part<In> }) # ({ Symbol<Parts<In>> })
] # 256];
/// The slices holding results: the first input part of each column group and output block.
type Reduced<In, Out, const K: usize, W> = m![[
    W / ({ Cs<In, Out, K, W> }),
    Out / ({ Block<Out, K> }),
    1 # ({ Symbol<Parts<In>> })
] # 256];
/// The pixels of a slice.
type Pixels<In, Out, const K: usize, B, W> = m![
    B % ({ Symbol<Half<B>> }),
    W % ({ Cs<In, Out, K, W> })
];
type Lanes<Out, const K: usize> = m![Out % ({ Block<Out, K> }) / 8];
type Packet<In> = m![In % ({ Part<In> })];
type Flit<In> = m![In % ({ Part<In> }) # 16];
type Time<In, Out, const K: usize, B, W> =
    m![{ Pixels<In, Out, K, B, W> }, { Lanes<Out, K> }, { Tap<K> }];

/// A band's windows, one a tap.
type Landed<In, Out, const K: usize, B, W, X> = DmTensor<
    bf16,
    X,
    Cluster<B>,
    Slices<In, Out, K, W>,
    m![{ Tap<K> }, { Pixels<In, Out, K, B, W> }, { Packet<In> }],
>;
type Result<In, Out, const K: usize, B, W, X> = DmTensor<
    bf16,
    X,
    Cluster<B>,
    Reduced<In, Out, K, W>,
    m![{ Pixels<In, Out, K, B, W> }, Out % ({ Block<Out, K> })],
>;
type Register<In, Out, const K: usize, B, W, X> = TrfTensor<
    bf16,
    X,
    Cluster<B>,
    Slices<In, Out, K, W>,
    m![Out % 8],
    m![{ Lanes<Out, K> }, { Tap<K> }, { Flit<In> }],
>;
type Offset<In, Out, const K: usize, B, W, X> =
    VrfTensor<f32, X, Cluster<B>, Reduced<In, Out, K, W>, m![Out % ({ Block<Out, K> })]>;

/// `ROWS` rows and `COLUMNS` columns of an image from a framed row and column on.
pub fn window<C, H, X, const ROWS: usize, const COLUMNS: usize, const WIDE: usize>(
    image: &Image<C, H, Wide<WIDE>, X>,
    row: usize,
    column: usize,
) -> HbmTensorView<'_, bf16, X, Window<C, H, ROWS, COLUMNS, WIDE>>
where
    C: AxisName,
    H: AxisName,
    X: M,
{
    let window = image
        .view()
        .tile::<m![{ Symbol<FramedRows<H>> }], ROWS, m![
            { Symbol<FramedRows<H>> } = { ROWS } # ({ Symbol<FramedRows<H>> }),
            { Symbol<FramedColumns<Wide<WIDE>>> },
            C
        ]>(row)
        .tile::<m![{ Symbol<FramedColumns<Wide<WIDE>>> }], COLUMNS, m![
            { Symbol<FramedRows<H>> } = { ROWS } # ({ Symbol<FramedRows<H>> }),
            { Symbol<FramedColumns<Wide<WIDE>>> } = { COLUMNS } # ({ Symbol<FramedColumns<Wide<WIDE>>> }),
            C
        ]>(column);
    // SAFETY: the live rows and columns are the window's; only the axes are renamed.
    unsafe { window.reshape() }
}

/// [`window`], to write.
pub fn window_mut<C, H, X, const ROWS: usize, const COLUMNS: usize, const WIDE: usize>(
    image: &mut Image<C, H, Wide<WIDE>, X>,
    row: usize,
    column: usize,
) -> HbmTensorViewMut<'_, bf16, X, WindowMut<C, H, ROWS, COLUMNS, WIDE>>
where
    C: AxisName,
    H: AxisName,
    X: M,
{
    let window = image
        .view_mut()
        .tile::<m![{ Symbol<FramedRows<H>> }], ROWS, m![
            { Symbol<FramedRows<H>> } = { ROWS } #{!} ({ Symbol<FramedRows<H>> }),
            { Symbol<FramedColumns<Wide<WIDE>>> },
            C
        ]>(row)
        .tile::<m![{ Symbol<FramedColumns<Wide<WIDE>>> }], COLUMNS, m![
            { Symbol<FramedRows<H>> } = { ROWS } #{!} ({ Symbol<FramedRows<H>> }),
            { Symbol<FramedColumns<Wide<WIDE>>> } = { COLUMNS } #{!} ({ Symbol<FramedColumns<Wide<WIDE>>> }),
            C
        ]>(column);
    // SAFETY: as in `window`.
    unsafe { window.reshape() }
}

/// Lands the windows of the band from row `from` on.
fn land<In, Out, H, X, const K: usize, const BAND: usize, const WIDE: usize>(
    device: &mut Device,
    image: &Image<In, H, Wide<WIDE>, X>,
    from: usize,
    landed: &mut Landed<In, Out, K, Band<BAND>, Wide<WIDE>, X>,
) where
    In: AxisName,
    Out: AxisName,
    H: AxisName,
    X: M,
{
    #[unroll]
    for tap in 0..K * K {
        // A kernel one wide reads the image itself, inside the frame.
        let (down, right) = if const { K == 1 } {
            (1, 1)
        } else {
            (tap / 3, tap % 3)
        };
        let window = window::<_, _, _, BAND, WIDE, WIDE>(image, from + LEAD - 1 + down, right);
        window.to_dm_view(
            &mut device.tdma,
            landed.view_mut().tile::<m![{ Tap<K> }], 1, m![
                { Tap<K> } = 1 #{!} ({ Tap<K> }),
                { Pixels<In, Out, K, Band<BAND>, Wide<WIDE>> },
                { Packet<In> }
            ]>(tap),
        );
    }
}

fn contract<In, Out, X, const K: usize, const BAND: usize, const WIDE: usize>(
    device: &mut Device,
    landed: &Landed<In, Out, K, Band<BAND>, Wide<WIDE>, X>,
    register: &Register<In, Out, K, Band<BAND>, Wide<WIDE>, X>,
    bias: &Offset<In, Out, K, Band<BAND>, Wide<WIDE>, X>,
    result: &mut Result<In, Out, K, Band<BAND>, Wide<WIDE>, X>,
) where
    In: AxisName,
    Out: AxisName,
    X: M,
{
    device
        .main
        .begin(landed.view())
        .fetch::<Time<In, Out, K, Band<BAND>, Wide<WIDE>>, Packet<In>>()
        .collect::<Time<In, Out, K, Band<BAND>, Wide<WIDE>>, Flit<In>>()
        .contract_outer::<Time<In, Out, K, Band<BAND>, Wide<WIDE>>, Flit<In>, _, _, _>(register)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Pixels<In, Out, K, Band<BAND>, Wide<WIDE>> }, { Lanes<Out, K> }]>()
        .contract_lane::<m![{ Pixels<In, Out, K, Band<BAND>, Wide<WIDE>> }, { Lanes<Out, K> }], m![Out % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<
            Reduced<In, Out, K, Wide<WIDE>>,
            m![{ Pixels<In, Out, K, Band<BAND>, Wide<WIDE>> }, { Lanes<Out, K> }],
        >(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Pixels<In, Out, K, Band<BAND>, Wide<WIDE>> }, { Lanes<Out, K> }, Out % 8 / 4],
            m![Out % 4],
        >()
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_widen_concat::<
            m![{ Pixels<In, Out, K, Band<BAND>, Wide<WIDE>> }, { Lanes<Out, K> }],
            m![Out % 8],
        >()
        .vector_final()
        .cast::<bf16, m![Out % 8 # 16]>()
        .commit_trim::<m![Out % 8]>()
        .commit_view(result.view_mut());
}

fn store<In, Out, H, X, const K: usize, const BAND: usize, const WIDE: usize>(
    device: &mut Device,
    result: &Result<In, Out, K, Band<BAND>, Wide<WIDE>, X>,
    output: &mut Image<Out, H, Wide<WIDE>, X>,
    from: usize,
) where
    In: AxisName,
    Out: AxisName,
    H: AxisName,
    X: M,
{
    let window = window_mut::<_, _, _, BAND, WIDE, WIDE>(output, from + LEAD, 1);
    result.view().to_hbm_view(&mut device.tdma, window);
}

/// `y[r, c, o] = b[o] + sum_t sum_i w[o, t, i] x[r + t / K - K / 2, c + t % K - K / 2, i]`; the
/// frame of the result is left unwritten.
pub fn convolve<In, Out, H, X, const K: usize, const BAND: usize, const WIDE: usize>(
    device: &mut Device,
    image: &Image<In, H, Wide<WIDE>, X>,
    weight: &Kernel<In, Out, K, X>,
    bias: &HbmTensor<f32, X, m![Out]>,
) -> Image<Out, H, Wide<WIDE>, X>
where
    In: AxisName,
    Out: AxisName,
    H: AxisName,
    X: M,
{
    // SAFETY: the output channels are only renamed.
    let bias = unsafe { bias.view().reshape::<X, m![{ Symbol<Produced<Out>> }]>() };
    let output = filter::<In, Produced<Out>, H, X, K, BAND, WIDE>(device, image, weight, bias);
    // SAFETY: as above.
    unsafe { output.reshape() }
}

/// [`convolve`] with output channels `Out` distinct from the input's.
fn filter<In, Out, H, X, const K: usize, const BAND: usize, const WIDE: usize>(
    device: &mut Device,
    image: &Image<In, H, Wide<WIDE>, X>,
    weight: &HbmTensor<bf16, X, m![Out, { Symbol<Square<K>> }, In]>,
    bias: HbmTensorView<'_, f32, X, m![Out]>,
) -> Image<Out, H, Wide<WIDE>, X>
where
    In: AxisName,
    Out: AxisName,
    H: AxisName,
    X: M,
{
    let weight: DmTensor<
        bf16,
        X,
        Cluster<Band<BAND>>,
        Slices<In, Out, K, Wide<WIDE>>,
        m![Out % ({ Block<Out, K> }), { Tap<K> }, { Packet<In> }],
    > = weight.to_dm(&mut device.tdma);
    let register: Register<In, Out, K, Band<BAND>, Wide<WIDE>, X> = device
        .sub
        .begin(weight.view())
        .fetch::<m![Out % 8, { Lanes<Out, K> }, { Tap<K> }], Packet<In>>()
        .collect::<m![Out % 8, { Lanes<Out, K> }, { Tap<K> }], Flit<In>>()
        .to_trf();
    let bias: DmTensor<
        f32,
        X,
        Cluster<Band<BAND>>,
        Reduced<In, Out, K, Wide<WIDE>>,
        m![Out % ({ Block<Out, K> })],
    > = bias.to_dm(&mut device.tdma);
    let bias: Offset<In, Out, K, Band<BAND>, Wide<WIDE>, X> = device
        .sub
        .begin(bias.view())
        .fetch::<Lanes<Out, K>, m![Out % 8]>()
        .collect::<Lanes<Out, K>, m![Out % 8]>()
        .to_vrf();

    let bands = const {
        let bands = H::SIZE / BAND;
        assert!(bands >= 2 && bands.is_multiple_of(2) && H::SIZE.is_multiple_of(bands));
        bands
    };
    let mut output: Image<Out, H, Wide<WIDE>, X> = HbmTensor::new();
    // Two bands in turn: one lands and one is stored while another contracts.
    let mut even: Landed<In, Out, K, Band<BAND>, Wide<WIDE>, X> = DmTensor::new();
    let mut odd: Landed<In, Out, K, Band<BAND>, Wide<WIDE>, X> = DmTensor::new();
    let mut first: Result<In, Out, K, Band<BAND>, Wide<WIDE>, X> = DmTensor::new();
    let mut second: Result<In, Out, K, Band<BAND>, Wide<WIDE>, X> = DmTensor::new();
    land::<In, Out, H, X, K, BAND, WIDE>(device, image, 0, &mut even);
    land::<In, Out, H, X, K, BAND, WIDE>(device, image, BAND, &mut odd);
    for pair in 0..bands / 2 {
        let next = |at: usize| at.min(bands - 1) * BAND;
        contract::<In, Out, X, K, BAND, WIDE>(device, &even, &register, &bias, &mut first);
        land::<In, Out, H, X, K, BAND, WIDE>(device, image, next(2 * pair + 2), &mut even);
        store::<In, Out, H, X, K, BAND, WIDE>(device, &first, &mut output, 2 * pair * BAND);
        contract::<In, Out, X, K, BAND, WIDE>(device, &odd, &register, &bias, &mut second);
        land::<In, Out, H, X, K, BAND, WIDE>(device, image, next(2 * pair + 3), &mut odd);
        store::<In, Out, H, X, K, BAND, WIDE>(device, &second, &mut output, (2 * pair + 1) * BAND);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::parallel::Shard;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    type Chips = m![{ Symbol<Shard<2>> }];

    axes![Fine = 96, Rows = 512, Deep = 384, Few = 128];

    /// Every output within a BF16 step of the FP64 sum, on pixels across bands, slices and edges.
    macro_rules! convolves {
        ($name:ident, $entry:ident, $c:ident, $h:ident, $w:literal) => {
            #[tokio::test(flavor = "current_thread")]
            async fn $name() {
                let _lease = DEVICE.lock().await;
                let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
                let (c, h, w) = ($c::SIZE, $h::SIZE, $w);
                let frame = (h + 2 * LEAD) * (w + 2) * c;
                let pixels = random(2 * frame, 7);
                let weights = random(c * 9 * c, 11);
                let bias: Vec<f32> = random(c, 13).iter().map(|b| b.to_f32()).collect();
                let image = HostTensor::<
                    bf16,
                    m![{ Chips }, { Symbol<FramedRows<$h>> }, { Symbol<FramedColumns<Wide<$w>>> }, $c],
                >::from_vec(pixels.clone())
                .to_hbm::<Chips, m![{ Symbol<FramedRows<$h>> }, { Symbol<FramedColumns<Wide<$w>>> }, $c]>(
                    &mut device.pdma,
                )
                .await
                .unwrap();
                let weight = HostTensor::<bf16, m![{ Symbol<Produced<$c>> }, { Symbol<Square<3>> }, $c]>::from_vec(
                    weights.clone(),
                )
                .to_hbm::<Chips, m![{ Symbol<Produced<$c>> }, { Symbol<Square<3>> }, $c]>(&mut device.pdma)
                .await
                .unwrap();
                let offset = HostTensor::<f32, m![$c]>::from_vec(bias.clone())
                    .to_hbm::<Chips, m![$c]>(&mut device.pdma)
                    .await
                    .unwrap();
                let output = launch($entry, (&mut device, &image, &weight, &offset))
                    .await
                    .unwrap()
                    .to_host::<m![{ Chips }, { Symbol<FramedRows<$h>> }, { Symbol<FramedColumns<Wide<$w>>> }, $c]>(
                        &mut device.pdma,
                    )
                    .await
                    .unwrap()
                    .into_vec();
                let at = |chip: usize, row: usize, column: usize| {
                    ((chip * (h + 2 * LEAD) + row) * (w + 2) + column) * c
                };
                for (chip, row, column) in (0..2).flat_map(|chip| {
                    (0..60).map(move |k| (chip, k * 37 % h, k * 101 % w))
                        .chain([(chip, 0, 0), (chip, h - 1, w - 1), (chip, 0, w - 1)])
                }) {
                    for out in 0..c {
                        let (mut sum, mut size) = (f64::from(bias[out]), 0.0);
                        for tap in 0..9 {
                            let from = at(chip, row + LEAD - 1 + tap / 3, column + tap % 3);
                            for i in 0..c {
                                let term = f64::from(pixels[from + i].to_f32())
                                    * f64::from(weights[(out * 9 + tap) * c + i].to_f32());
                                sum += term;
                                size += term.abs();
                            }
                        }
                        let got = f64::from(output[at(chip, row + LEAD, column + 1) + out].to_f32());
                        assert!(
                            (got - sum).abs() <= sum.abs() / 256.0 + size * 1e-6,
                            "chip {chip} row {row} column {column} output {out}: {got} vs {sum}"
                        );
                    }
                }
            }
        };
    }

    #[device(chip = 2)]
    fn fine(
        device: &mut Device,
        image: &Image<Fine, Rows, Wide<1024>, Chips>,
        weight: &Kernel<Fine, Fine, 3, Chips>,
        bias: &HbmTensor<f32, Chips, m![Fine]>,
    ) -> Image<Fine, Rows, Wide<1024>, Chips> {
        convolve::<_, _, _, _, 3, 16, 1024>(device, image, weight, bias)
    }

    #[device(chip = 2)]
    fn deep(
        device: &mut Device,
        image: &Image<Deep, Few, Wide<256>, Chips>,
        weight: &Kernel<Deep, Deep, 3, Chips>,
        bias: &HbmTensor<f32, Chips, m![Deep]>,
    ) -> Image<Deep, Few, Wide<256>, Chips> {
        convolve::<_, _, _, _, 3, 8, 256>(device, image, weight, bias)
    }

    fn random(count: usize, mut state: u64) -> Vec<bf16> {
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bf16::from_f32((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
            })
            .collect()
    }

    convolves!(convolves_the_finest_image, fine, Fine, Rows, 1024);
    convolves!(convolves_the_deepest_image, deep, Deep, Few, 256);
}
