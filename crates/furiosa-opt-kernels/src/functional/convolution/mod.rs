//! Convolution, torch's `conv1d` and `conv2d`: one leaf whose coefficients come
//! in the mapping its strategy contracts with, over time-major frames, or over channel-first
//! signals and images, which no kernel implements yet.
//!
//! - The strategy is how the contraction maps onto a slice's lanes, chosen from the groups, the
//!   output channels and the taps (`tiling::Strategy::of`): dense, banded or
//!   depthwise. The loader builds the coefficients in the strategy's mapping.
//! - Dense: a cluster's slices split the work three ways, groups of rows, blocks of output channels
//!   and parts of the input channels. A slice keeps its block's weights for its part, every tap,
//!   in its tensor register file, eight output channels a lane.
//! - Each tap's input is one window of the frame, written as that tap's rows of the column tensor;
//!   the write repeats a part's rows on every output block's slices.
//! - Input channels stream up to sixteen a packet and reduce in the packet and over taps in time;
//!   the parts of the input channels then reduce across slices. Products accumulate in FP32 and
//!   the bias is added on the way out.
//! - Banded and depthwise: each lane computes one output sample. The tensor register file holds
//!   each lane's band of the coefficients (the Toeplitz band: lane `l` weighs window row `q` by tap
//!   `q - STRIDE l`), and two windows of the input one block apart cover an output block's reach.
//!   Banded reduces the input channels into one output channel; depthwise filters each channel
//!   alone with one filter, the channels passing through the packet.

// Public types are bounded by traits that only this crate implements.
use crate::functional::convolution::image::Grid;
use crate::functional::linear;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::order::{Interleaved, Lanes as _, Packets, ReadAs};
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::{Chip, Parameter, alloc, dm, layout::Single, prelude::*, scalar::Bf16In, view};
use core::marker::PhantomData;
use frames::{Blocked, Doubled, Extent, FrameRows, Frames, Groups, LEAD, Scaled, Stereo};
use tiling::{Group, Narrow, Outputs, Slabs, Strategy};
use transpose::Phased;

pub mod frames;
pub mod image;
pub(crate) mod tiling;
pub mod transpose;

axes![Term = 2, Lag = 8, Lane = 8, Reach = 16, Split = 2];

/// A signal and the coefficients that convolve it, in the mapping of their strategy: [`conv1d`].
pub(crate) trait Conv1d {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

/// A signal and the band that resamples it by two, down or up: [`interpolate`].
pub(crate) trait Interpolate<Out> {
    fn execute(self, device: &mut Device) -> Out;
}

/// Dense coefficients over frames, BF16 in output, tap, input order, held as `T`, the HBM tensor
/// or a borrow of it.
pub type Coefficients<
    In,
    Out,
    Tap,
    X = Chip,
    T = HbmTensor<bf16, X, m![{ Symbol<Produced<Out>> }, Tap, In]>,
> = Parameter<m![{ Symbol<Produced<Out>> }, Tap, In], X, T>;

/// An FP32 bias per output channel of dense coefficients over frames.
pub type Bias<Out, X = Chip> = HbmTensor<f32, X, m![{ Symbol<Produced<Out>> }]>;

/// The output channels of a convolution, named apart from its input channels.
#[derive(Clone, Debug)]
pub struct Produced<Out>(PhantomData<Out>);

impl<Out: AxisName> AxisName for Produced<Out> {
    const NAME: Ident = Ident::new("Produced");
    const SIZE: usize = Out::SIZE;
}

/// Depthwise coefficients by two: each of eight output lanes' weights of the 32 window-pair rows,
/// from 5 rows before the block's first input row, as a BF16 sum of two (`Split`).
pub type DownBand<X = Chip> = HbmTensor<bf16, X, m![Lane, Split, Term, Reach]>;

/// Banded coefficients into one channel: lane `l` weighs row `q` of the window pair by tap `q - l`;
/// held as `T`, the HBM tensor or a borrow of it.
pub type Band<C, X = Chip, T = HbmTensor<bf16, X, m![Lane, Term, Lag, C]>> =
    Parameter<m![Lane, Term, Lag, C], X, T>;

/// Scale an axis extent by an exact positive rational factor.
#[derive(Clone, Debug)]
pub struct Scale<Extent, const NUMERATOR: usize, const DENOMINATOR: usize>(PhantomData<Extent>);

impl<Extent: AxisName, const N: usize, const D: usize> AxisName for Scale<Extent, N, D> {
    const NAME: Ident = Extent::NAME;

    const SIZE: usize = {
        assert!(N > 0 && D > 0 && Extent::SIZE % D == 0);
        Extent::SIZE / D * N
    };
}

/// Half an even axis extent.
pub type Half<E> = Scale<E, 1, 2>;

/// Twice an axis extent.
pub type Double<E> = Scale<E, 2, 1>;

/// Row-major spatial positions of an image.
pub type Pixels<H, W> = Grid<H, W, Single, Single>;

/// Channel-first FP32 coefficients over one spatial axis: output channel, input channel, tap.
pub type Temporal<In, Out, Tap> = HbmTensor<f32, m![1], m![Out, In, Tap]>;

/// Channel-first FP32 coefficients over two spatial axes: output channel, input channel, kernel
/// row and column.
pub type Spatial<In, Out, Kernel> = HbmTensor<
    f32,
    m![1],
    m![
        { Symbol<linear::affine::Outputs<Out>> },
        { Symbol<linear::affine::Inputs<In>> },
        { Symbol<KernelRows<Kernel>> },
        { Symbol<KernelColumns<Kernel>> }
    ],
>;

/// Vertical position in a square convolution kernel.
#[derive(Clone, Debug)]
pub struct KernelRows<K>(PhantomData<K>);

impl<K: AxisName> AxisName for KernelRows<K> {
    const NAME: Ident = Ident::new("KernelRows");
    const SIZE: usize = K::SIZE;
}

/// Horizontal position in a square convolution kernel.
#[derive(Clone, Debug)]
pub struct KernelColumns<K>(PhantomData<K>);

impl<K: AxisName> AxisName for KernelColumns<K> {
    const NAME: Ident = Ident::new("KernelColumns");
    const SIZE: usize = K::SIZE;
}

type Part<In> = Symbol<Narrow<In>>;
type Block<Out, Tap> = Symbol<Outputs<Out, Tap>>;
type Rows<In, Out, Tap, S> = Symbol<Group<In, Out, Tap, S>>;
type Count<D, In, Out, Tap, S> = Symbol<Slabs<D, In, Out, Tap, S>>;

/// A slab's output channels: the outer digit of `Out`.
type Slab<D, In, Out, Tap, S> = m![Out / (Out / ({ Count<D, In, Out, Tap, S> }))];
/// A slice's output channels of one slab.
type Within<D, In, Out, Tap, S> = m![Out % ({ Block<Out, Tap> } / ({ Count<D, In, Out, Tap, S> }))];
/// The output block of a slab a slice computes.
type Blocks<D, In, Out, Tap, S> = m![
    Out % (Out / ({ Count<D, In, Out, Tap, S> })) / ({ Block<
        Out,
        Tap,
    > } / ({ Count<D, In, Out, Tap, S> }))
];

/// A cluster's slices: row group, output block, input part.
type Slices<D, In, Out, Tap, S> = m![[
    { Symbol<S> } / ({ Rows<In, Out, Tap, S> }),
    { Blocks<D, In, Out, Tap, S> },
    In / ({ Part<In> })
] # 256];

/// The slices holding results: the first input part of each row group and output block.
type Reduced<D, In, Out, Tap, S> = m![[
    { Symbol<S> } / ({ Rows<In, Out, Tap, S> }),
    { Blocks<D, In, Out, Tap, S> },
    1 # (In / ({ Part<In> }))
] # 256];

type Row<In, Out, Tap, S> = m![{ Symbol<S> } % ({ Rows<In, Out, Tap, S> })];
type Packet<In> = m![In % ({ Part<In> })];
type Chunks<In> = m![In / ({ Part<In> })];
type Flit<In> = m![In % ({ Part<In> }) # 16];
type Lanes<D, In, Out, Tap, S> = m![{ Within<D, In, Out, Tap, S> } / 8];

/// `y[c, t] = sum_k f[k] x[c, clamp(2t + k - 5)]` for every row of each block, the result in the
/// output span `S`; `input` repeats its edge samples over its padding rows.
impl<C: AxisName, S: Scaled<Doubled>, X: M> Interpolate<Blocked<bf16, C, S, X>>
    for (&Frames<bf16, C, S::Output, X>, &DownBand<X>)
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Blocked<bf16, C, S, X> {
        let (input, weight) = self;
        const {
            assert!(matches!(
                Strategy::of(C::SIZE, C::SIZE, Strategy::reach(2), 2),
                Strategy::Depthwise
            ))
        };
        let band: &DownBand<X> = weight;
        type Rows<C, S, X> =
            DmTensor<bf16, X, m![Stereo], frames::Blocks<S>, m![{ Symbol<Groups<S>> }, Reach, C]>;
        let near: Rows<C, S, X> =
            view::relabel(<S::Output as Extent>::read(&mut *device, input, LEAD - 5));
        let far: Rows<C, S, X> = view::relabel(<S::Output as Extent>::read(
            &mut *device,
            input,
            LEAD - 5 + 16,
        ));
        let band = contramap::<
            DmTensor<bf16, X, m![Stereo], frames::Blocks<S>, m![Lane, Split, Term, Reach]>,
            { Transport::Tdma },
            (),
            _,
        >(device, band);
        let register: TrfTensor<
            bf16,
            X,
            m![Stereo],
            frames::Blocks<S>,
            m![Lane],
            m![Split, Term, Reach],
        > = contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Lane, Split, Term], m![Reach]>,
            _,
        >(device, band.view());
        type Time<C, S> = m![{ Symbol<Groups<S>> }, { Chunks<C> }, Split, Term, Reach];
        let filtered: DmTensor<
            bf16,
            X,
            m![Stereo],
            frames::Blocks<S>,
            m![{ Symbol<Groups<S>> }, Lane, C],
        > = contract(
            device,
            Contract::<
                DmTensor<bf16, _, _, _, _>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Interleaved<Term, Packets<Time<C, S>, Flit<C>, Flit<C>, Time<C, S>, Packet<C>>>,
                    Packets<Time<C, S>, Flit<C>>,
                    Packets<m![{ Symbol<Groups<S>> }, { Chunks<C> }], Packet<C>>,
                    Packets<
                        m![{ Symbol<Groups<S>> }, { Chunks<C> }, Lane, C % ({ Symbol<Narrow<C>> }) / 8],
                        m![C % 8],
                    >,
                >,
            >::new(LaneMode::Sequential),
            ((near.view(), far.view()), &register, ()),
        );
        view::relabel(filtered)
    }
}

/// `y[t] = sum_k sum_c w[k, c] x[c, t + k - 3]` for seven taps, the input channels into one;
/// `input` holds zeros in its padding rows.
impl<C: AxisName, S: Extent, X: M> Conv1d
    for (
        &Frames<bf16, C, S, X>,
        &HbmTensor<bf16, X, m![Lane, Term, Lag, C]>,
    )
{
    type Output = HbmTensor<f32, X, m![Stereo, { Symbol<S> }]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight) = self;
        const {
            assert!(C::SIZE <= 16);
            assert!(matches!(Strategy::of(1, 1, 7, 1), Strategy::Banded));
        };
        type Rows<C, S, X> =
            DmTensor<bf16, X, m![Stereo], frames::Blocks<S>, m![{ Symbol<Groups<S>> }, Lag, C]>;
        let near: Rows<C, S, X> = view::relabel(S::read(&mut *device, input, LEAD - 3));
        let far: Rows<C, S, X> = view::relabel(S::read(&mut *device, input, LEAD - 3 + 8));
        let band = contramap::<
            DmTensor<bf16, X, m![Stereo], frames::Blocks<S>, m![Lane, Term, Lag, C]>,
            { Transport::Tdma },
            (),
            _,
        >(device, weight);
        let register: TrfTensor<
            bf16,
            X,
            m![Stereo],
            frames::Blocks<S>,
            m![Lane],
            m![Term, Lag, C # 16],
        > = contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Lane, Term, Lag], m![C # 16], m![C # 16], m![Lane, Term, Lag], m![C]>,
            _,
        >(device, band.view());
        let samples: DmTensor<
            f32,
            X,
            m![Stereo],
            frames::Blocks<S>,
            m![{ Symbol<Groups<S>> }, Lane],
        > = contract(
            device,
            Contract::<
                DmTensor<f32, _, _, _, _>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Interleaved<
                        Term,
                        Packets<
                            m![{ Symbol<Groups<S>> }, Term, Lag],
                            m![C # 16],
                            m![C # 16],
                            m![{ Symbol<Groups<S>> }, Term, Lag],
                            m![C],
                        >,
                    >,
                    Packets<m![{ Symbol<Groups<S>> }, Term, Lag], m![C # 16]>,
                    Packets<m![{ Symbol<Groups<S>> }], m![1]>,
                    Packets<m![{ Symbol<Groups<S>> }], m![Lane]>,
                >,
            >::new(LaneMode::Interleaved),
            ((near.view(), far.view()), &register, ()),
        );
        let samples: DmTensor<f32, X, m![Stereo], frames::Blocks<S>, m![{ frames::Row<S> }]> =
            view::relabel(samples);
        contramap::<HbmTensor<f32, X, m![Stereo, { Symbol<S> }]>, { Transport::Tdma }, (), _>(
            device, &samples,
        )
    }
}

/// `y[t] = b + sum_k W_k x[t + k * dilation - pad]` in FP32, `pad = (taps - 1) * dilation / 2`,
/// over zero-padded `input`; the result's padding rows are left unwritten.
impl<D: Bf16In, In: AxisName, Out: AxisName, Tap: AxisName, S: Extent, X: M> Conv1d
    for (
        &Frames<D, In, S, X>,
        usize,
        &HbmTensor<bf16, X, m![Out, Tap, In]>,
        &HbmTensor<f32, X, m![Out]>,
    )
{
    type Output = Frames<f32, Out, S, X>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, dilation, weight, bias) = self;
        const { assert!(Tap::SIZE % 2 == 1) };
        let pad = (Tap::SIZE - 1) * dilation / 2;
        let mut columns: DmTensor<
            D,
            X,
            m![Stereo],
            Slices<D, In, Out, Tap, S>,
            m![Tap, { Row<In, Out, Tap, S> }, { Packet<In> }],
        > = dm();
        #[unroll]
        for tap in 0..Tap::SIZE {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    S::window(input, LEAD - pad + tap * dilation),
                    view::tile::<
                        m![Tap],
                        1,
                        m![ Tap = 1 #{!} Tap, { Row<In, Out, Tap, S> }, { Packet<In> } ],
                        _,
                    >(columns.view_mut(), tap),
                ),
            );
        }
        let mut output = alloc::<Frames<f32, Out, S, X>>();
        type Selected<D, In, Out, Tap, S> =
            m![{ Slab<D, In, Out, Tap, S> } = 1 # ({ Slab<D, In, Out, Tap, S> })];
        type Time<D, In, Out, Tap, S> =
            m![{ Row<In, Out, Tap, S> }, { Lanes<D, In, Out, Tap, S> }, Tap];
        for slab in 0..<Slab<D, In, Out, Tap, S> as M>::SIZE {
            let weight = contramap::<
                DmTensor<
                    bf16,
                    X,
                    m![Stereo],
                    Slices<D, In, Out, Tap, S>,
                    m![{ Within<D, In, Out, Tap, S> }, Tap, { Packet<In> }],
                >,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<
                    Slab<D, In, Out, Tap, S>,
                    1,
                    m![ { Selected<D, In, Out, Tap, S> }, Out % (Out / ({ Count<D, In, Out, Tap, S> })), Tap, In ],
                    _,
                >(weight.view(), slab),
            );
            let register: TrfTensor<
                bf16,
                X,
                m![Stereo],
                Slices<D, In, Out, Tap, S>,
                m![Out % 8],
                m![{ Lanes<D, In, Out, Tap, S> }, Tap, { Flit<In> }],
            > = contramap::<
                TrfTensor<_, _, _, _, _, _>,
                { Transport::Direct(Tu::Sub) },
                Packets<
                    m![Out % 8, { Lanes<D, In, Out, Tap, S> }, Tap],
                    Flit<In>,
                    Flit<In>,
                    m![Out % 8, { Lanes<D, In, Out, Tap, S> }, Tap],
                    Packet<In>,
                >,
                _,
            >(device, weight.view());
            let bias = contramap::<
                DmTensor<
                    f32,
                    X,
                    m![Stereo],
                    Reduced<D, In, Out, Tap, S>,
                    m![{ Within<D, In, Out, Tap, S> }],
                >,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<
                    Slab<D, In, Out, Tap, S>,
                    1,
                    m![ { Selected<D, In, Out, Tap, S> }, Out % (Out / ({ Count<D, In, Out, Tap, S> })) ],
                    _,
                >(bias.view(), slab),
            );
            let bias: VrfTensor<
                f32,
                X,
                m![Stereo],
                Reduced<D, In, Out, Tap, S>,
                m![{ Within<D, In, Out, Tap, S> }],
            > = contramap::<
                VrfTensor<_, _, _, _, _>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![{ Lanes<D, In, Out, Tap, S> }], m![Out % 8]>,
                _,
            >(device, bias.view());
            type Each<D, In, Out, Tap, S> =
                m![{ Row<In, Out, Tap, S> }, { Lanes<D, In, Out, Tap, S> }];
            let result: DmTensor<
                f32,
                X,
                m![Stereo],
                Reduced<D, In, Out, Tap, S>,
                m![{ Row<In, Out, Tap, S> }, { Within<D, In, Out, Tap, S> }],
            > = contract(
                device,
                Contract::<
                    DmTensor<f32, _, _, Reduced<D, In, Out, Tap, S>, _>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        ReadAs<
                            bf16,
                            Packets<
                                Time<D, In, Out, Tap, S>,
                                Flit<In>,
                                Flit<In>,
                                Time<D, In, Out, Tap, S>,
                                Packet<In>,
                            >,
                        >,
                        Packets<Time<D, In, Out, Tap, S>, Flit<In>>,
                        Packets<Each<D, In, Out, Tap, S>, m![1]>,
                        Packets<Each<D, In, Out, Tap, S>, m![Out % 8]>,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, Each<D, In, Out, Tap, S>>()
                        .plain()
                        .fp(|x| x.add(&bias))
                }),
                (columns.view(), &register, ()),
            );
            let interior: HbmTensorViewMut<'_, f32, X, _> = view::relabel::<
                HbmTensorViewMut<
                    _,
                    X,
                    m![
                        Stereo,
                        { Symbol<S> } #{!} ({ FrameRows<S> }),
                        { Slab<D, In, Out, Tap, S> },
                        Out % (Out / ({ Count<D, In, Out, Tap, S> }))
                    ],
                >,
                _,
            >(S::interior(&mut output));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    result.view(),
                    view::tile::<
                        Slab<D, In, Out, Tap, S>,
                        1,
                        m![ Stereo, { Symbol<S> } #{!} ({ FrameRows<S> }), { Slab<D, In, Out, Tap, S> } = 1 #{!} ({ Slab<D, In, Out, Tap, S> }), Out % (Out / ({ Count<D, In, Out, Tap, S> })) ],
                        _,
                    >(interior, slab),
                ),
            );
        }
        output
    }
}

/// torch's `conv1d` of a time-major signal, in FP32.
#[inline(always)]
pub(crate) fn conv1d<A: Conv1d>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}

/// A signal at half or twice its rate, each channel filtered alone.
#[inline(always)]
pub(crate) fn interpolate<Out, A: Interpolate<Out>>(device: &mut Device, args: A) -> Out {
    args.execute(device)
}

/// The phases of `phased` as consecutive rows of `output`.
#[inline(always)]
pub(crate) fn unfold<Out: AxisName, const STRIDE: usize, S: Extent, U: Extent, X: M>(
    device: &mut Device,
    (phased, output): (
        &Frames<f32, Phased<Out, STRIDE>, S, X>,
        &mut Frames<f32, Out, U, X>,
    ),
) {
    let rows: HbmTensorView<'_, f32, X, m![Stereo, { transpose::Scaled<S, STRIDE> }, Out]> =
        view::relabel(phased.view());
    let rows = U::within(rows, LEAD * STRIDE);
    contramap::<_, { Transport::Tdma }, (), _>(device, (rows, U::interior(output)));
}

#[cfg(test)]
pub(crate) mod tests {
    use super::frames;
    use super::frames::{Extent, FrameRows, Frames, LEAD, Pads, Span, Stereo};
    use crate::tensor::Chip;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    /// Pseudo-random values in `[-1, 1)`.
    impl Case {
        pub(crate) fn random(count: usize, mut state: u64) -> Vec<f32> {
            (0..count)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                })
                .collect()
        }

        fn bf(values: Vec<f32>) -> Vec<f32> {
            values
                .into_iter()
                .map(|v| bf16::from_f32(v).to_f32())
                .collect()
        }

        /// A stereo signal as a frame of `rows` rows, every padding row zero.
        pub(crate) fn frame(
            samples: usize,
            channels: usize,
            rows: usize,
            values: &[f32],
        ) -> Vec<f32> {
            let mut frame = vec![0.0; 2 * rows * channels];
            for b in 0..2 {
                for t in 0..samples {
                    let (to, from) = (
                        (b * rows + LEAD + t) * channels,
                        (b * samples + t) * channels,
                    );
                    frame[to..to + channels].copy_from_slice(&values[from..from + channels]);
                }
            }
            frame
        }
    }
    /// Random BF16 signal, weights and FP32 bias of a convolution.
    pub(crate) struct Case {
        pub(crate) signal: Vec<f32>,
        pub(crate) weights: Vec<f32>,
        pub(crate) bias: Vec<f32>,
    }

    impl Case {
        pub(crate) fn new(samples: usize, cin: usize, cout: usize, taps: usize) -> Self {
            let scale = 1.0 / ((cin * taps) as f32).sqrt();
            Self {
                signal: Self::bf(Self::random(2 * samples * cin, 7)),
                weights: Self::bf(
                    Self::random(cout * taps * cin, 11)
                        .into_iter()
                        .map(|v| v * scale)
                        .collect(),
                ),
                bias: Self::random(cout, 13),
            }
        }
    }

    /// The case uploaded as the device convolution reads it.
    impl Case {
        async fn upload<In: AxisName, Out: AxisName, Tap: AxisName, S: Extent>(
            device: &mut Device,
            case: &Case,
            samples: usize,
        ) -> (
            Frames<bf16, In, S>,
            HbmTensor<bf16, Chip, m![Out, Tap, In]>,
            HbmTensor<f32, Chip, m![Out]>,
        ) {
            let rows = LEAD + S::SIZE + LEAD;
            let input = HostTensor::<bf16, m![Stereo, { FrameRows<S> }, In]>::from_vec(
                Self::frame(samples, In::SIZE, rows, &case.signal)
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            )
            .to_hbm::<Chip, m![Stereo, { FrameRows<S> }, In]>(&mut device.pdma)
            .await
            .unwrap();
            let weight = HostTensor::<bf16, m![Out, Tap, In]>::from_vec(
                case.weights
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            )
            .to_hbm::<Chip, m![Out, Tap, In]>(&mut device.pdma)
            .await
            .unwrap();
            let bias = HostTensor::<f32, m![Out]>::from_vec(case.bias.clone())
                .to_hbm::<Chip, m![Out]>(&mut device.pdma)
                .await
                .unwrap();
            (input, weight, bias)
        }

        /// The device result against the definition with zeros outside the signal, on every
        /// `stride`-th output row and the last; padding rows must be zero.
        fn check<In: AxisName, Out: AxisName, Tap: AxisName, const DILATION: usize, S: Extent>(
            case: &Case,
            actual: &[f32],
            samples: usize,
            stride: usize,
        ) {
            Self::check_rows::<In, Out, Tap, DILATION, S>(case, actual, samples, stride, true);
        }

        fn check_rows<
            In: AxisName,
            Out: AxisName,
            Tap: AxisName,
            const DILATION: usize,
            S: Extent,
        >(
            case: &Case,
            actual: &[f32],
            samples: usize,
            stride: usize,
            pads: bool,
        ) {
            let (cin, cout, taps) = (In::SIZE, Out::SIZE, Tap::SIZE);
            let pad = (taps - 1) * DILATION / 2;
            let rows = LEAD + S::SIZE + LEAD;
            let mut worst = 0.0f64;
            for b in 0..2 {
                for t in (0..samples).step_by(stride).chain([samples - 1]) {
                    for o in 0..cout {
                        let mut want = f64::from(case.bias[o]);
                        for k in 0..taps {
                            let s = (t + k * DILATION) as isize - pad as isize;
                            if (0..samples as isize).contains(&s) {
                                let x = &case.signal[(b * samples + s as usize) * cin..][..cin];
                                let w = &case.weights[(o * taps + k) * cin..][..cin];
                                want += x
                                    .iter()
                                    .zip(w)
                                    .map(|(x, w)| f64::from(*x) * f64::from(*w))
                                    .sum::<f64>();
                            }
                        }
                        let got = f64::from(actual[(b * rows + LEAD + t) * cout + o]);
                        let error = (got - want).abs() / want.abs().max(1.0);
                        worst = worst.max(error);
                        assert!(
                            error <= 1e-4,
                            "stereo {b} row {t} channel {o}: {got} vs {want}"
                        );
                    }
                }
                for t in (0..LEAD)
                    .chain(LEAD + samples..LEAD + samples + LEAD)
                    .filter(|_| pads)
                {
                    for o in 0..cout {
                        assert_eq!(actual[(b * rows + t) * cout + o], 0.0, "padding row {t}");
                    }
                }
            }
            eprintln!("conv {cin}->{cout} k{taps} d{DILATION} worst relative error {worst:e}");
        }
    }
    mod narrow {
        use super::super::conv1d;
        use super::*;
        use crate::tests::DEVICE;
        type Rows = Span<4000, 16, 3990>;
        axes![In = 8, Out = 8, Tap = 11];

        #[device(chip = 1)]
        fn convolution(
            device: &mut Device,
            input: &Frames<bf16, In, Rows>,
            weight: &HbmTensor<bf16, Chip, m![Out, Tap, In]>,
            bias: &HbmTensor<f32, Chip, m![Out]>,
        ) -> Frames<f32, Out, Rows> {
            let mut output = conv1d(&mut *device, (input, 5, weight, bias));
            frames::Zero::fill(&mut *device, &mut output, 4000);
            output
        }

        /// Eleven taps at dilation five over eight channels: one slice a block of rows.
        #[tokio::test(flavor = "current_thread")]
        async fn dilated_convolution_matches_definition() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(convolution.topology());
            let case = Case::new(4000, In::SIZE, Out::SIZE, Tap::SIZE);
            let (input, weight, bias) =
                Case::upload::<In, Out, Tap, Rows>(&mut device, &case, 4000).await;
            let output = launch(convolution, (&mut device, &input, &weight, &bias))
                .await
                .unwrap();
            let actual = output
                .to_host::<m![Stereo, { FrameRows<Rows> }, Out]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            Case::check::<In, Out, Tap, 5, Rows>(&case, &actual, 4000, 1);
        }
    }

    mod split {
        use super::super::conv1d;
        use super::*;
        use crate::tests::DEVICE;
        type Rows = Span<1040, 8, 1035>;
        axes![In = 512, Out = 512, Tap = 11];

        #[device(chip = 1)]
        fn convolution(
            device: &mut Device,
            input: &Frames<bf16, In, Rows>,
            weight: &HbmTensor<bf16, Chip, m![Out, Tap, In]>,
            bias: &HbmTensor<f32, Chip, m![Out]>,
        ) -> Frames<f32, Out, Rows> {
            let mut output = conv1d(&mut *device, (input, 5, weight, bias));
            frames::Zero::fill(&mut *device, &mut output, 1035);
            output
        }

        /// Eleven taps at dilation five over 512 channels: input parts reduce across slices and
        /// the rows are written on every output block's slices.
        #[tokio::test(flavor = "current_thread")]
        async fn split_convolution_matches_definition() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(convolution.topology());
            let case = Case::new(1035, In::SIZE, Out::SIZE, Tap::SIZE);
            let (input, weight, bias) =
                Case::upload::<In, Out, Tap, Rows>(&mut device, &case, 1035).await;
            let output = launch(convolution, (&mut device, &input, &weight, &bias))
                .await
                .unwrap();
            let actual = output
                .to_host::<m![Stereo, { FrameRows<Rows> }, Out]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            Case::check::<In, Out, Tap, 5, Rows>(&case, &actual, 1035, 37);
        }
    }

    mod wide {
        use super::super::conv1d;
        use super::*;
        use crate::tests::DEVICE;
        type Rows = Span<208, 8, 207>;
        axes![In = 1024, Out = 2560, Tap = 3];

        #[device(chip = 1)]
        fn single(
            device: &mut Device,
            input: &Frames<f32, In, Rows>,
            weight: &HbmTensor<bf16, Chip, m![Out, Tap, In]>,
            bias: &HbmTensor<f32, Chip, m![Out]>,
        ) -> Frames<f32, Out, Rows> {
            conv1d(device, (input, 1, weight, bias))
        }

        #[device(chip = 1)]
        fn half(
            device: &mut Device,
            input: &Frames<bf16, In, Rows>,
            weight: &HbmTensor<bf16, Chip, m![Out, Tap, In]>,
            bias: &HbmTensor<f32, Chip, m![Out]>,
        ) -> Frames<f32, Out, Rows> {
            conv1d(device, (input, 1, weight, bias))
        }

        /// 1024 input channels in 64 parts and 2560 outputs in four blocks of two slabs, every row
        /// on one slice group: FP32 input.
        #[tokio::test(flavor = "current_thread")]
        async fn wide_single_convolution_matches_definition() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(single.topology());
            let case = Case::new(207, In::SIZE, Out::SIZE, Tap::SIZE);
            let (_, weight, bias) =
                Case::upload::<In, Out, Tap, Rows>(&mut device, &case, 207).await;
            let rows = LEAD + Rows::SIZE + LEAD;
            let input = HostTensor::<f32, m![Stereo, { FrameRows<Rows> }, In]>::from_vec(
                Case::frame(207, In::SIZE, rows, &case.signal),
            )
            .to_hbm::<Chip, m![Stereo, { FrameRows<Rows> }, In]>(&mut device.pdma)
            .await
            .unwrap();
            let output = launch(single, (&mut device, &input, &weight, &bias))
                .await
                .unwrap();
            let actual = output
                .to_host::<m![Stereo, { FrameRows<Rows> }, Out]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            Case::check_rows::<In, Out, Tap, 1, Rows>(&case, &actual, 207, 23, false);
        }

        /// The same with BF16 input.
        #[tokio::test(flavor = "current_thread")]
        async fn wide_half_convolution_matches_definition() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(half.topology());
            let case = Case::new(207, In::SIZE, Out::SIZE, Tap::SIZE);
            let (input, weight, bias) =
                Case::upload::<In, Out, Tap, Rows>(&mut device, &case, 207).await;
            let output = launch(half, (&mut device, &input, &weight, &bias))
                .await
                .unwrap();
            let actual = output
                .to_host::<m![Stereo, { FrameRows<Rows> }, Out]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            Case::check_rows::<In, Out, Tap, 1, Rows>(&case, &actual, 207, 23, false);
        }
    }
}
