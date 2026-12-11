//! Elementwise functions over bounded device-memory windows: FP32 arithmetic, rounded once to the
//! source element type.

use crate::load::Load;
use crate::ops::normalization::Chunk;
use crate::schedule::algebra::Context;
use crate::specialize::pointwise;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub mod abs;
pub mod activation;
pub mod add;
mod arithmetic;
pub mod cast;
pub mod clamp;
pub mod gated;
pub mod guidance;
pub mod multiply;
mod prefix;
pub mod rescale;
pub mod snake;
pub mod softplus;
pub mod subtract;
pub mod sum;

/// `silu(gate) * up` of rows packed as their gate features followed by their up features.
#[derive(Clone, Copy, Default, DeviceSend, Load, Residency)]
pub struct SwiGlu;

/// Flattened logical element count, independent of the input's named axes.
#[derive(Clone, Debug)]
pub(crate) struct Flat<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Flat<S> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = S::SIZE;
}

/// The flattened elements, a single one padded to a vector of eight.
#[derive(Clone, Debug)]
pub(crate) struct Vector<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Vector<S> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = if S::SIZE == 1 { 8 } else { S::SIZE };
}

/// Elements per slice, an eight-element multiple.
#[derive(Clone, Debug)]
pub struct Part<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Part<S> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = pointwise::part(S::SIZE);
}

/// One transfer window covering equal slices and dividing the flattened input.
#[derive(Clone, Debug)]
pub struct Window<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Window<S> {
    const NAME: Ident = Ident::new("Window");
    const SIZE: usize = pointwise::window(S::SIZE);
}

type Width<S> = Symbol<Vector<S>>;
type Extent<S> = Symbol<Window<Width<S>>>;
type Segment<S> = Symbol<Part<Width<S>>>;
type Batch<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 # ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
type BatchMut<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 #{!} ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
type Slices<S> = m![{ Width<S> } % ({ Extent<S> }) / ({ Segment<S> }) # 256];
type Elements<S> = m![{ Width<S> } % ({ Segment<S> })];
type Rows<D, S, Chips = m![1]> = DmTensor<D, Chips, m![1 # 2], Slices<S>, Elements<S>>;
type Registers<S, Chips = m![1]> = VrfTensor<f32, Chips, m![1 # 2], Slices<S>, Elements<S>>;

#[derive(Clone, Debug)]
pub(crate) struct DualSpan<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for DualSpan<S> {
    const NAME: Ident = Ident::new("DualSpan");
    const SIZE: usize =
        if S::SIZE >= 512 * 8 && S::SIZE <= 512 * 1024 && S::SIZE.is_multiple_of(512 * 8) {
            S::SIZE
        } else {
            Window::<Width<S>>::SIZE
        };
}

#[derive(Clone, Debug)]
pub(crate) struct DualChunk<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for DualChunk<S> {
    const NAME: Ident = Ident::new("DualChunk");
    const SIZE: usize =
        if S::SIZE >= 512 * 8 && S::SIZE <= 512 * 1024 && S::SIZE.is_multiple_of(512 * 8) {
            S::SIZE / 512
        } else {
            Part::<Width<S>>::SIZE
        };
}

#[derive(Clone, Debug)]
pub(crate) struct DualHalf<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for DualHalf<S> {
    const NAME: Ident = Ident::new("DualHalf");
    const SIZE: usize =
        if S::SIZE >= 512 * 8 && S::SIZE <= 512 * 1024 && S::SIZE.is_multiple_of(512 * 8) {
            S::SIZE / 2
        } else {
            Window::<Width<S>>::SIZE
        };
}

type Ds<S> = Symbol<DualSpan<S>>;
type Dc<S> = Symbol<DualChunk<S>>;
type Dh<S> = Symbol<DualHalf<S>>;
type DualTile<S> = m![
    { Width<S> } / ({ Ds<S> }) = 1 # ({ Width<S> } / ({ Ds<S> })),
    { Width<S> } % ({ Ds<S> })
];
type DualTileMut<S> = m![
    { Width<S> } / ({ Ds<S> }) = 1 #{!} ({ Width<S> } / ({ Ds<S> })),
    { Width<S> } % ({ Ds<S> })
];
type DualRows<D, S, Chips> = DmTensor<
    D,
    Chips,
    m![{ Width<S> } % ({ Ds<S> }) / ({ Dh<S> }) # 2],
    m![{ Width<S> } % ({ Dh<S> }) / ({ Dc<S> }) # 256],
    m![{ Width<S> } % ({ Dc<S> })],
>;
type DualRegisters<S, Chips> = VrfTensor<
    f32,
    Chips,
    m![{ Width<S> } % ({ Ds<S> }) / ({ Dh<S> }) # 2],
    m![{ Width<S> } % ({ Dh<S> }) / ({ Dc<S> }) # 256],
    m![{ Width<S> } % ({ Dc<S> })],
>;

#[derive(Clone, Debug)]
pub(crate) struct DualWindow<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for DualWindow<S> {
    const NAME: Ident = Ident::new("DualWindow");
    const SIZE: usize = {
        let w = Window::<S>::SIZE;
        if S::SIZE >= w * 2 && (S::SIZE / w).is_multiple_of(2) {
            w * 2
        } else {
            w
        }
    };
}

type DualExtent<S> = Symbol<DualWindow<Width<S>>>;
type DualBatch<S> = m![
    { Width<S> } / ({ DualExtent<S> }) = 1 # ({ Width<S> } / ({ DualExtent<S> })),
    { Width<S> } % ({ DualExtent<S> })
];
type DualBatchMut<S> = m![
    { Width<S> } / ({ DualExtent<S> }) = 1 #{!} ({ Width<S> } / ({ DualExtent<S> })),
    { Width<S> } % ({ DualExtent<S> })
];
type DualCluster<S> = m![{ Width<S> } % ({ DualExtent<S> }) / ({ Extent<S> }) # 2];
type DualWindowRows<D, S, Chips = m![1]> =
    DmTensor<D, Chips, DualCluster<S>, Slices<S>, Elements<S>>;
type DualWindowRegisters<S, Chips = m![1]> =
    VrfTensor<f32, Chips, DualCluster<S>, Slices<S>, Elements<S>>;

/// Scalars widened to FP32 for arithmetic and converted back at the window boundary.
pub(crate) trait Float: MaterializableScalar + FetchCast<f32> {
    fn commit_dm<const U: Tu, Chips: M, Cluster: M, Slice: M, Width: AxisName>(
        stream: VectorFinalTensor<'_, U, f32, Chips, Cluster, Slice, m![Width / 8], m![Width % 8]>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, m![Width]>;

    fn narrow_on<const U: Tu, S: M + 'static, Chips: M>(
        tu: &mut TuContext<U>,
        input: Rows<f32, S, Chips>,
    ) -> Rows<Self, S, Chips>;

    fn narrow<S: M + 'static, Chips: M>(
        device: &mut Device,
        input: Rows<f32, S, Chips>,
    ) -> Rows<Self, S, Chips> {
        Self::narrow_on(&mut device.main, input)
    }

    fn narrow_dual<S: M + 'static, Chips: M>(
        device: &mut Device,
        input: DualRows<f32, S, Chips>,
    ) -> DualRows<Self, S, Chips>;

    fn combine_dual<S: M + 'static, const MULTIPLY: bool, Chips: M>(
        device: &mut Device,
        lhs: &DualWindowRows<Self, S, Chips>,
        rhs: &DualWindowRows<Self, S, Chips>,
    ) -> DualWindowRows<Self, S, Chips>;
}

impl Float for f32 {
    fn commit_dm<const U: Tu, Chips: M, Cluster: M, Slice: M, Width: AxisName>(
        stream: VectorFinalTensor<'_, U, f32, Chips, Cluster, Slice, m![Width / 8], m![Width % 8]>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, m![Width]> {
        stream.commit_trim::<m![Width % 8]>().commit()
    }

    fn narrow_on<const U: Tu, S: M + 'static, Chips: M>(
        _: &mut TuContext<U>,
        input: Rows<f32, S, Chips>,
    ) -> Rows<Self, S, Chips> {
        input
    }

    fn narrow_dual<S: M + 'static, Chips: M>(
        _: &mut Device,
        input: DualRows<f32, S, Chips>,
    ) -> DualRows<Self, S, Chips> {
        input
    }

    fn combine_dual<S: M + 'static, const MULTIPLY: bool, Chips: M>(
        device: &mut Device,
        lhs: &DualWindowRows<Self, S, Chips>,
        rhs: &DualWindowRows<Self, S, Chips>,
    ) -> DualWindowRows<Self, S, Chips> {
        let rhs: DualWindowRegisters<S, Chips> = device
            .sub
            .begin(rhs.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .to_vrf();
        device
            .main
            .begin(lhs.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
            .vector_fp_binary(
                if MULTIPLY {
                    FpBinaryOp::MulF(FpMulAlu::Mul0)
                } else {
                    FpBinaryOp::AddF
                },
                &rhs,
            )
            .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit()
    }
}

impl Float for bf16 {
    fn commit_dm<const U: Tu, Chips: M, Cluster: M, Slice: M, Width: AxisName>(
        stream: VectorFinalTensor<'_, U, f32, Chips, Cluster, Slice, m![Width / 8], m![Width % 8]>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, m![Width]> {
        stream
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit()
    }

    fn narrow_on<const U: Tu, S: M + 'static, Chips: M>(
        tu: &mut TuContext<U>,
        input: Rows<f32, S, Chips>,
    ) -> Rows<Self, S, Chips> {
        tu.begin(input.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .cast::<bf16, m![{ Width<S> } % 8 # 16]>()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit()
    }

    fn narrow_dual<S: M + 'static, Chips: M>(
        device: &mut Device,
        input: DualRows<f32, S, Chips>,
    ) -> DualRows<Self, S, Chips> {
        device
            .main
            .begin(input.view())
            .fetch::<m![{ Width<S> } % ({ Dc<S> }) / 8], m![{ Width<S> } % 8]>()
            .collect::<m![{ Width<S> } % ({ Dc<S> }) / 8], m![{ Width<S> } % 8]>()
            .cast::<bf16, m![{ Width<S> } % 8 # 16]>()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit()
    }

    fn combine_dual<S: M + 'static, const MULTIPLY: bool, Chips: M>(
        device: &mut Device,
        lhs: &DualWindowRows<Self, S, Chips>,
        rhs: &DualWindowRows<Self, S, Chips>,
    ) -> DualWindowRows<Self, S, Chips> {
        let rhs: DualWindowRegisters<S, Chips> = device
            .sub
            .begin(rhs.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .to_vrf();
        device
            .main
            .begin(lhs.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
            .vector_fp_binary(
                if MULTIPLY {
                    FpBinaryOp::MulF(FpMulAlu::Mul0)
                } else {
                    FpBinaryOp::AddF
                },
                &rhs,
            )
            .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_final()
            .cast::<bf16, m![{ Width<S> } % 8 # 16]>()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit()
    }
}

impl<S: M + 'static> Window<S> {
    /// `input` through `formula` window by window on `Main`, computed in FP32 in DM and rounded
    /// once to `D` on its way back; a single element pads to a vector of eight.
    pub(in crate::ops) fn map<D: Float, Chips: M>(
        device: &mut Device,
        input: &HbmTensor<D, Chips, S>,
        formula: impl Fn(&mut Device, Rows<D, S, Chips>) -> Rows<f32, S, Chips>,
    ) -> HbmTensor<D, Chips, S> {
        Self::map_on::<{ Context::Main }, D, Chips>(device, input, formula)
    }

    /// `input` through `formula` window by window on `CONTEXT` (`Main` or `Sub`), rounded once.
    pub(in crate::ops) fn map_on<const CONTEXT: Context, D: Float, Chips: M>(
        device: &mut Device,
        input: &HbmTensor<D, Chips, S>,
        formula: impl Fn(&mut Device, Rows<D, S, Chips>) -> Rows<f32, S, Chips>,
    ) -> HbmTensor<D, Chips, S> {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "pointwise window maps execute on Main or Sub"
            );
        }
        let narrow = |device: &mut Device, output: Rows<f32, S, Chips>| {
            if const { matches!(CONTEXT, Context::Sub) } {
                D::narrow_on(&mut device.sub, output)
            } else {
                D::narrow_on(&mut device.main, output)
            }
        };
        if const { S::SIZE == 1 } {
            // Padded to a part (eight cells here) rather than to 8: this branch is instantiated for
            // every `S`, and the reshape below asserts equal sizes for each.
            type Padded<S> = m![{ Symbol<Flat<S>> } = 1 # ({ Segment<S> })];
            // SAFETY: flattening preserves the contiguous element order.
            let input = unsafe { input.view().reshape::<Chips, m![{ Symbol<Flat<S>> }]>() };
            let input: DmTensor<D, Chips, m![1 # 2], m![1 # 256], Padded<S>> =
                input.pad::<Padded<S>>().to_dm(&mut device.tdma);
            // SAFETY: both mappings cover the same eight contiguous cells; only lane 0 reaches HBM.
            let input: Rows<D, S, Chips> = unsafe { input.reshape() };
            let mut result = HbmTensor::<D, Chips, m![{ Symbol<Flat<S>> }]>::new();
            let output = formula(&mut *device, input);
            narrow(&mut *device, output)
                .view()
                .tile::<m![{ Width<S> }], 1, m![{ Width<S> } = 1 # 8]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    result
                        .view_mut()
                        .tile::<m![{ Symbol<Flat<S>> }], 1, m![{ Symbol<Flat<S>> } = 1]>(0),
                );
            // SAFETY: flattening preserves the contiguous element order.
            return unsafe { result.reshape() };
        }

        let mut result = HbmTensor::<D, Chips, m![{ Symbol<Flat<S>> }]>::new();
        for index in 0..S::SIZE / Window::<Width<S>>::SIZE {
            let input: Rows<D, S, Chips> =
                unsafe { input.view().reshape::<Chips, m![{ Symbol<Flat<S>> }]>() }
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                    .to_dm(&mut device.tdma);
            let output = formula(&mut *device, input);
            narrow(&mut *device, output).view().to_hbm_view(
                &mut device.tdma,
                result
                    .view_mut()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
            );
        }
        // SAFETY: flattening preserves the contiguous element order.
        unsafe { result.reshape() }
    }

    /// Each window's values in FP32, and the same values narrowed to four lanes, on `tu`.
    fn stream_on<'l, const U: Tu, D: Float, Chips: M>(
        tu: &'l mut TuContext<U>,
        input: &'l Rows<D, S, Chips>,
    ) -> VectorNarrowTensor<
        'l,
        U,
        f32,
        Chips,
        m![1 # 2],
        Slices<S>,
        m![{ Width<S> } % ({ Segment<S> }) / 4],
        m![{ Width<S> } % 4],
        Fresh,
        { stage::VeOrder::IntraFirst },
    > {
        tu.begin(input.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
    }

    /// Each window's values in FP32, and the same values narrowed to four lanes, as the stream a
    /// formula computes in.
    fn stream<'l, D: Float, Chips: M>(
        main: &'l mut TuContext<{ Tu::Main }>,
        input: &'l Rows<D, S, Chips>,
    ) -> VectorNarrowTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        m![1 # 2],
        Slices<S>,
        m![{ Width<S> } % ({ Segment<S> }) / 4],
        m![{ Width<S> } % 4],
        Fresh,
        { stage::VeOrder::IntraFirst },
    > {
        Self::stream_on(main, input)
    }
}

impl<S: M + 'static> Window<S> {
    pub(in crate::ops) fn combine_on<
        const CONTEXT: Context,
        D: Float,
        const MULTIPLY: bool,
        Chips: M,
    >(
        device: &mut Device,
        lhs: &HbmTensor<D, Chips, S>,
        rhs: &HbmTensor<D, Chips, S>,
    ) -> HbmTensor<D, Chips, S> {
        const {
            assert!(
                matches!(
                    CONTEXT,
                    Context::Main | Context::Sub | Context::Tdma | Context::Pdma
                ),
                "pointwise combine executes on Main, Sub, Tdma, or Pdma"
            );
        }
        if const { S::SIZE >= 512 * 8 && S::SIZE <= 512 * 1024 && S::SIZE.is_multiple_of(512 * 8) }
        {
            // SAFETY: flattening preserves contiguous element order in HBM.
            let l_dm: DualRows<D, S, Chips> =
                unsafe { lhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                    .tile::<m![{ Width<S> } / ({ Ds<S> })], 1, DualTile<S>>(0)
                    .to_dm(&mut device.tdma);
            // SAFETY: flattening preserves contiguous element order in HBM.
            let r_dm: DualRows<D, S, Chips> =
                unsafe { rhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                    .tile::<m![{ Width<S> } / ({ Ds<S> })], 1, DualTile<S>>(0)
                    .to_dm(&mut device.tdma);
            let mut flat = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
            let narrowed: DualRows<D, S, Chips> = if const { matches!(CONTEXT, Context::Sub) } {
                if const { MULTIPLY } {
                    multiply::Multiply::dm_on(&mut device.sub, (l_dm.view(), r_dm.view()))
                } else {
                    add::Add::dm_on(&mut device.sub, (l_dm.view(), r_dm.view()))
                }
            } else {
                let r_vrf: DualRegisters<S, Chips> = device
                    .sub
                    .begin(r_dm.view())
                    .fetch::<m![{ Width<S> } % ({ Dc<S> }) / 8], m![{ Width<S> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Width<S> } % ({ Dc<S> }) / 8], m![{ Width<S> } % 8]>()
                    .to_vrf();
                let output: DualRows<f32, S, Chips> = device
                        .main
                        .begin(l_dm.view())
                        .fetch::<m![{ Width<S> } % ({ Dc<S> }) / 8], m![{ Width<S> } % 8]>()
                        .fetch_cast::<f32>()
                        .collect::<m![{ Width<S> } % ({ Dc<S> }) / 8], m![{ Width<S> } % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![{ Width<S> } % ({ Dc<S> }) / 4],
                            m![{ Width<S> } % 4],
                        >()
                        .vector_fp_binary(
                            if MULTIPLY {
                                FpBinaryOp::MulF(FpMulAlu::Mul0)
                            } else {
                                FpBinaryOp::AddF
                            },
                            &r_vrf,
                        )
                        .vector_widen_concat::<
                            m![{ Width<S> } % ({ Dc<S> }) / 8],
                            m![{ Width<S> } % 8],
                        >()
                        .vector_final()
                        .commit_trim::<m![{ Width<S> } % 8]>()
                        .commit();
                D::narrow_dual(device, output)
            };
            narrowed.view().to_hbm_view(
                &mut device.tdma,
                flat.view_mut()
                    .tile::<m![{ Width<S> } / ({ Ds<S> })], 1, DualTileMut<S>>(0),
            );
            // SAFETY: flattening inverse restores logical shape `S`.
            return unsafe { flat.reshape() };
        }
        let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
        if const {
            S::SIZE > 1
                && (S::SIZE / Window::<S>::SIZE) >= 2
                && (S::SIZE / Window::<S>::SIZE).is_multiple_of(2)
        } {
            let dual_wins = S::SIZE / DualWindow::<Width<S>>::SIZE;
            let load_pair = |device: &mut Device,
                             idx: usize,
                             l_dst: &mut DualWindowRows<D, S, Chips>,
                             r_dst: &mut DualWindowRows<D, S, Chips>| {
                // SAFETY: flattening preserves contiguous element order.
                unsafe { lhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                    .tile::<m![{ Width<S> } / ({ DualExtent<S> })], 1, DualBatch<S>>(idx)
                    .to_dm_view(&mut device.tdma, l_dst.view_mut());
                // SAFETY: flattening preserves contiguous element order.
                unsafe { rhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                    .tile::<m![{ Width<S> } / ({ DualExtent<S> })], 1, DualBatch<S>>(idx)
                    .to_dm_view(&mut device.tdma, r_dst.view_mut());
            };
            let mut store_win = |device: &mut Device,
                                 out: &DualWindowRows<D, S, Chips>,
                                 idx: usize| {
                out.view().to_hbm_view(
                    &mut device.tdma,
                    result
                        .view_mut()
                        .tile::<m![{ Width<S> } / ({ DualExtent<S> })], 1, DualBatchMut<S>>(idx),
                );
            };
            let (mut la, mut ra): (DualWindowRows<D, S, Chips>, DualWindowRows<D, S, Chips>) =
                (DmTensor::new(), DmTensor::new());
            load_pair(device, 0, &mut la, &mut ra);
            if const { S::SIZE / DualWindow::<Width<S>>::SIZE == 1 } {
                let out = D::combine_dual::<S, MULTIPLY, Chips>(device, &la, &ra);
                store_win(device, &out, 0);
            } else {
                let (mut lb, mut rb): (DualWindowRows<D, S, Chips>, DualWindowRows<D, S, Chips>) =
                    (DmTensor::new(), DmTensor::new());
                load_pair(device, 1, &mut lb, &mut rb);
                for pair in 0..dual_wins / 2 {
                    let at = 2 * pair;
                    let out_a = D::combine_dual::<S, MULTIPLY, Chips>(device, &la, &ra);
                    if at + 2 < dual_wins {
                        load_pair(device, at + 2, &mut la, &mut ra);
                    }
                    store_win(device, &out_a, at);
                    let out_b = D::combine_dual::<S, MULTIPLY, Chips>(device, &lb, &rb);
                    if at + 3 < dual_wins {
                        load_pair(device, at + 3, &mut lb, &mut rb);
                    }
                    store_win(device, &out_b, at + 1);
                }
                if const { (S::SIZE / DualWindow::<Width<S>>::SIZE) % 2 == 1 } {
                    let out = D::combine_dual::<S, MULTIPLY, Chips>(device, &la, &ra);
                    store_win(device, &out, dual_wins - 1);
                }
            }
            // SAFETY: flattening preserves the contiguous element order.
            return unsafe { result.reshape() };
        }
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let lhs: Rows<D, S, Chips> = unsafe { lhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                .to_dm(&mut device.tdma);
            let rhs: Rows<D, S, Chips> = unsafe { rhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                .to_dm(&mut device.tdma);
            let narrowed: Rows<D, S, Chips> = if const { matches!(CONTEXT, Context::Sub) } {
                if const { MULTIPLY } {
                    multiply::Multiply::dm_on(&mut device.sub, (lhs.view(), rhs.view()))
                } else {
                    add::Add::dm_on(&mut device.sub, (lhs.view(), rhs.view()))
                }
            } else {
                let rhs: Registers<S, Chips> = device
                    .sub
                    .begin(rhs.view())
                    .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                    .to_vrf();
                let output: Rows<f32, S, Chips> = device
                        .main
                        .begin(lhs.view())
                        .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                        .fetch_cast::<f32>()
                        .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![{ Width<S> } % ({ Segment<S> }) / 4],
                            m![{ Width<S> } % 4],
                        >()
                        .vector_fp_binary(
                            if MULTIPLY {
                                FpBinaryOp::MulF(FpMulAlu::Mul0)
                            } else {
                                FpBinaryOp::AddF
                            },
                            &rhs,
                        )
                        .vector_widen_concat::<
                            m![{ Width<S> } % ({ Segment<S> }) / 8],
                            m![{ Width<S> } % 8],
                        >()
                        .vector_final()
                        .commit_trim::<m![{ Width<S> } % 8]>()
                        .commit();
                D::narrow(device, output)
            };
            narrowed.view().to_hbm_view(
                &mut device.tdma,
                result
                    .view_mut()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
            );
        }
        // SAFETY: flattening preserves the contiguous element order.
        unsafe { result.reshape() }
    }
}

/// One feature-slice tile of every row: its time and packet axes.
pub(super) type SpreadTime<W, R> = m![R, W % ({ Symbol<Chunk<W>> }) / 8];
pub(super) type SpreadPacket<W> = m![W % 8];

#[cfg(test)]
mod tests {
    use super::{activation::Silu, add::Add, multiply::Multiply};
    use crate::Op;
    use crate::ops::normalization::tests::random;
    use crate::ops::{index::scatter::Store, normalization::Spread};
    use crate::tensor;
    use crate::tensor::axis::Rows;
    use crate::tensor::live::tests::origins;
    use crate::tensor::scalar::Value;
    use crate::tensor::{axis::Sixteen, live::Live};
    use crate::tests::DEVICE;
    use furiosa_opt_std::{prelude::*, runtime::launch};

    type Envelope = Rows<8>;
    type Row = m![Features];
    axes![Features = 4096];

    #[device(chip = 1)]
    fn gated_rows(
        device: &mut Device,
        (gate, up): (
            &HbmTensor<bf16, m![1], m![Envelope, Features]>,
            &HbmTensor<bf16, m![1], m![Envelope, Features]>,
        ),
        live: &Value,
    ) -> HbmTensor<bf16, m![1], m![Envelope, Features]> {
        let tiles = Live::<(), Envelope>::read(live);
        let gate: Live<Spread<Features, Envelope>, Envelope> =
            tiles.with(gate.to_dm(&mut device.tdma));
        let up: Live<Spread<Features, Envelope>, Envelope> = tiles.with(up.to_dm(&mut device.tdma));
        let active = Silu.forward(&mut *device, &gate);
        let product = Multiply.forward(&mut *device, (&active, &up));
        Store.forward(device, &product)
    }

    #[device(chip = 1)]
    fn gated_row(
        device: &mut Device,
        (gate, up): (&HbmTensor<bf16, m![1], Row>, &HbmTensor<bf16, m![1], Row>),
    ) -> HbmTensor<bf16, m![1], Row> {
        let active = crate::Module::forward(&Silu, &mut *device, (), &mut (), gate);
        crate::Module::forward(&Multiply, device, (), &mut (), (&active, up))
    }

    /// A call's live rows in feature slices pass the activation and product exactly as each row
    /// alone passes them.
    #[tokio::test(flavor = "current_thread")]
    async fn gates_rows_as_alone() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gated_rows.topology());
        let values = |seed| random(8 * 4096, seed);
        let (gates, ups) = (values(3), values(5));
        async fn upload<E: M>(device: &mut Device, values: &[bf16]) -> HbmTensor<bf16, m![1], E> {
            HostTensor::<bf16, E>::from_vec(values.iter().map(|v| bf16::from_f32(v.to_f32() * 4.0)))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap()
        }
        let gate = upload::<m![Envelope, Features]>(&mut device, &gates).await;
        let up = upload::<m![Envelope, Features]>(&mut device, &ups).await;
        let live = tensor::live::tests::count(5)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let rows = launch(gated_rows, (&mut device, (&gate, &up), &live))
            .await
            .unwrap()
            .to_host::<m![Envelope, Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for row in 0..5 {
            let gate = upload::<Row>(&mut device, &gates[row * 4096..][..4096]).await;
            let up = upload::<Row>(&mut device, &ups[row * 4096..][..4096]).await;
            let alone = launch(gated_row, (&mut device, (&gate, &up)))
                .await
                .unwrap()
                .to_host::<Row>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(bits(&rows[row * 4096..][..4096]), bits(&alone), "row {row}");
        }
    }

    #[device(chip = 1)]
    fn summed_origin_rows(
        device: &mut Device,
        (gate, up): (
            &HbmTensor<bf16, m![1], m![Sixteen, Features]>,
            &HbmTensor<bf16, m![1], m![Sixteen, Features]>,
        ),
        (start, rows): (&Value, &Value),
    ) -> HbmTensor<bf16, m![1], m![Sixteen, Features]> {
        let live = Live::<(), Sixteen>::all()
            .subrange(start.extent::<m![Sixteen]>(), rows.extent::<m![Sixteen]>());
        let gate: Live<Spread<Features, Sixteen>, Sixteen> =
            live.with(gate.to_dm(&mut device.tdma));
        let up: Live<Spread<Features, Sixteen>, Sixteen> = live.with(up.to_dm(&mut device.tdma));
        let active = Silu.forward(&mut *device, &gate);
        let product = Multiply.forward(&mut *device, (&active, &up));
        let sum = Add.forward(&mut *device, (&product, &up));
        Store.forward(device, &sum)
    }

    #[device(chip = 1)]
    fn summed_row(
        device: &mut Device,
        (gate, up): (&HbmTensor<bf16, m![1], Row>, &HbmTensor<bf16, m![1], Row>),
    ) -> HbmTensor<bf16, m![1], Row> {
        let active = crate::Module::forward(&Silu, &mut *device, (), &mut (), gate);
        let product = crate::Module::forward(&Multiply, &mut *device, (), &mut (), (&active, up));
        crate::Module::forward(&Add, device, (), &mut (), (&product, up))
    }

    /// Live rows that start past the envelope's first row, at a group boundary and across one,
    /// pass the activation, product and sum as each row alone does; rows outside them hold NaN.
    #[tokio::test(flavor = "current_thread")]
    async fn sums_rows_past_the_origin_as_alone() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(summed_origin_rows.topology());
        let values = |seed| random(16 * 4096, seed);
        let (gates, ups) = (values(7), values(11));
        let upload = async |device: &mut Device, values: Vec<bf16>| {
            HostTensor::<bf16, m![Sixteen, Features]>::from_vec(values)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap()
        };
        let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for live in origins() {
            let (first, count) = (live.start(), live.rows());
            let outside = |values: &[bf16]| -> Vec<bf16> {
                values
                    .iter()
                    .enumerate()
                    .map(|(at, v)| {
                        if (first..first + count).contains(&(at / 4096)) {
                            *v
                        } else {
                            bf16::from_f32(f32::NAN)
                        }
                    })
                    .collect()
            };
            let gate = upload(&mut device, outside(&gates)).await;
            let up = upload(&mut device, outside(&ups)).await;
            let (start, rows) = (
                tensor::live::tests::count(first)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                tensor::live::tests::count(count)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            );
            let summed = launch(
                summed_origin_rows,
                (&mut device, (&gate, &up), (&start, &rows)),
            )
            .await
            .unwrap()
            .to_host::<m![Sixteen, Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            for row in first..first + count {
                let row_of = async |device: &mut Device, values: &[bf16]| {
                    HostTensor::<bf16, Row>::from_vec(values[row * 4096..][..4096].to_vec())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap()
                };
                let (gate, up) = (
                    row_of(&mut device, &gates).await,
                    row_of(&mut device, &ups).await,
                );
                let alone = launch(summed_row, (&mut device, (&gate, &up)))
                    .await
                    .unwrap()
                    .to_host::<Row>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                assert_eq!(
                    bits(&summed[row * 4096..][..4096]),
                    bits(&alone),
                    "{first}, {count}: row {row}"
                );
            }
        }
    }
}
