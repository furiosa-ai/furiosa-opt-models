//! Weight-stationary `Wide = 256`-row FP8 projections: weights land once in data memory while
//! every 256-row fill of an `R`-row input streams through tensor registers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::ops::linear::kernel::Rounded;
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::specialize::{SLICES, TRF};
use crate::{Module, Op};

pub mod gated;
pub mod halves;

axes![
    Wide = 256,
    Narrow128 = 128,
    Narrow64 = 64,
    Narrow32 = 32,
    Narrow16 = 16
];

pub const NARROW16_LIMIT: usize = Narrow16::SIZE;
pub const NARROW32_LIMIT: usize = Narrow32::SIZE;
pub const NARROW64_LIMIT: usize = Narrow64::SIZE;
pub const NARROW128_LIMIT: usize = Narrow128::SIZE;
pub const NARROW_LIMIT: usize = Wide::SIZE;

const FILL_BYTES: usize = TRF / 2;
const WEIGHT_BYTES: usize = 320 * 1024;
const PANEL_BYTES: usize = 64 * 1024;
const MAX_PARTS: usize = 64;

#[derive(Clone, Copy)]
pub(crate) struct Fit {
    pub(crate) chunk: usize,
    pub(crate) block: usize,
    pub(crate) parts: usize,
    pub(crate) grain: usize,
    pub(crate) panels: usize,
}

impl Fit {
    pub(crate) const fn of(input: usize, output: usize) -> Self {
        let mut blocks = SLICES / MAX_PARTS;
        while output.is_multiple_of(2) && blocks <= SLICES {
            let half = output / 2;
            let parts = SLICES / blocks;
            if half.is_multiple_of(blocks) && input.is_multiple_of(parts) {
                let block = half / blocks;
                let chunk = input / parts;
                if block.is_multiple_of(16)
                    && chunk.is_multiple_of(16)
                    && Wide::SIZE * chunk <= FILL_BYTES
                    && block * chunk <= WEIGHT_BYTES
                    && Wide::SIZE / 8 <= parts
                {
                    let panels = if block * chunk > PANEL_BYTES && (block / 2).is_multiple_of(16) {
                        2
                    } else {
                        1
                    };
                    return Self {
                        chunk,
                        block,
                        parts,
                        grain: if chunk.is_multiple_of(32) { 32 } else { 16 },
                        panels,
                    };
                }
            }
            blocks *= 2;
        }
        panic!("weight matrix does not fit single-slab Wide=256 stationary DM budget")
    }
}

#[derive(Clone, Debug)]
pub struct PartInputs<In, Out>(PhantomData<(In, Out)>);
impl<In: AxisName, Out: AxisName> AxisName for PartInputs<In, Out> {
    const NAME: Ident = Ident::new("StatChunk");
    const SIZE: usize = Fit::of(In::SIZE, Out::SIZE).chunk;
}

#[derive(Clone, Debug)]
pub struct BlockOutputs<In, Out>(PhantomData<(In, Out)>);
impl<In: AxisName, Out: AxisName> AxisName for BlockOutputs<In, Out> {
    const NAME: Ident = Ident::new("StatBlock");
    const SIZE: usize = Fit::of(In::SIZE, Out::SIZE).block;
}

#[derive(Clone, Debug)]
pub struct PanelOutputs<In, Out>(PhantomData<(In, Out)>);
impl<In: AxisName, Out: AxisName> AxisName for PanelOutputs<In, Out> {
    const NAME: Ident = Ident::new("StatPanel");
    const SIZE: usize = {
        let fit = Fit::of(In::SIZE, Out::SIZE);
        fit.block / fit.panels
    };
}

#[derive(Clone, Debug)]
pub struct PanelCount<In, Out>(PhantomData<(In, Out)>);
impl<In: AxisName, Out: AxisName> AxisName for PanelCount<In, Out> {
    const NAME: Ident = Ident::new("StatPanels");
    const SIZE: usize = Fit::of(In::SIZE, Out::SIZE).panels;
}

#[derive(Clone, Debug)]
pub struct GrainInputs<In, Out>(PhantomData<(In, Out)>);
impl<In: AxisName, Out: AxisName> AxisName for GrainInputs<In, Out> {
    const NAME: Ident = Ident::new("StatGrain");
    const SIZE: usize = Fit::of(In::SIZE, Out::SIZE).grain;
}

#[derive(Clone, Debug)]
pub struct GrainRows<In, Out>(PhantomData<(In, Out)>);
impl<In: AxisName, Out: AxisName> AxisName for GrainRows<In, Out> {
    const NAME: Ident = Ident::new("StatPaired");
    const SIZE: usize = 8 * 32 / Fit::of(In::SIZE, Out::SIZE).grain;
}

#[derive(Clone, Debug)]
pub struct Fills<R>(PhantomData<R>);
impl<R: AxisName> AxisName for Fills<R> {
    const NAME: Ident = Ident::new("StatFills");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(Wide::SIZE));
        R::SIZE / Wide::SIZE
    };
}

pub(crate) type Chunk<In, Out> = Symbol<PartInputs<In, Out>>;
pub(crate) type Block<In, Out> = Symbol<BlockOutputs<In, Out>>;
pub(crate) type Panel<In, Out> = Symbol<PanelOutputs<In, Out>>;
pub(crate) type Grain<In, Out> = Symbol<GrainInputs<In, Out>>;
pub(crate) type Paired<In, Out> = Symbol<GrainRows<In, Out>>;
pub(crate) type FillIdx<R> = Symbol<Fills<R>>;

pub(crate) type Cluster<Out> = m![Out / (Out / 2)];
pub(crate) type Blocks<In, Out> = m![Out % (Out / 2) / ({ Block<In, Out> })];
pub(crate) type Parts<In, Out> = m![In / ({ Chunk<In, Out> })];
pub(crate) type Slices<In, Out> = m![{ Blocks<In, Out> }, { Parts<In, Out> }];
pub(crate) type Reduced<In, Out, Tile = Wide> =
    m![{ Blocks<In, Out> }, Tile / 8 # ({ Parts<In, Out> })];

pub(crate) type Held<In, Out> =
    m![Out % ({ Block<In, Out> }) / 4, In % ({ Chunk<In, Out> }) / 16, Out % 4, In % 16];

pub type Slabs<In, Out> =
    m![{ Cluster<Out> }, { Blocks<In, Out> }, { Parts<In, Out> }, { Held<In, Out> }];

pub(crate) type Weights<In, Out, Chips> =
    DmTensor<f8e4m3, Chips, Cluster<Out>, Slices<In, Out>, Held<In, Out>>;

pub(crate) type PanelIndex<In, Out> = m![Out % ({ Block<In, Out> }) / ({ Panel<In, Out> })];

pub type Spill<In, Out, R, Chips> = HbmTensor<
    f8e4m3,
    Chips,
    m![{ FillIdx<R> }, { Parts<In, Out> }, Wide, In % ({ Chunk<In, Out> })],
>;

pub type SpillTile<In, Out, Chips, Tile> =
    HbmTensor<f8e4m3, Chips, m![{ Parts<In, Out> }, Tile, In % ({ Chunk<In, Out> })]>;

pub type GroupedOut<In, Out, R, Chips> = HbmTensor<
    bf16,
    Chips,
    m![{ FillIdx<R> }, { Cluster<Out> }, { Blocks<In, Out> }, Wide / 8, Wide % 8, Out % ({ Block<In, Out> })],
>;

pub(crate) type Replicas<In, Out, Chips, Tile = Wide> =
    DmTensor<f8e4m3, Chips, Cluster<Out>, Slices<In, Out>, m![Tile, In % ({ Chunk<In, Out> })]>;

pub(crate) type Filled<In, Out, Chips, Tile = Wide> = TrfTensor<
    f8e4m3,
    Chips,
    Cluster<Out>,
    Slices<In, Out>,
    m![Tile % 8],
    m![In % ({ Chunk<In, Out> }) / ({ Grain<In, Out> }), Tile / 8, In % ({ Grain<In, Out> })],
>;

pub(crate) type Projected<In, Out, Chips, Tile = Wide> = DmTensor<
    bf16,
    Chips,
    Cluster<Out>,
    Reduced<In, Out, Tile>,
    m![Tile % 8, Out % ({ Block<In, Out> }) / 4, Out % 4],
>;

pub type ScaleTensor<Chips> = HbmTensor<f32, Chips, m![1 # 8]>;
pub(crate) type ScaleVrf<In, Out, Chips, Tile = Wide> =
    VrfTensor<f32, Chips, Cluster<Out>, Reduced<In, Out, Tile>, m![1 # 8]>;

#[derive(DeviceSend)]
pub struct StationaryWeight<In: AxisName, Out: AxisName, Chips: M> {
    pub codes: HbmTensor<f8e4m3, Chips, Slabs<In, Out>>,
    pub scale: ScaleTensor<Chips>,
}

impl<In: AxisName, Out: AxisName, Chips: M> StationaryWeight<In, Out, Chips> {
    pub fn new(codes: HbmTensor<f8e4m3, Chips, Slabs<In, Out>>, scale: ScaleTensor<Chips>) -> Self {
        Self { codes, scale }
    }

    pub(crate) fn load_scale(&self, device: &mut Device) -> ScaleVrf<In, Out, Chips, Wide> {
        self.load_scale_tile::<Wide>(device)
    }

    pub(crate) fn load_scale_tile<Tile: AxisName>(
        &self,
        device: &mut Device,
    ) -> ScaleVrf<In, Out, Chips, Tile> {
        let dm: DmTensor<f32, Chips, Cluster<Out>, Reduced<In, Out, Tile>, m![1 # 8]> =
            self.scale.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf()
    }

    pub(crate) fn land_all(&self, device: &mut Device) -> Weights<In, Out, Chips> {
        let mut weights: Weights<In, Out, Chips> = DmTensor::new();
        self.land_all_into(device, &mut weights);
        weights
    }

    pub(crate) fn land_all_into(&self, device: &mut Device, weights: &mut Weights<In, Out, Chips>) {
        self.codes
            .view()
            .to_dm_view(&mut device.tdma, weights.view_mut());
    }

    pub(crate) fn land_panel(
        &self,
        device: &mut Device,
        weights: &mut Weights<In, Out, Chips>,
        panel: usize,
    ) {
        type Src<In, Out> = m![
            { Cluster<Out> },
            { Blocks<In, Out> },
            { Parts<In, Out> },
            { PanelIndex<In, Out> } = 1 # ({ PanelIndex<In, Out> }),
            Out % ({ Panel<In, Out> }) / 4,
            In % ({ Chunk<In, Out> }) / 16,
            Out % 4,
            In % 16
        ];
        type Dst<In, Out> = m![
            { PanelIndex<In, Out> } = 1 #{!} ({ PanelIndex<In, Out> }),
            Out % ({ Panel<In, Out> }) / 4,
            In % ({ Chunk<In, Out> }) / 16,
            Out % 4,
            In % 16
        ];
        self.codes
            .view()
            .tile::<PanelIndex<In, Out>, 1, Src<In, Out>>(panel)
            .to_dm_view(
                &mut device.tdma,
                weights
                    .view_mut()
                    .tile::<PanelIndex<In, Out>, 1, Dst<In, Out>>(panel),
            );
    }
}

#[derive(DeviceSend)]
pub struct StationaryLinear<In: AxisName, Out: AxisName, Chips: M> {
    pub weight: StationaryWeight<In, Out, Chips>,
}

impl<In: AxisName, Out: AxisName, Chips: M> StationaryLinear<In, Out, Chips> {
    pub fn new(codes: HbmTensor<f8e4m3, Chips, Slabs<In, Out>>, scale: ScaleTensor<Chips>) -> Self {
        Self {
            weight: StationaryWeight::new(codes, scale),
        }
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, Chips: M> !Op<&Spill<In, Out, R, Chips>>
    for StationaryLinear<In, Out, Chips>
{
}

impl<
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Spill<In, Out, R, Chips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryLinear<In, Out, Chips>
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        spill: &Spill<In, Out, R, Chips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryLinear executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryLinear requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryLinear requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weights = self.weight.land_all(device);
        let scale = self.weight.load_scale(device);
        let mut output: HbmTensor<bf16, Chips, m![R, Out]> = HbmTensor::new();
        let mut proj: Projected<In, Out, Chips> = DmTensor::new();
        let fills = Fills::<R>::SIZE;
        let write_fill = |device: &mut Device,
                          src: &Projected<In, Out, Chips>,
                          dst: &mut HbmTensor<bf16, Chips, m![R, Out]>,
                          at: usize| {
            // SAFETY: `R == Fills * Wide` and `Out == 2 * Blocks * Block`, preserving cells.
            let tile = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    { FillIdx<R> },
                    Wide / 8,
                    Wide % 8,
                    { Cluster<Out> },
                    { Blocks<In, Out> },
                    Out % ({ Block<In, Out> })
                ]>()
            }
            .tile::<m![{ FillIdx<R> }], 1, m![
                { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
                Wide / 8,
                Wide % 8,
                { Cluster<Out> },
                { Blocks<In, Out> },
                Out % ({ Block<In, Out> })
            ]>(at);
            src.view().to_hbm_view(&mut device.tdma, tile);
        };
        let mut r_a: Replicas<In, Out, Chips> = DmTensor::new();
        let mut r_b: Replicas<In, Out, Chips> = DmTensor::new();
        load_fill_into(device, spill, 0, &mut r_a);
        #[unroll]
        for f in 0..fills - 1 {
            if f % 2 == 0 {
                let l = fill_trf(device, &r_a);
                load_fill_into(device, spill, f + 1, &mut r_b);
                contract_bf16(device, &weights, &l, &scale, &mut proj);
            } else {
                let l = fill_trf(device, &r_b);
                load_fill_into(device, spill, f + 1, &mut r_a);
                contract_bf16(device, &weights, &l, &scale, &mut proj);
            }
            write_fill(device, &proj, &mut output, f);
        }
        let last = if (fills - 1) % 2 == 0 { &r_a } else { &r_b };
        let l = fill_trf(device, last);
        contract_bf16(device, &weights, &l, &scale, &mut proj);
        write_fill(device, &proj, &mut output, fills - 1);
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, Chips: M, PlainEnvArg: PlainEnv>
    Module<&Spill<In, Out, R, Chips>, PlainEnvArg, &mut ()> for StationaryLinear<In, Out, Chips>
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Spill<In, Out, R, Chips>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// Contiguous-burst `GroupedOut` stationary linear (avoids strided `[R, Out]` scatter writes).
#[derive(DeviceSend)]
pub struct StationaryGrouped<In: AxisName, Out: AxisName, Chips: M> {
    pub weight: StationaryWeight<In, Out, Chips>,
}

impl<In: AxisName, Out: AxisName, Chips: M> StationaryGrouped<In, Out, Chips> {
    pub fn new(codes: HbmTensor<f8e4m3, Chips, Slabs<In, Out>>, scale: ScaleTensor<Chips>) -> Self {
        Self {
            weight: StationaryWeight::new(codes, scale),
        }
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, Chips: M> !Op<&Spill<In, Out, R, Chips>>
    for StationaryGrouped<In, Out, Chips>
{
}

impl<
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Spill<In, Out, R, Chips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryGrouped<In, Out, Chips>
{
    type Output = GroupedOut<In, Out, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        spill: &Spill<In, Out, R, Chips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryGrouped executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryGrouped requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryGrouped requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weights = self.weight.land_all(device);
        let scale = self.weight.load_scale(device);
        let mut output: GroupedOut<In, Out, R, Chips> = HbmTensor::new();
        let mut proj: Projected<In, Out, Chips> = DmTensor::new();
        let fills = Fills::<R>::SIZE;
        let write_fill = |device: &mut Device,
                          src: &Projected<In, Out, Chips>,
                          dst: &mut GroupedOut<In, Out, R, Chips>,
                          at: usize| {
            let tile = dst.view_mut().tile::<m![{ FillIdx<R> }], 1, m![
                { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
                { Cluster<Out> },
                { Blocks<In, Out> },
                Wide / 8,
                Wide % 8,
                Out % ({ Block<In, Out> })
            ]>(at);
            src.view().to_hbm_view(&mut device.tdma, tile);
        };
        let mut r_a: Replicas<In, Out, Chips> = DmTensor::new();
        let mut r_b: Replicas<In, Out, Chips> = DmTensor::new();
        load_fill_into(device, spill, 0, &mut r_a);
        #[unroll]
        for f in 0..fills - 1 {
            if f % 2 == 0 {
                let l = fill_trf(device, &r_a);
                load_fill_into(device, spill, f + 1, &mut r_b);
                contract_bf16(device, &weights, &l, &scale, &mut proj);
            } else {
                let l = fill_trf(device, &r_b);
                load_fill_into(device, spill, f + 1, &mut r_a);
                contract_bf16(device, &weights, &l, &scale, &mut proj);
            }
            write_fill(device, &proj, &mut output, f);
        }
        let last = if (fills - 1) % 2 == 0 { &r_a } else { &r_b };
        let l = fill_trf(device, last);
        contract_bf16(device, &weights, &l, &scale, &mut proj);
        write_fill(device, &proj, &mut output, fills - 1);
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, Chips: M, PlainEnvArg: PlainEnv>
    Module<&Spill<In, Out, R, Chips>, PlainEnvArg, &mut ()> for StationaryGrouped<In, Out, Chips>
{
    type Output = GroupedOut<In, Out, R, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Spill<In, Out, R, Chips>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

pub fn pack_stationary<In: AxisName, Out: AxisName, Chips: M>(
    raw: HostTensor<f8e4m3, m![{ Chips }, Out, In]>,
) -> HostTensor<f8e4m3, m![{ Chips }, { Slabs<In, Out> }]> {
    let chips = Chips::SIZE;
    let out_size = Out::SIZE;
    let in_size = In::SIZE;
    let fit = Fit::of(in_size, out_size);
    let blocks = (out_size / 2) / fit.block;
    let src = raw.into_vec();
    let mut dst = vec![f8e4m3::from_f32(0.0); src.len()];
    let mut idx = 0usize;
    for c in 0..chips {
        let chip_off = c * out_size * in_size;
        for cl in 0..2 {
            for b in 0..blocks {
                let o_base = cl * (out_size / 2) + b * fit.block;
                for p in 0..fit.parts {
                    let i_base = p * fit.chunk;
                    for o4 in 0..(fit.block / 4) {
                        for i16 in 0..(fit.chunk / 16) {
                            for om in 0..4 {
                                let row = o_base + o4 * 4 + om;
                                let row_off = chip_off + row * in_size + i_base + i16 * 16;
                                dst[idx..idx + 16].copy_from_slice(&src[row_off..row_off + 16]);
                                idx += 16;
                            }
                        }
                    }
                }
            }
        }
    }
    HostTensor::from_vec(dst)
}

pub(crate) fn load_fill<In: AxisName, Out: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    spill: &Spill<In, Out, R, Chips>,
    at: usize,
) -> Replicas<In, Out, Chips> {
    let mut replicas: Replicas<In, Out, Chips> = DmTensor::new();
    load_fill_into(device, spill, at, &mut replicas);
    replicas
}

pub(crate) fn load_fill_into<In: AxisName, Out: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    spill: &Spill<In, Out, R, Chips>,
    at: usize,
    replicas: &mut Replicas<In, Out, Chips>,
) {
    spill
        .view()
        .tile::<m![{ FillIdx<R> }], 1, m![
            { FillIdx<R> } = 1 # ({ FillIdx<R> }),
            { Parts<In, Out> },
            Wide,
            In % ({ Chunk<In, Out> })
        ]>(at)
        .to_dm_view(&mut device.tdma, replicas.view_mut());
}

pub(crate) fn load_tile_into<In: AxisName, Out: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    spill: &SpillTile<In, Out, Chips, Tile>,
    replicas: &mut Replicas<In, Out, Chips, Tile>,
) {
    spill
        .view()
        .to_dm_view(&mut device.tdma, replicas.view_mut());
}

pub(crate) fn fill_trf<In: AxisName, Out: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    replicas: &Replicas<In, Out, Chips, Tile>,
) -> Filled<In, Out, Chips, Tile> {
    type Moved<In, Out, Tile> = m![
        Tile % 8,
        In % ({ Chunk<In, Out> }) / ({ Grain<In, Out> }),
        Tile / ({ Paired<In, Out> })
    ];
    type Packet<In, Out, Tile> = m![Tile % ({ Paired<In, Out> }) / 8, In % ({ Grain<In, Out> })];
    device
        .sub
        .begin(replicas.view())
        .fetch::<Moved<In, Out, Tile>, Packet<In, Out, Tile>>()
        .collect::<Moved<In, Out, Tile>, Packet<In, Out, Tile>>()
        .to_trf()
}

pub(crate) fn contract_bf16<In: AxisName, Out: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    weights: &Weights<In, Out, Chips>,
    lanes: &Filled<In, Out, Chips, Tile>,
    scale: &ScaleVrf<In, Out, Chips, Tile>,
    out: &mut Projected<In, Out, Chips, Tile>,
) {
    contract_bf16_view(device, weights, lanes, scale, out.view_mut());
}

pub(crate) fn contract_bf16_view<In: AxisName, Out: AxisName, Chips: M, Tile: AxisName, E: M>(
    device: &mut Device,
    weights: &Weights<In, Out, Chips>,
    lanes: &Filled<In, Out, Chips, Tile>,
    scale: &ScaleVrf<In, Out, Chips, Tile>,
    out: DmTensorViewMut<'_, bf16, Chips, Cluster<Out>, Reduced<In, Out, Tile>, E>,
) {
    type Feed<In, Out> = m![
        Out % ({ Block<In, Out> }) / 4,
        In % ({ Chunk<In, Out> }) / ({ Grain<In, Out> }),
        In % ({ Grain<In, Out> }) / 16
    ];
    type Sums<In, Out, Tile> = m![Out % ({ Block<In, Out> }) / 4, Tile / 8, Out % 4];
    type Kept<In, Out> = m![Out % ({ Block<In, Out> }) / 4, Out % 4];
    let restored = device
        .main
        .begin(weights.view())
        .fetch::<Feed<In, Out>, m![Out % 4, In % 16]>()
        .collect::<m![{ Feed<In, Out> }, Out % 4 / 2], m![Out % 2, In % 16]>()
        .contract_outer::<m![{ Feed<In, Out> }, Tile / 8], m![Out % 4, In % 16], _, _, _>(lanes)
        .contract_packet::<m![Out % 4]>()
        .contract_time::<m![Out % ({ Block<In, Out> }) / 4, Tile / 8]>()
        .contract_lane::<Sums<In, Out, Tile>, m![Tile % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Reduced<In, Out, Tile>, Kept<In, Out>>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Kept<In, Out> }, Tile % 8 / 4], m![Tile % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<Kept<In, Out>, m![Tile % 8]>()
        .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![Tile % 8],
        m![Out % ({ Block<In, Out> }) / 4, Tile % 8],
        m![Out % 4],
        _,
        _,
    >(restored, out);
}

pub(crate) fn contract_panel_bf16<In: AxisName, Out: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    weights: &Weights<In, Out, Chips>,
    lanes: &Filled<In, Out, Chips, Tile>,
    scale: &ScaleVrf<In, Out, Chips, Tile>,
    panel: usize,
    out: &mut Projected<In, Out, Chips, Tile>,
) {
    type Src<In, Out> = m![
        { PanelIndex<In, Out> } = 1 # ({ PanelIndex<In, Out> }),
        Out % ({ Panel<In, Out> }) / 4,
        In % ({ Chunk<In, Out> }) / 16,
        Out % 4,
        In % 16
    ];
    type Feed<In, Out> = m![
        Out % ({ Panel<In, Out> }) / 4,
        In % ({ Chunk<In, Out> }) / ({ Grain<In, Out> }),
        In % ({ Grain<In, Out> }) / 16
    ];
    type Sums<In, Out, Tile> = m![Out % ({ Panel<In, Out> }) / 4, Tile / 8, Out % 4];
    type Kept<In, Out> = m![Out % ({ Panel<In, Out> }) / 4, Out % 4];
    type Dst<In, Out, Tile> = m![
        Tile % 8,
        { PanelIndex<In, Out> } = 1 #{!} ({ PanelIndex<In, Out> }),
        Out % ({ Panel<In, Out> }) / 4,
        Out % 4
    ];
    let weight = weights
        .view()
        .tile::<PanelIndex<In, Out>, 1, Src<In, Out>>(panel);
    let restored = device
        .main
        .begin(weight)
        .fetch::<Feed<In, Out>, m![Out % 4, In % 16]>()
        .collect::<m![{ Feed<In, Out> }, Out % 4 / 2], m![Out % 2, In % 16]>()
        .contract_outer::<m![{ Feed<In, Out> }, Tile / 8], m![Out % 4, In % 16], _, _, _>(lanes)
        .contract_packet::<m![Out % 4]>()
        .contract_time::<m![Out % ({ Panel<In, Out> }) / 4, Tile / 8]>()
        .contract_lane::<Sums<In, Out, Tile>, m![Tile % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Reduced<In, Out, Tile>, Kept<In, Out>>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Kept<In, Out> }, Tile % 8 / 4], m![Tile % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<Kept<In, Out>, m![Tile % 8]>()
        .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![Tile % 8],
        m![Out % ({ Panel<In, Out> }) / 4, Tile % 8],
        m![Out % 4],
        _,
        _,
    >(
        restored,
        out.view_mut()
            .tile::<PanelIndex<In, Out>, 1, Dst<In, Out, Tile>>(panel),
    );
}
