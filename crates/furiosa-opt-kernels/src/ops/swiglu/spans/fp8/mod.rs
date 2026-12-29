//! The block-scaled E4M3 forms of the span MLP's weights: projections of E4M3 rows quantized
//! by row scales, with the weights' channel scales folded into the results.

use super::*;
use crate::Module;
use crate::ops::Begin;
use crate::ops::normalization::span::Owned;
use crate::ops::pointwise::add::Add;
use crate::ops::swiglu::Mlp;
use crate::tensor::mapping;
use crate::tensor::memory::{Dram, Memory, Transfer};
use activation::*;
use contract::*;
use std::collections::VecDeque;

use input::*;
use spread::*;
use transfer::*;

mod activation;
pub mod channel;
mod channel_compute;
mod channel_down;
mod compute;
mod contract;
mod down;
mod input;
mod spread;
mod transfer;

const WAVE: usize = 256;
axes![Copies = 32, Side = 2, Panels = 3, DownGroups = 4];

pub(crate) type Panel<H, I> =
    DmTensor<f8e4m3, Chip, Cluster<I>, Partition<H, I>, m![{ Out<I> }, { K<H> }]>;
pub(crate) type GateUp<H, I> =
    DmTensor<f8e4m3, Chip, Cluster<I>, Partition<H, I>, m![Term, { Out<I> }, { K<H> }]>;
type Both<I, Rows> =
    DmTensor<bf16, Chip, Cluster<I>, Slice<I, Rows>, m![Rows % (Rows / 8), Term, { Out<I> }]>;
type Input<H, I, Rows> = DmTensor<
    f8e4m3,
    Chip,
    Cluster<I>,
    m![H % 1024 / 32, Rows / (Rows / 8)],
    m![H / 1024, Rows % (Rows / 8), H % 32],
>;
type Lanes<H, I, Rows> = TrfTensor<
    f8e4m3,
    Chip,
    Cluster<I>,
    Partition<H, I>,
    m![Rows % 8],
    m![Rows % 16 / 8, H % 128 / 32, Rows / (Rows / 8), H % 32],
>;
/// The down projection's eight blocks of hidden outputs, one a slice of each output block.
type DownSlice<H, I> = m![H / (H / 8), { Blocks<I> }];
pub(crate) type Down<H, I, const B: usize = 64> =
    DmTensor<f8e4m3, Chip, Cluster<I>, DownSlice<H, I>, m![H % (H / 8), I % { B }]>;
type Product<H, I, Rows> = DmTensor<bf16, Chip, Cluster<I>, DownSlice<H, I>, m![Rows, I % 64]>;
type Activation<H, I, Rows, const B: usize = 64> =
    DmTensor<f8e4m3, Chip, Cluster<I>, DownSlice<H, I>, m![Rows, I % { B }]>;
type Spread<I, Rows, E> =
    DmTensor<E, Chip, Cluster<I>, Slice<I, Rows>, m![Panels, Rows % (Rows / 8), I % 64]>;
type Scale<H, I, Rows> = DmTensor<bf16, Chip, Cluster<I>, m![H / 16], m![Rows]>;
type RowLanes<Rows> = mapping::RowGroups<Rows>::Lanes;
type Operand<H, I, Rows, Fill, const W: usize> = TrfTensor<
    f8e4m3,
    Chip,
    Cluster<I>,
    DownSlice<H, I>,
    RowLanes<Rows>,
    m![
        { Fill } % { W } / 32,
        { Fill } / { W },
        Rows % 32 / 8,
        I % 64
    ],
>;
pub(crate) type Chunks<I, Rows> = m![{ Cluster<I> }, I % (I / 2) / 64, Rows, I % 64];
type ChunkSlices<I, Rows> = m![{ Cluster<I> }, { Blocks<I> }, { Out<I> } / 64, Rows, I % 64];
type ChunkPanel<I, Rows> = m![
    { Cluster<I> },
    { Blocks<I> },
    { Out<I> } / 64 = 1 # ({ Out<I> } / 64),
    Rows,
    I % 64
];
type Partial<H, I, Rows> =
    DmTensor<bf16, Chip, Cluster<I>, m![H / 16], m![{ Groups<Rows> }, { RowLanes<Rows> }, H % 16]>;
type Scales<Rows> = HbmTensor<bf16, Chip, m![Rows]>;
type Labels<Rows> = m![
    Rows % (Rows / 8) / 8,
    Rows % (Rows / 2) / (Rows / 4),
    Rows % (Rows / 4) / (Rows / 8),
    Rows % 8
];
type RowScale<I, Rows> = VrfTensor<f32, Chip, Cluster<I>, Slice<I, Rows>, m![Rows % (Rows / 8)]>;
type ChannelScale<I, Rows> = VrfTensor<f32, Chip, Cluster<I>, Slice<I, Rows>, m![{ Out<I> }]>;
type PanelScale<H, I, Rows> =
    VrfTensor<f32, Chip, Cluster<I>, m![H / 16], m![{ Groups<Rows> }, { RowLanes<Rows> }]>;
pub type Stored<H, I> = m![
    { Out<I> } / 64,
    { Cluster<I> },
    H / (H / 8),
    { Blocks<I> },
    H % (H / 8),
    I % 64
];
type StoredPanel<H, I> = m![{ Out<I> } / 64 = 1 # ({ Out<I> } / 64), { Cluster<I> },
    H / (H / 8), { Blocks<I> }, H % (H / 8), I % 64];
pub type Blocked<H, I> = m![Term, H / 1024, I / (I / 64), H % 1024 / 128, { Out<I> }, H % 128];
/// The packed gate/up weights, E4M3 blocks of 128 inputs, and their FP32 channel scales.
#[derive(DeviceSend, Transfer)]
pub struct GateUpWeights<H: AxisName, I: AxisName, Space: Memory = Dram>(
    pub Space::Tensor<f8e4m3, Chip, Blocked<H, I>>,
    pub Space::Tensor<f32, Chip, m![Term, I]>,
);

/// The down weights, E4M3 panels of 64 inputs, and their FP32 channel scales.
#[derive(DeviceSend, Transfer)]
pub struct DownWeights<H: AxisName, I: AxisName, Space: Memory = Dram>(
    pub Space::Tensor<f8e4m3, Chip, Stored<H, I>>,
    pub Space::Tensor<f32, Chip, m![H]>,
);

pub type QuantizedMlp<H, I> = Mlp<H, I, GateUpWeights<H, I>, DownWeights<H, I>>;

type Channels<I, Rows, D = f32> = DmTensor<D, Chip, Cluster<I>, Slice<I, Rows>, m![{ Out<I> }]>;

/// Gate/up weight pair `panel`, the weights of 1024 inputs, written on chip.
impl<Hidden: AxisName, Intermediate: AxisName> Module<Begin<usize>>
    for GateUpWeights<Hidden, Intermediate>
{
    type Output = GateUp<Hidden, Intermediate>;

    fn forward(&self, context: &mut Device, Begin(panel): Begin<usize>) -> Self::Output {
        stage_gate_up(context, &self.0, panel)
    }
}

/// The first gate/up weight pair, which needs no rows: it is copied while the rows travel.
impl<Hidden: AxisName, Intermediate: AxisName> Module<Begin<()>>
    for GateUpWeights<Hidden, Intermediate>
{
    type Output = GateUp<Hidden, Intermediate>;

    fn forward(&self, context: &mut Device, _: Begin<()>) -> Self::Output {
        self.forward(context, Begin(0))
    }
}

/// Down weight panel `panel`, the weights of 64 inputs of each slice's output block, written on
/// chip.
impl<Hidden: AxisName, Intermediate: AxisName> Module<Begin<usize>>
    for DownWeights<Hidden, Intermediate>
{
    type Output = Down<Hidden, Intermediate>;

    fn forward(&self, context: &mut Device, Begin(panel): Begin<usize>) -> Self::Output {
        let mut down = Down::new();
        self.0
            .view()
            .tile::<m![{ Out<Intermediate> } / 64], 1, StoredPanel<Hidden, Intermediate>>(panel)
            .to_dm_view(&mut context.tdma, down.view_mut());
        down
    }
}

impl<Hidden: AxisName, Intermediate: AxisName> Module<Begin<Begin<()>>>
    for DownWeights<Hidden, Intermediate>
{
    type Output = Down<Hidden, Intermediate>;

    fn forward(&self, _: &mut Device, _: Begin<Begin<()>>) -> Self::Output {
        Down::new()
    }
}

/// The first down weight panel written into its place.
impl<Hidden: AxisName, Intermediate: AxisName> Module<&mut Down<Hidden, Intermediate>>
    for DownWeights<Hidden, Intermediate>
{
    type Output = ();

    fn forward(&self, context: &mut Device, down: &mut Down<Hidden, Intermediate>) {
        self.0
            .view()
            .tile::<m![{ Out<Intermediate> } / 64], 1, StoredPanel<Hidden, Intermediate>>(0)
            .to_dm_view(&mut context.tdma, down.view_mut());
    }
}

fn stage_gate_up<Hidden: AxisName, Intermediate: AxisName>(
    context: &mut Device,
    stored: &HbmTensor<f8e4m3, Chip, Blocked<Hidden, Intermediate>>,
    panel: usize,
) -> GateUp<Hidden, Intermediate> {
    stored
        .view()
        .tile::<m![Hidden / 1024], 1, m![Term, Hidden / 1024 = 1 # (Hidden / 1024),
                Intermediate / (Intermediate / 64), Hidden % 1024 / 128, { Out<Intermediate> },
                Hidden % 128]>(panel)
        .to_dm(&mut context.tdma)
}
