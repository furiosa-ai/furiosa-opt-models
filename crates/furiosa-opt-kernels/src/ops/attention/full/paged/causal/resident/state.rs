//! Peaks, weights and running products of a query block across spans.

use furiosa_opt_std::prelude::*;

use super::score::head_mut;
use super::*;
use crate::Module;

/// Largest of the slices' peaks, in every slice of the span.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SpanPeak;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName> Module<&Peak<Chips, KvHeads, Groups>>
    for SpanPeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(&self, device: &mut Device, local: &Peak<Chips, KvHeads, Groups>) -> Self::Output {
        device
            .main
            .begin(local.view())
            .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Max, KEY_SLICE_LEVELS)
            .vector_final()
            .commit_trim::<m![Queries % 4, 1 # 2]>()
            .commit()
    }
}

/// Largest score of each query over the keys it sees in a slice.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct VisiblePeak;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(&Scores<Chips, KvHeads, Groups>, &Tags<Chips, KvHeads>)> for VisiblePeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, tags): (&Scores<Chips, KvHeads, Groups>, &Tags<Chips, KvHeads>),
    ) -> Self::Output {
        let mut local: Peak<Chips, KvHeads, Groups> = DmTensor::new();
        #[unroll]
        for at in 0..4 {
            let cells = local.view_mut().tile::<m![Groups], 1, m![
                Groups = 1 #{!} 4,
                Queries % { TILE_ROWS },
                1 # 2
            ]>(at);
            masked(device, (scores, tags), at)
                .vector_intra_slice_reduce::<Keys, m![Queries % { TILE_ROWS }], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(cells);
        }
        local
    }
}

/// Writes `exp(score - peak)` of the keys each query sees as the weights of head `.1.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct VisibleExponents;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(
        (
            &Scores<Chips, KvHeads, Groups>,
            &Tags<Chips, KvHeads>,
            &Peak<Chips, KvHeads, Groups>,
        ),
        (&mut Weights<Chips, KvHeads, Groups>, usize),
    )> for VisibleExponents
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((scores, tags, peak), (weights, head)): (
            (
                &Scores<Chips, KvHeads, Groups>,
                &Tags<Chips, KvHeads>,
                &Peak<Chips, KvHeads, Groups>,
            ),
            (&mut Weights<Chips, KvHeads, Groups>, usize),
        ),
    ) -> Self::Output {
        let top_of = |device: &mut Device, at: usize| -> Top<Chips, KvHeads> {
            device
                .sub
                .begin(peak.view().tile::<m![Groups], 1, m![
                    Groups = 1 # 4,
                    Queries % { TILE_ROWS },
                    1 # 2
                ]>(at))
                .fetch::<m![Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
                .collect::<m![Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
                .to_vrf()
        };
        let tops = [
            top_of(device, 0),
            top_of(device, 1),
            top_of(device, 2),
            top_of(device, 3),
        ];
        #[unroll]
        for at in 0..4 {
            masked(device, (scores, tags), at)
            .vector_fp_binary(FpBinaryOp::SubF, &tops[at])
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<
                m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8],
                m![Keys % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Min, CEILING)
            .vector_final()
            .cast::<bf16, m![Keys % 8 # 16]>()
            .commit_trim::<m![Keys % 8]>()
            .commit_view(head_group(weights, (head, at)));
        }
    }
}
/// Writes the weights of head `.1.1` with those of hidden keys zeroed.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ClearHidden;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(
        (&Scores<Chips, KvHeads, Groups>, &Tags<Chips, KvHeads>),
        (&mut Weights<Chips, KvHeads, Groups>, usize),
    )> for ClearHidden
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((raw, tags), (weights, head)): (
            (&Scores<Chips, KvHeads, Groups>, &Tags<Chips, KvHeads>),
            (&mut Weights<Chips, KvHeads, Groups>, usize),
        ),
    ) -> Self::Output {
        #[unroll]
        for at in 0..4 {
            let tagged = device
                .main
                .begin(group(raw, at))
                .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
                .vector_init()
                .vector_tagged(tags);
            VectorTensor::<_, _, f32, _, _, _, _, _, _, _, _, _>::vector_logic_with_mode(
                tagged,
                LogicBinaryOpF32::BitAnd,
                BinaryArgMode::Mode11,
                Branched::imm(ABSENT, 0.0f32),
            )
            .vector_final()
            .cast::<bf16, m![Keys % 8 # 16]>()
            .commit_trim::<m![Keys % 8]>()
            .commit_view(head_group(weights, (head, at)));
        }
    }
}
/// Keeps the peaks of a block's head as the base of its later spans.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct KeepPeak;

impl<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(
        &Peak<Chips, KvHeads, Groups>,
        &mut Bases<Chips, All, KvHeads, Groups>,
        (usize, usize),
    )> for KeepPeak
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (peak, bases, (block, head)): (
            &Peak<Chips, KvHeads, Groups>,
            &mut Bases<Chips, All, KvHeads, Groups>,
            (usize, usize),
        ),
    ) -> Self::Output {
        let cells = bases
            .view_mut()
            .tile::<QB<All>, 1, m![
                { QB<All> } = 1 #{!} ({ QB<All> }),
                KvHeads % 2,
                Groups,
                Queries % { TILE_ROWS },
                1 # 2
            ]>(block)
            .tile::<m![KvHeads % 2], 1, m![
                { QB<All> } = 1 #{!} ({ QB<All> }),
                KvHeads % 2 = 1 #{!} 2,
                Groups,
                Queries % { TILE_ROWS },
                1 # 2
            ]>(head);
        device
            .main
            .begin(peak.view())
            .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .commit_trim::<m![Queries % 4, 1 # 2]>()
            .commit_view(cells);
    }
}
/// Holds the kept base of a block's head as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct HeldPeak;

impl<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(&Bases<Chips, All, KvHeads, Groups>, (usize, usize))> for HeldPeak
{
    type Output = Base<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (bases, (block, head)): (&Bases<Chips, All, KvHeads, Groups>, (usize, usize)),
    ) -> Self::Output {
        let cells = bases
            .view()
            .tile::<QB<All>, 1, m![
                { QB<All> } = 1 # ({ QB<All> }),
                KvHeads % 2,
                Groups,
                Queries % { TILE_ROWS },
                1 # 2
            ]>(block)
            .tile::<m![KvHeads % 2], 1, m![
                { QB<All> } = 1 # ({ QB<All> }),
                KvHeads % 2 = 1 # 2,
                Groups,
                Queries % { TILE_ROWS },
                1 # 2
            ]>(head);
        device
            .sub
            .begin(cells)
            .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .to_vrf()
    }
}
/// Holds a block's peaks as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PeakOperand;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName> Module<&Peak<Chips, KvHeads, Groups>>
    for PeakOperand
{
    type Output = Base<Chips, KvHeads, Groups>;

    fn forward(&self, device: &mut Device, peak: &Peak<Chips, KvHeads, Groups>) -> Self::Output {
        device
            .sub
            .begin(peak.view())
            .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .to_vrf()
    }
}

fn group<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    scores: &Scores<Chips, KvHeads, Groups>,
    at: usize,
) -> DmTensorView<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Groups = 1 # 4, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
> {
    scores.view().tile::<m![Groups], 1, m![
        Groups = 1 # 4,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ]>(at)
}

fn head_group<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    weights: &mut Weights<Chips, KvHeads, Groups>,
    (head, group): (usize, usize),
) -> DmTensorViewMut<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![KvHeads % 2 = 1 #{!} 2, Groups = 1 #{!} 4, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
> {
    head_mut(weights, head).tile::<m![Groups], 1, m![
        KvHeads % 2 = 1 #{!} 2,
        Groups = 1 #{!} 4,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ]>(group)
}

fn masked<'l, Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &'l mut Device,
    (scores, tags): (&'l Scores<Chips, KvHeads, Groups>, &Tags<Chips, KvHeads>),
    at: usize,
) -> Masked<'l, Chips, KvHeads> {
    let collected = device
        .main
        .begin(group(scores, at))
        .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .vector_init();
    VectorTensor::<_, _, f32, _, _, _, _, _, _, _, _, _>::vector_logic_with_mode(
        collected.vector_tagged(tags),
        LogicBinaryOpF32::BitAnd,
        BinaryArgMode::Mode11,
        Branched::imm(ABSENT, f32::from_bits(LOWEST)),
    )
    .vector_narrow_split::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 4], m![Keys % 4]>()
}
