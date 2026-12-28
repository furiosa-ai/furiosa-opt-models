//! Peaks, weights and running products of a query block across spans.

use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{
    Along, Contramap, Fold, Monoid, Packets, Slices as SliceFold, Span, ZipWith,
};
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
        Fold::<
            { Monoid::Max },
            Peak<Chips, KvHeads, Groups>,
            SliceFold<
                Packets<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>,
                Span,
            >,
        >::new(Main)
        .forward(device, (local.view(), KEY_SLICE_LEVELS))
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
            Fold::<
                { Monoid::Max },
                Peak<Chips, KvHeads, Groups>,
                Along<
                    Keys,
                    Packets<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>,
                    m![Queries % { TILE_ROWS }],
                    m![1 # 2],
                >,
            >::on(
                Main,
                |x| x.select(ABSENT, f32::from_bits(LOWEST)).narrow(),
                |m| m.pad(),
            )
            .forward(device, ((group(scores, at), tags), cells));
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
            Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(
                device,
                peak.view().tile::<m![Groups], 1, m![
                    Groups = 1 # 4,
                    Queries % { TILE_ROWS },
                    1 # 2
                ]>(at),
            )
        };
        let tops = [
            top_of(device, 0),
            top_of(device, 1),
            top_of(device, 2),
            top_of(device, 3),
        ];
        #[unroll]
        for at in 0..4 {
            ZipWith::<
                DmTensor<
                    bf16,
                    Chips,
                    Cluster<KvHeads>,
                    Slices,
                    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
                >,
            >::eights(Main, |x, (tags, top)| {
                x.tagged(tags)
                    .select(ABSENT, f32::from_bits(LOWEST))
                    .narrow()
                    .sub(top)
                    .exp()
                    .widen()
                    .min(CEILING)
            })
            .forward(
                device,
                (
                    group(scores, at),
                    (tags, &tops[at]),
                    head_group(weights, (head, at)),
                ),
            );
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
            ZipWith::<
                DmTensor<
                    bf16,
                    Chips,
                    Cluster<KvHeads>,
                    Slices,
                    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
                >,
            >::eights(Main, |x, tags| x.tagged(tags).select(ABSENT, 0.0f32))
            .forward(
                device,
                (group(raw, at), tags, head_group(weights, (head, at))),
            );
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
        Contramap::<DmTensor<_, _, _, _, m![Groups, Queries % { TILE_ROWS }, 1 # 2]>, Direct<Main>>::new()
        .forward(device, (peak.view(), cells));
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
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, cells)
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
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, peak.view())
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
