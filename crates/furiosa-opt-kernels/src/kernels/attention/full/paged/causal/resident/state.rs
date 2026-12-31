//! Peaks, weights and running products of a query block across spans.

use furiosa_opt_std::prelude::*;

use super::score::head_mut;
use super::*;
use crate::primitives::order::Packets;
use crate::primitives::reduce::Along;
use crate::primitives::{Reduce, Transport, ZipWith, contramap, reduce, zip_with};

/// Largest of the slices' peaks, in every slice of the span.
pub fn span_peak<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    local: &Peak<Chips, KvHeads, Groups>,
) -> Peak<Chips, KvHeads, Groups> {
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            Peak<Chips, KvHeads, Groups>,
            reduce::Slices<
                Packets<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>,
            >,
        >::new()
        .within(reduce::Span(KEY_SLICE_LEVELS)),
        local.view(),
    )
}

/// Largest score of each query over the keys it sees in a slice.
pub fn visible_peak<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    scores: &Scores<Chips, KvHeads, Groups>,
    tags: &Tags<Chips, KvHeads>,
) -> Peak<Chips, KvHeads, Groups> {
    let mut local: Peak<Chips, KvHeads, Groups> = DmTensor::new();
    #[unroll]
    for at in 0..4 {
        let cells = local.view_mut().tile::<m![Groups], 1, m![
            Groups = 1 #{!} 4,
            Queries % { TILE_ROWS },
            1 # 2
        ]>(at);
        reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                Peak<Chips, KvHeads, Groups>,
                Along<
                    Keys,
                    Packets<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>,
                    m![Queries % { TILE_ROWS }],
                    m![1 # 2],
                >,
            >::untagged(
                |x| {
                    x.tagged(tags)
                        .select(ABSENT.into(), f32::from_bits(LOWEST))
                        .narrow()
                },
                |m| m.pad(),
            ),
            (group(scores, at), cells),
        );
    }
    local
}

/// Writes `exp(score - peak)` of the keys each query sees as the weights of head `.1.1`.
pub fn visible_exponents<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    (scores, tags, peak): (
        &Scores<Chips, KvHeads, Groups>,
        &Tags<Chips, KvHeads>,
        &Peak<Chips, KvHeads, Groups>,
    ),
    (weights, head): (&mut Weights<Chips, KvHeads, Groups>, usize),
) {
    let top_of = |device: &mut Device, at: usize| -> Top<Chips, KvHeads> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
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
    #[expect(
        clippy::needless_range_loop,
        reason = "device unrolling requires indexed loops"
    )]
    #[unroll]
    for at in 0..4 {
        zip_with(
            device,
            ZipWith::<
                DmTensor<
                    bf16,
                    Chips,
                    Cluster<KvHeads>,
                    Slices,
                    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
                >,
            >::eights(|x, (tags, top)| {
                x.tagged(tags)
                    .select(ABSENT.into(), f32::from_bits(LOWEST))
                    .narrow()
                    .sub(top)
                    .exp()
                    .widen()
                    .min(CEILING)
            }),
            (
                group(scores, at),
                (tags, &tops[at]),
                head_group(weights, (head, at)),
            ),
        );
    }
}

/// Writes the weights of head `.1.1` with those of hidden keys zeroed.
pub fn clear_hidden<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    (raw, tags): (&Scores<Chips, KvHeads, Groups>, &Tags<Chips, KvHeads>),
    (weights, head): (&mut Weights<Chips, KvHeads, Groups>, usize),
) {
    #[unroll]
    for at in 0..4 {
        zip_with(
            device,
            ZipWith::<
                DmTensor<
                    bf16,
                    Chips,
                    Cluster<KvHeads>,
                    Slices,
                    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
                >,
            >::eights(|x, tags| x.tagged(tags).select(ABSENT.into(), 0.0f32)),
            (group(raw, at), tags, head_group(weights, (head, at))),
        );
    }
}

/// Keeps the peaks of a block's head as the base of its later spans.
pub fn keep_peak<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    peak: &Peak<Chips, KvHeads, Groups>,
    bases: &mut Bases<Chips, All, KvHeads, Groups>,
    (block, head): (usize, usize),
) {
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
    contramap::<
        DmTensor<_, _, _, _, m![Groups, Queries % { TILE_ROWS }, 1 # 2]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(device, (peak.view(), cells));
}

/// Holds the kept base of a block's head as a vector operand.
pub fn held_peak<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    bases: &Bases<Chips, All, KvHeads, Groups>,
    (block, head): (usize, usize),
) -> Base<Chips, KvHeads, Groups> {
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
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, cells)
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
