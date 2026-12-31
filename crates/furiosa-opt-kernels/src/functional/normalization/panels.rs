//! Apply a row norm at the projection's panel or head layout.

use super::{Blocked, Chunk, Element, Spread};
use crate::functional::linear::panels::{Count, FeaturePanels, read, read_heads};
use crate::functional::rotary::NormalizedHeads;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// Projected heads in the feature-block layout read directly by normalization.
pub struct ProjectedHeads<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    pub(crate) HbmTensor<bf16, C, m![{ N<R, T> }, Heads, { Blocked<H, T> }]>,
);

pub(crate) type Rows<R, W, C> = HbmTensor<bf16, C, m![R, W]>;
type N<R, T> = Symbol<Count<R, T>>;
type NormPanel<W, T, C> = Spread<W, T, C>;

/// Apply an existing norm on row panels and leave each result in contiguous feature blocks.
pub(crate) fn apply_norm<R: AxisName, T: AxisName, C: M, W: AxisName>(
    device: &mut Device,
    mut norm: impl FnMut(&mut Device, &NormPanel<W, T, C>) -> NormPanel<W, T, C>,
    input: &Rows<R, W, C>,
    work: &Live<(), R, T>,
) -> FeaturePanels<W, Chunk<W>, R, T, C> {
    let mut output = FeaturePanels::new();
    for panel in 0..work.blocks() {
        let rows = read::<R, T, _, _, _>(input, panel);
        let rows = contramap::<NormPanel<W, T, C>, { Transport::Tdma }, (), _>(device, &rows);
        let normalized = norm(device, &rows);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                normalized.view(),
                output.view_mut().tile::<m![{ N<R, T> }], 1, m![
                    { N<R, T> } = 1 #{!} ({ N<R, T> }), { Blocked<W, T> },
                ]>(panel),
            ),
        );
    }
    output
}

/// Normalize a panel whose feature blocks already hold all rows for one head.
pub(crate) fn apply_norm_blocked<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    norm: impl FnMut(&mut Device, &NormPanel<H, T, C>) -> NormPanel<H, T, C>,
    input: &ProjectedHeads<R, Heads, H, T, C>,
    panel: usize,
) -> NormalizedHeads<Heads, T, H, C> {
    let input = input
        .0
        .view()
        .tile::<m![{ N<R, T> }], 1, m![{ N<R, T> } = 1 # ({ N<R, T> }), Heads, { Blocked<H, T> }]>(
            panel,
        );
    heads(device, norm, |device, head| {
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            input.clone().tile::<m![Heads], 1, m![
                { N<R, T> } = 1 # ({ N<R, T> }), Heads = 1 # Heads, { Blocked<H, T> },
            ]>(head),
        )
    })
}

/// Normalize a panel whose rows hold consecutive heads in head order.
pub(crate) fn apply_norm_heads<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    norm: impl FnMut(&mut Device, &NormPanel<H, T, C>) -> NormPanel<H, T, C>,
    input: &HbmTensor<bf16, C, m![R, Heads, H]>,
    panel: usize,
) -> NormalizedHeads<Heads, T, H, C> {
    let input = read_heads::<R, T, _, _, _>(input, panel);
    heads(device, norm, |device, head| {
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            input
                .view()
                .tile::<m![Heads], 1, m![T, Heads = 1 # Heads, H]>(head),
        )
    })
}

/// A panel's heads as rows, each normalized alone by `norm`.
pub(crate) fn heads<Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    mut norm: impl FnMut(&mut Device, &NormPanel<H, T, C>) -> NormPanel<H, T, C>,
    mut read: impl FnMut(&mut Device, usize) -> NormPanel<H, T, C>,
) -> NormalizedHeads<Heads, T, H, C> {
    let mut output = NormalizedHeads::<Heads, T, H, C>::new();
    for at in 0..Heads::SIZE {
        let rows = read(device, at);
        let normalized = norm(device, &rows);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                normalized.view(),
                output
                    .view_mut()
                    .tile::<m![Heads], 1, m![Heads = 1 #{!} Heads, { Element<H, T> }]>(at),
            ),
        );
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::linear::panels::FeatureBlock;
    use crate::functional::linear::rows::panels::linear_blocked;
    use crate::functional::normalization::EPSILON;
    use crate::modules::normalization::UnitRmsNorm;
    use crate::modules::shape::Reshape;
    use crate::tensor::Parameter;
    use furiosa_opt_std::runtime::launch;

    axes![
        Capacity = 256,
        Panel = 128,
        Width = 1024,
        Projected = 2048,
        Heads = 16,
        Head = 128
    ];
    type Chip = m![1];
    type Input = FeaturePanels<Width, Chunk<Width>, Capacity, Panel, Chip>;
    type Matrix = HbmTensor<bf16, Chip, m![Projected, Width]>;
    type Norm = UnitRmsNorm<Head>;

    #[device(chip = 1)]
    fn project_and_normalize(
        device: &mut Device,
        input: HbmTensor<
            bf16,
            Chip,
            m![{ N<Capacity, Panel> }, { FeatureBlock<Width, Chunk<Width>, Panel> }],
        >,
        weight: &Matrix,
        norm: &Norm,
    ) -> HbmTensor<bf16, Chip, m![Heads, Panel, Head]> {
        let input: Input = FeaturePanels::from_tensor(input);
        let work = Live::<(), Capacity, Panel>::try_blocks(Capacity::SIZE).unwrap();
        let panels = linear_blocked::<_, _, Chunk<Head>, _, _, _, _>(device, weight, &input, &work);
        let heads = Module::forward(
            &Reshape::<m![Heads, Head]>::default(),
            device,
            work.with(panels),
        )
        .into_value();
        let normalized =
            apply_norm_blocked(device, |device, rows| norm.forward(device, rows), &heads, 1);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &normalized)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_each_projected_head_in_the_second_panel() {
        let sample = |row, feature| {
            ((row * 17 + feature * 13 + (row ^ feature)) % 61) as f32 / 32.0 - 0.9375
        };
        let source = |feature| (feature * 37 + feature / Head::SIZE * 19 + 11) % Width::SIZE;
        let mut device = crate::tests::open(project_and_normalize.topology());
        let block = Chunk::<Width>::SIZE;
        let input = HostTensor::<
            bf16,
            m![{ N<Capacity, Panel> }, { FeatureBlock<Width, Chunk<Width>, Panel> }],
        >::from_vec((0..Capacity::SIZE * Width::SIZE).map(|at| {
            let panel = at / (Panel::SIZE * Width::SIZE);
            let feature = at / (Panel::SIZE * block) % (Width::SIZE / block) * block + at % block;
            let row = panel * Panel::SIZE + at / block % Panel::SIZE;
            bf16::from_f32(sample(row, feature))
        }))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let weight = HostTensor::<bf16, m![Projected, Width]>::from_vec(
            (0..Projected::SIZE * Width::SIZE).map(|at| {
                bf16::from_f32(if at % Width::SIZE == source(at / Width::SIZE) {
                    1.0
                } else {
                    0.0
                })
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let gain = HostTensor::<bf16, m![Head]>::from_vec(std::iter::repeat_n(
            bf16::from_f32(1.0),
            Head::SIZE,
        ))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let norm = Norm::new(Parameter::new(gain));
        let output = launch(project_and_normalize, (&mut device, input, &weight, &norm))
            .await
            .unwrap()
            .to_host::<m![Heads, Panel, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, head) in output.chunks_exact(Head::SIZE).enumerate() {
            let row = Panel::SIZE + at % Panel::SIZE;
            let first = at / Panel::SIZE * Head::SIZE;
            let expected = |feature| sample(row, source(first + feature));
            let variance = (0..Head::SIZE)
                .map(|feature| expected(feature).powi(2))
                .sum::<f32>()
                / Head::SIZE as f32;
            let inverse = (variance + f32::from_bits(EPSILON as u32)).sqrt().recip();
            for (feature, got) in head.iter().enumerate() {
                let want = bf16::from_f32(expected(feature) * inverse).to_f32();
                assert!(
                    (got.to_f32() - want).abs() <= 1.0 / 64.0,
                    "row {row}, feature {}: {got:?} != {want}",
                    first + feature
                );
            }
        }
    }
}
