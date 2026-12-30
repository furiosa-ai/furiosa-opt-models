//! Apply a row norm at the projection's panel or head layout.

use super::{Blocked, Chunk, Element, Learned, RmsNorm, Spread};
use crate::Module;
use crate::functional::linear::panels::{Count, FeaturePanels, read, read_heads};
use crate::functional::rotary::NormalizedHeads;
use crate::functional::shape::Reshape;

use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// Panel-resident heads awaiting per-panel normalization and rotation in SRAM.
pub struct DeferredHeadNorm<X, R: AxisName, T: AxisName, Norm> {
    rows: Live<X, R, T>,
    norm: Norm,
}

impl<X, R: AxisName, T: AxisName, Norm> DeferredHeadNorm<X, R, T, Norm> {
    pub(crate) fn new(rows: Live<X, R, T>, norm: Norm) -> Self {
        Self { rows, norm }
    }

    pub(crate) fn work(&self) -> Live<(), R, T> {
        self.rows.with(())
    }

    pub(crate) fn value(&self) -> &X {
        self.rows.value()
    }

    pub(crate) fn norm(&self) -> &Norm {
        &self.norm
    }
}

/// Projected heads in the feature-block layout read directly by normalization.
pub struct ProjectedHeads<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    HbmTensor<bf16, C, m![{ N<R, T> }, Heads, { Blocked<H, T> }]>,
);

impl<O, Heads, Head, R, T, C> Module<Live<FeaturePanels<O, Chunk<Head>, R, T, C>, R, T>>
    for Reshape<m![Heads, Head]>
where
    O: AxisName,
    Heads: AxisName,
    Head: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
{
    type Output = Live<ProjectedHeads<R, Heads, Head, T, C>, R, T>;

    fn forward(
        &self,
        _: &mut Device,
        input: Live<FeaturePanels<O, Chunk<Head>, R, T, C>, R, T>,
    ) -> Self::Output {
        const {
            assert!(O::SIZE == Heads::SIZE * Head::SIZE);
            assert!(Head::SIZE.is_multiple_of(Chunk::<Head>::SIZE));
        }
        let work = input.with(());
        // SAFETY: O == Heads * Head and each head holds whole norm feature chunks in stored order.
        work.with(ProjectedHeads(unsafe {
            input.into_value().into_inner().reshape()
        }))
    }
}

type Rows<R, W, C> = HbmTensor<bf16, C, m![R, W]>;
type N<R, T> = Symbol<Count<R, T>>;
type NormPanel<W, T, C> = Spread<W, T, C>;

impl<W: AxisName, const EPSILON: usize, C: M, P, R: AxisName, T: AxisName>
    Module<&Live<Rows<R, W, C>, R, T>> for RmsNorm<W, EPSILON, C, P>
where
    P: Learned<W, C>,
{
    type Output = Live<FeaturePanels<W, Chunk<W>, R, T, C>, R, T>;

    fn forward(&self, device: &mut Device, input: &Live<Rows<R, W, C>, R, T>) -> Self::Output {
        input.with(normalize(device, self, input.value(), &input.with(())))
    }
}

/// Apply an existing norm on row panels and leave each result in contiguous feature blocks.
pub(crate) fn normalize<R: AxisName, T: AxisName, C: M, W: AxisName>(
    device: &mut Device,
    norm: &impl for<'a> Module<&'a NormPanel<W, T, C>, Output = NormPanel<W, T, C>>,
    input: &Rows<R, W, C>,
    work: &Live<(), R, T>,
) -> FeaturePanels<W, Chunk<W>, R, T, C> {
    let mut output = FeaturePanels::new();
    for panel in 0..work.blocks() {
        let rows = read::<R, T, _, _, _>(input, panel);
        let rows = contramap::<NormPanel<W, T, C>, { Transport::Tdma }, (), _>(device, &rows);
        let normalized = norm.forward(device, &rows);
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
pub(crate) fn blocked_heads<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    norm: &impl for<'a> Module<&'a NormPanel<H, T, C>, Output = NormPanel<H, T, C>>,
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
pub(crate) fn row_heads<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    norm: &impl for<'a> Module<&'a NormPanel<H, T, C>, Output = NormPanel<H, T, C>>,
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

fn heads<Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    norm: &impl for<'a> Module<&'a NormPanel<H, T, C>, Output = NormPanel<H, T, C>>,
    mut read: impl FnMut(&mut Device, usize) -> NormPanel<H, T, C>,
) -> NormalizedHeads<Heads, T, H, C> {
    let mut output = NormalizedHeads::<Heads, T, H, C>::new();
    for at in 0..Heads::SIZE {
        let rows = read(device, at);
        let normalized = norm.forward(device, &rows);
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
    use crate::functional::linear::panels::FeatureBlock;
    use crate::functional::linear::rows::panels::blocked;
    use crate::functional::normalization::{EPSILON, UnitRmsNorm};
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
        let panels = blocked::<_, _, Chunk<Head>, _, _, _, _>(device, weight, &input, &work);
        let heads = Module::forward(
            &Reshape::<m![Heads, Head]>::default(),
            device,
            work.with(panels),
        )
        .into_value();
        blocked_heads(device, norm, &heads, 1).to_hbm(&mut device.tdma)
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
