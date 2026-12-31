//! Apply a row norm at the projection's panel or head layout.

use super::{Blocked, Chunk, Element, Spread};
use crate::functional::linear::panels::{Count, FeaturePanels};
use crate::functional::rotary::NormalizedHeads;
use crate::primitives::{Transport, contramap};
use crate::tensor::{dm, live::Live, prelude::*, view};

/// Projected heads in the feature-block layout read directly by normalization.
pub struct ProjectedHeads<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    pub(crate) HbmTensor<bf16, C, m![{ N<R, T> }, Heads, { Blocked<H, T> }]>,
);

pub(crate) type Rows<R, W, C> = HbmTensor<bf16, C, m![R, W]>;
type N<R, T> = Symbol<Count<R, T>>;
type NormPanel<W, T, C> = Spread<W, T, C>;

impl<R: AxisName, T: AxisName, C: M, W: AxisName> FeaturePanels<W, Chunk<W>, R, T, C> {
    /// Apply an existing norm on row panels and leave each result in contiguous feature blocks.
    #[inline(always)]
    pub(crate) fn normalize(
        device: &mut Device,
        mut norm: impl FnMut(&mut Device, &NormPanel<W, T, C>) -> NormPanel<W, T, C>,
        input: &Rows<R, W, C>,
        work: &Live<(), R, T>,
    ) -> Self {
        let mut output = Self::new();
        for panel in 0..work.blocks() {
            let rows = Count::<R, T>::read(input, panel);
            let rows = contramap::<NormPanel<W, T, C>, { Transport::Tdma }, (), _>(device, &*rows);
            let normalized = norm(device, &rows);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    normalized.view(),
                    view::tile::<
                        m![{ N<R, T> }],
                        1,
                        m![ { N<R, T> } = 1 #{!} ({ N<R, T> }), { Blocked<W, T> }, ],
                        _,
                    >(output.view_mut(), panel),
                ),
            );
        }
        output
    }
}

impl<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>
    ProjectedHeads<R, Heads, H, T, C>
{
    /// Normalize a panel whose feature blocks already hold all rows for one head.
    #[inline(always)]
    pub(crate) fn normalize(
        &self,
        device: &mut Device,
        norm: impl FnMut(&mut Device, &NormPanel<H, T, C>) -> NormPanel<H, T, C>,
        panel: usize,
    ) -> NormalizedHeads<Heads, T, H, C> {
        let input = view::tile::<
            m![{ N<R, T> }],
            1,
            m![{ N<R, T> } = 1 # ({ N<R, T> }), Heads, { Blocked<H, T> }],
            _,
        >(self.0.view(), panel);
        NormalizedHeads::each(device, norm, |device, head| {
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![Heads],
                    1,
                    m![ { N<R, T> } = 1 # ({ N<R, T> }), Heads = 1 # Heads, { Blocked<H, T> }, ],
                    _,
                >(input.clone(), head),
            )
        })
    }
}

impl<Heads: AxisName, H: AxisName, T: AxisName, C: M> NormalizedHeads<Heads, T, H, C> {
    /// Normalize a panel whose rows hold consecutive heads in head order.
    #[inline(always)]
    pub(crate) fn normalize<R: AxisName>(
        device: &mut Device,
        norm: impl FnMut(&mut Device, &NormPanel<H, T, C>) -> NormPanel<H, T, C>,
        input: &HbmTensor<bf16, C, m![R, Heads, H]>,
        panel: usize,
    ) -> Self {
        let input = Count::<R, T>::heads(input, panel);
        Self::each(device, norm, |device, head| {
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![Heads], 1, m![T, Heads = 1 # Heads, H], _>(input.view(), head),
            )
        })
    }

    /// A panel's heads as rows, each normalized alone by `norm`.
    #[inline(always)]
    fn each(
        device: &mut Device,
        mut norm: impl FnMut(&mut Device, &NormPanel<H, T, C>) -> NormPanel<H, T, C>,
        mut read: impl FnMut(&mut Device, usize) -> NormPanel<H, T, C>,
    ) -> Self {
        let mut output = dm();
        for at in 0..Heads::SIZE {
            let rows = read(device, at);
            let normalized = norm(device, &rows);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    normalized.view(),
                    view::tile::<m![Heads], 1, m![Heads = 1 #{!} Heads, { Element<H, T> }], _>(
                        output.view_mut(),
                        at,
                    ),
                ),
            );
        }
        Self(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::linear::linear;
    use crate::functional::linear::panels::FeatureBlock;
    use crate::functional::normalization::EPSILON;
    use crate::modules::normalization::RmsNorm;
    use crate::modules::shape::Reshape;
    use crate::tensor::{Ones, Parameter, scalar::F32};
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
    type Norm = RmsNorm<Head, F32<EPSILON>, Chip, Ones<Parameter<m![Head]>>>;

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
        let mut panels = FeaturePanels::<Projected, Chunk<Head>, Capacity, Panel, Chip>::new();
        linear(device, (&work.with(input), weight, &(), &mut panels));
        let heads = Module::forward(
            &Reshape::<m![Heads, Head]>::default(),
            device,
            work.with(panels),
        )
        .into_value();
        let normalized = heads.normalize(device, |device, rows| norm.forward(device, rows), 1);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &normalized.0)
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
        let norm = Norm::new(Ones(Parameter::new(gain)));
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
