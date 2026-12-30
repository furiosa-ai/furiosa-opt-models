use super::tiling::{capacity, last};
use crate::Module;
use crate::functional::normalization::rms_norm::share;
use crate::functional::normalization::{FeatureSlices, Offset, Part};
use crate::primitives::Prefix;

use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{Monoid, Reduce, Transport, contramap, reduce};
use crate::tensor::Chip;
use crate::tensor::live::{Live, Rows};
use furiosa_opt_std::prelude::*;
pub(crate) use residency::{Fill, Selection, Spill};

pub(crate) mod kernel;
mod residency;
/// The rows one span loop trip holds: a norm's two cluster halves of 256 rows.
pub(crate) type Span = Rows<512>;
pub(crate) type Scale<Width, Rows> =
    DmTensor<bf16, Chip, m![Rows / (Rows / 2)], FeatureSlices<Width>, Offset<Width>>;
/// A span's rows, each cluster's half of them in the feature slices a chunk of features at a time.
pub(crate) type Owned<Width, All, Chips = Chip> = DmTensor<
    bf16,
    Chips,
    m![All / (All / 2)],
    FeatureSlices<Width>,
    m![All % (All / 2), { Offset<Width> }],
>;

/// A span's rows in one cluster's half.
type Half = m![Span % (Span / 2)];
const FEW: usize = 8;
type Few = m![{ Half } = { FEW }];

/// A width whose norm runs a cluster's half of a span in tiles of `Capacity` rows, then a last one
/// of `Last` rows: the rows its vector registers hold, which the norm checks.
pub(crate) trait Tiled: AxisName {
    type Capacity;
    type Last;
}

/// A norm whose gain is in HBM writes it to DM for each span it normalizes.
impl<Width, R: AxisName, const EPSILON: usize, const CAPACITY: usize, const LAST: usize>
    Module<&Live<Owned<Width, Span>, R>> for super::RmsNorm<Width, EPSILON, Chip>
where
    Width: Tiled<Capacity = Rows<CAPACITY>, Last = Rows<LAST>>,
{
    type Output = Live<Owned<Width, Span>, R>;

    fn forward(&self, context: &mut Device, rows: &Live<Owned<Width, Span>, R>) -> Self::Output {
        let staged = stage_gain(context, self);
        staged.forward(context, rows)
    }
}

/// The live rows of each cluster's half of a span, capped at the half; the norm keeps them.
impl<Width, R: AxisName, const EPSILON: usize, const CAPACITY: usize, const LAST: usize>
    Module<&Live<Owned<Width, Span>, R>>
    for super::RmsNorm<Width, EPSILON, Chip, Scale<Width, Span>>
where
    Width: Tiled<Capacity = Rows<CAPACITY>, Last = Rows<LAST>>,
{
    type Output = Live<Owned<Width, Span>, R>;

    fn forward(&self, context: &mut Device, rows: &Live<Owned<Width, Span>, R>) -> Self::Output {
        self.normalize_span(context, rows, reach::<Span>(rows.rows()) <= FEW)
    }
}

impl<Width: AxisName, const EPSILON: usize>
    super::RmsNorm<Width, EPSILON, Chip, Scale<Width, Span>>
{
    /// Use the eight-row tile only for a pure decode launch with at most eight live rows.
    pub(crate) fn normalize_span<R: AxisName, const CAPACITY: usize, const LAST: usize>(
        &self,
        context: &mut Device,
        rows: &Live<Owned<Width, Span>, R>,
        short_decode: bool,
    ) -> Live<Owned<Width, Span>, R>
    where
        Width: Tiled<Capacity = Rows<CAPACITY>, Last = Rows<LAST>>,
    {
        let reach = reach::<Span>(rows.rows());
        let gain: VrfTensor<f32, Chip, m![Span / (Span / 2)], FeatureSlices<Width>, Offset<Width>> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context,
                self.weight().view(),
            );
        // The variances of the rows each slice holds, reduced over the slices of their features.
        let mut variance: DmTensor<f32, Chip, m![Span / (Span / 2)], m![256], m![{ Half }, 1 # 8]> =
            DmTensor::new();
        if short_decode {
            reduce(
                &mut *context,
                Reduce::<
                    { Monoid::Sum },
                    DmTensor<
                        f32,
                        Chip,
                        m![Span / (Span / 2)],
                        m![256],
                        m![{ kernel::Place<Half, FEW> }, 1 # 8],
                    >,
                    Along<Width, kernel::Eights<Few, Offset<Width>>, Few, m![1 # 2], Everywhere>,
                >::on(
                    |x| x.narrow().square(),
                    |sum| {
                        sum.div(const { Width::SIZE as f32 })
                            .pad()
                            .plus(const { share::<EPSILON>(<Part<Width> as M>::SIZE) })
                    },
                ),
                (
                    rows.value()
                        .view()
                        .tile::<Half, FEW, m![{ kernel::Window<Half, FEW> }, { Offset<Width> }]>(0)
                        .unpad::<m![{ Few }, { Offset<Width> }]>(),
                    variance
                        .view_mut()
                        .tile::<Half, FEW, m![{ kernel::Place<Half, FEW> }, 1 # 8]>(0),
                    Prefix::<Few>::new(reach),
                ),
            );
        } else {
            reduce(
                &mut *context,
                Reduce::<
                    { Monoid::Sum },
                    DmTensor<f32, Chip, m![Span / (Span / 2)], m![256], m![{ Half }, 1 # 8]>,
                    Along<Width, kernel::Eights<Half, Offset<Width>>, Half, m![1 # 2], Everywhere>,
                >::on(
                    |x| x.narrow().square(),
                    |sum| {
                        sum.div(const { Width::SIZE as f32 })
                            .pad()
                            .plus(const { share::<EPSILON>(<Part<Width> as M>::SIZE) })
                    },
                ),
                (
                    rows.value().view(),
                    variance.view_mut(),
                    Prefix::<Half>::new(reach),
                ),
            );
        }
        // SAFETY: the reduction broadcasts each scalar to the original feature partitions.
        let variance: DmTensor<
            f32,
            Chip,
            m![Span / (Span / 2)],
            FeatureSlices<Width>,
            m![{ Half }, 1 # 8],
        > = unsafe { variance.reshape() };
        let input = (rows.value(), &variance, &gain);
        let mut output = Owned::<Width, Span>::new();
        if short_decode {
            kernel::normalize::<FEW, _, _, _, _>(context, input, &mut output, 0, reach);
        } else {
            tiles::<Width, CAPACITY, LAST>(context, input, &mut output, reach);
        }
        rows.with(output)
    }
}

/// A norm with its retained gain written once in DM, where its forward on a span's rows reads it.
pub(crate) fn stage_gain<Width: AxisName, const EPSILON: usize>(
    device: &mut Device,
    norm: &super::RmsNorm<Width, EPSILON, Chip>,
) -> super::RmsNorm<Width, EPSILON, Chip, Scale<Width, Span>> {
    super::RmsNorm::new(contramap::<
        DmTensor<_, _, _, _, _>,
        { Transport::Tdma },
        (),
        _,
    >(device, norm.weight().tensor()))
}

/// A cluster's half of a span normalized into `output` in tiles of `CAPACITY` rows, then a last one
/// of `LAST` rows; each tile's rows past the live ones keep stale values.
fn tiles<Width: AxisName, const CAPACITY: usize, const LAST: usize>(
    context: &mut Device,
    input: kernel::Inputs<'_, m![Span / (Span / 2)], FeatureSlices<Width>, Half, Offset<Width>>,
    output: &mut Owned<Width, Span>,
    reach: usize,
) {
    const {
        assert!(CAPACITY == capacity::<Offset<Width>>());
        assert!(LAST == last::<Half, Offset<Width>>());
    };
    #[unroll]
    for tile in 0..const { (Half::SIZE - LAST) / CAPACITY } {
        let start = tile * CAPACITY;
        kernel::normalize::<CAPACITY, _, _, _, _>(context, input, output, start, reach - start);
    }
    let start = Half::SIZE - LAST;
    kernel::normalize::<LAST, _, _, _, _>(context, input, output, start, reach - start);
}

/// Rows of each cluster's half of `Rows` that the first `rows` rows fill: `rows` capped at the
/// half, spelled without a comparison since `rows` is a runtime count; no step goes negative.
pub(crate) fn reach<Rows: AxisName>(rows: usize) -> usize {
    let half = Rows::SIZE / 2;
    rows + rows / (half + 1) * half - rows / (half + 1) * rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::activation::elementwise::add::Add;
    use crate::functional::attention::geometry::Hidden;
    use crate::functional::normalization::tests::random;
    use crate::functional::normalization::{Blocked, EPSILON, RmsNorm};
    use crate::tensor::Parameter;
    use crate::tensor::live::tests::count;
    use crate::tensor::scalar::Value;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    impl Tiled for Hidden<1024> {
        type Capacity = Rows<126>;
        type Last = Rows<4>;
    }

    impl Tiled for Hidden<2048> {
        type Capacity = Rows<126>;
        type Last = Rows<4>;
    }

    impl Tiled for Hidden<2560> {
        type Capacity = Rows<126>;
        type Last = Rows<4>;
    }

    impl Tiled for Hidden<4096> {
        type Capacity = Rows<126>;
        type Last = Rows<4>;
    }

    impl Tiled for Hidden<5120> {
        type Capacity = Rows<125>;
        type Last = Rows<6>;
    }

    impl Tiled for Hidden<6656> {
        type Capacity = Rows<125>;
        type Last = Rows<6>;
    }

    type Stored<W> = HbmTensor<bf16, Chip, Blocked<W, Span>>;

    #[test]
    fn accepts_gain_in_dm_and_live_rows() {
        fn accepts<N>()
        where
            N: for<'a> Module<
                    &'a Live<Owned<Hidden<4096>, Span>, Span>,
                    Output = Live<Owned<Hidden<4096>, Span>, Span>,
                >,
        {
        }
        accepts::<RmsNorm<Hidden<4096>, EPSILON, Chip, Scale<Hidden<4096>, Span>>>();
    }

    /// A span's live rows normalized, then added to themselves as a layer's residual adds them.
    #[device(chip = 1)]
    fn residual<W: AxisName>(
        device: &mut Device,
        norm: &RmsNorm<W, EPSILON, Chip>,
        rows: &Value,
        input: &Stored<W>,
        output: &mut Stored<W>,
    ) where
        RmsNorm<W, EPSILON, Chip>:
            for<'t> Module<&'t Live<Owned<W, Span>, Span>, Output = Live<Owned<W, Span>, Span>>,
    {
        let live = Live::<(), Span>::read(rows);
        let tile = live.with(Fill.forward(&mut *device, (input, live)));
        let normalized = Module::forward(norm, &mut *device, &tile);
        let sum = Module::forward(&Add, &mut *device, (&normalized, &tile));
        Spill.forward(&mut *device, (output, sum.value(), live));
    }

    /// `bf16(bf16(x * gain / sqrt(mean(x²) + epsilon)) + x)` of every row, FP32 statistics.
    fn definition(rows: &[bf16], gain: &[bf16]) -> Vec<f32> {
        let width = gain.len();
        rows.chunks_exact(width)
            .flat_map(|row| {
                let mean = row.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / width as f32;
                let inverse = 1.0 / (mean + 1e-6).sqrt();
                row.iter().zip(gain).map(move |(v, g)| {
                    let normalized = bf16::from_f32(v.to_f32() * inverse * g.to_f32()).to_f32();
                    bf16::from_f32(normalized + v.to_f32()).to_f32()
                })
            })
            .collect()
    }

    async fn residual_matches_the_definition<W: AxisName>(device: &mut Device)
    where
        RmsNorm<W, EPSILON, Chip>:
            for<'t> Module<&'t Live<Owned<W, Span>, Span>, Output = Live<Owned<W, Span>, Span>>,
    {
        let width = W::SIZE;
        let values = random(Span::SIZE * width, 0x9e37_79b9_7f4a_7c15 ^ width as u64);
        let gain = random(width, 0x0123_4567_89ab_cdef);
        let expected = definition(&values, &gain);
        let input = HostTensor::<bf16, m![Span, W]>::from_vec(values)
            .to_hbm::<Chip, Blocked<W, Span>>(&mut device.pdma)
            .await
            .unwrap();
        let norm = RmsNorm::new(Parameter::new(
            HostTensor::<bf16, m![W]>::from_vec(gain)
                .to_hbm::<Chip, m![W]>(&mut device.pdma)
                .await
                .unwrap(),
        ));
        for live in [1, 200, 300, 512] {
            let rows = count(live).to_hbm(&mut device.pdma).await.unwrap();
            let mut output = HostTensor::<bf16, m![Span, W]>::zero()
                .to_hbm::<Chip, Blocked<W, Span>>(&mut device.pdma)
                .await
                .unwrap();
            launch(residual, (&mut *device, &norm, &rows, &input, &mut output))
                .await
                .unwrap();
            let actual = output
                .to_host::<m![Span, W]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let rows = actual.iter().zip(&expected).take(live * width);
            for (index, (got, expected)) in rows.enumerate() {
                assert!(
                    (got.to_f32() - expected).abs() <= 0.02 * expected.abs().max(1.0),
                    "width {width}, {live} live rows, row {} feature {}: {} vs {expected}",
                    index / width,
                    index % width,
                    got.to_f32(),
                );
            }
        }
    }

    /// The span's norm and residual add at every listed hidden width, padded feature slices
    /// included, match the definition on each live row.
    #[tokio::test(flavor = "current_thread")]
    async fn residual_matches_at_every_width() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        residual_matches_the_definition::<Hidden<1024>>(&mut device).await;
        residual_matches_the_definition::<Hidden<2048>>(&mut device).await;
        residual_matches_the_definition::<Hidden<2560>>(&mut device).await;
        residual_matches_the_definition::<Hidden<4096>>(&mut device).await;
        residual_matches_the_definition::<Hidden<5120>>(&mut device).await;
        residual_matches_the_definition::<Hidden<6656>>(&mut device).await;
    }
}
