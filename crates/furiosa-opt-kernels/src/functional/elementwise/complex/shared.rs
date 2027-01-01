//! Products of every row of heads with the same coefficients.

use super::{Coefficients, InputHalf, OutputHalf, Row, Sixteens};
use crate::functional::elementwise::{Cast, Mul, cast};
use crate::primitives::zip_with::Unzip;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::layout::{BroadcastClusters as Cluster, Single};
use crate::tensor::{dm, prelude::*, scalar::Float, view};

type Table<Slice, Count, Row, Chips> =
    DmTensor<bf16, Chips, Cluster, Slice, m![{ Count }, OutputHalf, Row]>;

/// Whole heads within each slice.
type HeadTile<Heads, Head, D, Chips> = DmTensor<D, Chips, Cluster, m![{Heads} # 256], m![Head]>;

/// Head rows times coefficients that every row shares: the first `Rotated / 2` pairs of a head
/// turn, the others keep their values, and all are written to the last operand.
impl<Head: AxisName, Rotated: AxisName, Chip: M, Heads: Cells, Out: Float> Mul
    for (
        &HbmTensor<bf16, Chip, m![{ Heads }, Head]>,
        [&Coefficients<Single, Rotated, Chip>; 2],
        &mut HbmTensor<Out, Chip, m![{ Heads }, Head]>,
    )
where
    HeadTile<Heads, Head, bf16, Chip>: Cast<HeadTile<Heads, Head, Out, Chip>>,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, [low, high], rows) = self;
        const {
            assert!(
                Rotated::SIZE > 0
                    && Rotated::SIZE <= Head::SIZE
                    && Rotated::SIZE % 32 == 0
                    && Head::SIZE % Rotated::SIZE == 0
            );
        }
        type HeadSlices<Heads> = m![{Heads} # 256];
        let heads = contramap::<
            DmTensor<bf16, Chip, Cluster, HeadSlices<Heads>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, input);
        let heads: DmTensor<
            bf16,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![InputHalf, {Symbol<Row<Head>>}],
        > = view::relabel(heads);
        let mut prefix: DmTensor<
            bf16,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![InputHalf, {Symbol<Row<Head>>} = (Rotated / 2)],
        > = dm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![{Symbol<Row<Head>>} / (Rotated / 2)],
                    1,
                    m![ InputHalf, {Symbol<Row<Head>>} / (Rotated / 2) = 1 # (Head / Rotated), {Symbol<Row<Head>>} % (Rotated / 2) ],
                    _,
                >(heads.view(), 0),
                prefix.view_mut(),
            ),
        );
        let prefix: DmTensor<
            bf16,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![1, 1, InputHalf, {Symbol<Row<Rotated>>}],
        > = view::relabel(prefix);
        let mut output: DmTensor<
            Out,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![1, 1, OutputHalf, {Symbol<Row<Rotated>>}],
        > = dm();
        let (low, high) = (
            view::relabel::<HbmTensorView<_, Chip, m![Rotated]>, _>(low.view()),
            view::relabel::<HbmTensorView<_, Chip, m![Rotated]>, _>(high.view()),
        );
        let low = contramap::<
            DmTensor<bf16, Chip, Cluster, m![256], m![Rotated]>,
            { Transport::Tdma },
            (),
            _,
        >(device, low);
        let high = contramap::<
            DmTensor<bf16, Chip, Cluster, m![256], m![Rotated]>,
            { Transport::Tdma },
            (),
            _,
        >(device, high);
        let low: Table<HeadSlices<Heads>, m![1], Row<Rotated>, Chip> = view::relabel(low);
        let high: Table<HeadSlices<Heads>, m![1], Row<Rotated>, Chip> = view::relabel(high);
        let mut factors: DmTensor<
            bf16,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![1, 1, OutputHalf, InputHalf, {Symbol<Row<Rotated>>}],
        > = dm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                low.view(),
                view::tile::<
                    m![InputHalf],
                    1,
                    m![1, 1, OutputHalf, InputHalf = 1 #{!} 2, {Symbol<Row<Rotated>>}],
                    _,
                >(factors.view_mut(), 0),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                high.view(),
                view::tile::<
                    m![InputHalf],
                    1,
                    m![1, 1, OutputHalf, InputHalf = 1 #{!} 2, {Symbol<Row<Rotated>>}],
                    _,
                >(factors.view_mut(), 1),
            ),
        );
        type Order<Rotated> = Sixteens<m![OutputHalf, InputHalf], Symbol<Row<Rotated>>>;
        let factors = contramap::<
            VrfTensor<
                f32,
                Chip,
                Cluster,
                HeadSlices<Heads>,
                m![1, 1, OutputHalf, InputHalf, {Symbol<Row<Rotated>>}],
            >,
            { Transport::Direct(Tu::Sub) },
            Order<Rotated>,
            _,
        >(&mut *device, factors.view());
        let mut values: DmTensor<
            bf16,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![1, 1, OutputHalf, InputHalf, {Symbol<Row<Rotated>>}],
        > = dm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (prefix.view(), values.view_mut()));
        let products = map(
            &mut *device,
            Map::<
                DmTensor<
                    bf16,
                    Chip,
                    Cluster,
                    HeadSlices<Heads>,
                    m![1, 1, OutputHalf, InputHalf, {Symbol<Row<Rotated>>}],
                >,
                Order<Rotated>,
            >::fours(|x| x.mul(&factors)),
            values.view(),
        );
        zip_with(
            &mut *device,
            ZipWith::<
                DmTensor<
                    Out,
                    Chip,
                    Cluster,
                    HeadSlices<Heads>,
                    m![1, 1, OutputHalf, {Symbol<Row<Rotated>>}],
                >,
                Unzip<InputHalf, m![OutputHalf], m![{Symbol<Row<Rotated>>} / 16], 16>,
            >::on(|halves| halves.zip_add()),
            (products.view(), output.view_mut()),
        );
        let output: DmTensor<
            Out,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![InputHalf, {Symbol<Row<Head>>} = (Rotated / 2)],
        > = view::relabel(output);
        let heads: HeadTile<Heads, Head, bf16, Chip> = view::relabel(heads);
        let heads: HeadTile<Heads, Head, Out, Chip> = cast(device, heads);
        let mut heads: DmTensor<
            Out,
            Chip,
            Cluster,
            HeadSlices<Heads>,
            m![InputHalf, {Symbol<Row<Head>>}],
        > = view::relabel(heads);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                output.view(),
                view::tile::<
                    m![{Symbol<Row<Head>>} / (Rotated / 2)],
                    1,
                    m![ InputHalf, {Symbol<Row<Head>>} / (Rotated / 2) = 1 #{!} (Head / Rotated), {Symbol<Row<Head>>} % (Rotated / 2) ],
                    _,
                >(heads.view_mut(), 0),
            ),
        );
        let heads: DmTensor<Out, Chip, Cluster, HeadSlices<Heads>, m![Head]> = view::relabel(heads);
        contramap::<_, { Transport::Tdma }, (), _>(device, (heads.view(), rows.view_mut()));
    }
}

#[cfg(test)]
mod tests {
    use super::{Coefficients, Single};
    use crate::functional::attention::tests::Head;
    use crate::functional::elementwise::mul;
    use crate::tensor::{Chip, hbm};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Groups = 2];

    #[device(chip = 1)]
    fn rotate<D: AxisName, R: AxisName>(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![Groups, D]>,
        (low, high): (&Coefficients<Single, R>, &Coefficients<Single, R>),
    ) -> HbmTensor<bf16, Chip, m![Groups, D]> {
        let mut output = hbm();
        mul(device, (input, [low, high], &mut output));
        output
    }

    async fn check_products<D: AxisName, R: AxisName>(device: &mut Device) {
        let input = (0..Groups::SIZE * D::SIZE)
            .map(|at| bf16::from_f32((at * 7 % 137) as f32 / 64.0 - 1.0))
            .collect::<Vec<_>>();
        let low = (0..R::SIZE)
            .map(|i| bf16::from_f32(if i < R::SIZE / 2 { 0.8 } else { 0.6 }))
            .collect::<Vec<_>>();
        let high = (0..R::SIZE)
            .map(|i| bf16::from_f32(if i < R::SIZE / 2 { -0.6 } else { 0.8 }))
            .collect::<Vec<_>>();
        let values = HostTensor::<bf16, m![Groups, D]>::from_vec(input.clone())
            .to_hbm::<Chip, m![Groups, D]>(&mut device.pdma)
            .await
            .unwrap();
        let coefficients: (Coefficients<Single, R>, Coefficients<Single, R>) = (
            HostTensor::<bf16, m![Single, R]>::from_vec(low.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<bf16, m![Single, R]>::from_vec(high.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let actual = launch(
            rotate,
            (&mut *device, &values, (&coefficients.0, &coefficients.1)),
        )
        .await
        .unwrap()
        .to_host::<m![Groups, D]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        for (at, actual) in actual.into_iter().enumerate() {
            let channel = at % D::SIZE;
            let pair = channel % (D::SIZE / 2);
            let expected = if pair < R::SIZE / 2 {
                let start = at / D::SIZE * D::SIZE;
                let coefficient = pair + channel / (D::SIZE / 2) * (R::SIZE / 2);
                let a = bf16::from_f32(input[start + pair].to_f32() * low[coefficient].to_f32());
                let b = bf16::from_f32(
                    input[start + D::SIZE / 2 + pair].to_f32() * high[coefficient].to_f32(),
                );
                bf16::from_f32(a.to_f32() + b.to_f32())
            } else {
                input[at]
            };
            assert_eq!(actual, expected, "channel {at}");
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rounds_products_before_adding() {
        axes![Full = 256, Partial = 512];
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(rotate.topology());
        check_products::<Full, Full>(&mut device).await;
        check_products::<Partial, Head>(&mut device).await;
    }
}
