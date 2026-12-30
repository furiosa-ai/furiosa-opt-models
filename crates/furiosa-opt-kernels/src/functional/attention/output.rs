use super::{geometry, gqa};
use crate::Module;
use crate::functional::linear::{Groups, Linear};
use crate::functional::normalization::Spread;
use crate::functional::{linear, normalization};
use crate::primitives::contract::Nest;
use crate::primitives::contramap::ClusterSwap;
use crate::primitives::hardware::layout;
use crate::primitives::hardware::layout::{Lanes, RowGroups as Layout};
use crate::primitives::hardware::ve::{Packets, Routed, Turned};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Contract, Monoid, Transport, ZipWith, contract, contramap, zip_with};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use crate::tensor::quantization::{GroupScales, Quantization, Scaled};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;

type Hidden = geometry::Hidden<4096>;
type QWidth = geometry::QueryWidth<4096>;

/// Rows one contraction pass holds: the switched input pads its row groups to two.
type Tile<Rows> = layout::Tile<Rows, 16>;

type Cluster = m![QWidth / 2048];
type ProjectionSlices = m![Hidden / 32, QWidth % 2048 / 1024];
type Reduced = m![Hidden / 16];
type Weight = DmTensor<bf16, Chip, Cluster, ProjectionSlices, m![Hidden % 32, QWidth % 1024]>;

/// Rows of the staged input that share one slice: one lane group of every tile.
#[derive(Debug, Clone)]
struct Part<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for Part<Rows> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = Rows::SIZE / <Groups<Tile<Rows>> as M>::SIZE;
}

#[derive(Debug, Clone)]
struct Lane<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for Lane<Rows> {
    const NAME: Ident = Ident::new("Lane");
    const SIZE: usize = <Layout<Tile<Rows>>::Lanes as M>::SIZE;
}

type Staging<Rows> = m![Hidden / 2048, QWidth % 2048 / 32, Rows / ({ Symbol<Part<Rows>> }) # 2];

type Input<Rows> =
    DmTensor<bf16, Chip, Cluster, Staging<Rows>, m![Rows % ({ Symbol<Part<Rows>> }), QWidth % 32]>;

type Output<Rows> = DmTensor<bf16, Chip, Cluster, Reduced, m![Rows, Hidden % 16]>;

/// Which tile a lane group of the staged input belongs to: a slice holds one of every tile.
type Tiles<Rows> = m![Rows % ({ Symbol<Part<Rows>> }) / ({ Symbol<Lane<Rows>> })];

type Read<'x, Width, Rows, KvHeads> = DmTensorView<
    'x,
    bf16,
    Chip,
    gqa::Cluster<Rows>,
    m![Width / (Width / KvHeads), { Layout<Rows>::Lanes } # 8 % 4, 1 # 8],
    m![{ linear::Groups<Rows> }, Width % (Width / KvHeads)],
>;

/// The output projection of every live row's attention, each row read as one row of `QWidth`:
/// its heads' values in head order.
impl<
    'x,
    Hidden: AxisName,
    QWidth: AxisName,
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Matrix,
> Module<&'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>> for linear::Affine<Matrix, ()>
where
    Matrix: linear::Matrix<Chip, In = QWidth, Out = Hidden>
        + Borrow<HbmTensor<bf16, Chip, m![Hidden, QWidth]>>,
{
    type Output = Live<Spread<Hidden, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>,
    ) -> Self::Output {
        let (live, rows) = read::<QWidth, _, _, _, _>(input);
        // This output kernel uses a shape-specific contraction and cluster reduction.
        if const { Hidden::SIZE == 4096 && QWidth::SIZE == 4096 } {
            type Width = geometry::Hidden<4096>;
            type InputWidth = geometry::QueryWidth<4096>;

            let weight = self
                .weight
                .borrow()
                .view()
                .relabel::<Chip, m![Width, InputWidth]>();
            let rows = rows.relabel::<Chip,
                gqa::Cluster<Rows>,
                m![InputWidth / (QWidth / KvHeads), { Layout<Rows>::Lanes } # 8 % 4, 1 # 8],
                m![{ linear::Groups<Rows> }, InputWidth % (QWidth / KvHeads)],>();
            // Every live row through the projection; a tile holding no live row is not contracted.
            let result: Spread<Width, Rows> = {
                let input = rows;
                // Contracts tile `tile` of the staged rows with the weight into its cells of
                // `partial`.
                let contract = |device: &mut Device,
                                weight: &Weight,
                                rows: &Input<Rows>,
                                partial: &mut Output<Rows>,
                                tile: usize| {
                    let input = rows.view().tile::<Tiles<Rows>, 1, m![
                        { Tiles<Rows> } = 1 # ({ Tiles<Rows> }),
                        Rows % ({ Symbol<Lane<Rows>> }), InputWidth % 32,
                    ]>(tile);
                    // SAFETY: spatial row groups and the selected lane prefix keep their physical
                    // cells.
                    let input = unsafe {
                        input.reshape::<Chip, Cluster, m![
                            Width / 2048,
                            InputWidth % 2048 / 32,
                            { linear::Groups<Tile<Rows>> } # 2
                        ], m![
                            { Layout<Tile<Rows>>::Lanes } # ({ Symbol<Part<Rows>> }),
                            InputWidth % 32
                        ]>()
                    }
                    .unpad::<m![{ Layout<Tile<Rows>>::Lanes }, InputWidth % 32]>();
                    let lanes: TrfTensor<
                        bf16,
                        Chip,
                        Cluster,
                        ProjectionSlices,
                        m![{ Layout<Tile<Rows>>::Lanes }],
                        m![
                            InputWidth % 1024 / 32,
                            { linear::Groups<Tile<Rows>> } # 2,
                            InputWidth % 32
                        ],
                    > = contramap::<
                        TrfTensor<_, _, _, ProjectionSlices, _, _>,
                        { Transport::Switch(Tu::Sub) },
                        Routed<
                            m![
                                { Layout<Tile<Rows>>::Lanes },
                                InputWidth % 1024 / 32,
                                { linear::Groups<Tile<Rows>> } # 2
                            ],
                            Packets<
                                m![
                                    { Layout<Tile<Rows>>::Lanes },
                                    InputWidth % 1024 / 32,
                                    { linear::Groups<Tile<Rows>> } # 2,
                                    InputWidth % 32 / 16
                                ],
                                m![InputWidth % 16],
                                m![InputWidth % 16],
                                m![{ Layout<Tile<Rows>>::Lanes }],
                                m![InputWidth % 32],
                            >,
                        >,
                        _,
                    >(
                        &mut *device,
                        (
                            input,
                            SwitchConfig::TransposedBroadcast1 {
                                slice1: 2,
                                slice0: 64,
                            },
                        ),
                    );
                    let output = partial.view_mut().tile::<Tiles<Rows>, 1, m![
                        Rows / ({ Symbol<Part<Rows>> }),
                        { Tiles<Rows> } = 1 #{!} ({ Tiles<Rows> }),
                        Rows % ({ Symbol<Lane<Rows>> }), Width % 16,
                    ]>(tile);
                    // SAFETY: each group writes the selected lanes while preserving the owner's row
                    // stride.
                    let output = unsafe {
                        output.reshape::<Chip, Cluster, Reduced, m![
                            { linear::Groups<Tile<Rows>> },
                            { Layout<Tile<Rows>>::Lanes } #{!} ({ Symbol<Part<Rows>> }),
                            Width % 16,
                        ]>()
                    };
                    type Stream<Width, InputWidth> = Packets<
                        m![Width % 16, InputWidth % 1024 / 16, Width % 32 / 16],
                        m![InputWidth % 16],
                        m![InputWidth % 16],
                        m![Width % 16, InputWidth % 1024 / 16],
                        m![Width % 32 / 16, InputWidth % 16],
                    >;
                    type Products<Width, InputWidth, Rows> = Packets<
                        m![
                            Width % 16,
                            InputWidth % 1024 / 16,
                            { linear::Groups<Tile<Rows>> }
                        ],
                        m![Width % 32 / 16, InputWidth % 16],
                    >;
                    type Each<Width, Rows> = m![Width % 16, { linear::Groups<Tile<Rows>> }];
                    type Sums<Width, Rows> = Packets<
                        m![{ Each<Width, Rows> }, Width % 32 / 16],
                        m![{ Layout<Tile<Rows>>::Lanes } # 8],
                        Turned<
                            m![
                                Width % 16 / 4,
                                { linear::Groups<Tile<Rows>> },
                                { Layout<Tile<Rows>>::Lanes }
                            ],
                            m![Width % 4],
                        >,
                    >;
                    contract(
                        &mut *device,
                        Contract::<
                            DmTensor<bf16, _, _, Reduced, m![1]>,
                            { Transport::Direct(Tu::Main) },
                            Nest<
                                Stream<Width, InputWidth>,
                                Products<Width, InputWidth, Rows>,
                                Packets<Each<Width, Rows>, m![Width % 32 / 16]>,
                                Sums<Width, Rows>,
                            >,
                        >::then(LaneMode::Interleaved, |x| {
                            x.reduce_slices::<{ Monoid::Sum }, _, Each<Width, Rows>>()
                        }),
                        (weight.view(), &lanes, output),
                    );
                };
                let weight = contramap::<Weight, { Transport::Tdma }, (), _>(device, weight);
                let mut rows: Input<Rows> = DmTensor::new();
                contramap::<_, { Transport::Tdma }, (), _>(device, (input, rows.view_mut()));
                let mut partial: Output<Rows> = DmTensor::new();
                // Live row group `k` is written in tile `k`: fewer live groups than tiles leave the
                // later tiles out.
                if <Tiles<Rows> as M>::SIZE <= live.count::<Lanes<Rows>>() {
                    #[unroll]
                    for tile in 0..<Tiles<Rows> as M>::SIZE {
                        contract(device, &weight, &rows, &mut partial, tile);
                    }
                } else {
                    for tile in 0..live.count::<Lanes<Rows>>() % <Tiles<Rows> as M>::SIZE {
                        contract(device, &weight, &rows, &mut partial, tile);
                    }
                }
                let exchanged =
                    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, ClusterSwap, _>(
                        device, &partial,
                    );
                let result: Output<Rows> = zip_with(
                    device,
                    ZipWith::<
                        Output<Rows>,
                        Interleave<
                            linear::Groups<Rows>,
                            m![{ Layout<Rows>::Lanes }, Width % 16 / 8],
                        >,
                    >::on(|pair, ()| pair.zip_add()),
                    (partial.view(), exchanged.view(), ()),
                );
                // SAFETY: both clusters now contain the complete sum in the same row-major cells.
                unsafe { result.reshape() }
            };
            return live.with(result.relabel());
        }
        project(self, device, (live, rows))
    }
}

/// The channel-scaled output projection of every live row's attention, its codes restored to the
/// BF16 tiles the general BF16 projection contracts.
impl<
    'x,
    Hidden: AxisName,
    QWidth: AxisName,
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
> Module<&'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>>
    for Scaled<
        HbmTensor<f8e4m3, Chip, m![Hidden, QWidth]>,
        HbmTensor<f32, Chip, m![Hidden, 1 # 8]>,
        { Quantization::Fp8Channel },
    >
{
    type Output = Live<Spread<Hidden, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>,
    ) -> Self::Output {
        let rows = read::<QWidth, _, _, _, _>(input);
        project(&linear::Affine::new(self, ()), device, rows)
    }
}

/// The block-scaled output projection of every live row's attention, each row read as one row of
/// `QWidth` as the BF16 projection reads it.
impl<
    'x,
    Hidden: AxisName,
    QWidth: AxisName,
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const Q: Quantization,
    Extra,
> Module<&'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>>
    for Scaled<
        HbmTensor<f4e2m1, Chip, m![Hidden, QWidth]>,
        HbmTensor<f8e4m3, Chip, GroupScales<QWidth, Hidden>>,
        Q,
        Extra,
    >
where
    Self: Module<
            (
                Live<PhantomData<Rows>, Rows>,
                Read<'x, QWidth, Rows, KvHeads>,
            ),
            Output = Live<Spread<Hidden, Rows>, Rows>,
        >,
{
    type Output = Live<Spread<Hidden, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>,
    ) -> Self::Output {
        self.forward(device, read::<QWidth, _, _, _, _>(input))
    }
}

/// The live rows and each row's attention as one row of `Width`: its heads' values in head order.
fn read<Width: AxisName, Rows: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    input: &Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>,
) -> (
    Live<PhantomData<Rows>, Rows>,
    Read<'_, Width, Rows, KvHeads>,
) {
    const { assert!(Width::SIZE == KvHeads::SIZE * Groups::SIZE * Head::SIZE) };
    // SAFETY: each physical class keeps its cells; the head index and each head's values
    // become the high and low digits of `Width`, while row coordinates stay in place.
    (input.with(PhantomData), unsafe {
        input.value().view().reshape()
    })
}

/// Every live row's attention, read as `rows`, through `projection`'s contraction of BF16 tiles,
/// written to the feature slices the next projection reads.
fn project<'x, Hidden, QWidth, Rows, KvHeads, Matrix>(
    projection: &linear::Affine<Matrix, ()>,
    device: &mut Device,
    (live, rows): (
        Live<PhantomData<Rows>, Rows>,
        Read<'x, QWidth, Rows, KvHeads>,
    ),
) -> Live<Spread<Hidden, Rows>, Rows>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Rows: AxisName,
    KvHeads: AxisName,
    Matrix: linear::Matrix<Chip, In = QWidth, Out = Hidden>,
{
    let group = |at| {
        rows.clone().tile::<Layout<Rows>::Groups, 1, m![
            { Layout<Rows>::Selected },
            QWidth % (QWidth / KvHeads)
        ]>(at)
    };
    let projected = projection.forward(&mut *device, (live, rows.clone(), group));
    let mut output: Spread<Hidden, Rows> = DmTensor::new();
    live.cover::<Lanes<Rows>, _>(
        &mut (device, &mut output),
        (
            |(device, output)| {
                contramap::<_, { Transport::Tdma }, (), _>(device, (projected
                    .view(), output.view_mut()))
            },
            |(device, output), packet| {
                contramap::<_, { Transport::Tdma }, (), _>(device, (Linear::<QWidth, Hidden>::group(&projected, packet), output
                        .view_mut()
                        .tile::<Layout<Rows>::Groups, 1, Layout<Rows>::GroupMut<
                            m![Hidden % ({ Symbol<normalization::Chunk<Hidden>> })],
                        >>(packet)));
            },
            |(device, output), row| {
                contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view().tile::<m![Rows], 1, m![
                Hidden / (Hidden / ({ linear::kernel::Passes<QWidth, Hidden> })),
                Rows = 1 # Rows,
                Hidden % ({ linear::kernel::Block<QWidth, Hidden> }) / 4,
                Hidden % 4
            ]>(row), output.view_mut().tile::<
                    m![Rows],
                    1,
                    m![Rows = 1 #{!} Rows, Hidden % ({ Symbol<normalization::Chunk<Hidden>> })],
                >(row)));
            },
        ),
    );
    live.with(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::tests::{Head, KvHeads};
    use crate::functional::linear::nvfp4::tests::projection;
    use crate::functional::normalization::RowMajor;
    use crate::functional::normalization::tests::random;
    use crate::primitives::hardware::layout::Sixteen;
    use crate::tensor::live::tests::count;
    use crate::tensor::quantization::{Activations, ScalePoint};
    use crate::tensor::scalar::Value;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;
    use std::ops::Range;

    /// Live rows of a partial launch: one whole row group and part of the next.
    const LIVE: usize = 11;

    #[device(chip = 1)]
    fn attended_rows<H: AxisName, G: AxisName, P>(
        device: &mut Device,
        output: &P,
        live: &Value,
        attended: &HbmTensor<bf16, Chip, m![Sixteen, KvHeads, G, Head]>,
    ) -> HbmTensor<bf16, Chip, RowMajor<H, Sixteen>>
    where
        P: DeviceSend
            + for<'x> Module<
                &'x Live<gqa::Attended<Sixteen, KvHeads, G, Head>, Sixteen>,
                Output = Live<Spread<H, Sixteen>, Sixteen>,
            >,
    {
        let value = attended.to_dm(&mut device.tdma);
        let attended: Live<gqa::Attended<Sixteen, KvHeads, G, Head>, Sixteen> =
            Live::<(), Sixteen>::read(live).with(value);
        output
            .forward(&mut *device, &attended)
            .value()
            .to_hbm(&mut device.tdma)
    }

    /// Each live row's attended heads, read in head order as one input row, project to the FP32
    /// product with the output weight; the 4096-wide contraction rounds each cluster's half-row
    /// partial to BF16 before adding the two.
    async fn projects_attended_rows<H: AxisName, G: AxisName, Q: AxisName>(device: &mut Device) {
        let live = count(LIVE).to_hbm(&mut device.pdma).await.unwrap();
        let attended = random(Sixteen::SIZE * Q::SIZE, 0x3f84_d5b5);
        let weight = random(H::SIZE * Q::SIZE, 0xb547_0917);
        let output = linear::Affine::new(
            HostTensor::<bf16, m![H, Q]>::from_vec(weight.clone())
                .to_hbm::<Chip, m![H, Q]>(&mut device.pdma)
                .await
                .unwrap(),
            (),
        );
        let input = HostTensor::<bf16, m![Sixteen, KvHeads, G, Head]>::from_vec(attended.clone())
            .to_hbm::<Chip, m![Sixteen, KvHeads, G, Head]>(&mut device.pdma)
            .await
            .unwrap();
        let projected: HbmTensor<bf16, Chip, RowMajor<H, Sixteen>> =
            launch(attended_rows, (&mut *device, &output, &live, &input))
                .await
                .unwrap();
        let projected = projected
            .to_host::<RowMajor<H, Sixteen>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in 0..LIVE {
            for column in 0..H::SIZE {
                let partial = |inputs: Range<usize>| -> f32 {
                    inputs
                        .map(|at| {
                            attended[row * Q::SIZE + at].to_f32()
                                * weight[column * Q::SIZE + at].to_f32()
                        })
                        .sum()
                };
                let (low, high) = (partial(0..Q::SIZE / 2), partial(Q::SIZE / 2..Q::SIZE));
                let expected = low + high;
                let tolerance = (low.abs() + high.abs()) / 128.0 + expected.abs() / 256.0 + 1e-3;
                let got = projected[row * H::SIZE + column].to_f32();
                assert!(
                    (got - expected).abs() <= tolerance,
                    "{} wide, row {row} column {column}: {got} vs {expected}",
                    H::SIZE,
                );
            }
        }
    }

    /// The general and the 4096-wide contractions project each live row's heads in head order.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_attended_rows_in_head_order() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attended_rows.topology());

        projects_attended_rows::<
            geometry::Hidden<4096>,
            geometry::QueryGroups<4>,
            geometry::QueryWidth<4096>,
        >(&mut device)
        .await;
    }

    /// Block-scaled weights project each live row's heads in head order as BF16 inputs: the exact
    /// sum times the weight tensor scale, within one BF16 rounding and FP32 accumulation error.
    #[tokio::test(flavor = "current_thread")]
    async fn block_scaled_projects_bf16_attended_rows() {
        type H = geometry::Hidden<2048>;
        type G = geometry::QueryGroups<2>;
        type Q = geometry::QueryWidth<2048>;
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attended_rows.topology());
        let live = count(LIVE).to_hbm(&mut device.pdma).await.unwrap();
        let attended = random(Sixteen::SIZE * Q::SIZE, 0x3f84_d5b5);
        let codes: Vec<f4e2m1> = (0..H::SIZE * Q::SIZE)
            .map(|at| f4e2m1::from_bits((at * 7 + at / 13) as u8 & 15))
            .collect();
        let scales: Vec<f8e4m3> = random(H::SIZE * Q::SIZE / 16, 0xb547_0917)
            .iter()
            .map(|seed| f8e4m3::from_f32(2f32.powf(6.0 * seed.to_f32() + 2.0)))
            .collect();
        let weight_scale_2 = 0.00017293295240961015;
        let output = projection::<
            Q,
            H,
            _,
            { Quantization::nvfp4(Activations::Bf16, ScalePoint::Late) },
        >(&mut device, &codes, &scales, (), weight_scale_2)
        .await;
        let input = HostTensor::<bf16, m![Sixteen, KvHeads, G, Head]>::from_vec(attended.clone())
            .to_hbm::<Chip, m![Sixteen, KvHeads, G, Head]>(&mut device.pdma)
            .await
            .unwrap();
        let projected: HbmTensor<bf16, Chip, RowMajor<H, Sixteen>> =
            launch(attended_rows, (&mut device, &output, &live, &input))
                .await
                .unwrap();
        let projected = projected
            .to_host::<RowMajor<H, Sixteen>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let scale = f64::from(weight_scale_2);
        for row in 0..LIVE {
            for column in 0..H::SIZE {
                let (sum, magnitude) = (0..Q::SIZE)
                    .map(|at| {
                        let weight = codes[column * Q::SIZE + at].to_f32()
                            * scales[(column * Q::SIZE + at) / 16].to_f32();
                        f64::from(weight) * f64::from(attended[row * Q::SIZE + at].to_f32())
                    })
                    .fold((0.0, 0.0), |(sum, magnitude), term: f64| {
                        (sum + term, magnitude + term.abs())
                    });
                let exact = sum * scale;
                let bound = exact.abs() / 128.0 + magnitude * scale / f64::from(1 << 14);
                let got = f64::from(projected[row * H::SIZE + column].to_f32());
                assert!(
                    (got - exact).abs() <= bound,
                    "row {row} column {column}: {got} against {exact}"
                );
            }
        }
    }
}
