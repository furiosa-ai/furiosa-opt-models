//! Fused query/key/value projection with grouped weights and tiled gather input.

use super::{Joint, PackInputs, PackKeys, Projection, QkvSource, SCRATCH_TAIL, flash};
use crate::Op;
use crate::load::Load;
use crate::ops::collective::{GatherTile as Tile, Pieces, Tiled};
use crate::ops::linear::{self, Linear};
use crate::tensor::form::grouped::{Grouped, Layout};
use crate::tensor::live::{BlockPrefix, Live, Partitioned};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Shard;
use core::borrow::Borrow;
use furiosa_opt_std::prelude::*;

type GatheredPrefix<In, S, U, const N: usize, const T: usize, const K: usize, const HEAD: usize> =
    BlockPrefix<Tiled<Tile<bf16, N, In, T>, Pieces<S, N>, N, T, K, HEAD>, S, U>;

type PackedQkv<S, W, Spans, const N: usize> = (
    HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
    HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
    flash::Tokens<Spans, flash::HeadPairs<W>, m![{ Symbol<Shard<N>> }]>,
);

/// Place each gathered part's computed prefix immediately after the preceding part's prefix.
/// The projection stores establish a contiguous work interval without a separate HBM copy.
/// Input intervals must start at zero and contain whole contraction blocks; every input row
/// within that work, including semantic padding, must be initialized.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(P))]
pub struct Joined<P>(
    #[load(rename = "")]
    #[residency(transparent)]
    pub P,
);

impl<
    'x,
    In: AxisName,
    W: AxisName,
    S: AxisName,
    U: AxisName,
    Storage,
    Head,
    Rotated,
    const N: usize,
    const T: usize,
    const K: usize,
    const HEAD: usize,
    const SOURCE: QkvSource,
> Op<&'x BlockPrefix<Tiled<Tile<bf16, N, In, T>, Pieces<S, N>, N, T, K, HEAD>, S, U>>
    for Joined<
        Projection<
            Linear<
                In,
                Joint<W>,
                m![{ Symbol<Shard<N>> }],
                Grouped<In, Joint<W>, m![{ Symbol<Shard<N>> }], Storage>,
            >,
            Head,
            Rotated,
            SOURCE,
        >,
    >
where
    Storage: Borrow<HbmTensor<bf16, m![{ Symbol<Shard<N>> }], Layout<In, Joint<W>>>>,
{
    type Output = Live<
        (
            HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
            HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
            HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
        ),
        Pieces<S, N>,
    >;

    fn forward(
        &self,
        device: &mut Device,
        tiles: &'x BlockPrefix<Tiled<Tile<bf16, N, In, T>, Pieces<S, N>, N, T, K, HEAD>, S, U>,
    ) -> Self::Output {
        let (mut query, mut key, mut value) =
            (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
        let weight = linear::rows::grouped::Packed(self.0.0.affine.weight.tensor());
        linear::LiveProjection::<In, Joint<W>, Pieces<S, N>, m![{ Symbol<Shard<N>> }], (), bf16, _>::new(
            &weight,
            &(),
        )
        .tiled_prefix::<bf16, _, _, _, _, U, N, T, K, HEAD>(
            device,
            tiles.value(),
            tiles.with(()),
            &mut (&mut query, &mut key, &mut value),
        );
        Live::<(), Pieces<S, N>>::all()
            .subrange(0, N * tiles.rows())
            .with((query, key, value))
    }
}

/// Project the same live interval of each gathered part, retaining the parts' capacity stride.
/// The result's intervals exclude padding computed at either edge of a row block.
impl<
    'x,
    In: AxisName,
    W: AxisName,
    S: AxisName,
    Storage,
    Head,
    Rotated,
    const N: usize,
    const T: usize,
    const K: usize,
    const HEAD: usize,
    const SOURCE: QkvSource,
> Op<&'x Partitioned<Tiled<Tile<bf16, N, In, T>, Pieces<S, N>, N, T, K, HEAD>, S, N>>
    for Projection<
        Linear<
            In,
            Joint<W>,
            m![{ Symbol<Shard<N>> }],
            Grouped<In, Joint<W>, m![{ Symbol<Shard<N>> }], Storage>,
        >,
        Head,
        Rotated,
        SOURCE,
    >
where
    Storage: Borrow<HbmTensor<bf16, m![{ Symbol<Shard<N>> }], Layout<In, Joint<W>>>>,
{
    type Output = Partitioned<
        (
            HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
            HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
            HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
        ),
        S,
        N,
    >;

    fn forward(
        &self,
        device: &mut Device,
        tiles: &'x Partitioned<Tiled<Tile<bf16, N, In, T>, Pieces<S, N>, N, T, K, HEAD>, S, N>,
    ) -> Self::Output {
        let (mut query, mut key, mut value) =
            (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
        let weight = linear::rows::grouped::Packed(self.0.affine.weight.tensor());
        linear::LiveProjection::<In, Joint<W>, Pieces<S, N>, m![{ Symbol<Shard<N>> }], (), bf16, _>::new(
            &weight,
            &(),
        )
        .tiled_live::<bf16, _, _, _, _, N, T, K, HEAD>(
            device,
            tiles.value(),
            tiles.interval(),
            &mut (&mut query, &mut key, &mut value),
        );
        tiles.with((query, key, value))
    }
}

impl<
    'x,
    In: AxisName,
    W: AxisName,
    R: AxisName,
    Chips: M,
    T,
    Head,
    Rotated,
    const SOURCE: QkvSource,
> Op<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Projection<
        Linear<In, Joint<W>, Chips, Grouped<In, Joint<W>, Chips, T>>,
        Head,
        Rotated,
        SOURCE,
    >
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Joint<W>>>>,
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> Self::Output {
        let (mut query, mut key, mut value) =
            (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
        let weight = linear::rows::grouped::Packed(self.0.affine.weight.tensor());
        let projection =
            linear::LiveProjection::<In, Joint<W>, R, Chips, (), bf16, _>::new(&weight, &());
        if const { <linear::rows::Passes<In, Joint<W>, R> as AxisName>::SIZE == 1 } {
            projection.forward(device, (input, &mut (&mut query, &mut key, &mut value)));
        } else {
            projection.forward(device, (input, (&mut query, &mut key, &mut value)));
        }
        (query, key, value)
    }
}

impl<
    'x,
    In: AxisName,
    W: AxisName,
    S: AxisName,
    Storage,
    Head,
    Rotated,
    const N: usize,
    const T: usize,
    const K: usize,
    const HEAD: usize,
    const SOURCE: QkvSource,
> Op<&'x Tiled<Tile<bf16, N, In, T>, Pieces<S, N>, N, T, K, HEAD>>
    for Projection<
        Linear<
            In,
            Joint<W>,
            m![{ Symbol<Shard<N>> }],
            Grouped<In, Joint<W>, m![{ Symbol<Shard<N>> }], Storage>,
        >,
        Head,
        Rotated,
        SOURCE,
    >
where
    Storage: Borrow<HbmTensor<bf16, m![{ Symbol<Shard<N>> }], Layout<In, Joint<W>>>>,
{
    type Output = (
        HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
        HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
        HbmTensor<bf16, m![{ Symbol<Shard<N>> }], m![{ Symbol<Pieces<S, N>> }, W]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        tiles: &'x Tiled<Tile<bf16, N, In, T>, Pieces<S, N>, N, T, K, HEAD>,
    ) -> Self::Output {
        let (mut query, mut key, mut value) =
            (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
        let weight = linear::rows::grouped::Packed(self.0.affine.weight.tensor());
        linear::LiveProjection::<In, Joint<W>, Pieces<S, N>, m![{ Symbol<Shard<N>> }], (), bf16, _>::new(
            &weight, &(),
        ).tiled::<bf16, _, _, _, N, T, K, HEAD>(
            device, (tiles, &mut (&mut query, &mut key, &mut value)),
        );
        (query, key, value)
    }
}

/// Input marker selecting direct head-major packing of interior V blocks during QKV projection.
pub struct PackedValues<X, P>(pub X, pub P);

/// Fused joined QKV projection writing interior 256-row V blocks directly into head-major tokens.
impl<
    'x,
    'p,
    In: AxisName,
    W: AxisName,
    S: AxisName,
    U: AxisName,
    Spans: AxisName,
    Storage,
    Head,
    Rotated,
    const N: usize,
    const T: usize,
    const K: usize,
    const HEAD: usize,
    const RUNS: usize,
    const MIN_KEYS: usize,
    const SCRATCH: usize,
    const SOURCE: QkvSource,
>
    Op<
        PackedValues<
            &'x GatheredPrefix<In, S, U, N, T, K, HEAD>,
            &'p PackInputs<Pieces<S, N>, Spans, m![{ Symbol<Shard<N>> }], RUNS, MIN_KEYS, SCRATCH>,
        >,
    >
    for Joined<
        Projection<
            Linear<
                In,
                Joint<W>,
                m![{ Symbol<Shard<N>> }],
                Grouped<In, Joint<W>, m![{ Symbol<Shard<N>> }], Storage>,
            >,
            Head,
            Rotated,
            SOURCE,
        >,
    >
where
    Storage: Borrow<HbmTensor<bf16, m![{ Symbol<Shard<N>> }], Layout<In, Joint<W>>>>,
{
    type Output = Live<PackedQkv<S, W, Spans, N>, Pieces<S, N>>;

    fn forward(
        &self,
        device: &mut Device,
        PackedValues(tiles, inputs): PackedValues<
            &'x GatheredPrefix<In, S, U, N, T, K, HEAD>,
            &'p PackInputs<Pieces<S, N>, Spans, m![{ Symbol<Shard<N>> }], RUNS, MIN_KEYS, SCRATCH>,
        >,
    ) -> Self::Output {
        const {
            assert!(
                SCRATCH >= SCRATCH_TAIL,
                "packed V sink requires a checked 256-row trailing scratch slot"
            );
        }
        let (mut query, mut key, mut boundary_value) =
            (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
        let mut values: flash::Tokens<Spans, flash::HeadPairs<W>, m![{ Symbol<Shard<N>> }]> =
            HbmTensor::new();
        let weight = linear::rows::grouped::Packed(self.0.0.affine.weight.tensor());
        let rows = Live::<(), Pieces<S, N>>::all().subrange(0, N * tiles.rows());
        let pack = PackKeys::<Spans>::default();
        pack.clear_trailing(device, inputs.read_key_count(), &mut values);
        let direct = inputs.read_direct();
        let mut sink = linear::rows::QkvPackedSink {
            query: &mut query,
            key: &mut key,
            boundary_value: &mut boundary_value,
            values: &mut values,
            direct,
        };
        linear::LiveProjection::<In, Joint<W>, Pieces<S, N>, m![{ Symbol<Shard<N>> }], (), bf16, _>::new(
            &weight,
            &(),
        )
        .tiled_prefix::<bf16, _, _, _, _, U, N, T, K, HEAD>(
            device,
            tiles.value(),
            tiles.with(()),
            &mut sink,
        );
        pack.clear_scratch_tail(device, &mut values);
        pack.write_boundaries(device, rows.with(&boundary_value), inputs, 256, &mut values);
        rows.with((query, key, values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::modules::parallel::Gathered;
    use crate::ops::attention::flash::{Duo, Head, HeadPairs, Span, Tokens};
    use crate::ops::attention::full::{PackInputs, PackPlan};
    use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
    use crate::ops::collective::{AllGather, InTiles};
    use crate::tensor::axis::Rows;
    use crate::tensor::form::Weight;
    use crate::tensor::parallel::Parallel;
    use crate::tensor::scalar::Value;
    use furiosa_opt_std::runtime::launch;

    axes![Three = 3];
    type Chips = m![{ Symbol<Shard<4>> }];
    type In = Hidden<128>;
    type Out = ProjectionWidth<512>;
    type Local = Rows<768>;
    type JoinedRows = Pieces<Local, 4>;
    type Gather = InTiles<512, 2, 256>;
    type Qkv =
        Joined<Projection<Linear<In, Joint<Out>, Chips, Grouped<In, Joint<Out>, Chips>>, Head>>;
    type PlanInput = PackInputs<JoinedRows, Three, Chips, 4, 0, { SCRATCH_TAIL }>;

    #[device(chip = 4)]
    fn run_packed(
        device: &mut Device,
        qkv: &Qkv,
        input: &HbmTensor<bf16, Chips, m![Local, In]>,
        blocks: &Value<Chips>,
        plan: &PlanInput,
    ) -> PackedQkv<Local, Out, Three, 4> {
        let prefix = BlockPrefix::<(), Local, Rows<256>>::read(blocks);
        Gathered::<_, Parallel<4>, Gather>::new(qkv)
            .forward(device, (), &mut (), PackedValues(&prefix.with(input), plan))
            .into_value()
    }

    #[device(chip = 4)]
    fn run_unfused(
        device: &mut Device,
        qkv: &Qkv,
        input: &HbmTensor<bf16, Chips, m![Local, In]>,
        blocks: &Value<Chips>,
        plan: &PlanInput,
    ) -> PackedQkv<Local, Out, Three, 4> {
        let prefix = BlockPrefix::<(), Local, Rows<256>>::read(blocks);
        let plan = plan.read();
        let projected = Gathered::<_, Parallel<4>, Gather>::new(qkv).forward(
            &mut *device,
            (),
            &mut (),
            &prefix.with(input),
        );
        let rows = projected.with(());
        let (query, key, value) = projected.into_value();
        let values = Op::forward(
            &PackKeys::<Three>::default(),
            device,
            (rows.with(&value), &plan),
        );
        (query, key, values)
    }

    /// PackedValues QKV projection matches unfused Joined + PackKeys bit-for-bit across direct
    /// interior V blocks, unaligned boundaries, and the cleared scratch tail.
    #[tokio::test(flavor = "current_thread")]
    async fn packed_values_matches_unfused_projection_and_pack() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let canonical = Tensor::<bf16, m![{ Chips }, { Symbol<Joint<Out>> }, In]>::from_vec(
            (0..4 * Joint::<Out>::SIZE * In::SIZE)
                .map(|at| bf16::from_f32((((at * 7 + at / 13) % 29) as f32 - 14.0) / 64.0)),
        );
        let packed_weight = canonical
            .transpose::<m![{ Chips }, { Layout<In, Joint<Out>> }]>(false)
            .into_vec();
        let weight = Grouped::new(Weight::new(
            HostTensor::<bf16, m![{ Chips }, { Layout<In, Joint<Out>> }]>::from_vec(packed_weight)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        ));
        let qkv = Joined(Projection::new(Linear::new(Weight::new(weight))));
        let input: HbmTensor<bf16, Chips, m![Local, In]> =
            HostTensor::<bf16, m![{ Chips }, Local, In]>::from_vec(
                (0..4 * Local::SIZE * In::SIZE)
                    .map(|at| bf16::from_f32((((at * 11 + at / 17) % 31) as f32 - 15.0) / 32.0)),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let blocks: Value<Chips> = HostTensor::<i32, m![{ Chips }, 1]>::from_vec([3; 4])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let plan = PackPlan::<JoinedRows, Three, 4, { SCRATCH_TAIL }>::try_from_runs(
            0..JoinedRows::SIZE,
            [(13..900, 0..887), (1000..2200, 887..2087)],
        )
        .unwrap();
        let request = PlanInput::upload(&mut device, &plan).await.unwrap();
        let _ = AllGather::<Parallel<4>, Gather>::default();
        let fused = launch(run_packed, (&mut device, &qkv, &input, &blocks, &request))
            .await
            .unwrap();
        let reference = launch(run_unfused, (&mut device, &qkv, &input, &blocks, &request))
            .await
            .unwrap();
        let to_vec_q = async |dev: &mut Device, t: HbmTensor<bf16, Chips, m![JoinedRows, Out]>| {
            t.to_host::<m![{ Chips }, JoinedRows, Out]>(&mut dev.pdma)
                .await
                .unwrap()
                .into_vec()
        };
        let to_vec_v = async |dev: &mut Device, t: Tokens<Three, HeadPairs<Out>, Chips>| {
            t.to_host::<m![{ Chips }, { Symbol<HeadPairs<Out>> }, Duo, Three, Span, Head]>(
                &mut dev.pdma,
            )
            .await
            .unwrap()
            .into_vec()
        };
        assert_eq!(
            to_vec_q(&mut device, fused.0).await,
            to_vec_q(&mut device, reference.0).await,
            "query mismatch"
        );
        assert_eq!(
            to_vec_q(&mut device, fused.1).await,
            to_vec_q(&mut device, reference.1).await,
            "key mismatch"
        );
        let got_v = to_vec_v(&mut device, fused.2).await;
        let want_v = to_vec_v(&mut device, reference.2).await;
        assert_eq!(got_v.len(), want_v.len());
        for (at, (got, want)) in got_v.iter().zip(&want_v).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "packed V mismatch at {at}");
        }
    }
}
