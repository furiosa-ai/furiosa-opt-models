//! Tensor-parallel linear layers: row split followed by an all-reduce, or rows split over the
//! chips gathered before, or exchanged for column parts after, the layer. A column split needs no
//! layer of its own: its weight's mapping holds each chip's columns.

use crate::Module;
use crate::load::Load;
use crate::ops::collective::{AllGather, AllReduce, Exchange, InTiles, Pieces, Whole};
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, Extents, Live, PrefixPlan};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::{Parallel, Parallelism as Placement, Part, Replicated, Shard};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type ChipMap<const N: usize> = m![{ Symbol<Shard<N>> }];
type Split<R, W, const N: usize> =
    HbmTensor<bf16, ChipMap<N>, m![{ Symbol<Pieces<R, N>> }, { Symbol<Part<W, N>> }]>;
type Local<R, W, const N: usize> = HbmTensor<bf16, ChipMap<N>, m![R, W]>;

/// Sums chip-local partial products of the input columns into a replicated output.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(L))]
pub struct RowParallel<L, P: Placement = Parallel<1>> {
    #[load(rename = "")]
    pub operation: L,
    placement: PhantomData<P>,
}

/// A composition, not an op.
impl<I, L, P: Placement> !crate::Op<I> for RowParallel<L, P> {}

impl<L, P: Placement> RowParallel<L, P> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

impl<I, O, L, P: Placement, Env: Copy> Module<I, Env, &mut ()> for RowParallel<L, P>
where
    L: for<'s> Module<I, Env, &'s mut (), Output = O>,
    AllReduce<P>: for<'s> Module<O, Env, &'s mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, _: &mut (), input: I) -> Self::Output {
        let partial = self.operation.forward(&mut *device, env, &mut (), input);
        AllReduce::<P>::default().forward(device, env, &mut (), partial)
    }
}

/// Gathers every chip's part of the input rows onto every chip, then computes chip-local output
/// columns of all the rows.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(L))]
pub struct Gathered<L, P: Placement, Strategy = Whole> {
    #[load(rename = "")]
    pub operation: L,
    placement: PhantomData<(P, Strategy)>,
}

/// A composition, not an op.
impl<X, L, P: Placement, Strategy> !crate::Op<&X> for Gathered<L, P, Strategy> {}

impl<L, P: Placement, Strategy> Gathered<L, P, Strategy> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

/// Every chip already holds every row.
impl<'x, X, E, S, L, const N: usize, Strategy> Module<&'x X, E, S>
    for Gathered<L, Replicated<N>, Strategy>
where
    L: Module<&'x X, E, S>,
{
    type Output = L::Output;

    fn forward(&self, device: &mut Device, env: E, state: S, input: &'x X) -> Self::Output {
        self.operation.forward(device, env, state, input)
    }
}

impl<'x, X, Y, O, L, const N: usize, Env: Copy> Module<&'x X, Env, &mut ()>
    for Gathered<L, Parallel<N>>
where
    Parallel<N>: Placement,
    AllGather<Parallel<N>>: for<'a, 's> Module<&'a X, Env, &'s mut (), Output = Y>,
    L: for<'a, 's> Module<&'a Y, Env, &'s mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, _: &mut (), input: &'x X) -> Self::Output {
        let gathered =
            AllGather::<Parallel<N>>::default().forward(&mut *device, env, &mut (), input);
        self.operation.forward(device, env, &mut (), &gathered)
    }
}

impl<'x, X, Y, O, L, const N: usize, Env: Copy, const T: usize, const K: usize, const HEAD: usize>
    Module<&'x X, Env, &mut ()> for Gathered<L, Parallel<N>, InTiles<T, K, HEAD>>
where
    Parallel<N>: Placement,
    AllGather<Parallel<N>, InTiles<T, K, HEAD>>:
        for<'a, 's> Module<&'a X, Env, &'s mut (), Output = Y>,
    L: for<'a, 's> Module<&'a Y, Env, &'s mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, _: &mut (), input: &'x X) -> Self::Output {
        let gathered = AllGather::<Parallel<N>, InTiles<T, K, HEAD>>::default().forward(
            &mut *device,
            env,
            &mut (),
            input,
        );
        self.operation.forward(device, env, &mut (), &gathered)
    }
}

/// Exchanges each chip's columns of all the rows for all the columns of the chip's part of the
/// rows, then computes the part's output rows.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(L))]
pub struct Exchanged<L, P: Placement> {
    #[load(rename = "")]
    pub operation: L,
    placement: PhantomData<P>,
}

/// A composition, not an op.
impl<X, L, P: Placement> !crate::Op<&X> for Exchanged<L, P> {}

impl<L, P: Placement> Exchanged<L, P> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

impl<L, const N: usize> Exchanged<L, Parallel<N>>
where
    Parallel<N>: Placement,
{
    /// Borrow this composition for Live compact work within the extent list `G`.
    ///
    /// The input's checked prefix restricts work to positive, 256-row-aligned extents in `G`.
    /// Its source parts use that compact work stride within the allocation capacity.
    /// One exchange kernel selects the DMA mapping; every request uses this same Module.
    ///
    /// The exchange allocates its usual destination, then lends the same checked prefix to the
    /// child. Environment and state pass through unchanged. The view holds no additional weight
    /// or state; the owning composition's loading and residency names stay unchanged.
    pub fn prefix<G: Extents>(&self) -> ExchangedPrefix<'_, L, G, N> {
        ExchangedPrefix {
            operation: &self.operation,
            work: PhantomData,
        }
    }
}

/// Every chip already holds every head of every row.
impl<'x, X, E, S, L, const N: usize> Module<&'x X, E, S> for Exchanged<L, Replicated<N>>
where
    L: Module<&'x X, E, S>,
{
    type Output = L::Output;

    fn forward(&self, device: &mut Device, env: E, state: S, input: &'x X) -> Self::Output {
        self.operation.forward(device, env, state, input)
    }
}

impl<'x, X, Y, O, L, const N: usize, Env: Copy> Module<&'x X, Env, &mut ()>
    for Exchanged<L, Parallel<N>>
where
    Parallel<N>: Placement,
    Exchange<Parallel<N>>: for<'a, 's> Module<&'a X, Env, &'s mut (), Output = Y>,
    L: for<'a, 's> Module<&'a Y, Env, &'s mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, _: &mut (), input: &'x X) -> Self::Output {
        let exchanged =
            Exchange::<Parallel<N>>::default().forward(&mut *device, env, &mut (), input);
        self.operation.forward(device, env, &mut (), &exchanged)
    }
}

/// A borrowed [`Exchanged`] call for the fixed extent list `G` and runtime compact work.
///
/// Created by [`Exchanged::prefix`]. The checked input's [`BlockPrefix`] describes local work within
/// capacity `R`; its tensor holds `N` compact parts of that work in a `Pieces<R,N>` allocation.
/// The child's returned [`Live`] value cannot borrow the temporary exchange destination.
pub struct ExchangedPrefix<'a, L, G, const N: usize> {
    operation: &'a L,
    work: PhantomData<G>,
}

impl<I, L, G, const N: usize> !crate::Op<I> for ExchangedPrefix<'_, L, G, N> {}

impl<'i, 'p, R: AxisName, W: AxisName, G: Extents, L, E, State, O, const N: usize>
    Module<&'p PrefixPlan<&'i Split<R, W, N>, R, G, Rows<256>>, E, State>
    for ExchangedPrefix<'_, L, G, N>
where
    Parallel<N>: Placement,
    L: for<'x, 'v> Module<
            &'v BlockPrefix<&'x Local<R, W, N>, R, Rows<256>>,
            E,
            State,
            Output = Live<O, R>,
        >,
{
    type Output = Live<O, R>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: State,
        input: &'p PrefixPlan<&'i Split<R, W, N>, R, G, Rows<256>>,
    ) -> Self::Output {
        let mut exchanged = Local::<R, W, N>::new();
        Exchange::<Parallel<N>>::default().write_prefix::<bf16, R, W, G, Rows<256>>(
            device,
            input,
            &mut exchanged,
        );
        self.operation
            .forward(device, env, state, &input.prefix().with(&exchanged))
    }
}

#[cfg(test)]
mod tests {
    mod gather {
        //! Public checkpoint loading, collective ordering, and fused projection together.

        use super::super::Gathered;
        use crate::load::{Checkpoint, Context, Load};
        use crate::ops::attention::full::{Joined, Joint, Projection};
        use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
        use crate::ops::collective::{AllGather, GatherTile, InTiles, Pieces, Tiled};
        use crate::ops::linear::Linear;
        use crate::tensor::axis::Rows;
        use crate::tensor::form::grouped::{Grouped, Layout};
        use crate::tensor::live::{BlockPrefix, Live, Partitioned};
        use crate::tensor::parallel::{Parallel, Shard};
        use crate::tensor::scalar::Value;
        use crate::{Module, Op};
        use furiosa_opt_std::prelude::*;
        use furiosa_opt_std::runtime::launch;

        axes![Head = 128];

        type Chips = m![{ Symbol<Shard<4>> }];
        type Input<I, S> = HbmTensor<bf16, Chips, m![S, I]>;
        type Output<W, S> = HbmTensor<bf16, Chips, m![{ Symbol<Pieces<S, 4>> }, W]>;
        type Qkv<W, S> = (Output<W, S>, Output<W, S>, Output<W, S>);
        type GatheredRows<I, S, const T: usize, const K: usize, const H: usize> =
            Tiled<GatherTile<bf16, 4, I, T>, Pieces<S, 4>, 4, T, K, H>;
        type Owned<I, W> =
            Projection<Linear<I, Joint<W>, Chips, Grouped<I, Joint<W>, Chips>>, Head>;
        type Borrowed<'a, I, W> = Projection<
            Linear<
                I,
                Joint<W>,
                Chips,
                Grouped<I, Joint<W>, Chips, &'a HbmTensor<bf16, Chips, Layout<I, Joint<W>>>>,
            >,
            Head,
        >;
        type Plain<I, W> = Projection<Linear<I, Joint<W>, Chips>, Head>;

        #[device(chip = 4)]
        fn tiled<
            I: AxisName,
            W: AxisName,
            S: AxisName,
            const T: usize,
            const K: usize,
            const H: usize,
        >(
            device: &mut Device,
            projection: &Borrowed<'_, I, W>,
            input: &Input<I, S>,
            _gather: &AllGather<Parallel<4>, InTiles<T, K, H>>,
        ) -> Qkv<W, S>
        where
            for<'a> AllGather<Parallel<4>, InTiles<T, K, H>>:
                Op<&'a Input<I, S>, Output = GatheredRows<I, S, T, K, H>>,
        {
            Gathered::<_, Parallel<4>, InTiles<T, K, H>>::new(projection).forward(
                device,
                (),
                &mut (),
                input,
            )
        }

        #[device(chip = 4)]
        fn live<
            I: AxisName,
            W: AxisName,
            S: AxisName,
            const T: usize,
            const K: usize,
            const H: usize,
        >(
            device: &mut Device,
            projection: &Borrowed<'_, I, W>,
            input: &Input<I, S>,
            start: &Value<Chips>,
            count: &Value<Chips>,
            _gather: &AllGather<Parallel<4>, InTiles<T, K, H>>,
        ) -> Qkv<W, S>
        where
            for<'a, 'b> AllGather<Parallel<4>, InTiles<T, K, H>>: Op<
                    &'a Live<&'b Input<I, S>, S>,
                    Output = Partitioned<GatheredRows<I, S, T, K, H>, S, 4>,
                >,
        {
            let interval =
                Live::<(), S>::all().subrange(start.extent::<m![S]>(), count.extent::<m![S]>());
            Gathered::<_, Parallel<4>, InTiles<T, K, H>>::new(projection)
                .forward(device, (), &mut (), &interval.with(input))
                .into_value()
        }

        #[device(chip = 4)]
        fn joined<
            I: AxisName,
            W: AxisName,
            S: AxisName,
            const T: usize,
            const K: usize,
            const H: usize,
        >(
            device: &mut Device,
            projection: &Joined<Borrowed<'_, I, W>>,
            input: &Input<I, S>,
            blocks: &Value<Chips>,
            _gather: &AllGather<Parallel<4>, InTiles<T, K, H>>,
        ) -> Qkv<W, S>
        where
            for<'a, 'b> AllGather<Parallel<4>, InTiles<T, K, H>>: Op<
                    &'a BlockPrefix<&'b Input<I, S>, S, Rows<H>>,
                    Output = BlockPrefix<GatheredRows<I, S, T, K, H>, S, Rows<H>>,
                >,
        {
            let interval = BlockPrefix::<(), S, Rows<H>>::read(blocks);
            Gathered::<_, Parallel<4>, InTiles<T, K, H>>::new(projection)
                .forward(device, (), &mut (), &interval.with(input))
                .into_value()
        }

        #[device(chip = 4)]
        fn whole<I: AxisName, W: AxisName, S: AxisName>(
            device: &mut Device,
            projection: &Borrowed<'_, I, W>,
            input: &Input<I, S>,
        ) -> Qkv<W, S> {
            Gathered::<_, Parallel<4>>::new(projection).forward(device, (), &mut (), input)
        }

        #[device(chip = 4)]
        fn ordinary<I: AxisName, W: AxisName, S: AxisName>(
            device: &mut Device,
            projection: &Plain<I, W>,
            input: &Input<I, S>,
        ) -> Qkv<W, S> {
            Gathered::<_, Parallel<4>>::new(projection).forward(device, (), &mut (), input)
        }

        async fn download<W: AxisName, S: AxisName>(
            device: &mut Device,
            output: &Qkv<W, S>,
        ) -> [Vec<bf16>; 3] {
            let first = output
                .0
                .to_host::<m![{ Symbol<Shard<4>> }, { Symbol<Pieces<S, 4>> }, W]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let second = output
                .1
                .to_host::<m![{ Symbol<Shard<4>> }, { Symbol<Pieces<S, 4>> }, W]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let third = output
                .2
                .to_host::<m![{ Symbol<Shard<4>> }, { Symbol<Pieces<S, 4>> }, W]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            [first, second, third]
        }

        fn checkpoint<I: AxisName, W: AxisName>(
            weights: &[bf16],
        ) -> (tempfile::TempDir, Checkpoint) {
            let dir = tempfile::tempdir().unwrap();
            let bytes = bf16::to_buf(weights);
            let view = safetensors::tensor::TensorView::new(
                safetensors::Dtype::BF16,
                vec![4 * 3 * W::SIZE, I::SIZE],
                &bytes,
            )
            .unwrap();
            safetensors::serialize_to_file(
                [("weight", view)],
                &None,
                &dir.path().join("weights.safetensors"),
            )
            .unwrap();
            let source = Checkpoint::new(dir.path(), Some(serde_json::json!({}))).unwrap();
            (dir, source)
        }

        async fn check<
            I: AxisName + 'static,
            W: AxisName + 'static,
            S: AxisName + 'static,
            const T: usize,
            const K: usize,
            const H: usize,
        >(
            device: &mut Device,
        ) where
            for<'a> AllGather<Parallel<4>, InTiles<T, K, H>>:
                Op<&'a Input<I, S>, Output = GatheredRows<I, S, T, K, H>>,
            for<'a, 'b> AllGather<Parallel<4>, InTiles<T, K, H>>: Op<
                    &'a Live<&'b Input<I, S>, S>,
                    Output = Partitioned<GatheredRows<I, S, T, K, H>, S, 4>,
                >,
            for<'a, 'b> AllGather<Parallel<4>, InTiles<T, K, H>>: Op<
                    &'a BlockPrefix<&'b Input<I, S>, S, Rows<H>>,
                    Output = BlockPrefix<GatheredRows<I, S, T, K, H>, S, Rows<H>>,
                >,
        {
            let weights: Vec<_> = (0..4 * 3 * W::SIZE * I::SIZE)
                .map(|i| bf16::from_f32(((i * 17 % 63) as f32 - 31.0) / 32.0))
                .collect();
            let inputs: Vec<_> = (0..4 * S::SIZE * I::SIZE)
                .map(|i| bf16::from_f32(((i * 23 % 61) as f32 - 30.0) / 32.0))
                .collect();
            let (_dir, source) = checkpoint::<I, W>(&weights);
            let mut grouped: Owned<I, W> = source.load(device).unwrap();
            let plain: Plain<I, W> = source.load(device).unwrap();
            let borrowed: Borrowed<'_, I, W> =
                Load::load(&mut Context::new(None), &grouped).unwrap();
            let joined_projection: Joined<Borrowed<'_, I, W>> =
                Joined(Load::load(&mut Context::new(None), &grouped).unwrap());
            let input =
                HostTensor::<bf16, m![{ Symbol<Shard<4>> }, S, I]>::from_vec(inputs.clone())
                    .to_hbm::<Chips, m![S, I]>(&mut device.pdma)
                    .await
                    .unwrap();
            let gather = AllGather::<Parallel<4>, InTiles<T, K, H>>::default();
            let tiled_output = launch(tiled, (&mut *device, &borrowed, &input, &gather))
                .await
                .unwrap();
            let got = download(device, &tiled_output).await;
            drop(tiled_output);
            let whole_output = launch(whole, (&mut *device, &borrowed, &input))
                .await
                .unwrap();
            let whole_values = download(device, &whole_output).await;
            drop(whole_output);
            let plain_output = launch(ordinary, (&mut *device, &plain, &input))
                .await
                .unwrap();
            let plain_values = download(device, &plain_output).await;
            drop(plain_output);
            for part in 0..3 {
                for (at, ((got, full), plain)) in got[part]
                    .iter()
                    .zip(&whole_values[part])
                    .zip(&plain_values[part])
                    .enumerate()
                {
                    assert_eq!(
                        got.to_bits(),
                        full.to_bits(),
                        "whole/tiled part {part}, element {at}"
                    );
                    assert_eq!(
                        got.to_bits(),
                        plain.to_bits(),
                        "ordinary/tiled part {part}, element {at}"
                    );
                }
            }
            // Poison rows outside each part's interval. Only live output slices may be downloaded;
            // other output rows are intentionally unspecified, including an entirely empty call.
            let mut ranges = vec![
                (0, 0),
                (0, 128),
                (0, H),
                (0, H + 1),
                (H, T),
                (H + 1, T - 3),
                (S::SIZE - 128, 128),
                (S::SIZE, 0),
                (0, S::SIZE),
                (0, 128),
            ];
            if T >= 1024 {
                ranges.push((H + 256, 768));
            }
            if S::SIZE >= 9984 {
                ranges.extend([(0, 9472), (0, 9728)]);
            }
            if S::SIZE > 9984 {
                ranges.extend([(0, 9984), (0, 10240)]);
            }
            if I::SIZE == 128 {
                for rows in (H..S::SIZE).step_by(H) {
                    if !ranges.contains(&(0, rows)) {
                        ranges.push((0, rows));
                    }
                }
            }
            let mut live_elements = 0usize;
            let mut joined_elements = 0usize;
            for (origin, length) in ranges {
                let poisoned = inputs.iter().enumerate().map(|(at, &value)| {
                    let row = at / I::SIZE % S::SIZE;
                    if (origin..origin + length).contains(&row) {
                        value
                    } else {
                        bf16::from_bits(0x7fc1)
                    }
                });
                let input: Input<I, S> =
                    HostTensor::<bf16, m![{ Symbol<Shard<4>> }, S, I]>::from_vec(poisoned)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                let start: Value<Chips> = HostTensor::<i32, m![1]>::from_vec([origin as i32])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                let count: Value<Chips> = HostTensor::<i32, m![1]>::from_vec([length as i32])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                let result = launch(
                    live,
                    (&mut *device, &borrowed, &input, &start, &count, &gather),
                )
                .await
                .unwrap();
                let joined_result = if origin == 0 && length.is_multiple_of(H) {
                    let units = BlockPrefix::<(), S, Rows<H>>::try_over(length)
                        .unwrap()
                        .blocks();
                    let blocks: Value<Chips> = HostTensor::<i32, m![1]>::from_vec([units as i32])
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                    Some(
                        launch(
                            joined,
                            (&mut *device, &joined_projection, &input, &blocks, &gather),
                        )
                        .await
                        .unwrap(),
                    )
                } else {
                    None
                };
                if length == 0 {
                    continue;
                }
                for (term, tensor) in [result.0, result.1, result.2].into_iter().enumerate() {
                    let storage = tensor.into_buffer();
                    let stride = W::SIZE * 2;
                    for part in 0..4 {
                        let begin = (part * S::SIZE + origin) * stride;
                        let bytes = storage
                            .slice(.., begin..begin + length * stride)
                            .unwrap()
                            .to_host(&mut device.pdma)
                            .await
                            .unwrap();
                        for (at, b) in bytes.chunks_exact(2).enumerate() {
                            let chip = at / (length * W::SIZE);
                            let offset = at % (length * W::SIZE);
                            let expected = got[term]
                                [(chip * 4 * S::SIZE + part * S::SIZE + origin) * W::SIZE + offset];
                            assert_eq!(
                                u16::from_le_bytes([b[0], b[1]]),
                                expected.to_bits(),
                                "live origin {origin}, length {length}, term {term}, chip {chip}, part {part}, element {offset}"
                            );
                            live_elements += 1;
                        }
                    }
                }
                if let Some(result) = joined_result {
                    for (term, tensor) in [result.0, result.1, result.2].into_iter().enumerate() {
                        let prefix = tensor
                            .into_buffer()
                            .slice(.., ..4 * length * W::SIZE * 2)
                            .unwrap()
                            .to_host(&mut device.pdma)
                            .await
                            .unwrap();
                        for (at, b) in prefix.chunks_exact(2).enumerate() {
                            let chip = at / (4 * length * W::SIZE);
                            let row_part = at / (length * W::SIZE) % 4;
                            let within = at % (length * W::SIZE);
                            let expected = got[term]
                                [(chip * 4 * S::SIZE + row_part * S::SIZE) * W::SIZE + within];
                            assert_eq!(
                                u16::from_le_bytes([b[0], b[1]]),
                                expected.to_bits(),
                                "joined length {length}, term {term}, chip {chip}, part {row_part}, element {within}"
                            );
                            joined_elements += 1;
                        }
                    }
                }
            }
            println!(
                "PASS runtime gather/QKV capacity={} input={} part_width={} live_elements={live_elements} joined_elements={joined_elements}",
                S::SIZE,
                I::SIZE,
                W::SIZE
            );
            // The device constructor bounds units before deriving addresses. Exercise that boundary
            // on real hardware as well as the host constructor's ordinary refusal contract.
            if I::SIZE == 128 && S::SIZE == 1280 {
                for units in [-1, (S::SIZE / H + 3) as i32] {
                    let blocks: Value<Chips> = HostTensor::<i32, m![1]>::from_vec([units])
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                    let output = launch(
                        joined,
                        (&mut *device, &joined_projection, &input, &blocks, &gather),
                    )
                    .await
                    .unwrap();
                    if units < 0 {
                        drop(output);
                    } else {
                        let bounded = download(device, &output).await;
                        for (actual, expected) in bounded.iter().flatten().zip(got.iter().flatten())
                        {
                            assert_eq!(
                                actual.to_bits(),
                                expected.to_bits(),
                                "bounded joined prefix"
                            );
                        }
                    }
                }
                println!("PASS device block-count bounds");
            }

            let rows = 4 * S::SIZE;
            let heads = W::SIZE / Head::SIZE;
            let mut sampled_rows = vec![0, H - 1, H, H + T - 1, S::SIZE - 1, S::SIZE, rows - 1];
            sampled_rows.sort_unstable();
            sampled_rows.dedup();
            let columns = [0, 31, 32, Head::SIZE - 1, Head::SIZE, W::SIZE - 1];
            let mut samples = 0;
            for chip in 0..4 {
                for part in 0..3 {
                    for &row in &sampled_rows {
                        for &column in &columns {
                            let stored = ((chip * heads + column / Head::SIZE) * 3 + part)
                                * Head::SIZE
                                + column % Head::SIZE;
                            let expected: f64 = inputs[row * I::SIZE..][..I::SIZE]
                                .iter()
                                .zip(&weights[stored * I::SIZE..][..I::SIZE])
                                .map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()))
                                .sum();
                            assert_eq!(
                                got[part][(chip * rows + row) * W::SIZE + column].to_bits(),
                                bf16::from_f32(expected as f32).to_bits(),
                                "FP64 chip {chip}, part {part}, row {row}, column {column}"
                            );
                            samples += 1;
                        }
                    }
                }
            }
            println!(
                "PASS input={} part_width={} rows_per_chip={} tile={} tiles={} head={} elements={} fp64_samples={samples}",
                I::SIZE,
                W::SIZE,
                S::SIZE,
                T,
                K,
                H,
                got.iter().map(Vec::len).sum::<usize>()
            );
            let before_update = (I::SIZE == 128).then(|| got.clone());
            drop((got, whole_values, plain_values));

            drop((borrowed, joined_projection));

            if I::SIZE == 128 {
                let replacement: Vec<_> = weights
                    .iter()
                    .map(|w| bf16::from_f32(-w.to_f32()))
                    .collect();
                let (_dir, source) = checkpoint::<I, W>(&replacement);
                <&mut Owned<I, W> as Load<_>>::load(
                    &mut Context::new(Some(&mut *device)),
                    (&mut grouped, &source),
                )
                .unwrap();
                let borrowed: Borrowed<'_, I, W> =
                    Load::load(&mut Context::new(None), &grouped).unwrap();
                let output = launch(tiled, (&mut *device, &borrowed, &input, &gather))
                    .await
                    .unwrap();
                let updated = download(device, &output).await;
                for (actual, prior) in updated
                    .iter()
                    .flatten()
                    .zip(before_update.as_ref().unwrap().iter().flatten())
                {
                    assert_eq!(actual.to_f32(), -prior.to_f32(), "updated QKV value");
                }
                println!("PASS grouped QKV checkpoint update");
            }
        }

        #[tokio::test(flavor = "current_thread")]
        async fn tiled_gather_preserves_fused_projection() {
            let _lease = crate::tests::DEVICE.lock().await;
            let mut device = Device::new(Topology { chips: 4, pes: 8 }).unwrap();
            check::<Hidden<128>, ProjectionWidth<512>, Rows<768>, 512, 2, 256>(&mut device).await;
            check::<Hidden<128>, ProjectionWidth<512>, Rows<1280>, 512, 3, 256>(&mut device).await;
        }

        /// One first/body gather envelope serves the runtime work extents required through 2048 text
        /// tokens. This checks compact projection placement; full model packing is validated separately.
        #[tokio::test(flavor = "current_thread")]
        async fn joined_gather_prefixes_preserve_projection() {
            let _lease = crate::tests::DEVICE.lock().await;
            let mut device = Device::new(Topology { chips: 4, pes: 8 }).unwrap();
            check::<Hidden<5376>, ProjectionWidth<1792>, Rows<10496>, 1024, 11, 256>(&mut device)
                .await;
        }
    }

    mod exchange {
        //! Whole exchange of compact parts and bounded grouped projection through a borrowed Module view.

        use super::super::Exchanged;
        use crate::Module;
        use crate::load::{Checkpoint, Context, Load, Named};
        use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
        use crate::ops::collective::Pieces;
        use crate::ops::linear::Linear;
        use crate::tensor::axis::Rows;
        use crate::tensor::form::grouped::{Grouped, Layout};
        use crate::tensor::live::{
            BlockPrefix, ExtentRange, Extents, Live, PrefixInputs, PrefixPlan,
        };
        use crate::tensor::parallel::{Parallel, Part, Shard};
        use crate::tensor::scalar::Value;
        use furiosa_opt_std::prelude::*;
        use furiosa_opt_std::runtime::launch;

        const CHIPS: usize = 4;
        const ROW_CLASSES: usize = 29;
        const COLUMN_CLASSES: usize = 31;
        const POISON: u16 = 0x7fc1;
        type Chips = m![{ Symbol<Shard<4>> }];
        type B = Rows<256>;
        type Split<R, I> =
            HbmTensor<bf16, Chips, m![{ Symbol<Pieces<R, 4>> }, { Symbol<Part<I, 4>> }]>;
        type Local<R, W> = HbmTensor<bf16, Chips, m![R, W]>;
        type Owned<I, O> =
            Exchanged<Named<"projection", Linear<I, O, Chips, Grouped<I, O, Chips>>>, Parallel<4>>;
        type Borrowed<'a, I, O> = Exchanged<
            Named<
                "projection",
                Linear<I, O, Chips, Grouped<I, O, Chips, &'a HbmTensor<bf16, Chips, Layout<I, O>>>>,
            >,
            Parallel<4>,
        >;
        type State<R, O> = (Local<R, O>, Value<Chips>);

        // Deliberately not Copy: the view must pass this reader through exactly as supplied.
        struct Reader<'a>(&'a Value<Chips>);

        /// The real named projection writes caller-owned output. A separate per-chip scalar copy
        /// witnesses that the view passes a non-Copy environment and mutable child state through.
        struct Writing<L>(L);

        impl<I, L> !crate::Op<I> for Writing<L> {}

        impl<'i, 'p, 'e, 's, R: AxisName, I: AxisName, O: AxisName, L>
            Module<&'p BlockPrefix<&'i Local<R, I>, R, B>, Reader<'e>, &'s mut State<R, O>>
            for Writing<L>
        where
            L: for<'x, 'v, 'o, 'u> Module<
                    (&'v BlockPrefix<&'x Local<R, I>, R, B>, &'o mut Local<R, O>),
                    (),
                    &'u mut (),
                    Output = Live<(), R>,
                >,
        {
            type Output = Live<(), R>;

            fn forward(
                &self,
                device: &mut Device,
                env: Reader<'e>,
                state: &'s mut State<R, O>,
                input: &'p BlockPrefix<&'i Local<R, I>, R, B>,
            ) -> Self::Output {
                env.0
                    .view()
                    .to_hbm_view(&mut device.tdma, state.1.view_mut());
                self.0.forward(device, (), &mut (), (input, &mut state.0))
            }
        }

        #[device(chip = 4)]
        fn borrowed<R: AxisName, I: AxisName, O: AxisName, G: Extents>(
            device: &mut Device,
            weights: &Borrowed<'_, I, O>,
            input: &Split<R, I>,
            blocks: &PrefixInputs<R, G, B, Chips>,
            env: &Value<Chips>,
            state: &mut State<R, O>,
        ) {
            let prefix = blocks.read().with(input);
            let model = Exchanged::<_, Parallel<4>>::new(Writing(&weights.operation));
            model
                .prefix::<G>()
                .forward(device, Reader(env), state, &prefix);
        }

        #[device(chip = 4)]
        fn owned<R: AxisName, I: AxisName, O: AxisName, S: AxisName>(
            device: &mut Device,
            weights: &Owned<I, O>,
            input: &Split<R, I>,
            blocks: &PrefixInputs<R, ExtentRange<S, S, B>, B, Chips>,
        ) -> Local<R, O> {
            let prefix = blocks.read().with(input);
            weights
                .prefix::<ExtentRange<S, S, B>>()
                .forward(device, (), &mut (), &prefix)
                .into_value()
        }

        fn source(source_chip: usize, target_chip: usize, row: usize, column: usize) -> bf16 {
            bf16::from_f32(
                ((row * 11 + column * 5 + source_chip * 17 + target_chip * 3) % ROW_CLASSES) as f32
                    / 16.0
                    - 14.0 / 16.0,
            )
        }

        fn coefficient(column: usize, k: usize) -> bf16 {
            bf16::from_f32(((column * 17 + k * 7) % COLUMN_CLASSES) as f32 / 64.0 - 15.0 / 64.0)
        }

        /// Desired target rows join the corresponding local row from all source chips. This computes
        /// that logical operation directly, independently of TDMA layouts, aliases and Grouped packing.
        /// Dyadic terms and bounded partial sums are exact in FP32, making BF16 bits a strict oracle.
        fn reference<I: AxisName>() -> Vec<bf16> {
            (0..CHIPS * ROW_CLASSES * COLUMN_CLASSES)
                .map(|at| {
                    let chip = at / (ROW_CLASSES * COLUMN_CLASSES);
                    let row = at / COLUMN_CLASSES % ROW_CLASSES;
                    let column = at % COLUMN_CLASSES;
                    let sum = (0..I::SIZE)
                        .map(|k| {
                            f64::from(
                                source(k / (I::SIZE / CHIPS), chip, row, k % (I::SIZE / CHIPS))
                                    .to_f32(),
                            ) * f64::from(coefficient(column, k).to_f32())
                        })
                        .sum::<f64>();
                    bf16::from_f32(sum as f32)
                })
                .collect()
        }

        fn expected(reference: &[bf16], chip: usize, row: usize, column: usize) -> bf16 {
            reference[(chip * ROW_CLASSES + row % ROW_CLASSES) * COLUMN_CLASSES
                + column % COLUMN_CLASSES]
        }

        fn checkpoint<I: AxisName, O: AxisName>() -> (tempfile::TempDir, Checkpoint) {
            let directory = tempfile::tempdir().unwrap();
            let bytes = bf16::to_buf(
                &(0..O::SIZE * I::SIZE)
                    .map(|at| coefficient(at / I::SIZE, at % I::SIZE))
                    .collect::<Vec<_>>(),
            );
            let view = safetensors::tensor::TensorView::new(
                safetensors::Dtype::BF16,
                vec![O::SIZE, I::SIZE],
                &bytes,
            )
            .unwrap();
            safetensors::serialize_to_file(
                [("projection.weight", view)],
                &None,
                &directory.path().join("weights.safetensors"),
            )
            .unwrap();
            let checkpoint =
                Checkpoint::new(directory.path(), Some(serde_json::json!({}))).unwrap();
            (directory, checkpoint)
        }

        async fn scalar(device: &mut Device, values: [i32; CHIPS]) -> Value<Chips> {
            HostTensor::<i32, m![{ Chips }, 1]>::from_vec(values)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap()
        }

        async fn input<R: AxisName, I: AxisName>(device: &mut Device, work: usize) -> Split<R, I> {
            let width = I::SIZE / CHIPS;
            let per_chip = CHIPS * R::SIZE * width;
            HostTensor::<bf16, m![{ Chips }, { Symbol<Pieces<R, 4>> }, { Symbol<Part<I, 4>> }]>::from_vec(
                (0..CHIPS * per_chip).map(|at| {
                    let source_chip = at / per_chip;
                    let compact_row = at / width % (CHIPS * R::SIZE);
                    if compact_row < CHIPS * work {
                        source(
                            source_chip,
                            compact_row / work,
                            compact_row % work,
                            at % width,
                        )
                    } else {
                        bf16::from_bits(POISON)
                    }
                }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
        }

        async fn check<R: AxisName, I: AxisName, O: AxisName, G: Extents>(works: &[usize]) {
            let mut device = Device::new(Topology {
                chips: CHIPS as u8,
                pes: 8,
            })
            .unwrap();
            let (_directory, checkpoint) = checkpoint::<I, O>();
            let weights: Owned<I, O> = checkpoint.load(&mut device).unwrap();
            let borrowed_weights = Borrowed::load(&mut Context::new(None), &weights).unwrap();
            let reference = reference::<I>();
            for &work in works {
                let prefix = BlockPrefix::<(), R, B>::try_over(work).unwrap();
                let plan = PrefixPlan::<(), R, G, B>::new(prefix).unwrap();
                let count = PrefixInputs::<R, G, B, Chips>::upload(&mut device, &plan)
                    .await
                    .unwrap();
                let input = input::<R, I>(&mut device, work).await;
                let witness = [11, 19, 23, 31];
                let env = scalar(&mut device, witness).await;
                let output = HostTensor::<bf16, m![{ Chips }, R, O]>::from_vec(
                    std::iter::repeat_n(bf16::from_bits(POISON), CHIPS * R::SIZE * O::SIZE),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
                let mut state: State<R, O> = (output, scalar(&mut device, [0; CHIPS]).await);
                launch(
                    borrowed,
                    (
                        &mut device,
                        &borrowed_weights,
                        &input,
                        &count,
                        &env,
                        &mut state,
                    ),
                )
                .await
                .unwrap();
                let got = state
                    .0
                    .to_host::<m![{ Chips }, R, O]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let marker = state
                    .1
                    .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                assert_eq!(marker, witness, "environment/state routing at work {work}");
                for (at, value) in got.iter().enumerate() {
                    let chip = at / (R::SIZE * O::SIZE);
                    let row = at / O::SIZE % R::SIZE;
                    let column = at % O::SIZE;
                    let want = if row < work {
                        expected(&reference, chip, row, column).to_bits()
                    } else {
                        POISON
                    };
                    assert_eq!(
                        value.to_bits(),
                        want,
                        "chip {chip}, row {row}, column {column}, work {work}"
                    );
                }
                if work == G::First::SIZE {
                    let plan = PrefixPlan::<(), R, ExtentRange<G::First, G::First, B>, B>::new(
                        BlockPrefix::try_over(work).unwrap(),
                    )
                    .unwrap();
                    let owned_count =
                        PrefixInputs::<R, ExtentRange<G::First, G::First, B>, B, Chips>::upload(
                            &mut device,
                            &plan,
                        )
                        .await
                        .unwrap();
                    let output = launch(owned, (&mut device, &weights, &input, &owned_count))
                        .await
                        .unwrap();
                    // Only the initialized prefix is read: owned allocation tails are unspecified.
                    let bytes = output
                        .into_buffer()
                        .slice(.., ..work * O::SIZE * 2)
                        .unwrap()
                        .to_host(&mut device.pdma)
                        .await
                        .unwrap();
                    for (at, bytes) in bytes.chunks_exact(2).enumerate() {
                        let chip = at / (work * O::SIZE);
                        let row = at / O::SIZE % work;
                        let column = at % O::SIZE;
                        assert_eq!(
                            u16::from_le_bytes([bytes[0], bytes[1]]),
                            expected(&reference, chip, row, column).to_bits(),
                            "owned chip {chip}, row {row}, column {column}, work {work}"
                        );
                    }
                }
            }
        }

        #[tokio::test(flavor = "current_thread")]
        async fn full_width_exchange_projection_matches_fp64_at_one_block() {
            let _lease = crate::tests::DEVICE.lock().await;
            check::<
                Rows<768>,
                Hidden<7168>,
                ProjectionWidth<5376>,
                ExtentRange<Rows<256>, Rows<256>, B>,
            >(&[256])
            .await;
        }
    }
}
