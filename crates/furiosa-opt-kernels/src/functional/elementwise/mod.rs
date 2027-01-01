//! Elementwise functions over bounded device-memory windows: FP32 arithmetic, rounded once to the
//! source element type.

use crate::primitives::hardware::engine::SLICES;
use crate::primitives::order::Own;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::{hbm, layout::Flat, prelude::*, scalar::F32, scalar::Float, view};
use std::marker::PhantomData;

pub mod add;
pub mod cast;
pub mod complex;
pub mod lerp;
pub mod multiply;

/// The terms of a sum, by how they lie: [`add()`].
pub trait Add {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// The terms of a scaled sum: [`addcmul`].
pub trait AddCmul {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// The factors of a product: [`mul`].
pub trait Mul {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// What converts to the tensor `Out`: [`cast()`].
pub trait Cast<Out> {
    fn forward(self, device: &mut Device) -> Out;
}

/// The flattened elements, a single one padded to a vector of eight.
#[derive(Clone, Debug)]
pub(crate) struct Vector<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Vector<S> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = if S::SIZE == 1 { 8 } else { S::SIZE };
}

/// Elements a part holds at most.
const PART: usize = 512;

/// Elements per slice, an eight-element multiple.
#[derive(Clone, Debug)]
pub struct Part<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Part<S> {
    const NAME: Ident = Ident::new("Part");
    /// The smallest multiple of eight that spreads the elements over the slices, at most `PART`,
    /// lowered by eights until it divides them.
    const SIZE: usize = {
        assert!(
            S::SIZE > 0 && S::SIZE.is_multiple_of(8),
            "pointwise tensors require complete eight-element vectors"
        );
        let minimum = S::SIZE.div_ceil(SLICES).next_multiple_of(8);
        let mut part = if minimum < PART { minimum } else { PART };
        while !S::SIZE.is_multiple_of(part) {
            part -= 8;
        }
        part
    };
}

/// One transfer window covering equal slices and dividing the flattened input.
#[derive(Clone, Debug)]
pub struct Window<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Window<S> {
    const NAME: Ident = Ident::new("Window");
    /// As many parts as divide the elements, at most one a slice.
    const SIZE: usize = {
        let parts = S::SIZE / <Part<S> as AxisName>::SIZE;
        let mut lanes = if parts < SLICES { parts } else { SLICES };
        while !parts.is_multiple_of(lanes) {
            lanes -= 1;
        }
        lanes * <Part<S> as AxisName>::SIZE
    };
}

type Width<S> = Symbol<Vector<S>>;
type Extent<S> = Symbol<Window<Width<S>>>;
type Segment<S> = Symbol<Part<Width<S>>>;
type Batch<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 # ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
type BatchMut<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 #{!} ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
pub(super) type Slices<S> = m![{ Width<S> } % ({ Extent<S> }) / ({ Segment<S> }) # 256];
pub(super) type Elements<S> = m![{ Width<S> } % ({ Segment<S> })];
pub(crate) type Rows<D, S, Chips = m![1]> = DmTensor<D, Chips, m![1 # 2], Slices<S>, Elements<S>>;
pub(super) type Registers<S, Chips = m![1]> =
    VrfTensor<f32, Chips, m![1 # 2], Slices<S>, Elements<S>>;

impl<S: Cells> Window<S> {
    /// `input` through `formula` window by window, computed in FP32 in DM and rounded once to `D`
    /// on its way back; a single element pads to a vector of eight.
    pub(in crate::functional) fn map<D: Float, Chips: M>(
        device: &mut Device,
        input: &HbmTensor<D, Chips, S>,
        formula: impl Fn(&mut Device, Rows<D, S, Chips>) -> Rows<f32, S, Chips>,
    ) -> HbmTensor<D, Chips, S> {
        if const { S::SIZE == 1 } {
            // Padded to a part (eight cells here) rather than to 8: this branch is instantiated for
            // every `S`, and the reshape below asserts equal sizes for each.
            type Padded<S> = m![{ Symbol<Flat<S>> } = 1 # ({ Segment<S> })];
            let input =
                view::relabel::<HbmTensorView<_, Chips, m![{ Symbol<Flat<S>> }]>, _>(input.view());
            let input = contramap::<
                DmTensor<D, Chips, m![1 # 2], m![1 # 256], Padded<S>>,
                { Transport::Tdma },
                (),
                _,
            >(device, view::pad::<Padded<S>, _>(input));
            let input: Rows<D, S, Chips> = view::relabel(input);
            let mut result = hbm::<D, Chips, m![{ Symbol<Flat<S>> }]>();
            let output = formula(&mut *device, input);
            let output = map(&mut *device, Map::<Rows<D, S, Chips>>::round(), output);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![{ Width<S> }], 1, m![{ Width<S> } = 1 # 8], _>(
                        output.view(),
                        0,
                    ),
                    view::tile::<m![{ Symbol<Flat<S>> }], 1, m![{ Symbol<Flat<S>> } = 1], _>(
                        result.view_mut(),
                        0,
                    ),
                ),
            );
            return view::relabel(result);
        }

        let mut result = hbm::<D, Chips, m![{ Symbol<Flat<S>> }]>();
        for index in 0..S::SIZE / Window::<Width<S>>::SIZE {
            let input = contramap::<Rows<D, S, Chips>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>, _>(
                    view::relabel::<HbmTensorView<_, Chips, m![{ Symbol<Flat<S>> }]>, _>(
                        input.view(),
                    ),
                    index,
                ),
            );
            let output = formula(&mut *device, input);
            let output = map(&mut *device, Map::<Rows<D, S, Chips>>::round(), output);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    output.view(),
                    view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>, _>(
                        result.view_mut(),
                        index,
                    ),
                ),
            );
        }
        view::relabel(result)
    }

    pub(in crate::functional) fn combine<D: Float, const MULTIPLY: bool, Chips: M>(
        device: &mut Device,
        lhs: &HbmTensor<D, Chips, S>,
        rhs: &HbmTensor<D, Chips, S>,
    ) -> HbmTensor<D, Chips, S> {
        let mut result = hbm::<D, Chips, m![{ Width<S> }]>();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let lhs = contramap::<Rows<D, S, Chips>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>, _>(
                    view::relabel::<HbmTensorView<_, Chips, m![{ Width<S> }]>, _>(lhs.view()),
                    index,
                ),
            );
            let rhs = contramap::<Rows<D, S, Chips>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>, _>(
                    view::relabel::<HbmTensorView<_, Chips, m![{ Width<S> }]>, _>(rhs.view()),
                    index,
                ),
            );
            let rhs = contramap::<Registers<S, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                rhs.view(),
            );
            let output = zip_with(
                &mut *device,
                ZipWith::<Rows<f32, S, Chips>>::on(
                    |x, y| {
                        if MULTIPLY { x.mul(y) } else { x.add(y) }
                    },
                ),
                (lhs.view(), &rhs),
            );
            let output = map(&mut *device, Map::<Rows<D, S, Chips>>::round(), output);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    output.view(),
                    view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>, _>(
                        result.view_mut(),
                        index,
                    ),
                ),
            );
        }
        view::relabel(result)
    }
}

/// `x + y` elementwise in FP32, rounded once to the scalar of the terms.
#[inline(always)]
pub fn add<A: Add>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// `input + tensor1 * tensor2` elementwise in FP32.
#[inline(always)]
pub fn addcmul<A: AddCmul>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// `x * y` elementwise in FP32, rounded once to the scalar of the factors.
#[inline(always)]
pub fn mul<A: Mul>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// Every element converted to the scalar of `Out`, in the slices and the order of the input.
#[inline(always)]
pub fn cast<Out, A: Cast<Out>>(device: &mut Device, args: A) -> Out {
    args.forward(device)
}

/// `min(max(x, LOWER), UPPER)` of every element, the bounds given as FP32 bits.
#[inline(always)]
pub fn clamp<D: Float, S: Cells, Chips: M, const LOWER: usize, const UPPER: usize>(
    device: &mut Device,
    (input, lower, upper): (&HbmTensor<D, Chips, S>, F32<LOWER>, F32<UPPER>),
) -> HbmTensor<D, Chips, S> {
    Window::<S>::map(device, input, |device, input| {
        map(
            device,
            Map::<Rows<f32, S, Chips>, Own<Elements<S>>>::on(|x| {
                x.max(f32::from(lower)).min(f32::from(upper))
            }),
            input.view(),
        )
    })
}

/// `start + weight * (toward - start)` in FP32, over the first `S` elements of `[toward, start]`.
#[inline(always)]
pub fn lerp<P: Cells, S: Cells>(
    device: &mut Device,
    (ends, weight): (&[HbmTensor<f32, m![1], P>; 2], &lerp::Weight),
) -> HbmTensor<f32, m![1], S> {
    lerp::Planes::<P, S>::between(device, ends, weight)
}

#[cfg(test)]
mod tests {
    use crate::functional::embedding::scatter;
    use crate::functional::normalization::Spread;
    use crate::functional::normalization::tests::random;
    use crate::models::decoder::mamba2::Clamp;
    use crate::modules::activation::Silu;
    use crate::modules::elementwise::{Add, Multiply};
    use crate::primitives::{Transport, contramap};
    use crate::tensor::hbm;
    use crate::tensor::live::{Live, Rows};
    use crate::tensor::{layout::Sixteen, live::tests::origins, scalar::F32, scalar::Index};
    use crate::tests::DEVICE;
    use crate::{Module, tensor};
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    type Envelope = Rows<8>;
    type Row = m![Features];
    type Hardtanh =
        Clamp<F32<{ (-1.0f32).to_bits() as usize }>, F32<{ 1.0f32.to_bits() as usize }>>;
    axes![Features = 4096];

    #[device(chip = 1)]
    fn gated_rows(
        device: &mut Device,
        (gate, up): (
            &HbmTensor<bf16, m![1], m![Envelope, Features]>,
            &HbmTensor<bf16, m![1], m![Envelope, Features]>,
        ),
        live: &Index,
    ) -> HbmTensor<bf16, m![1], m![Envelope, Features]> {
        let tiles = Live::<(), Envelope>::read(live);
        let gate = tiles.with(contramap::<
            Spread<Features, Envelope>,
            { Transport::Tdma },
            (),
            _,
        >(device, gate));
        let up = tiles.with(contramap::<
            Spread<Features, Envelope>,
            { Transport::Tdma },
            (),
            _,
        >(device, up));
        let active = Silu.forward(&mut *device, &gate);
        let product = Multiply.forward(&mut *device, (&active, &up));
        let mut out = hbm();
        scatter(device, ((product.value(), product.with(())), &mut out));
        out
    }

    #[device(chip = 1)]
    fn gated_row(
        device: &mut Device,
        (gate, up): (&HbmTensor<bf16, m![1], Row>, &HbmTensor<bf16, m![1], Row>),
    ) -> HbmTensor<bf16, m![1], Row> {
        let active = Silu.forward(&mut *device, gate);
        Multiply.forward(device, (&active, up))
    }

    /// A call's live rows in feature slices pass the activation and product exactly as each row
    /// alone passes them.
    #[tokio::test(flavor = "current_thread")]
    async fn gates_rows_as_alone() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gated_rows.topology());
        let values = |seed| random(8 * 4096, seed);
        let (gates, ups) = (values(3), values(5));
        async fn upload<E: M>(device: &mut Device, values: &[bf16]) -> HbmTensor<bf16, m![1], E> {
            HostTensor::<bf16, E>::from_vec(values.iter().map(|v| bf16::from_f32(v.to_f32() * 4.0)))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap()
        }
        let gate = upload::<m![Envelope, Features]>(&mut device, &gates).await;
        let up = upload::<m![Envelope, Features]>(&mut device, &ups).await;
        let live = tensor::live::tests::count(5)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let rows = launch(gated_rows, (&mut device, (&gate, &up), &live))
            .await
            .unwrap()
            .to_host::<m![Envelope, Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for row in 0..5 {
            let gate = upload::<Row>(&mut device, &gates[row * 4096..][..4096]).await;
            let up = upload::<Row>(&mut device, &ups[row * 4096..][..4096]).await;
            let alone = launch(gated_row, (&mut device, (&gate, &up)))
                .await
                .unwrap()
                .to_host::<Row>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(bits(&rows[row * 4096..][..4096]), bits(&alone), "row {row}");
        }
    }

    #[device(chip = 1)]
    fn summed_origin_rows(
        device: &mut Device,
        (gate, up): (
            &HbmTensor<bf16, m![1], m![Sixteen, Features]>,
            &HbmTensor<bf16, m![1], m![Sixteen, Features]>,
        ),
        (start, rows): (&Index, &Index),
    ) -> HbmTensor<bf16, m![1], m![Sixteen, Features]> {
        let live = Live::<(), Sixteen>::all()
            .subrange(start.extent::<m![Sixteen]>(), rows.extent::<m![Sixteen]>());
        let gate = live.with(contramap::<
            Spread<Features, Sixteen>,
            { Transport::Tdma },
            (),
            _,
        >(device, gate));
        let up = live.with(contramap::<
            Spread<Features, Sixteen>,
            { Transport::Tdma },
            (),
            _,
        >(device, up));
        let active = Silu.forward(&mut *device, &gate);
        let product = Multiply.forward(&mut *device, (&active, &up));
        let sum = Add.forward(&mut *device, (&product, &up));
        let mut out = hbm();
        scatter(device, ((sum.value(), sum.with(())), &mut out));
        out
    }

    #[device(chip = 1)]
    fn summed_row(
        device: &mut Device,
        (gate, up): (&HbmTensor<bf16, m![1], Row>, &HbmTensor<bf16, m![1], Row>),
    ) -> HbmTensor<bf16, m![1], Row> {
        let active = Silu.forward(&mut *device, gate);
        let product = Multiply.forward(&mut *device, (&active, up));
        Add.forward(device, (&product, up))
    }

    /// Live rows that start past the envelope's first row, at a group boundary and across one,
    /// pass the activation, product and sum as each row alone does; rows outside them hold NaN.
    #[tokio::test(flavor = "current_thread")]
    async fn sums_rows_past_the_origin_as_alone() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(summed_origin_rows.topology());
        let values = |seed| random(16 * 4096, seed);
        let (gates, ups) = (values(7), values(11));
        let upload = async |device: &mut Device, values: Vec<bf16>| {
            HostTensor::<bf16, m![Sixteen, Features]>::from_vec(values)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap()
        };
        let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for live in origins() {
            let (first, count) = (live.start(), live.rows());
            let outside = |values: &[bf16]| -> Vec<bf16> {
                values
                    .iter()
                    .enumerate()
                    .map(|(at, v)| {
                        if (first..first + count).contains(&(at / 4096)) {
                            *v
                        } else {
                            bf16::from_f32(f32::NAN)
                        }
                    })
                    .collect()
            };
            let gate = upload(&mut device, outside(&gates)).await;
            let up = upload(&mut device, outside(&ups)).await;
            let (start, rows) = (
                tensor::live::tests::count(first)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                tensor::live::tests::count(count)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            );
            let summed = launch(
                summed_origin_rows,
                (&mut device, (&gate, &up), (&start, &rows)),
            )
            .await
            .unwrap()
            .to_host::<m![Sixteen, Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            for row in first..first + count {
                let row_of = async |device: &mut Device, values: &[bf16]| {
                    HostTensor::<bf16, Row>::from_vec(values[row * 4096..][..4096].to_vec())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap()
                };
                let (gate, up) = (
                    row_of(&mut device, &gates).await,
                    row_of(&mut device, &ups).await,
                );
                let alone = launch(summed_row, (&mut device, (&gate, &up)))
                    .await
                    .unwrap()
                    .to_host::<Row>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                assert_eq!(
                    bits(&summed[row * 4096..][..4096]),
                    bits(&alone),
                    "{first}, {count}: row {row}"
                );
            }
        }
    }

    #[device(chip = 1)]
    fn clamp(
        device: &mut Device,
        input: &HbmTensor<f32, m![1], m![Features]>,
    ) -> HbmTensor<f32, m![1], m![Features]> {
        Hardtanh::default().forward(device, input)
    }

    /// Every element equals torch's `clamp(x, -1, 1)`, bit for bit.
    #[tokio::test(flavor = "current_thread")]
    async fn clamp_matches_definition() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(clamp.topology());
        let values: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.0) / 512.0).collect();
        let input = HostTensor::<f32, m![Features]>::from_vec(values.iter().copied())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(clamp, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (x, y) in values.iter().zip(&output) {
            assert_eq!(y.to_bits(), x.clamp(-1.0, 1.0).to_bits(), "clamp({x})");
        }
    }
}
