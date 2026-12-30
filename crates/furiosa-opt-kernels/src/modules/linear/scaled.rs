use crate::Module;
use crate::functional::attention::output::{Read, read};
use crate::functional::attention::{gqa, output};
use crate::functional::linear::fp8::{Scale, Vector, block};
use crate::functional::linear::nvfp4::rows::{Rows, Staged};
use crate::functional::linear::nvfp4::{Half, rows};
use crate::functional::linear::{Matrix, fp8, nvfp4};
use crate::functional::normalization::Spread;
use crate::modules::linear::Affine;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::quantization::{BlockScales, GroupScales, Quantization, Scaled, TensorScale};
use crate::tensor::{Chip, quantization};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// A quantized weight a contraction reads as BF16 tiles projects as the affine projection of
/// itself without a bias: the live rows of a launch.
impl<
    'x,
    I: AxisName,
    O: AxisName,
    Codes,
    Scales,
    const Q: Quantization,
    Extra,
    Rows: AxisName,
    Chips: M,
    P: M,
    F: M,
> Module<&'x Live<DmTensor<bf16, m![1], Chips, P, m![Rows, { F }]>, Rows>>
    for Scaled<Codes, Scales, Q, Extra>
where
    Self: Matrix<In = I, Out = O>,
{
    type Output = Live<Spread<O, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<DmTensor<bf16, m![1], Chips, P, m![Rows, { F }]>, Rows>,
    ) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

/// One contiguous row through a quantized weight, as through its affine projection.
impl<I: AxisName, O: AxisName, Codes, Scales, const Q: Quantization, Extra>
    Module<HbmTensorView<'_, bf16, Chip, m![I]>> for Scaled<Codes, Scales, Q, Extra>
where
    Self: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chip, m![I]>,
    ) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

/// A row in HBM through a quantized weight, as through its affine projection.
impl<I: AxisName, O: AxisName, Codes, Scales, const Q: Quantization, Extra> Module<&Vector<I>>
    for Scaled<Codes, Scales, Q, Extra>
where
    Self: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O>;

    fn forward(&self, device: &mut Device, input: &Vector<I>) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

/// A row read as its heads in order through a quantized weight.
impl<
    I: AxisName,
    O: AxisName,
    Codes,
    Scales,
    const Q: Quantization,
    Extra,
    Heads: AxisName,
    Head: AxisName,
> Module<&HbmTensor<bf16, Chip, m![Heads, Head]>> for Scaled<Codes, Scales, Q, Extra>
where
    Self: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![Heads, Head]>,
    ) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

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
        output::project_scaled(device, input, &self)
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

/// Static per-tensor activation and weight scales: its checkpoint's `weight`, `weight_scale` and
/// `input_scale`, the coefficients held as `W` and the scales as `S`, owned or borrowed.
#[derive(DeviceSend)]
pub struct TensorScaled<
    In: AxisName,
    Out: AxisName,
    D: Scalar = bf16,
    Chips: M = Chip,
    W = HbmTensor<f8e4m3, Chips, m![Out, In]>,
    S = Scale<Chips>,
> {
    /// Compile-time output dtype; the final projection casts its FP32 result to D.
    pub output: PhantomData<D>,
    /// E4M3 coefficients in [output, input] order.
    pub weight: W,
    /// Multiply the contracted result by this scale to restore weight units.
    pub weight_scale: S,
    /// Divide BF16 activations before E4M3 quantization, then multiply the result by this scale.
    pub input_scale: S,
    pub shape: PhantomData<fn() -> (In, Out, Chips)>,
}

impl<I: AxisName, Out: AxisName, D: CommitScalar<Lane = f32> + FetchCast<f32>, Chips: M, W, S>
    Module<HbmTensorView<'_, bf16, Chips, m![I]>> for TensorScaled<I, Out, D, Chips, W, S>
where
    f32: CastEngineCast<D>,
    W: Borrow<HbmTensor<f8e4m3, Chips, m![Out, I]>>,
    S: Borrow<Scale<Chips>>,
{
    type Output = Vector<Out, D, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chips, m![I]>,
    ) -> Self::Output {
        fp8::row(
            device,
            input,
            self.weight.borrow(),
            self.weight_scale.borrow(),
            self.input_scale.borrow(),
        )
    }
}

impl<I: AxisName, Out: AxisName, D: CommitScalar<Lane = f32> + FetchCast<f32>, Chips: M, W, S>
    Module<&Vector<I, bf16, Chips>> for TensorScaled<I, Out, D, Chips, W, S>
where
    f32: CastEngineCast<D>,
    W: Borrow<HbmTensor<f8e4m3, Chips, m![Out, I]>>,
    S: Borrow<Scale<Chips>>,
{
    type Output = Vector<Out, D, Chips>;

    fn forward(&self, device: &mut Device, input: &Vector<I, bf16, Chips>) -> Self::Output {
        self.forward(device, input.view())
    }
}

impl<
    I: AxisName,
    Out: AxisName,
    Heads: AxisName,
    Head: AxisName,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    W,
    S,
> Module<&HbmTensor<bf16, Chips, m![Heads, Head]>> for TensorScaled<I, Out, D, Chips, W, S>
where
    f32: CastEngineCast<D>,
    W: Borrow<HbmTensor<f8e4m3, Chips, m![Out, I]>>,
    S: Borrow<Scale<Chips>>,
{
    type Output = Vector<Out, D, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Heads, Head]>,
    ) -> Self::Output {
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        let input: HbmTensorView<'_, bf16, Chips, m![I]> = input.view().relabel();
        self.forward(device, input)
    }
}

impl<I: AxisName, O: AxisName, Chips: M + 'static> Module<HbmTensorView<'_, bf16, Chips, m![I]>>
    for Scaled<
        HbmTensor<f8e4m3, Chips, m![O, I]>,
        HbmTensor<f32, Chips, BlockScales<I, O>>,
        { Quantization::FP8_BLOCK },
    >
{
    type Output = Vector<O, bf16, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chips, m![I]>,
    ) -> Self::Output {
        block::row(device, input, &self.codes, &self.scales)
    }
}

impl<I: AxisName, O: AxisName, Chips: M + 'static> Module<&Vector<I, bf16, Chips>>
    for Scaled<
        HbmTensor<f8e4m3, Chips, m![O, I]>,
        HbmTensor<f32, Chips, BlockScales<I, O>>,
        { Quantization::FP8_BLOCK },
    >
{
    type Output = Vector<O, bf16, Chips>;

    fn forward(&self, device: &mut Device, input: &Vector<I, bf16, Chips>) -> Self::Output {
        self.forward(device, input.view())
    }
}

impl<I: AxisName, O: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<&HbmTensor<bf16, Chips, m![Heads, Head]>>
    for Scaled<
        HbmTensor<f8e4m3, Chips, m![O, I]>,
        HbmTensor<f32, Chips, BlockScales<I, O>>,
        { Quantization::FP8_BLOCK },
    >
{
    type Output = Vector<O, bf16, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Heads, Head]>,
    ) -> Self::Output {
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        let input: HbmTensorView<'_, bf16, Chips, m![I]> = input.view().relabel();
        self.forward(device, input)
    }
}

impl<I: AxisName, O: AxisName, A, const Q: quantization::Quantization> Module<&Vector<I>>
    for Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        Q,
        (TensorScale, A),
    >
where
    A: Module<Half<I>, Output = Half<I>>,
{
    type Output = Vector<O>;

    fn forward(&self, device: &mut Device, input: &Vector<I>) -> Self::Output {
        nvfp4::row(device, input, self)
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, A, const Q: quantization::Quantization>
    Module<(Live<(), R>, &Rows<R, I>)>
    for Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        Q,
        (TensorScale, A),
    >
where
    A: Module<(Live<(), R>, Staged<I, O, R>), Output = Staged<I, O, R>>,
{
    type Output = Rows<R, O>;

    fn forward(
        &self,
        device: &mut Device,
        (live, input): (Live<(), R>, &Rows<R, I>),
    ) -> Self::Output {
        rows::rows(device, live, input, self)
    }
}

/// The live rows of a launch on chip through one projection, into the feature slices the next
/// projection reads; the projected rows keep the launch's live rows.
impl<
    'x,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    A,
    C: M,
    S: M,
    F: M,
    const Q: quantization::Quantization,
> Module<&'x Live<DmTensor<bf16, Chip, C, S, m![R, { F }]>, R>>
    for Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        Q,
        (TensorScale, A),
    >
where
    A: Module<(Live<(), R>, Staged<I, O, R>), Output = Staged<I, O, R>>,
{
    type Output = Live<Spread<O, R>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<DmTensor<bf16, Chip, C, S, m![R, { F }]>, R>,
    ) -> Self::Output {
        let staged =
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, input.value());
        self.spread(device, input.with(()), staged)
    }
}

/// The live rows of a launch read in place from any on-chip placement through one projection,
/// into the feature slices the next projection reads.
impl<
    'v,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    A,
    C: M,
    S: M,
    E: M,
    const Q: quantization::Quantization,
>
    Module<(
        Live<PhantomData<R>, R>,
        DmTensorView<'v, bf16, Chip, C, S, E>,
    )>
    for Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        Q,
        (TensorScale, A),
    >
where
    A: Module<(Live<(), R>, Staged<I, O, R>), Output = Staged<I, O, R>>,
{
    type Output = Live<Spread<O, R>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (live, input): (
            Live<PhantomData<R>, R>,
            DmTensorView<'v, bf16, Chip, C, S, E>,
        ),
    ) -> Self::Output {
        let mut staged = DmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (input, staged.view_mut()));
        self.spread(device, live.with(()), staged)
    }
}
