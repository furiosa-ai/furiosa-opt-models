//! Borrowed numerical compositions for the separately launched H3 denoising stages.

use super::super::request;
use crate::Module;
use crate::models::diffusion::minimax_h3::{
    denoiser::{self, BlockState},
    embeddings::{self, Chips, Condition as Encoded, Latent, Patch, Width},
    joint, transformer,
};
use crate::modules::attention;
use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, Param};
use crate::ops::{
    attention::flash,
    index::{
        gather::{Gather, RowStorage},
        packed::{Join, Span, Timestep, Trim},
    },
};
use crate::schedule::{Arg, Args, Eval, Handle, Layer, Range, Sequencer};
use crate::tensor::describe::{SingleTensor, TensorDesc, ValueType};
use crate::tensor::{axis::Rows, memory::Hbm};
use furiosa_opt_std::prelude::*;

/// Joined text/audio/video hidden rows on the pipeline's four chips.
pub type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;
/// FP32 video patches or velocities.
pub type Video<R> = HbmTensor<f32, Chips, m![R, Patch]>;
/// FP32 audio latents or velocities.
pub type Audio<R> = HbmTensor<f32, Chips, m![R, Latent]>;
/// FP32 `[64, 8]` timesteps, with video and audio in column zero of rows zero and one.
pub type Times = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, 1 # 8]>;

impl TensorDesc for RowStorage<Encoded, bf16, Chips> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: "RowStorage<Condition, bf16>".to_owned(),
        }
    }
}

impl SingleTensor for RowStorage<Encoded, bf16, Chips> {}

impl<K: AxisName> TensorDesc for flash::KeyCount<K, Chips> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: format!("KeyCount<{}>", K::NAME.as_str()),
        }
    }
}

impl<K: AxisName> SingleTensor for flash::KeyCount<K, Chips> {}

impl<R: AxisName, K: AxisName, T, A, V> TensorDesc for request::Inputs<R, K, T, A, V> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: format!("RequestInputs<{}, {}>", R::NAME.as_str(), K::NAME.as_str()),
        }
    }
}

impl<R: AxisName, K: AxisName, T, A, V> SingleTensor for request::Inputs<R, K, T, A, V> {}

impl<A> Describe<A> for embeddings::Text<Encoded, Width, Chips, &Hbm> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TextCondition",
            params: vec![Param::axis::<Encoded>(), Param::axis::<Width>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<A> Describe<A> for Trim {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Trim",
            params: Vec::new(),
            method: MethodSpec::Tdma,
        }
    }
}

impl<In: AxisName, A> Describe<A> for embeddings::Input<In, Width, Chips, &Hbm> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "MediaEmbed",
            params: vec![Param::axis::<In>(), Param::axis::<Width>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<A> Describe<A> for embeddings::Timesteps<Width, embeddings::Time, Chips, &Hbm> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TimestepEmbed",
            params: vec![Param::axis::<Width>(), Param::axis::<embeddings::Time>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<A> Describe<A> for embeddings::VideoHead<Width, embeddings::Time, Patch, Chips, &Hbm> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "VideoHead",
            params: vec![Param::axis::<Width>(), Param::axis::<Patch>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<A> Describe<A> for embeddings::AudioHead<Width, embeddings::Time, Latent, Chips, &Hbm> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "AudioHead",
            params: vec![Param::axis::<Width>(), Param::axis::<Latent>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

/// Source offsets select actual encoder rows and a separately initialized zero row for padding.
/// Every gathered row is initialized before the existing condition projection reads it.
#[derive(DeviceSend)]
pub struct Condition<'a, 'w: 'a> {
    /// Borrowed text projection weights.
    pub model: &'a embeddings::Text<Encoded, Width, Chips, &'w Hbm>,
}

/// Encoder row storage and checked gather offsets, including a zero-padding row.
pub type EncoderRows<'a, R> = (
    &'a RowStorage<Encoded, bf16, Chips>,
    &'a HbmTensor<i32, Chips, m![R]>,
);

impl Condition<'_, '_> {
    pub fn schedule<S, R, M, Storage, Offset>(
        model: &M,
        s: &mut S,
        storage: Storage,
        offsets: Offset,
    ) -> Handle<S, Hidden<R>>
    where
        S: Sequencer,
        R: AxisName,
        Storage: Arg<S>,
        Offset: Arg<S>,
        Gather:
            Module<(Storage::Raw, Offset::Raw), Output = HbmTensor<bf16, Chips, m![R, Encoded]>>,
        M: for<'a> Module<&'a HbmTensor<bf16, Chips, m![R, Encoded]>, Output = Hidden<R>>
            + for<'a> Describe<&'a HbmTensor<bf16, Chips, m![R, Encoded]>>,
    {
        let encoded = s.step(&Gather, (storage, offsets));
        s.step(model, &encoded)
    }
}

impl<'i, R: AxisName> Module<EncoderRows<'i, R>> for Condition<'_, '_> {
    type Output = Hidden<R>;

    fn forward(&self, device: &mut Device, (storage, offsets): EncoderRows<'i, R>) -> Self::Output {
        let mut eval = Eval::new(device);
        Eval::unwrap(Self::schedule(
            self.model,
            &mut eval,
            Eval::wrap(storage),
            Eval::wrap(offsets),
        ))
    }
}

/// An independently launched text-refiner layer with all attention heads on each chip.
#[derive(DeviceSend)]
pub struct RefinerLayer<'a, 'w: 'a> {
    /// Borrowed weights for one text-refiner layer.
    pub model:
        &'a transformer::RefinerLayer<Width, transformer::Attended, transformer::Expanded, &'w Hbm>,
}

struct RefinerStep<'a, 'w: 'a>(
    &'a transformer::RefinerLayer<Width, transformer::Attended, transformer::Expanded, &'w Hbm>,
);

impl<'e, const N: usize, K: AxisName>
    Module<(
        Hidden<Span<N, N>>,
        &'e flash::Visible<K, Chips>,
        &'e flash::KeyCount<K, Chips>,
    )> for RefinerStep<'_, '_>
{
    type Output = Hidden<Span<N, N>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, mask, bound): (
            Hidden<Span<N, N>>,
            &'e flash::Visible<K, Chips>,
            &'e flash::KeyCount<K, Chips>,
        ),
    ) -> Self::Output {
        let context = attention::Context {
            positions: (),
            write: (),
            read: (mask, bound),
        };
        self.0.forward(device, (input, &context, &mut ()))
    }
}

impl<A> Describe<A> for RefinerStep<'_, '_> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "RefinerLayer",
            params: vec![Param::axis::<Width>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl RefinerLayer<'_, '_> {
    pub fn schedule<S, const N: usize, M, Mask, Bound>(
        step: &M,
        s: &mut S,
        input: Handle<S, Hidden<Span<N, N>>>,
        mask: Mask,
        bound: Bound,
    ) -> Handle<S, Hidden<Span<N, N>>>
    where
        S: Sequencer,
        Mask: Arg<S>,
        Bound: Arg<S>,
        M: Module<(Hidden<Span<N, N>>, Mask::Raw, Bound::Raw), Output = Hidden<Span<N, N>>>
            + Describe<(Hidden<Span<N, N>>, Mask::Raw, Bound::Raw)>,
    {
        s.step(step, (input, mask, bound))
    }
}

impl<'e, const N: usize, K: AxisName>
    Module<(
        Hidden<Span<N, N>>,
        (&'e flash::Visible<K, Chips>, &'e flash::KeyCount<K, Chips>),
    )> for RefinerLayer<'_, '_>
{
    type Output = Hidden<Span<N, N>>;
    fn forward(
        &self,
        device: &mut Device,
        (input, (mask, bound)): (
            Hidden<Span<N, N>>,
            (&'e flash::Visible<K, Chips>, &'e flash::KeyCount<K, Chips>),
        ),
    ) -> Self::Output {
        let mut eval = Eval::new(device);
        Eval::unwrap(Self::schedule(
            &RefinerStep(self.model),
            &mut eval,
            Eval::wrap(input),
            Eval::wrap(mask),
            Eval::wrap(bound),
        ))
    }
}

/// Final normalization of the separately launched text refiner.
#[derive(DeviceSend)]
pub struct RefinerNorm<'a, 'w: 'a> {
    /// Borrowed final normalization weights.
    pub model: &'a transformer::Norm<Width, &'w Hbm>,
}

impl RefinerNorm<'_, '_> {
    pub fn schedule<S, const N: usize, M, In>(
        model: &M,
        s: &mut S,
        input: In,
    ) -> Handle<S, Hidden<Span<N, N>>>
    where
        S: Sequencer,
        In: Args<S>,
        M: Module<In::Raw, Output = Hidden<Span<N, N>>> + Describe<In::Raw>,
    {
        s.step(model, input)
    }
}

impl<'i, const N: usize> Module<&'i Hidden<Span<N, N>>> for RefinerNorm<'_, '_> {
    type Output = Hidden<Span<N, N>>;
    fn forward(&self, device: &mut Device, input: &'i Hidden<Span<N, N>>) -> Self::Output {
        let mut eval = Eval::new(device);
        Eval::unwrap(Self::schedule(self.model, &mut eval, Eval::wrap(input)))
    }
}

/// The two embedded timesteps retained beside the block loop.
pub type EmbeddedTime = HbmTensor<f32, Chips, m![Timestep, { Symbol<embeddings::Time> }]>;
/// Timesteps, input media and the request's conditioned text rows.
pub type StepInput<'a, T, A, V> = (&'a Times, (&'a Video<V>, &'a Audio<A>), &'a Hidden<T>);

/// Project media and timesteps, then join media with the request's conditioned text.
#[derive(DeviceSend)]
pub struct Embed<'a, 'w: 'a> {
    /// Borrowed media and timestep projections.
    pub model: &'a denoiser::Embeddings<&'w Hbm>,
}

struct JoinRows;

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(
        &Hidden<T>,
        &Hidden<A>,
        &Hidden<V>,
        &request::Inputs<R, K, T, A, V>,
    )> for JoinRows
{
    type Output = Hidden<R>;

    fn forward(
        &self,
        device: &mut Device,
        (text, audio, video, inputs): (
            &Hidden<T>,
            &Hidden<A>,
            &Hidden<V>,
            &request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        Join.forward(device, ((text, audio, video), &inputs.rows.read()))
            .into_value()
    }
}

impl<A> Describe<A> for JoinRows {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "JoinRows",
            params: Vec::new(),
            method: MethodSpec::Tdma,
        }
    }
}

impl Embed<'_, '_> {
    #[expect(clippy::too_many_arguments)]
    pub fn schedule<
        't,
        'e,
        S,
        R,
        K,
        T,
        A,
        V,
        TimeOut,
        TimeProj,
        VideoProj,
        AudioProj,
        Ts,
        Vid,
        Aud,
        Txt,
        In,
    >(
        time_proj: &TimeProj,
        video_proj: &VideoProj,
        audio_proj: &AudioProj,
        s: &mut S,
        times: Ts,
        media: (Vid, Aud),
        text: Txt,
        inputs: In,
    ) -> (Handle<S, Hidden<R>>, Handle<S, EmbeddedTime>)
    where
        S: Sequencer,
        R: AxisName,
        K: AxisName,
        T: AxisName,
        A: AxisName,
        V: AxisName,
        TimeOut: SingleTensor,
        Ts: Args<S>,
        Vid: Args<S>,
        Aud: Args<S>,
        Txt: Arg<S, Raw = &'t Hidden<T>>,
        In: Arg<S, Raw = &'e request::Inputs<R, K, T, A, V>>,
        TimeProj: Module<Ts::Raw, Output = TimeOut> + Describe<Ts::Raw>,
        Trim: for<'a> Module<&'a TimeOut, Output = EmbeddedTime>,
        VideoProj: Module<Vid::Raw, Output = Hidden<V>> + Describe<Vid::Raw>,
        AudioProj: Module<Aud::Raw, Output = Hidden<A>> + Describe<Aud::Raw>,
    {
        let embedded = s.step(time_proj, times);
        let time = s.step(&Trim, &embedded);
        let video = s.step(video_proj, media.0);
        let audio = s.step(audio_proj, media.1);
        let hidden = s.step(&JoinRows, (text, &audio, &video, inputs));
        (hidden, time)
    }
}

impl<'i, 'e, R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(StepInput<'i, T, A, V>, &'e request::Inputs<R, K, T, A, V>)> for Embed<'_, '_>
{
    type Output = (Hidden<R>, EmbeddedTime);
    fn forward(
        &self,
        device: &mut Device,
        ((times, (video, audio), text), inputs): (
            StepInput<'i, T, A, V>,
            &'e request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        let mut eval = Eval::new(device);
        let (hidden, time) = Self::schedule(
            &self.model.time,
            &self.model.video,
            &self.model.audio,
            &mut eval,
            Eval::wrap(times),
            (Eval::wrap(video), Eval::wrap(audio)),
            Eval::wrap(text),
            Eval::wrap(inputs),
        );
        (Eval::unwrap(hidden), Eval::unwrap(time))
    }
}

/// One launch per transformer block. The request owns transport; the model owns only this layer.
#[derive(DeviceSend)]
pub struct Block<'a, 'w: 'a> {
    /// Borrowed transformer block weights.
    pub model: &'a denoiser::Block<&'w Hbm>,
}

struct BlockStep<'a, 'w: 'a>(&'a denoiser::Block<&'w Hbm>);

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(
        Hidden<R>,
        &'i EmbeddedTime,
        &'e request::Inputs<R, K, T, A, V>,
    )> for BlockStep<'_, '_>
{
    type Output = Hidden<R>;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, time, inputs): (
            Hidden<R>,
            &'i EmbeddedTime,
            &'e request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        let call = inputs.blocks.read();
        let context = joint::Context::new(&call, &inputs.rotation, &inputs.visible);
        let mut state: BlockState = Default::default();
        self.0
            .forward(
                device,
                (
                    call.prefix().interval().with(hidden),
                    (time, (call.spans(), context.environment())),
                    &mut state,
                ),
            )
            .into_value()
    }
}

impl<A> Describe<A> for BlockStep<'_, '_> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "DenoiserBlock",
            params: vec![Param::axis::<Width>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl Block<'_, '_> {
    pub fn schedule<S, R, M, Tm, In>(
        step: &M,
        s: &mut S,
        hidden: Handle<S, Hidden<R>>,
        time: Tm,
        inputs: In,
    ) -> Handle<S, Hidden<R>>
    where
        S: Sequencer,
        R: AxisName,
        Tm: Arg<S>,
        In: Arg<S>,
        M: Module<(Hidden<R>, Tm::Raw, In::Raw), Output = Hidden<R>>
            + Describe<(Hidden<R>, Tm::Raw, In::Raw)>,
    {
        s.step(step, (hidden, time, inputs))
    }

    pub fn schedule_layers<S, R, M, Tm, In>(
        step: &M,
        s: &mut S,
        layers: Range<Layer>,
        hidden: Handle<S, Hidden<R>>,
        time: Tm,
        inputs: In,
    ) -> Handle<S, Hidden<R>>
    where
        S: Sequencer,
        R: AxisName,
        Tm: Arg<S> + Copy,
        In: Arg<S> + Copy,
        M: Module<(Hidden<R>, Tm::Raw, In::Raw, usize), Output = Hidden<R>>
            + Describe<(Hidden<R>, Tm::Raw, In::Raw, usize)>,
    {
        s.fold(layers, hidden, |s, layer, hidden| {
            s.step(step, (hidden, time, inputs, layer))
        })
    }
}

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(
        (Hidden<R>, &'i EmbeddedTime),
        &'e request::Inputs<R, K, T, A, V>,
    )> for Block<'_, '_>
{
    type Output = Hidden<R>;
    fn forward(
        &self,
        device: &mut Device,
        ((hidden, time), inputs): (
            (Hidden<R>, &'i EmbeddedTime),
            &'e request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        let mut eval = Eval::new(device);
        Eval::unwrap(Self::schedule(
            &BlockStep(self.model),
            &mut eval,
            Eval::wrap(hidden),
            Eval::wrap(time),
            Eval::wrap(inputs),
        ))
    }
}

/// Split the final joint rows and project video and audio velocities.
#[derive(DeviceSend)]
pub struct Heads<'a, 'w: 'a> {
    /// Borrowed video and audio readout weights.
    pub model: &'a denoiser::Readout<&'w Hbm>,
}

struct SplitRows;

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(&Hidden<R>, &request::Inputs<R, K, T, A, V>)> for SplitRows
{
    type Output = (Hidden<V>, Hidden<A>);

    fn forward(
        &self,
        device: &mut Device,
        (input, inputs): (&Hidden<R>, &request::Inputs<R, K, T, A, V>),
    ) -> Self::Output {
        let plan = inputs.rows.read();
        let (mut video, mut audio) = (HbmTensor::new(), HbmTensor::new());
        plan.extract_into::<2, V, _, _>(device, input, &mut video);
        plan.extract_into::<1, A, _, _>(device, input, &mut audio);
        (video, audio)
    }
}

impl<A> Describe<A> for SplitRows {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "SplitMedia",
            params: Vec::new(),
            method: MethodSpec::Tdma,
        }
    }
}

impl Heads<'_, '_> {
    pub fn schedule<'h, 'e, S, R, K, T, A, V, VideoHead, AudioHead, H, Tm, In>(
        video_head: &VideoHead,
        audio_head: &AudioHead,
        s: &mut S,
        hidden: H,
        time: Tm,
        inputs: In,
    ) -> (Handle<S, Video<V>>, Handle<S, Audio<A>>)
    where
        S: Sequencer,
        R: AxisName,
        K: AxisName,
        T: AxisName,
        A: AxisName,
        V: AxisName,
        H: Arg<S, Raw = &'h Hidden<R>>,
        Tm: Arg<S> + Copy,
        In: Arg<S, Raw = &'e request::Inputs<R, K, T, A, V>>,
        VideoHead: for<'v> Module<(&'v Hidden<V>, Tm::Raw), Output = Video<V>>
            + for<'v> Describe<(&'v Hidden<V>, Tm::Raw)>,
        AudioHead: for<'a> Module<(&'a Hidden<A>, Tm::Raw), Output = Audio<A>>
            + for<'a> Describe<(&'a Hidden<A>, Tm::Raw)>,
    {
        let (video, audio) = s.step(&SplitRows, (hidden, inputs));
        let video = s.step(video_head, (&video, time));
        let audio = s.step(audio_head, (&audio, time));
        (video, audio)
    }
}

impl<'i, 'e, R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(
        (&'i Hidden<R>, &'i EmbeddedTime),
        &'e request::Inputs<R, K, T, A, V>,
    )> for Heads<'_, '_>
{
    type Output = (Video<V>, Audio<A>);
    fn forward(
        &self,
        device: &mut Device,
        ((hidden, time), inputs): (
            (&'i Hidden<R>, &'i EmbeddedTime),
            &'e request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        let mut eval = Eval::new(device);
        let (video, audio) = Self::schedule(
            &self.model.0.video,
            &self.model.0.audio,
            &mut eval,
            Eval::wrap(hidden),
            Eval::wrap(time),
            Eval::wrap(inputs),
        );
        (Eval::unwrap(video), Eval::unwrap(audio))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::{IdxExpr, Quote, ScheduleIr, Stmt};

    axes![
        JointRows = 128,
        KeySpans = 4,
        TextRows = 32,
        AudioRows = 32,
        VideoRows = 64
    ];

    type ReqInputs = request::Inputs<JointRows, KeySpans, TextRows, AudioRows, VideoRows>;
    type RawTime = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, { Symbol<embeddings::Time> }]>;

    struct QuotedOp<Out> {
        op: &'static str,
        params: Vec<Param>,
        out: core::marker::PhantomData<fn() -> Out>,
    }

    impl<Out> QuotedOp<Out> {
        fn new(op: &'static str, params: Vec<Param>) -> Self {
            Self {
                op,
                params,
                out: core::marker::PhantomData,
            }
        }
    }

    impl<A, Out> Describe<A> for QuotedOp<Out> {
        fn describe(&self) -> OpDesc {
            OpDesc {
                op: self.op,
                params: self.params.clone(),
                method: MethodSpec::Direct {
                    tu: ComputeUnit::Main,
                },
            }
        }
    }

    impl<Args, Out> Module<Args> for QuotedOp<Out> {
        type Output = Out;

        fn forward(&self, _: &mut Device, _: Args) -> Self::Output {
            unreachable!("host quote test")
        }
    }

    struct IndexedBlocks<'a, 'w: 'a>(&'a [denoiser::Block<&'w Hbm>; denoiser::DEPTH]);

    impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
        Module<(
            Hidden<R>,
            &'i EmbeddedTime,
            &'e request::Inputs<R, K, T, A, V>,
            usize,
        )> for IndexedBlocks<'_, '_>
    {
        type Output = Hidden<R>;

        fn forward(
            &self,
            device: &mut Device,
            (hidden, time, inputs, layer): (
                Hidden<R>,
                &'i EmbeddedTime,
                &'e request::Inputs<R, K, T, A, V>,
                usize,
            ),
        ) -> Self::Output {
            Block {
                model: &self.0[layer],
            }
            .forward(device, ((hidden, time), inputs))
        }
    }

    impl<A> Describe<A> for IndexedBlocks<'_, '_> {
        fn describe(&self) -> OpDesc {
            OpDesc {
                op: "DenoiserBlock",
                params: vec![Param::axis::<Width>()],
                method: MethodSpec::Direct {
                    tu: ComputeUnit::Main,
                },
            }
        }
    }

    fn roundtrip(ir: &ScheduleIr) {
        assert_eq!(ir.schema_version, 1);
        let json = serde_json::to_string(ir).expect("serialize ScheduleIr");
        assert_eq!(
            serde_json::from_str::<ScheduleIr>(&json).expect("deserialize ScheduleIr"),
            *ir
        );
    }

    fn op_names(stmts: &[Stmt]) -> Vec<&str> {
        stmts
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Op { op, .. } => Some(op.as_str()),
                _ => None,
            })
            .collect()
    }

    /// All six H3 denoising stages and the 50-block `Layer` fold quote to valid v1 `ScheduleIr` JSON.
    #[test]
    fn quotes_h3_stages_and_depth_fold() {
        let _check_eval = |blocks: &[denoiser::Block<&Hbm>; denoiser::DEPTH],
                           device: &mut Device,
                           hidden: Hidden<JointRows>,
                           time: &EmbeddedTime,
                           inputs: &ReqInputs| {
            let mut eval = Eval::new(device);
            Eval::unwrap(Block::schedule_layers(
                &IndexedBlocks(blocks),
                &mut eval,
                Range::<Layer>::new(denoiser::DEPTH),
                Eval::wrap(hidden),
                Eval::wrap(time),
                Eval::wrap(inputs),
            ))
        };

        let mut quote = Quote::new("minimax_h3::condition", 4);
        let storage = quote.input::<RowStorage<Encoded, bf16, Chips>>();
        let offsets = quote.input::<HbmTensor<i32, Chips, m![TextRows]>>();
        let text_op = QuotedOp::new(
            "TextCondition",
            vec![Param::axis::<Encoded>(), Param::axis::<Width>()],
        );
        let cond_out = Condition::schedule(&text_op, &mut quote, &storage, &offsets);
        let cond_ir = quote.finish(cond_out);
        roundtrip(&cond_ir);
        assert_eq!(op_names(&cond_ir.body), vec!["Gather", "TextCondition"]);

        let mut quote = Quote::new("minimax_h3::refiner", 4);
        let span = quote.input::<Hidden<Span<32, 32>>>();
        let mask = quote.input::<flash::Visible<KeySpans, Chips>>();
        let bound = quote.input::<flash::KeyCount<KeySpans, Chips>>();
        let refiner_op =
            QuotedOp::<Hidden<Span<32, 32>>>::new("RefinerLayer", vec![Param::axis::<Width>()]);
        let norm_op =
            QuotedOp::<Hidden<Span<32, 32>>>::new("RmsNorm", vec![Param::axis::<Width>()]);
        let refined = RefinerLayer::schedule(&refiner_op, &mut quote, span, &mask, &bound);
        let normed = RefinerNorm::schedule(&norm_op, &mut quote, &refined);
        let refiner_ir = quote.finish(normed);
        roundtrip(&refiner_ir);
        assert_eq!(op_names(&refiner_ir.body), vec!["RefinerLayer", "RmsNorm"]);

        let mut quote = Quote::new("minimax_h3::step", 4);
        let times = quote.input::<Times>();
        let video = quote.input::<Video<VideoRows>>();
        let audio = quote.input::<Audio<AudioRows>>();
        let text = quote.input::<Hidden<TextRows>>();
        let inputs = quote.input::<ReqInputs>();
        let time_op = QuotedOp::<RawTime>::new(
            "TimestepEmbed",
            vec![Param::axis::<Width>(), Param::axis::<embeddings::Time>()],
        );
        let video_op = QuotedOp::<Hidden<VideoRows>>::new(
            "MediaEmbed",
            vec![Param::axis::<Patch>(), Param::axis::<Width>()],
        );
        let audio_op = QuotedOp::<Hidden<AudioRows>>::new(
            "MediaEmbed",
            vec![Param::axis::<Latent>(), Param::axis::<Width>()],
        );
        let block_op =
            QuotedOp::<Hidden<JointRows>>::new("DenoiserBlock", vec![Param::axis::<Width>()]);
        let video_head = QuotedOp::<Video<VideoRows>>::new(
            "VideoHead",
            vec![Param::axis::<Width>(), Param::axis::<Patch>()],
        );
        let audio_head = QuotedOp::<Audio<AudioRows>>::new(
            "AudioHead",
            vec![Param::axis::<Width>(), Param::axis::<Latent>()],
        );

        let (hidden, embedded_time) = Embed::schedule(
            &time_op,
            &video_op,
            &audio_op,
            &mut quote,
            &times,
            (&video, &audio),
            &text,
            &inputs,
        );
        let hidden = Block::schedule(&block_op, &mut quote, hidden, &embedded_time, &inputs);
        let layers = Range::<Layer>::new(denoiser::DEPTH);
        assert_eq!(layers.len(), denoiser::DEPTH);
        let hidden = Block::schedule_layers(
            &block_op,
            &mut quote,
            layers,
            hidden,
            &embedded_time,
            &inputs,
        );
        let (video_out, audio_out) = Heads::schedule(
            &video_head,
            &audio_head,
            &mut quote,
            &hidden,
            &embedded_time,
            &inputs,
        );
        let step_ir = quote.finish((video_out, audio_out));
        roundtrip(&step_ir);
        assert_eq!(
            op_names(&step_ir.body),
            vec![
                "TimestepEmbed",
                "Trim",
                "MediaEmbed",
                "MediaEmbed",
                "JoinRows",
                "DenoiserBlock",
                "SplitMedia",
                "VideoHead",
                "AudioHead",
            ]
        );
        let Some(Stmt::Fold {
            axis,
            start,
            end,
            carries,
            body,
            ..
        }) = step_ir.body.iter().find(|s| matches!(s, Stmt::Fold { .. }))
        else {
            panic!("expected 50-block Layer fold in step IR");
        };
        assert_eq!(axis, "Layer");
        assert_eq!(
            *start,
            IdxExpr::Start {
                axis: "Layer".to_owned(),
                off: 0,
            }
        );
        assert_eq!(
            *end,
            IdxExpr::End {
                axis: "Layer".to_owned(),
                off: 0,
            }
        );
        assert_eq!(carries.len(), 1);
        assert_eq!(op_names(body), vec!["DenoiserBlock"]);
    }
}
