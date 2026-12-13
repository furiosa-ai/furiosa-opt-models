use super::{Audio, Image, Served};
use crate::decoder::{HbmTensor, Rows};
use crate::weights::Weights;
use furiosa_opt_models::Module;
use furiosa_opt_models::encoder as encoder_model;
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::io;
use std::marker::PhantomData;
use std::pin::Pin;

mod execution;
mod planner;

use self::execution::{embed_frames, embed_patches, keep_rows, output_buffers, output_tensors};
use self::planner::{PackedLaunch, launches, validate_positions};

/// `R` rows of `W` BF16 features on one chip: a launch's input or its output.
type Tensor<R, W> = furiosa_opt_std::prelude::HbmTensor<bf16, Chip, m![R, W]>;

/// One offset of each of a launch's `R` patches.
type Offsets<R> = furiosa_opt_std::prelude::HbmTensor<i32, Chip, m![R]>;

/// A launch of `R` rows of `E`'s patches: the patches, their offsets for x and for y, and the
/// launch's rows.
type Patches<'x, E, R> = (
    &'x Tensor<R, <E as encoder_model::Vision>::Patch>,
    &'x Offsets<R>,
    &'x Offsets<R>,
    &'x mut Tensor<R, <E as encoder_model::Encoder>::Text>,
);

/// A launch of `R` rows of `E`'s audio frames, and the launch's rows.
type Frames<'x, E, R> = (
    &'x Tensor<R, <E as encoder_model::Audio>::Samples>,
    &'x mut Tensor<R, <E as encoder_model::Encoder>::Text>,
);

/// A loaded encoder tree that embeds vision launches of `R` rows.
pub(crate) trait EmbedsVision<E, R>:
    DeviceSend
    + Send
    + Sync
    + for<'x, 's> Module<
        Patches<'x, E, R>,
        (),
        &'s mut <E as encoder_model::Vision>::VisionState,
        Output = (),
    >
where
    E: encoder_model::Encoder + encoder_model::Vision,
    R: AxisName,
    for<'a> E::View<'a>: Load<&'a E>,
{
}

impl<T, E, R> EmbedsVision<E, R> for T
where
    E: encoder_model::Encoder + encoder_model::Vision,
    R: AxisName,
    T: DeviceSend
        + Send
        + Sync
        + for<'x, 's> Module<
            Patches<'x, E, R>,
            (),
            &'s mut <E as encoder_model::Vision>::VisionState,
            Output = (),
        >,
{
}

/// A loaded encoder tree that embeds audio launches of `R` rows.
pub(crate) trait EmbedsAudio<E, R>:
    DeviceSend
    + Send
    + Sync
    + for<'x, 's> Module<
        Frames<'x, E, R>,
        (),
        &'s mut <E as encoder_model::Audio>::AudioState,
        Output = (),
    >
where
    E: encoder_model::Encoder + encoder_model::Audio,
    R: AxisName,
    for<'a> E::View<'a>: Load<&'a E>,
{
}

impl<T, E, R> EmbedsAudio<E, R> for T
where
    E: encoder_model::Encoder + encoder_model::Audio,
    R: AxisName,
    T: DeviceSend
        + Send
        + Sync
        + for<'x, 's> Module<
            Frames<'x, E, R>,
            (),
            &'s mut <E as encoder_model::Audio>::AudioState,
            Output = (),
        >,
{
}

trait VisionPath: Send + Sync {
    fn input_width(&self) -> usize;
    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>>;
}

trait AudioPath: Send + Sync {
    fn input_width(&self) -> usize;
    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        clips: &'a [Audio],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>>;
}

struct VisionExecutor<E>(PhantomData<fn() -> E>);
struct AudioExecutor<E>(PhantomData<fn() -> E>);

impl<E> VisionPath for VisionExecutor<E>
where
    E: encoder_model::Encoder + encoder_model::Vision + Send + Sync + 'static,
    for<'a> E::View<'a>: EmbedsVision<E, <E as encoder_model::Vision>::SmallRows>
        + EmbedsVision<E, <E as encoder_model::Vision>::LargeRows>,
{
    fn input_width(&self) -> usize {
        <E as encoder_model::Vision>::Patch::SIZE
    }

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        Box::pin(async move {
            let encoder = weights.of::<E>()?;
            embed_vision(encoder, device, images).await
        })
    }
}

impl<E> AudioPath for AudioExecutor<E>
where
    E: encoder_model::Encoder + encoder_model::Audio + Send + Sync + 'static,
    for<'a> E::View<'a>: EmbedsAudio<E, <E as encoder_model::Audio>::SmallRows>
        + EmbedsAudio<E, <E as encoder_model::Audio>::LargeRows>,
{
    fn input_width(&self) -> usize {
        <E as encoder_model::Audio>::Samples::SIZE
    }

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        clips: &'a [Audio],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        Box::pin(async move {
            let encoder = weights.of::<E>()?;
            embed_audio(encoder, device, clips).await
        })
    }
}

/// Selects the statically implemented paths a model exposes at runtime.
pub(crate) struct Builder<E> {
    vision: Option<Box<dyn VisionPath>>,
    audio: Option<Box<dyn AudioPath>>,
    _marker: PhantomData<fn() -> E>,
}

impl<E> Builder<E>
where
    E: encoder_model::Encoder + for<'a> Load<&'a Checkpoint> + Send + Sync + 'static,
{
    pub(crate) fn new() -> Self {
        Self {
            vision: None,
            audio: None,
            _marker: PhantomData,
        }
    }

    pub(crate) fn vision(mut self) -> Self
    where
        E: encoder_model::Vision,
        for<'a> E::View<'a>: EmbedsVision<E, <E as encoder_model::Vision>::SmallRows>
            + EmbedsVision<E, <E as encoder_model::Vision>::LargeRows>,
    {
        const {
            assert!(
                <E as encoder_model::Vision>::SmallRows::SIZE > 0,
                "vision small launch row count must be positive"
            );
            assert!(
                <E as encoder_model::Vision>::SmallRows::SIZE
                    <= <E as encoder_model::Vision>::LargeRows::SIZE,
                "vision small launch row count must not exceed large launch row count"
            );
        }
        self.vision = Some(Box::new(VisionExecutor::<E>(PhantomData)));
        self
    }

    pub(crate) fn audio(mut self) -> Self
    where
        E: encoder_model::Audio,
        for<'a> E::View<'a>: EmbedsAudio<E, <E as encoder_model::Audio>::SmallRows>
            + EmbedsAudio<E, <E as encoder_model::Audio>::LargeRows>,
    {
        const {
            assert!(
                <E as encoder_model::Audio>::SmallRows::SIZE > 0,
                "audio small launch row count must be positive"
            );
            assert!(
                <E as encoder_model::Audio>::SmallRows::SIZE
                    <= <E as encoder_model::Audio>::LargeRows::SIZE,
                "audio small launch row count must not exceed large launch row count"
            );
        }
        self.audio = Some(Box::new(AudioExecutor::<E>(PhantomData)));
        self
    }

    pub(crate) fn build(self) -> Box<dyn Served> {
        assert!(
            self.vision.is_some() || self.audio.is_some(),
            "an encoder must expose at least one supported modality"
        );
        Box::new(EncoderAdapter::<E> {
            vision: self.vision,
            audio: self.audio,
            _marker: PhantomData,
        })
    }
}

struct EncoderAdapter<E> {
    vision: Option<Box<dyn VisionPath>>,
    audio: Option<Box<dyn AudioPath>>,
    _marker: PhantomData<fn() -> E>,
}

impl<E> Served for EncoderAdapter<E>
where
    E: encoder_model::Encoder + for<'a> Load<&'a Checkpoint> + Send + Sync + 'static,
{
    fn vision_input_width(&self) -> Option<usize> {
        self.vision.as_ref().map(|path| path.input_width())
    }

    fn audio_input_width(&self) -> Option<usize> {
        self.audio.as_ref().map(|path| path.input_width())
    }

    fn output_width(&self) -> usize {
        <E as encoder_model::Encoder>::Text::SIZE
    }

    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &str,
    ) -> Result<Weights, LoadError> {
        let mut context = Context::new(device);
        let tree = context.field("", scope, |cx| E::load(cx, checkpoint))?;
        Ok(Weights::new(tree))
    }

    fn vision<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        match self.vision.as_ref() {
            Some(path) => path.embed(device, weights, images),
            None => unsupported("vision"),
        }
    }

    fn audio<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        clips: &'a [Audio],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        match self.audio.as_ref() {
            Some(path) => path.embed(device, weights, clips),
            None => unsupported("audio"),
        }
    }
}

fn unsupported<'a>(
    modality: &'static str,
) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
    Box::pin(async move {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("this encoder has no {modality} capability"),
        ))
    })
}

trait Modality: Sync {
    type Input: M;
    type Text: M;

    const LARGE_ROWS: usize;

    fn run(
        &self,
        device: &mut Device,
        launch: &PackedLaunch,
        chunks: &[Rows<bf16, Self::Input>],
    ) -> impl Future<Output = io::Result<Vec<Rows<bf16, Self::Text>>>> + Send;
}

async fn embed_rows<T: Modality>(
    modality: &T,
    device: &mut Device,
    inputs: &[Rows<bf16, T::Input>],
) -> io::Result<Vec<HbmTensor>> {
    let counts: Vec<_> = inputs.iter().map(Rows::len).collect();
    let packed = launches(counts.iter().copied(), T::LARGE_ROWS);
    let mut output = output_buffers::<T::Text>(device, &counts, &packed)?;
    for launch in &packed {
        let chunks: Vec<_> = launch
            .items
            .iter()
            .map(|item| Rows::<bf16, T::Input>::new(inputs[item.item].buffer(), item.rows.clone()))
            .collect::<io::Result<_>>()?;
        let rows = modality.run(device, launch, &chunks).await?;
        keep_rows(device, launch, rows, &mut output)?;
    }
    output_tensors::<T::Text>(output, &counts)
}

struct VisionCall<'a, E> {
    encoder: &'a E,
    images: &'a [Image],
}

impl<E> Modality for VisionCall<'_, E>
where
    E: encoder_model::Encoder + encoder_model::Vision + Sync,
    for<'a> E::View<'a>: EmbedsVision<E, <E as encoder_model::Vision>::SmallRows>
        + EmbedsVision<E, <E as encoder_model::Vision>::LargeRows>,
{
    type Input = Symbol<<E as encoder_model::Vision>::Patch>;
    type Text = Symbol<<E as encoder_model::Encoder>::Text>;

    const LARGE_ROWS: usize = <E as encoder_model::Vision>::LargeRows::SIZE;

    async fn run(
        &self,
        device: &mut Device,
        launch: &PackedLaunch,
        chunks: &[Rows<bf16, Self::Input>],
    ) -> io::Result<Vec<Rows<bf16, Self::Text>>> {
        let items: Vec<_> = launch
            .items
            .iter()
            .zip(chunks)
            .map(|(item, patches)| {
                (
                    patches,
                    &self.images[item.item].positions[item.rows.clone()],
                )
            })
            .collect();
        if launch.rows <= <E as encoder_model::Vision>::SmallRows::SIZE {
            embed_patches::<E, <E as encoder_model::Vision>::SmallRows>(
                self.encoder,
                device,
                &items,
            )
            .await
        } else {
            embed_patches::<E, <E as encoder_model::Vision>::LargeRows>(
                self.encoder,
                device,
                &items,
            )
            .await
        }
    }
}

struct AudioCall<'a, E>(&'a E);

impl<E> Modality for AudioCall<'_, E>
where
    E: encoder_model::Encoder + encoder_model::Audio + Sync,
    for<'a> E::View<'a>: EmbedsAudio<E, <E as encoder_model::Audio>::SmallRows>
        + EmbedsAudio<E, <E as encoder_model::Audio>::LargeRows>,
{
    type Input = Symbol<<E as encoder_model::Audio>::Samples>;
    type Text = Symbol<<E as encoder_model::Encoder>::Text>;

    const LARGE_ROWS: usize = <E as encoder_model::Audio>::LargeRows::SIZE;

    async fn run(
        &self,
        device: &mut Device,
        launch: &PackedLaunch,
        chunks: &[Rows<bf16, Self::Input>],
    ) -> io::Result<Vec<Rows<bf16, Self::Text>>> {
        let items: Vec<_> = chunks.iter().collect();
        if launch.rows <= <E as encoder_model::Audio>::SmallRows::SIZE {
            embed_frames::<E, <E as encoder_model::Audio>::SmallRows>(self.0, device, &items).await
        } else {
            embed_frames::<E, <E as encoder_model::Audio>::LargeRows>(self.0, device, &items).await
        }
    }
}

/// Execute a model's vision capability with its own compiled row shapes.
async fn embed_vision<E>(
    encoder: &E,
    device: &mut Device,
    images: &[Image],
) -> io::Result<Vec<HbmTensor>>
where
    E: encoder_model::Encoder + encoder_model::Vision + Sync,
    for<'a> E::View<'a>: EmbedsVision<E, <E as encoder_model::Vision>::SmallRows>
        + EmbedsVision<E, <E as encoder_model::Vision>::LargeRows>,
{
    validate_positions(
        images.iter().flat_map(|image| image.positions.iter()),
        <E as encoder_model::Vision>::Positions::SIZE,
    )?;
    let patches = (images.iter())
        .map(Image::patches::<Symbol<<E as encoder_model::Vision>::Patch>>)
        .collect::<io::Result<Vec<_>>>()?;
    embed_rows(&VisionCall { encoder, images }, device, &patches).await
}

/// Execute a model's audio capability with its own compiled row shapes.
async fn embed_audio<E>(
    encoder: &E,
    device: &mut Device,
    clips: &[Audio],
) -> io::Result<Vec<HbmTensor>>
where
    E: encoder_model::Encoder + encoder_model::Audio + Sync,
    for<'a> E::View<'a>: EmbedsAudio<E, <E as encoder_model::Audio>::SmallRows>
        + EmbedsAudio<E, <E as encoder_model::Audio>::LargeRows>,
{
    let frames = (clips.iter())
        .map(Audio::frames::<Symbol<<E as encoder_model::Audio>::Samples>>)
        .collect::<io::Result<Vec<_>>>()?;
    embed_rows(&AudioCall(encoder), device, &frames).await
}

#[cfg(test)]
mod gemma4_unified_lowering_probes {
    use crate::{AsyncModule, Function, forward};
    use furiosa_opt_models::encoder as encoder_model;
    use furiosa_opt_models::models::vision_language::gemma4_unified;
    use furiosa_opt_models::tensor::memory::Hbm;
    use furiosa_opt_std::prelude::Device;
    use std::io;

    type LoadedModel = gemma4_unified::Encoder<Hbm>;
    type Model<'a> = <LoadedModel as encoder_model::Encoder>::View<'a>;
    type VisionSmallRows = <LoadedModel as encoder_model::Vision>::SmallRows;
    type VisionLargeRows = <LoadedModel as encoder_model::Vision>::LargeRows;
    type AudioSmallRows = <LoadedModel as encoder_model::Audio>::SmallRows;
    type AudioLargeRows = <LoadedModel as encoder_model::Audio>::LargeRows;
    type VisionState = <LoadedModel as encoder_model::Vision>::VisionState;
    type AudioState = <LoadedModel as encoder_model::Audio>::AudioState;

    type VisionInput<'a, R> = (
        &'a gemma4_unified::Patches<R>,
        &'a gemma4_unified::Offsets<R>,
        &'a gemma4_unified::Offsets<R>,
        &'a mut gemma4_unified::Rows<R>,
    );
    type AudioInput<'a, R> = (
        &'a gemma4_unified::Frames<R>,
        &'a mut gemma4_unified::Rows<R>,
    );

    /// Compile the production `Function::new(..., forward)` launch for each media dispatch shape.
    /// Referencing these helpers from the test below keeps their concrete launches in the archive
    /// without opening a device or running an NPU kernel.
    async fn gemma4_unified_vision_512(
        device: &mut Device,
        model: &Model<'_>,
        state: &mut VisionState,
        input: VisionInput<'_, VisionSmallRows>,
    ) -> io::Result<()> {
        Function::new(model, forward)
            .forward(device, (), state, input)
            .await
    }

    async fn gemma4_unified_vision_2304(
        device: &mut Device,
        model: &Model<'_>,
        state: &mut VisionState,
        input: VisionInput<'_, VisionLargeRows>,
    ) -> io::Result<()> {
        Function::new(model, forward)
            .forward(device, (), state, input)
            .await
    }

    async fn gemma4_unified_audio_512(
        device: &mut Device,
        model: &Model<'_>,
        state: &mut AudioState,
        input: AudioInput<'_, AudioSmallRows>,
    ) -> io::Result<()> {
        Function::new(model, forward)
            .forward(device, (), state, input)
            .await
    }

    async fn gemma4_unified_audio_2304(
        device: &mut Device,
        model: &Model<'_>,
        state: &mut AudioState,
        input: AudioInput<'_, AudioLargeRows>,
    ) -> io::Result<()> {
        Function::new(model, forward)
            .forward(device, (), state, input)
            .await
    }

    #[test]
    fn media_wrapper_specializations_are_retained_for_archive_compilation() {
        std::hint::black_box(gemma4_unified_vision_512 as *const ());
        std::hint::black_box(gemma4_unified_vision_2304 as *const ());
        std::hint::black_box(gemma4_unified_audio_512 as *const ());
        std::hint::black_box(gemma4_unified_audio_2304 as *const ());
    }
}
