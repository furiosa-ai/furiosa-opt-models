use super::plan::{PackedLaunch, launches, validate_positions};
use super::{Clip, Image, LoadedHbm, LoadedHost, Served};
use crate::decoder::Rows;
use crate::{Hbm, Tensor, entry};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::load::{Checkpoint, Context, Load, LoadError};
use furiosa_opt_kernels::models::vision_language::media as encoder_model;
use furiosa_opt_kernels::ops::index::copy;
use furiosa_opt_kernels::tensor::memory::{Dtype, alias};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::io;
use std::marker::PhantomData;
use std::ops::Range;
use std::pin::Pin;

/// Modality capability of an HBM encoder `E` over inputs `I`.
pub(crate) trait Embed<I>: encoder_model::Encoder + Send + Sync + 'static {
    const INPUT_WIDTH: usize;

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [I],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>>;
}

/// Construct a stateless modality backend for HBM encoder `E` and host encoder `H`.
pub(crate) fn serve<E, H, I>() -> Box<dyn Served<I>>
where
    E: Embed<I>
        + for<'a> Load<&'a Checkpoint>
        + for<'a> Load<&'a H>
        + for<'a, 's> Load<(&'a E, &'s Checkpoint)>,
    for<'t, 's> &'t mut E: Load<(&'t mut E, &'s Checkpoint)>,
    H: for<'a> Load<&'a Checkpoint>
        + for<'a> Load<&'a E>
        + for<'a, 's> Load<(&'a H, &'s Checkpoint)>
        + Send
        + Sync
        + 'static,
    I: 'static,
{
    const {
        assert!(<E as Embed<I>>::INPUT_WIDTH > 0);
    }
    Box::new(Stateless::<E, H, I>(PhantomData))
}

struct Stateless<E, H, I>(PhantomData<fn() -> (E, H, I)>);

struct HostTree<E, H, I> {
    encoder: H,
    scope: &'static str,
    _marker: PhantomData<fn() -> (E, I)>,
}

struct HbmTree<E, H, I> {
    encoder: E,
    scope: &'static str,
    _marker: PhantomData<fn() -> (H, I)>,
}

impl<E, H, I> Served<I> for Stateless<E, H, I>
where
    E: Embed<I>
        + for<'a> Load<&'a Checkpoint>
        + for<'a> Load<&'a H>
        + for<'a, 's> Load<(&'a E, &'s Checkpoint)>,
    for<'t, 's> &'t mut E: Load<(&'t mut E, &'s Checkpoint)>,
    H: for<'a> Load<&'a Checkpoint>
        + for<'a> Load<&'a E>
        + for<'a, 's> Load<(&'a H, &'s Checkpoint)>
        + Send
        + Sync
        + 'static,
    I: 'static,
{
    fn input_width(&self) -> usize {
        <E as Embed<I>>::INPUT_WIDTH
    }

    fn output_width(&self) -> usize {
        <E as encoder_model::Encoder>::Text::SIZE
    }

    fn load_host(
        &self,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn LoadedHost<I>>, LoadError> {
        let mut context = Context::new(None);
        let encoder = context.field("", scope, |cx| H::load(cx, checkpoint))?;
        Ok(Box::new(HostTree::<E, H, I> {
            encoder,
            scope,
            _marker: PhantomData,
        }))
    }

    fn load_hbm(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn LoadedHbm<I>>, LoadError> {
        let mut context = Context::new(device);
        let encoder = context.field("", scope, |cx| E::load(cx, checkpoint))?;
        Ok(Box::new(HbmTree::<E, H, I> {
            encoder,
            scope,
            _marker: PhantomData,
        }))
    }
}

impl<E, H, I> LoadedHost<I> for HostTree<E, H, I>
where
    E: Embed<I> + for<'a> Load<&'a H> + for<'a, 's> Load<(&'a E, &'s Checkpoint)>,
    for<'t, 's> &'t mut E: Load<(&'t mut E, &'s Checkpoint)>,
    H: for<'a> Load<&'a E> + for<'a, 's> Load<(&'a H, &'s Checkpoint)> + Send + Sync + 'static,
    I: 'static,
{
    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn LoadedHbm<I>>, LoadError> {
        let encoder = E::load(&mut Context::new(device), &self.encoder)?;
        Ok(Box::new(HbmTree::<E, H, I> {
            encoder,
            scope: self.scope,
            _marker: PhantomData,
        }))
    }

    fn replace(&self, delta: &Checkpoint) -> Result<Box<dyn LoadedHost<I>>, LoadError> {
        let mut context = Context::new(None);
        let encoder = context.field("", self.scope, |cx| H::load(cx, (&self.encoder, delta)))?;
        Ok(Box::new(HostTree::<E, H, I> {
            encoder,
            scope: self.scope,
            _marker: PhantomData,
        }))
    }
}

impl<E, H, I> LoadedHbm<I> for HbmTree<E, H, I>
where
    E: Embed<I> + for<'a> Load<&'a H> + for<'a, 's> Load<(&'a E, &'s Checkpoint)>,
    for<'t, 's> &'t mut E: Load<(&'t mut E, &'s Checkpoint)>,
    H: for<'a> Load<&'a E> + for<'a, 's> Load<(&'a H, &'s Checkpoint)> + Send + Sync + 'static,
    I: 'static,
{
    fn to_host(&self, device: &mut Device) -> Result<Box<dyn LoadedHost<I>>, LoadError> {
        let encoder = H::load(&mut Context::new(device), &self.encoder)?;
        Ok(Box::new(HostTree::<E, H, I> {
            encoder,
            scope: self.scope,
            _marker: PhantomData,
        }))
    }

    fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Box<dyn LoadedHbm<I>>, LoadError> {
        let mut context = Context::new(device);
        let encoder = context.field("", self.scope, |cx| E::load(cx, (&self.encoder, delta)))?;
        Ok(Box::new(HbmTree::<E, H, I> {
            encoder,
            scope: self.scope,
            _marker: PhantomData,
        }))
    }

    fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        let mut context = Context::new(device);
        context.field("", self.scope, |cx| {
            <&mut E as Load<(&mut E, &Checkpoint)>>::load(cx, (&mut self.encoder, delta))
                .map(|_| ())
        })
    }

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [I],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>> {
        self.encoder.embed(device, inputs)
    }
}

type LaunchTensor<R, W> = HbmTensor<bf16, Chip, m![R, W]>;
type Offsets<R> = HbmTensor<i32, Chip, m![R]>;

type Patches<'x, E, R> = (
    &'x LaunchTensor<R, <E as encoder_model::Vision>::Patch>,
    &'x Offsets<R>,
    &'x Offsets<R>,
    &'x mut LaunchTensor<R, <E as encoder_model::Encoder>::Text>,
);

type Frames<'x, E, R> = (
    &'x LaunchTensor<R, <E as encoder_model::Audio>::Samples>,
    &'x mut LaunchTensor<R, <E as encoder_model::Encoder>::Text>,
);

trait EmbedsVision<E, R>:
    DeviceSend
    + Send
    + Sync
    + for<'x, 's> Module<
        (
            Patches<'x, E, R>,
            &'s mut <E as encoder_model::Vision>::VisionState,
        ),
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
            (
                Patches<'x, E, R>,
                &'s mut <E as encoder_model::Vision>::VisionState,
            ),
            Output = (),
        >,
{
}

trait EmbedsAudio<E, R>:
    DeviceSend
    + Send
    + Sync
    + for<'x, 's> Module<
        (
            Frames<'x, E, R>,
            &'s mut <E as encoder_model::Audio>::AudioState,
        ),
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
            (
                Frames<'x, E, R>,
                &'s mut <E as encoder_model::Audio>::AudioState,
            ),
            Output = (),
        >,
{
}

impl<E> Embed<Image> for E
where
    E: encoder_model::Encoder + encoder_model::Vision + Send + Sync + 'static,
    for<'a> E::View<'a>: EmbedsVision<E, <E as encoder_model::Vision>::SmallRows>
        + EmbedsVision<E, <E as encoder_model::Vision>::LargeRows>,
{
    const INPUT_WIDTH: usize = {
        assert!(
            <E as encoder_model::Vision>::SmallRows::SIZE > 0,
            "vision small launch row count must be positive"
        );
        assert!(
            <E as encoder_model::Vision>::SmallRows::SIZE
                <= <E as encoder_model::Vision>::LargeRows::SIZE,
            "vision small launch row count must not exceed large launch row count"
        );
        <E as encoder_model::Vision>::Patch::SIZE
    };

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>> {
        Box::pin(embed_vision(self, device, images))
    }
}

impl<E> Embed<Clip> for E
where
    E: encoder_model::Encoder + encoder_model::Audio + Send + Sync + 'static,
    for<'a> E::View<'a>: EmbedsAudio<E, <E as encoder_model::Audio>::SmallRows>
        + EmbedsAudio<E, <E as encoder_model::Audio>::LargeRows>,
{
    const INPUT_WIDTH: usize = {
        assert!(
            <E as encoder_model::Audio>::SmallRows::SIZE > 0,
            "audio small launch row count must be positive"
        );
        assert!(
            <E as encoder_model::Audio>::SmallRows::SIZE
                <= <E as encoder_model::Audio>::LargeRows::SIZE,
            "audio small launch row count must not exceed large launch row count"
        );
        <E as encoder_model::Audio>::Samples::SIZE
    };

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        clips: &'a [Clip],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>> {
        Box::pin(embed_audio(self, device, clips))
    }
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
) -> io::Result<Vec<Tensor<Hbm>>> {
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

async fn embed_vision<E>(
    encoder: &E,
    device: &mut Device,
    images: &[Image],
) -> io::Result<Vec<Tensor<Hbm>>>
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

async fn embed_audio<E>(
    encoder: &E,
    device: &mut Device,
    clips: &[Clip],
) -> io::Result<Vec<Tensor<Hbm>>>
where
    E: encoder_model::Encoder + encoder_model::Audio + Sync,
    for<'a> E::View<'a>: EmbedsAudio<E, <E as encoder_model::Audio>::SmallRows>
        + EmbedsAudio<E, <E as encoder_model::Audio>::LargeRows>,
{
    let frames = (clips.iter())
        .map(Clip::frames::<Symbol<<E as encoder_model::Audio>::Samples>>)
        .collect::<io::Result<Vec<_>>>()?;
    embed_rows(&AudioCall(encoder), device, &frames).await
}

async fn embed_patches<E, R>(
    encoder: &E,
    device: &mut Device,
    items: &[(
        &Rows<bf16, Symbol<<E as encoder_model::Vision>::Patch>>,
        &[[i32; 2]],
    )],
) -> io::Result<Vec<Rows<bf16, Symbol<<E as encoder_model::Encoder>::Text>>>>
where
    E: encoder_model::Encoder + encoder_model::Vision + Sync,
    R: AxisName + Send + Sync,
    for<'a> E::View<'a>: EmbedsVision<E, R>,
{
    let offsets = |coordinate: encoder_model::Coordinate| {
        let positions = items.iter().flat_map(|(_, positions)| positions.iter());
        let mut offsets: Vec<i32> = positions
            .map(|xy| {
                <E as encoder_model::Vision>::offset(xy[coordinate.index()] as usize, coordinate)
            })
            .collect();
        // Unused patch rows are independent, but their offsets still index the position table.
        offsets.resize(R::SIZE, <E as encoder_model::Vision>::offset(0, coordinate));
        HostTensor::<i32, m![R]>::from_vec(offsets)
    };
    let (x, y) = (
        offsets(encoder_model::Coordinate::X),
        offsets(encoder_model::Coordinate::Y),
    );
    let inputs: Vec<_> = items.iter().map(|(patches, _)| *patches).collect();
    let launch = Launch::new::<R, _>(device, &inputs)?;
    let x: Offsets<R> = x.to_hbm(&mut device.pdma).await.map_err(io::Error::other)?;
    let y: Offsets<R> = y.to_hbm(&mut device.pdma).await.map_err(io::Error::other)?;
    let patches: LaunchTensor<R, <E as encoder_model::Vision>::Patch> = alias(&launch.input, ..)?;
    let mut rows: LaunchTensor<R, <E as encoder_model::Encoder>::Text> = alias(&launch.output, ..)?;
    let model: E::View<'_> =
        Load::load(&mut Context::new(None), encoder).map_err(io::Error::other)?;
    let input = (&patches, &x, &y, &mut rows);
    let mut state = <E as encoder_model::Vision>::VisionState::default();
    furiosa_opt_std::prelude::launch(entry::one, (device, &model, (input, &mut state)))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)
        .map_err(io::Error::other)?;
    launch.rows()
}

async fn embed_frames<E, R>(
    encoder: &E,
    device: &mut Device,
    items: &[&Rows<bf16, Symbol<<E as encoder_model::Audio>::Samples>>],
) -> io::Result<Vec<Rows<bf16, Symbol<<E as encoder_model::Encoder>::Text>>>>
where
    E: encoder_model::Encoder + encoder_model::Audio + Sync,
    R: AxisName + Send + Sync,
    for<'a> E::View<'a>: EmbedsAudio<E, R>,
{
    let launch = Launch::new::<R, _>(device, items)?;
    let frames: LaunchTensor<R, <E as encoder_model::Audio>::Samples> = alias(&launch.input, ..)?;
    let mut rows: LaunchTensor<R, <E as encoder_model::Encoder>::Text> = alias(&launch.output, ..)?;
    let model: E::View<'_> =
        Load::load(&mut Context::new(None), encoder).map_err(io::Error::other)?;
    let mut state = <E as encoder_model::Audio>::AudioState::default();
    furiosa_opt_std::prelude::launch(
        entry::one,
        (device, &model, ((&frames, &mut rows), &mut state)),
    )
    .output(&mut ())
    .submit()
    .accepted()
    .map(drop)
    .map_err(io::Error::other)?;
    launch.rows()
}

struct Launch<Text> {
    input: HbmBuffer,
    output: HbmBuffer,
    output_ranges: Vec<Range<usize>>,
    text: PhantomData<Text>,
}

impl<Text: M> Launch<Text> {
    fn new<R: AxisName, Input: M>(
        device: &mut Device,
        items: &[&Rows<bf16, Input>],
    ) -> io::Result<Self> {
        let row = Rows::<bf16, Input>::bytes();
        let ranges: Vec<Range<usize>> = (items.iter())
            .scan(0, |at, rows| {
                let start = *at;
                *at += rows.len();
                Some(start..*at)
            })
            .collect();
        let input = HbmBuffer::alloc(device, R::SIZE * row).map_err(io::Error::other)?;
        let mut targets = (ranges.iter())
            .map(|range| input.alias(range.start * row..range.end * row))
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        let sources = items.iter().map(|rows| rows.buffer());
        copy(&mut *device, sources.zip(&mut targets))?;
        let output = HbmBuffer::alloc(device, R::SIZE * Rows::<bf16, Text>::bytes())
            .map_err(io::Error::other)?;
        Ok(Self {
            input,
            output,
            output_ranges: ranges,
            text: PhantomData,
        })
    }

    fn rows(&self) -> io::Result<Vec<Rows<bf16, Text>>> {
        (self.output_ranges.iter())
            .map(|range| Rows::new(&self.output, range.clone()))
            .collect()
    }
}

enum OutputSlot {
    Single(Option<HbmBuffer>),
    Split(HbmBuffer),
}

fn output_buffers<Text: M>(
    device: &mut Device,
    counts: &[usize],
    launches: &[PackedLaunch],
) -> io::Result<Vec<OutputSlot>> {
    let mut pieces = vec![0; counts.len()];
    for item in launches.iter().flat_map(|launch| &launch.items) {
        pieces[item.item] += 1;
    }
    let bytes = Rows::<bf16, Text>::bytes();
    counts
        .iter()
        .zip(pieces)
        .map(|(&count, pieces)| match (count, pieces) {
            (0, 0) => HbmBuffer::alloc(device, 0usize)
                .map(|buffer| OutputSlot::Single(Some(buffer)))
                .map_err(io::Error::other),
            (0, _) => panic!("zero-row encoder item must not have launch rows"),
            (_, 0) => panic!("non-empty encoder item has no launch rows"),
            (_, 1) => Ok(OutputSlot::Single(None)),
            (_, _) => {
                let size = count.checked_mul(bytes).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "media output size overflows usize",
                    )
                })?;
                HbmBuffer::alloc(device, size)
                    .map(OutputSlot::Split)
                    .map_err(io::Error::other)
            }
        })
        .collect()
}

fn keep_rows<Text: M>(
    device: &mut Device,
    launch: &PackedLaunch,
    rows: Vec<Rows<bf16, Text>>,
    output: &mut [OutputSlot],
) -> io::Result<()> {
    assert_eq!(
        launch.items.len(),
        rows.len(),
        "launch output count must match planned items"
    );
    let row_bytes = Rows::<bf16, Text>::bytes();
    let mut sources = Vec::new();
    let mut targets = Vec::new();
    for (item, rows) in launch.items.iter().zip(rows) {
        match &mut output[item.item] {
            OutputSlot::Single(slot) => {
                assert!(
                    slot.is_none(),
                    "single-piece encoder item received more than one output"
                );
                *slot = Some(rows.into_buffer());
            }
            OutputSlot::Split(buffer) => {
                // Split-item allocation checked count * row_bytes; launch ranges fit that count.
                let start = item.rows.start * row_bytes;
                let end = item.rows.end * row_bytes;
                targets.push(buffer.alias(start..end).map_err(io::Error::other)?);
                sources.push(rows.into_buffer());
            }
        }
    }
    if !sources.is_empty() {
        copy(&mut *device, sources.iter().zip(&mut targets))?;
    }
    Ok(())
}

fn output_tensors<Text: M>(
    slots: Vec<OutputSlot>,
    counts: &[usize],
) -> io::Result<Vec<Tensor<Hbm>>> {
    assert_eq!(
        slots.len(),
        counts.len(),
        "output slot count must match item count"
    );
    slots
        .into_iter()
        .zip(counts)
        .map(|(slot, &count)| {
            let buffer = match slot {
                OutputSlot::Single(buffer) => buffer.expect("an encoder item has no output rows"),
                OutputSlot::Split(buffer) => buffer,
            };
            let rows = Rows::<bf16, Text>::new(&buffer, 0..count)?;
            Ok(Tensor::<Hbm>::new(
                rows.into_buffer(),
                vec![count, Text::SIZE],
                Dtype::BF16,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::plan::launches;
    use super::{keep_rows, output_buffers, output_tensors};
    use crate::decoder::Rows;
    use furiosa_opt_kernels::tensor::memory::Dtype;
    use furiosa_opt_std::prelude::*;
    use std::io;

    #[test]
    fn skips_launch_for_zero_rows() -> io::Result<()> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let counts = [0];
        let packed = launches(counts, 16);
        assert!(packed.is_empty());

        let slots = output_buffers::<m![4]>(&mut device, &counts, &packed)?;
        let tensors = output_tensors::<m![4]>(slots, &counts)?;

        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors[0].shape(), [0, 4]);
        assert_eq!(tensors[0].dtype(), Dtype::BF16);
        assert_eq!(tensors[0].buffer().size(), 0);
        Ok(())
    }

    #[test]
    fn keeps_zero_row_beside_launch() -> io::Result<()> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let counts = [0, 5];
        let packed = launches(counts, 16);
        assert_eq!(packed.len(), 1);

        let mut slots = output_buffers::<m![4]>(&mut device, &counts, &packed)?;
        let output = HbmBuffer::alloc(&device, 5 * Rows::<bf16, m![4]>::bytes())
            .map_err(io::Error::other)?;
        let produced = vec![Rows::<bf16, m![4]>::new(&output, 0..5)?];
        keep_rows(&mut device, &packed[0], produced, &mut slots)?;
        let tensors = output_tensors::<m![4]>(slots, &counts)?;

        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[0].shape(), [0, 4]);
        assert_eq!(tensors[0].dtype(), Dtype::BF16);
        assert_eq!(tensors[0].buffer().size(), 0);
        assert_eq!(tensors[1].shape(), [5, 4]);
        assert_eq!(tensors[1].dtype(), Dtype::BF16);
        assert_eq!(tensors[1].buffer().size(), 5 * Rows::<bf16, m![4]>::bytes());
        Ok(())
    }
}
