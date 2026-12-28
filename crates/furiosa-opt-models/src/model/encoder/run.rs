use super::plan::{PackedLaunch, launches, validate_positions};
use super::{Clip, Image};
use crate::Error;
use crate::checkpoint::{self, Checkpoint, Load, Transfer, View};
use crate::model::decoder::Rows;
use crate::model::{HbmWeights, forward};
use crate::registry::ErasedEncoder;
use crate::tensor::{Delta, Dtype, Lazy, Staged, Tensor, alias, device};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::vision_language::media as encoder_model;
use furiosa_opt_kernels::ops::index::copy;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;
use std::ops::Range;
use std::pin::Pin;

/// Chips an encoder launch's tensors span.
pub(crate) const CHIPS: usize = Chip::SIZE;

type EmbedFn<E, Input> =
    for<'a> fn(
        &'a E,
        &'a mut Device,
        &'a [Input],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Tensor>, Error>> + Send + 'a>>;

type LaunchTensor<R, W> = HbmTensor<bf16, Chip, m![R, W]>;
type Offsets<R> = HbmTensor<i32, Chip, m![R]>;

type VisionInput<'x, 's, E, R> = (
    (
        &'x LaunchTensor<R, <E as encoder_model::Vision>::Patch>,
        &'x Offsets<R>,
        &'x Offsets<R>,
        &'x mut LaunchTensor<R, <E as encoder_model::Encoder>::Text>,
    ),
    &'s mut <E as encoder_model::Vision>::VisionState,
);

type AudioInput<'x, 's, E, R> = (
    (
        &'x LaunchTensor<R, <E as encoder_model::Audio>::Samples>,
        &'x mut LaunchTensor<R, <E as encoder_model::Encoder>::Text>,
    ),
    &'s mut <E as encoder_model::Audio>::AudioState,
);

/// Construct a stateless vision encoder entry for canonical HBM encoder `E`.
pub(crate) fn serve_vision<E>(
    checkpoint: Checkpoint,
    scope: &'static str,
) -> Box<dyn ErasedEncoder<Image>>
where
    E: encoder_model::Encoder
        + encoder_model::Vision
        + Transfer<In<Hbm> = E>
        + Send
        + Sync
        + 'static,
    E::In<Lazy>: Load,
    E::In<Delta>: Load,
    E::In<Staged>: Send + Sync + 'static,
    for<'a> E::In<&'a Hbm>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Hbm>: Module<VisionInput<'x, 's, E, <E as encoder_model::Vision>::SmallRows>, Output = ()>
        + Module<VisionInput<'x, 's, E, <E as encoder_model::Vision>::LargeRows>, Output = ()>,
{
    const {
        assert!(
            <E as encoder_model::Vision>::Patch::SIZE > 0,
            "vision patch width must be positive"
        );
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
    Box::new(TypedEncoder::<E, Image> {
        state: EncoderState::Storage(checkpoint),
        scope,
        input_width: <E as encoder_model::Vision>::Patch::SIZE,
        embed: embed_vision::<E>,
    })
}

/// Construct a stateless audio encoder entry for canonical HBM encoder `E`.
pub(crate) fn serve_audio<E>(
    checkpoint: Checkpoint,
    scope: &'static str,
) -> Box<dyn ErasedEncoder<Clip>>
where
    E: encoder_model::Encoder
        + encoder_model::Audio
        + Transfer<In<Hbm> = E>
        + Send
        + Sync
        + 'static,
    E::In<Lazy>: Load,
    E::In<Delta>: Load,
    E::In<Staged>: Send + Sync + 'static,
    for<'a> E::In<&'a Hbm>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Hbm>: Module<AudioInput<'x, 's, E, <E as encoder_model::Audio>::SmallRows>, Output = ()>
        + Module<AudioInput<'x, 's, E, <E as encoder_model::Audio>::LargeRows>, Output = ()>,
{
    const {
        assert!(
            <E as encoder_model::Audio>::Samples::SIZE > 0,
            "audio frame width must be positive"
        );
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
    Box::new(TypedEncoder::<E, Clip> {
        state: EncoderState::Storage(checkpoint),
        scope,
        input_width: <E as encoder_model::Audio>::Samples::SIZE,
        embed: embed_audio::<E>,
    })
}

enum EncoderState<E: Transfer> {
    Storage(Checkpoint),
    Host(E::In<Staged>),
    Hbm(HbmWeights<E>),
}

struct TypedEncoder<E: Transfer, Input> {
    state: EncoderState<E>,
    scope: &'static str,
    input_width: usize,
    embed: EmbedFn<E, Input>,
}

impl<E: Transfer, Input> TypedEncoder<E, Input> {
    fn with(&self, state: EncoderState<E>) -> Self {
        Self {
            state,
            scope: self.scope,
            input_width: self.input_width,
            embed: self.embed,
        }
    }
}

impl<E, Input> ErasedEncoder<Input> for TypedEncoder<E, Input>
where
    E: encoder_model::Encoder + Transfer<In<Hbm> = E> + Send + Sync + 'static,
    E::In<Lazy>: Load,
    E::In<Delta>: Load,
    E::In<Staged>: Send + Sync + 'static,
    Input: 'static,
{
    fn input_width(&self) -> usize {
        self.input_width
    }

    fn output_width(&self) -> usize {
        <E as encoder_model::Encoder>::Text::SIZE
    }

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn ErasedEncoder<Input>>, Error> {
        let encoder = match (&self.state, device) {
            (EncoderState::Storage(checkpoint), None) => {
                let storage = checkpoint::load_at::<E::In<Lazy>>(checkpoint.view(), self.scope)?;
                checkpoint::to_host::<E>(&storage)?
            }
            (EncoderState::Hbm(weights), Some(device)) => {
                checkpoint::download::<E>(weights.check()?, device)?
            }
            _ => unreachable!("to_host expects Storage without a device or Hbm with a device"),
        };
        Ok(Box::new(self.with(EncoderState::Host(encoder))))
    }

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn ErasedEncoder<Input>>, Error> {
        let encoder = match &self.state {
            EncoderState::Storage(checkpoint) => {
                let storage = checkpoint::load_at::<E::In<Lazy>>(checkpoint.view(), self.scope)?;
                checkpoint::to_hbm::<E>(&storage, device)?
            }
            EncoderState::Host(encoder) => checkpoint::upload::<E>(encoder, device)?,
            EncoderState::Hbm(_) => unreachable!("HBM encoder is already in HBM"),
        };
        Ok(Box::new(
            self.with(EncoderState::Hbm(HbmWeights::new(encoder))),
        ))
    }

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: View<'_>,
    ) -> Result<Box<dyn ErasedEncoder<Input>>, Error> {
        let state = match (&self.state, device) {
            (EncoderState::Host(encoder), None) => {
                let patch = checkpoint::load_delta_at::<E::In<Delta>>(updates, self.scope)?;
                EncoderState::Host(checkpoint::replace_host::<E>(encoder, &patch)?)
            }
            (EncoderState::Hbm(weights), Some(device)) => {
                let next = weights.replace(|encoder| {
                    let patch = checkpoint::load_delta_at::<E::In<Delta>>(updates, self.scope)?;
                    checkpoint::replace::<E>(encoder, &patch, device)
                })?;
                EncoderState::Hbm(next)
            }
            _ => unreachable!("replace expects Host without a device or Hbm with a device"),
        };
        Ok(Box::new(self.with(state)))
    }

    fn overwrite(&mut self, device: Option<&mut Device>, updates: View<'_>) -> Result<(), Error> {
        let scope = self.scope;
        match (&mut self.state, device) {
            (EncoderState::Host(encoder), None) => {
                let patch = checkpoint::load_delta_at::<E::In<Delta>>(updates, scope)?;
                *encoder = checkpoint::replace_host::<E>(encoder, &patch)?;
                Ok(())
            }
            (EncoderState::Hbm(weights), Some(device)) => {
                weights.check_exclusive()?;
                let patch = checkpoint::load_delta_at::<E::In<Delta>>(updates, scope)?;
                weights.overwrite(|encoder| checkpoint::overwrite::<E>(encoder, &patch, device))
            }
            _ => unreachable!("overwrite expects Host without a device or Hbm with a device"),
        }
    }

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [Input],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Tensor>, Error>> + Send + 'a>> {
        let EncoderState::Hbm(weights) = &self.state else {
            unreachable!("HBM memory holds device weights");
        };
        match weights.check() {
            Ok(encoder) => (self.embed)(encoder, device, inputs),
            Err(error) => Box::pin(async move { Err(error) }),
        }
    }
}

fn launch_chunks<Input: M>(
    inputs: &[Rows<bf16, Input>],
    launch: &PackedLaunch,
) -> Result<Vec<Rows<bf16, Input>>, Error> {
    launch
        .items
        .iter()
        .map(|item| Rows::<bf16, Input>::new(inputs[item.item].buffer(), item.rows.clone()))
        .collect()
}

fn embed_vision<'a, E>(
    encoder: &'a E,
    device: &'a mut Device,
    images: &'a [Image],
) -> Pin<Box<dyn Future<Output = Result<Vec<Tensor>, Error>> + Send + 'a>>
where
    E: encoder_model::Encoder + encoder_model::Vision + Transfer<In<Hbm> = E> + Sync + 'static,
    for<'b> E::In<&'b Hbm>: DeviceSend + Send + Sync,
    for<'b, 'x, 's> E::In<&'b Hbm>: Module<VisionInput<'x, 's, E, <E as encoder_model::Vision>::SmallRows>, Output = ()>
        + Module<VisionInput<'x, 's, E, <E as encoder_model::Vision>::LargeRows>, Output = ()>,
{
    Box::pin(async move {
        validate_positions(
            images.iter().flat_map(|image| image.positions.iter()),
            <E as encoder_model::Vision>::Positions::SIZE,
        )?;
        let patches = (images.iter())
            .map(Image::patches::<Symbol<<E as encoder_model::Vision>::Patch>>)
            .collect::<Result<Vec<_>, _>>()?;
        let counts: Vec<_> = patches.iter().map(Rows::len).collect();
        let packed = launches(
            counts.iter().copied(),
            <E as encoder_model::Vision>::LargeRows::SIZE,
        );
        let mut output = output_buffers::<Symbol<<E as encoder_model::Encoder>::Text>>(
            device, &counts, &packed,
        )?;
        for launch in &packed {
            let chunks = launch_chunks(&patches, launch)?;
            let items: Vec<_> = launch
                .items
                .iter()
                .zip(&chunks)
                .map(|(item, chunk)| (chunk, &images[item.item].positions[item.rows.clone()]))
                .collect();
            let rows = if launch.rows <= <E as encoder_model::Vision>::SmallRows::SIZE {
                embed_patches::<E, <E as encoder_model::Vision>::SmallRows>(encoder, device, &items)
                    .await?
            } else {
                embed_patches::<E, <E as encoder_model::Vision>::LargeRows>(encoder, device, &items)
                    .await?
            };
            keep_rows(device, launch, rows, &mut output)?;
        }
        output_tensors::<Symbol<<E as encoder_model::Encoder>::Text>>(output, &counts)
    })
}

fn embed_audio<'a, E>(
    encoder: &'a E,
    device: &'a mut Device,
    clips: &'a [Clip],
) -> Pin<Box<dyn Future<Output = Result<Vec<Tensor>, Error>> + Send + 'a>>
where
    E: encoder_model::Encoder + encoder_model::Audio + Transfer<In<Hbm> = E> + Sync + 'static,
    for<'b> E::In<&'b Hbm>: DeviceSend + Send + Sync,
    for<'b, 'x, 's> E::In<&'b Hbm>: Module<AudioInput<'x, 's, E, <E as encoder_model::Audio>::SmallRows>, Output = ()>
        + Module<AudioInput<'x, 's, E, <E as encoder_model::Audio>::LargeRows>, Output = ()>,
{
    Box::pin(async move {
        let frames = (clips.iter())
            .map(Clip::frames::<Symbol<<E as encoder_model::Audio>::Samples>>)
            .collect::<Result<Vec<_>, _>>()?;
        let counts: Vec<_> = frames.iter().map(Rows::len).collect();
        let packed = launches(
            counts.iter().copied(),
            <E as encoder_model::Audio>::LargeRows::SIZE,
        );
        let mut output = output_buffers::<Symbol<<E as encoder_model::Encoder>::Text>>(
            device, &counts, &packed,
        )?;
        for launch in &packed {
            let chunks = launch_chunks(&frames, launch)?;
            let items: Vec<_> = chunks.iter().collect();
            let rows = if launch.rows <= <E as encoder_model::Audio>::SmallRows::SIZE {
                embed_frames::<E, <E as encoder_model::Audio>::SmallRows>(encoder, device, &items)
                    .await?
            } else {
                embed_frames::<E, <E as encoder_model::Audio>::LargeRows>(encoder, device, &items)
                    .await?
            };
            keep_rows(device, launch, rows, &mut output)?;
        }
        output_tensors::<Symbol<<E as encoder_model::Encoder>::Text>>(output, &counts)
    })
}

async fn embed_patches<E, R>(
    encoder: &E,
    device: &mut Device,
    items: &[(
        &Rows<bf16, Symbol<<E as encoder_model::Vision>::Patch>>,
        &[[i32; 2]],
    )],
) -> Result<Vec<Rows<bf16, Symbol<<E as encoder_model::Encoder>::Text>>>, Error>
where
    E: encoder_model::Encoder + encoder_model::Vision + Transfer<In<Hbm> = E> + Sync,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Hbm>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Hbm>: Module<VisionInput<'x, 's, E, R>, Output = ()>,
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
    let x: Offsets<R> = x
        .to_hbm(&mut device.pdma)
        .await
        .map_err(Error::device("encoder"))?;
    let y: Offsets<R> = y
        .to_hbm(&mut device.pdma)
        .await
        .map_err(Error::device("encoder"))?;
    let patches: LaunchTensor<R, <E as encoder_model::Vision>::Patch> = alias(&launch.input, ..)?;
    let mut rows: LaunchTensor<R, <E as encoder_model::Encoder>::Text> = alias(&launch.output, ..)?;
    let model = checkpoint::borrow::<E>(encoder);
    let input = (&patches, &x, &y, &mut rows);
    let mut state = <E as encoder_model::Vision>::VisionState::default();
    furiosa_opt_std::prelude::launch(forward, (device, &model, (input, &mut state)))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)
        .map_err(Error::device("encoder"))?;
    launch.rows()
}

async fn embed_frames<E, R>(
    encoder: &E,
    device: &mut Device,
    items: &[&Rows<bf16, Symbol<<E as encoder_model::Audio>::Samples>>],
) -> Result<Vec<Rows<bf16, Symbol<<E as encoder_model::Encoder>::Text>>>, Error>
where
    E: encoder_model::Encoder + encoder_model::Audio + Transfer<In<Hbm> = E> + Sync,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Hbm>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Hbm>: Module<AudioInput<'x, 's, E, R>, Output = ()>,
{
    let launch = Launch::new::<R, _>(device, items)?;
    let frames: LaunchTensor<R, <E as encoder_model::Audio>::Samples> = alias(&launch.input, ..)?;
    let mut rows: LaunchTensor<R, <E as encoder_model::Encoder>::Text> = alias(&launch.output, ..)?;
    let model = checkpoint::borrow::<E>(encoder);
    let mut state = <E as encoder_model::Audio>::AudioState::default();
    furiosa_opt_std::prelude::launch(
        forward,
        (device, &model, ((&frames, &mut rows), &mut state)),
    )
    .output(&mut ())
    .submit()
    .accepted()
    .map(drop)
    .map_err(Error::device("encoder"))?;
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
    ) -> Result<Self, Error> {
        let row = Rows::<bf16, Input>::bytes();
        let ranges: Vec<Range<usize>> = (items.iter())
            .scan(0, |at, rows| {
                let start = *at;
                *at += rows.len();
                Some(start..*at)
            })
            .collect();
        let input = HbmBuffer::alloc(device, R::SIZE * row).map_err(Error::device("encoder"))?;
        let mut targets = (ranges.iter())
            .map(|range| input.alias(range.start * row..range.end * row))
            .collect::<Result<Vec<_>, _>>()
            .map_err(Error::device("encoder"))?;
        let sources = items.iter().map(|rows| rows.buffer());
        copy(&mut *device, sources.zip(&mut targets))?;
        let output = HbmBuffer::alloc(device, R::SIZE * Rows::<bf16, Text>::bytes())
            .map_err(Error::device("encoder"))?;
        Ok(Self {
            input,
            output,
            output_ranges: ranges,
            text: PhantomData,
        })
    }

    fn rows(&self) -> Result<Vec<Rows<bf16, Text>>, Error> {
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
) -> Result<Vec<OutputSlot>, Error> {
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
                .map_err(Error::device("encoder")),
            (0, _) => panic!("zero-row encoder item must not have launch rows"),
            (_, 0) => panic!("non-empty encoder item has no launch rows"),
            (_, 1) => Ok(OutputSlot::Single(None)),
            (_, _) => {
                let size = count.checked_mul(bytes).ok_or_else(|| {
                    Error::InvalidInput("media output size overflows usize".into())
                })?;
                HbmBuffer::alloc(device, size)
                    .map(OutputSlot::Split)
                    .map_err(Error::device("encoder"))
            }
        })
        .collect()
}

fn keep_rows<Text: M>(
    device: &mut Device,
    launch: &PackedLaunch,
    rows: Vec<Rows<bf16, Text>>,
    output: &mut [OutputSlot],
) -> Result<(), Error> {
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
                targets.push(buffer.alias(start..end).map_err(Error::device("encoder"))?);
                sources.push(rows.into_buffer());
            }
        }
    }
    if !sources.is_empty() {
        copy(&mut *device, sources.iter().zip(&mut targets))?;
    }
    Ok(())
}

fn output_tensors<Text: M>(slots: Vec<OutputSlot>, counts: &[usize]) -> Result<Vec<Tensor>, Error> {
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
            Tensor::<device::Dram>::new(rows.into_buffer(), vec![count, Text::SIZE], Dtype::Bf16)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::plan::launches;
    use super::{
        EncoderState, Image, TypedEncoder, encoder_model, keep_rows, output_buffers, output_tensors,
    };
    use crate::Error;
    use crate::checkpoint::{Checkpoint, LeafOp, Load, Loader, PatchOp, Path, Transfer};
    use crate::model::decoder::Rows;
    use crate::registry::ErasedEncoder;
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_kernels::tensor::memory::Memory;
    use furiosa_opt_kernels::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    axes![Width = 8];
    type Weight = HbmTensor<f32, Chip, m![Width]>;

    /// An encoder of one weight, which no test launches.
    struct Single<W = Weight>(W);

    impl encoder_model::Encoder for Single {
        type Text = Width;
    }

    impl<W: Load> Load for Single<W> {
        fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
            W::load(loader).map(Self)
        }
    }

    impl Transfer for Single {
        type In<X: Memory> = Single<<Weight as Transfer>::In<X>>;

        fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
            from: &'a Self::In<From>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<Self::In<To>, Error> {
            <Weight as Transfer>::map::<From, To, O>(&from.0, op, path).map(Single)
        }

        fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
            target: &mut Self::In<Target>,
            patch: &'a Self::In<Patch>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<(), Error> {
            <Weight as Transfer>::patch::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
        }
    }

    /// A delta refused before any transfer leaves the HBM weights readable and writable.
    #[test]
    fn a_refused_delta_does_not_poison_hbm_weights() -> Result<(), Error> {
        let checkpoint = |len: usize| {
            let bytes = vec![0; len * size_of::<f32>()];
            let weight = Tensor::<host::Storage>::from_bytes(bytes, vec![len], Dtype::F32)?;
            let tensors = [("weight".to_owned(), weight)].into();
            Ok::<_, Error>(Checkpoint {
                tensors,
                ..Default::default()
            })
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let valid = checkpoint(Width::SIZE)?;
        let mut encoder = TypedEncoder::<Single, Image> {
            state: EncoderState::Storage(valid.clone()),
            scope: "weight",
            input_width: Width::SIZE,
            embed: |_, _, _| unreachable!("no input is embedded"),
        }
        .to_device(&mut device)?;

        assert!(matches!(
            encoder.overwrite(Some(&mut device), checkpoint(Width::SIZE / 2)?.view()),
            Err(Error::InvalidData { name, .. }) if name == "weight"
        ));
        encoder.to_host(Some(&mut device))?;
        encoder.overwrite(Some(&mut device), valid.view())
    }

    #[test]
    fn skips_launch_for_zero_rows() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let counts = [0];
        let packed = launches(counts, 16);
        assert!(packed.is_empty());

        let slots = output_buffers::<m![4]>(&mut device, &counts, &packed)?;
        let tensors = output_tensors::<m![4]>(slots, &counts)?;

        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors[0].shape(), [0, 4]);
        assert_eq!(tensors[0].dtype(), Dtype::Bf16);
        assert_eq!(tensors[0].buffer().size(), 0);
        Ok(())
    }

    #[test]
    fn keeps_zero_row_beside_launch() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let counts = [0, 5];
        let packed = launches(counts, 16);
        assert_eq!(packed.len(), 1);

        let mut slots = output_buffers::<m![4]>(&mut device, &counts, &packed)?;
        let output = HbmBuffer::alloc(&device, 5 * Rows::<bf16, m![4]>::bytes())
            .map_err(Error::device("encoder"))?;
        let produced = vec![Rows::<bf16, m![4]>::new(&output, 0..5)?];
        keep_rows(&mut device, &packed[0], produced, &mut slots)?;
        let tensors = output_tensors::<m![4]>(slots, &counts)?;

        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[0].shape(), [0, 4]);
        assert_eq!(tensors[0].dtype(), Dtype::Bf16);
        assert_eq!(tensors[0].buffer().size(), 0);
        assert_eq!(tensors[1].shape(), [5, 4]);
        assert_eq!(tensors[1].dtype(), Dtype::Bf16);
        assert_eq!(tensors[1].buffer().size(), 5 * Rows::<bf16, m![4]>::bytes());
        Ok(())
    }
}
