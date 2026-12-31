//! The encoders the registry lists: the launches of each that embed the media of a call.

use super::metadata::{Batch, Metadata};
use super::{Clip, Image, Options};
use crate::Error;
use crate::checkpoint::{Load, Transfer, View, tree};
use crate::models::packed::PackedArrays;
use crate::models::{parameters, submit, typed};
use crate::registry::Entry;
use crate::tensor::{Rows, Tensor, alias, copy_buffers, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::modules::multimodal;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::any::Any;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

/// What the calls of one vision encoder take and return, and the functions of its type that run
/// them.
#[derive(Debug)]
pub(crate) struct VisionProgram {
    /// Values of an input row.
    pub(super) input: usize,
    /// Values of an output row.
    pub(super) output: usize,
    /// How its parameters move, read by a prefix and a quantization.
    pub(super) ops: &'static parameters::Ops,
    /// Packs the metadata of a call on the host alone.
    pub(super) pack: fn(&[Image]) -> Result<Metadata<host::Dram>, Error>,
    /// The rows of each input of a call on its loaded parameters.
    pub(super) forward:
        fn(&dyn Any, &mut Device, &[Image], &Metadata) -> Result<Vec<Tensor>, Error>,
}

/// As [`VisionProgram`], that of one audio encoder, whose calls read no metadata.
#[derive(Debug)]
pub(crate) struct AudioProgram {
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) ops: &'static parameters::Ops,
    pub(super) forward: fn(&dyn Any, &mut Device, &[Clip]) -> Result<Vec<Tensor>, Error>,
}

type LaunchTensor<R, W> = HbmTensor<bf16, Chip, m![R, W]>;
type Offsets<R> = HbmTensor<i32, Chip, m![R]>;

type VisionInput<'x, 's, E, R> = (
    (
        &'x LaunchTensor<R, <E as multimodal::Vision>::Patch>,
        &'x Offsets<R>,
        &'x Offsets<R>,
        &'x mut LaunchTensor<R, <E as multimodal::RowEncoder>::Text>,
    ),
    &'s mut <E as multimodal::Vision>::VisionState,
);

type AudioInput<'x, 's, E, R> = (
    (
        &'x LaunchTensor<R, <E as multimodal::Audio>::Samples>,
        &'x mut LaunchTensor<R, <E as multimodal::RowEncoder>::Text>,
    ),
    &'s mut <E as multimodal::Audio>::AudioState,
);

impl Entry<Options, VisionProgram> {
    /// The vision path of `E`.
    pub(crate) const fn vision<E>(
        architecture: &'static str,
        size: &'static str,
        check: fn(View<'_>, &Options) -> Result<(), Error>,
    ) -> Self
    where
        E: multimodal::Vision + Transfer<In<Dram> = E> + Send + Sync + 'static,
        E::In<host::Storage>: Load + 'static,
        E::In<host::Dram>: Send + Sync + 'static,
        for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
        for<'a, 'x, 's> E::In<&'a Dram>: Module<VisionInput<'x, 's, E, E::SmallRows>, Output = ()>
            + Module<VisionInput<'x, 's, E, E::LargeRows>, Output = ()>,
    {
        // Input rows hold values, and the small launch, of at least one row, fits the large one.
        const {
            assert!(E::Patch::SIZE > 0 && E::SmallRows::SIZE > 0);
            assert!(E::SmallRows::SIZE <= E::LargeRows::SIZE);
        }
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            program: VisionProgram {
                input: E::Patch::SIZE,
                output: E::Text::SIZE,
                ops: const { &parameters::Ops::tree::<E, ()>() },
                pack: Metadata::images::<E>,
                forward: embed_vision::<E>,
            },
        }
    }
}

impl Entry<Options, AudioProgram> {
    /// The audio path of `E`.
    pub(crate) const fn audio<E>(
        architecture: &'static str,
        size: &'static str,
        check: fn(View<'_>, &Options) -> Result<(), Error>,
    ) -> Self
    where
        E: multimodal::Audio + Transfer<In<Dram> = E> + Send + Sync + 'static,
        E::In<host::Storage>: Load + 'static,
        E::In<host::Dram>: Send + Sync + 'static,
        for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
        for<'a, 'x, 's> E::In<&'a Dram>: Module<AudioInput<'x, 's, E, E::SmallRows>, Output = ()>
            + Module<AudioInput<'x, 's, E, E::LargeRows>, Output = ()>,
    {
        // Input rows hold values, and the small launch, of at least one row, fits the large one.
        const {
            assert!(E::Samples::SIZE > 0 && E::SmallRows::SIZE > 0);
            assert!(E::SmallRows::SIZE <= E::LargeRows::SIZE);
        }
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            program: AudioProgram {
                input: E::Samples::SIZE,
                output: E::Text::SIZE,
                ops: const { &parameters::Ops::tree::<E, ()>() },
                forward: embed_audio::<E>,
            },
        }
    }
}

/// The rows of `media` that `batch` embeds, one run for each of its items.
fn runs<Input: M>(
    media: &[Rows<bf16, Input>],
    batch: &Batch,
) -> Result<Vec<Rows<bf16, Input>>, Error> {
    (batch.items.iter())
        .map(|item| Rows::new(media[item.item].buffer(), item.rows.clone()))
        .collect()
}

fn embed_vision<E>(
    parameters: &dyn Any,
    device: &mut Device,
    images: &[Image],
    metadata: &Metadata,
) -> Result<Vec<Tensor>, Error>
where
    E: multimodal::Vision + Transfer<In<Dram> = E> + 'static,
    for<'b> E::In<&'b Dram>: DeviceSend + Send + Sync,
    for<'b, 'x, 's> E::In<&'b Dram>: Module<VisionInput<'x, 's, E, E::SmallRows>, Output = ()>
        + Module<VisionInput<'x, 's, E, E::LargeRows>, Output = ()>,
{
    let (encoder, _) = typed::<(E, Arc<()>)>(parameters);
    let patches = (images.iter())
        .map(|image| Rows::<bf16, Symbol<E::Patch>>::of(&image.patches))
        .collect::<Result<Vec<_>, _>>()?;
    if !(patches.iter().map(Rows::len)).eq(metadata.images.iter().copied()) {
        return Err(Error::InvalidInput(
            "the metadata was packed for other images".into(),
        ));
    }
    let mut views = metadata.arrays.unpack()?.into_iter();
    let counts = patches.iter().map(Rows::len);
    let mut output = Outputs::<Symbol<E::Text>>::new(device, counts, &metadata.launches)?;
    for batch in metadata.launches.iter() {
        let items = runs(&patches, batch)?;
        let offsets = [
            PackedArrays::next_view(&mut views)?,
            PackedArrays::next_view(&mut views)?,
        ];
        let rows = if batch.rows <= E::SmallRows::SIZE {
            embed_patches::<E, E::SmallRows>(encoder, device, &items, &offsets)?
        } else {
            embed_patches::<E, E::LargeRows>(encoder, device, &items, &offsets)?
        };
        output.keep(device, batch, rows)?;
    }
    output.into_tensors()
}

fn embed_audio<E>(
    parameters: &dyn Any,
    device: &mut Device,
    clips: &[Clip],
) -> Result<Vec<Tensor>, Error>
where
    E: multimodal::Audio + Transfer<In<Dram> = E> + 'static,
    for<'b> E::In<&'b Dram>: DeviceSend + Send + Sync,
    for<'b, 'x, 's> E::In<&'b Dram>: Module<AudioInput<'x, 's, E, E::SmallRows>, Output = ()>
        + Module<AudioInput<'x, 's, E, E::LargeRows>, Output = ()>,
{
    let (encoder, _) = typed::<(E, Arc<()>)>(parameters);
    let frames = (clips.iter())
        .map(|clip| Rows::<bf16, Symbol<E::Samples>>::of(&clip.frames))
        .collect::<Result<Vec<_>, _>>()?;
    let counts = frames.iter().map(Rows::len);
    let batches = Batch::pack(counts.clone(), E::LargeRows::SIZE);
    let mut output = Outputs::<Symbol<E::Text>>::new(device, counts, &batches)?;
    for batch in &batches {
        let items = runs(&frames, batch)?;
        let rows = if batch.rows <= E::SmallRows::SIZE {
            embed_frames::<E, E::SmallRows>(encoder, device, &items)?
        } else {
            embed_frames::<E, E::LargeRows>(encoder, device, &items)?
        };
        output.keep(device, batch, rows)?;
    }
    output.into_tensors()
}

fn embed_patches<E, R>(
    encoder: &E,
    device: &mut Device,
    items: &[Rows<bf16, Symbol<E::Patch>>],
    [x, y]: &[HbmBuffer; 2],
) -> Result<Vec<Rows<bf16, Symbol<E::Text>>>, Error>
where
    E: multimodal::Vision + Transfer<In<Dram> = E>,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<VisionInput<'x, 's, E, R>, Output = ()>,
{
    let launch = Launch::new::<R, _>(device, items)?;
    let x: Offsets<R> = alias(x, ..)?;
    let y: Offsets<R> = alias(y, ..)?;
    let patches: LaunchTensor<R, E::Patch> = alias(&launch.input, ..)?;
    let mut rows: LaunchTensor<R, E::Text> = alias(&launch.output, ..)?;
    let model = tree::borrow::<E>(encoder);
    let input = (&patches, &x, &y, &mut rows);
    let mut state = E::VisionState::default();
    submit(device, &model, (input, &mut state), &mut ())?;
    launch.rows()
}

fn embed_frames<E, R>(
    encoder: &E,
    device: &mut Device,
    items: &[Rows<bf16, Symbol<E::Samples>>],
) -> Result<Vec<Rows<bf16, Symbol<E::Text>>>, Error>
where
    E: multimodal::Audio + Transfer<In<Dram> = E>,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<AudioInput<'x, 's, E, R>, Output = ()>,
{
    let launch = Launch::new::<R, _>(device, items)?;
    let frames: LaunchTensor<R, E::Samples> = alias(&launch.input, ..)?;
    let mut rows: LaunchTensor<R, E::Text> = alias(&launch.output, ..)?;
    let model = tree::borrow::<E>(encoder);
    let mut state = E::AudioState::default();
    submit(device, &model, ((&frames, &mut rows), &mut state), &mut ())?;
    launch.rows()
}

/// The envelopes of one launch, whose input rows its items fill in order.
struct Launch<Text> {
    input: HbmBuffer,
    output: HbmBuffer,
    output_ranges: Vec<Range<usize>>,
    text: PhantomData<Text>,
}

impl<Text: M> Launch<Text> {
    fn new<R: AxisName, Input: M>(
        device: &mut Device,
        items: &[Rows<bf16, Input>],
    ) -> Result<Self, Error> {
        let row = Rows::<bf16, Input>::bytes();
        let ranges: Vec<Range<usize>> = (items.iter())
            .scan(0, |at, rows| {
                let start = *at;
                *at += rows.len();
                Some(start..*at)
            })
            .collect();
        let input = HbmBuffer::alloc(device, R::SIZE * row)?;
        let mut targets = (ranges.iter())
            .map(|range| input.alias(range.start * row..range.end * row))
            .collect::<Result<Vec<_>, _>>()?;
        let sources = items.iter().map(|rows| rows.buffer());
        copy_buffers(device, sources.zip(&mut targets)).map(drop)?;
        let output = HbmBuffer::alloc(device, R::SIZE * Rows::<bf16, Text>::bytes())?;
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

/// The output rows of each input of a call, collected launch by launch.
struct Outputs<Text> {
    slots: Vec<Slot>,
    counts: Vec<usize>,
    text: PhantomData<Text>,
}

/// Where the output rows of one input lie.
enum Slot {
    /// Those of the one launch that embeds the input, once it is submitted.
    Single(Option<HbmBuffer>),
    /// Memory that several launches' rows are copied to.
    Split(HbmBuffer),
}

impl<Text: M> Outputs<Text> {
    fn new(
        device: &mut Device,
        counts: impl Iterator<Item = usize>,
        batches: &[Batch],
    ) -> Result<Self, Error> {
        let counts: Vec<_> = counts.collect();
        let mut pieces = vec![0; counts.len()];
        for item in batches.iter().flat_map(|batch| &batch.items) {
            pieces[item.item] += 1;
        }
        let bytes = Rows::<bf16, Text>::bytes();
        let slots = (counts.iter().zip(pieces))
            .map(|(&count, pieces)| match (count, pieces) {
                (0, 0) => Ok(Slot::Single(Some(HbmBuffer::alloc(device, 0usize)?))),
                (0, _) => panic!("zero-row encoder item must not have launch rows"),
                (_, 0) => panic!("non-empty encoder item has no launch rows"),
                (_, 1) => Ok(Slot::Single(None)),
                (_, _) => {
                    let size = count.checked_mul(bytes).ok_or_else(|| {
                        Error::InvalidInput("media output size overflows usize".into())
                    })?;
                    Ok(Slot::Split(HbmBuffer::alloc(device, size)?))
                }
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            slots,
            counts,
            text: PhantomData,
        })
    }

    /// Takes the `rows` a launch of `batch` writes, one run for each of its items.
    fn keep(
        &mut self,
        device: &mut Device,
        batch: &Batch,
        rows: Vec<Rows<bf16, Text>>,
    ) -> Result<(), Error> {
        assert_eq!(
            batch.items.len(),
            rows.len(),
            "launch output count must match packed items"
        );
        let row_bytes = Rows::<bf16, Text>::bytes();
        let mut sources = Vec::new();
        let mut targets = Vec::new();
        for (item, rows) in batch.items.iter().zip(rows) {
            match &mut self.slots[item.item] {
                Slot::Single(slot) => {
                    assert!(
                        slot.is_none(),
                        "single-piece encoder item received more than one output"
                    );
                    *slot = Some(rows.into_buffer());
                }
                Slot::Split(buffer) => {
                    // The split allocation checked count * row_bytes; launch ranges fit that count.
                    let start = item.rows.start * row_bytes;
                    let end = item.rows.end * row_bytes;
                    targets.push(buffer.alias(start..end)?);
                    sources.push(rows.into_buffer());
                }
            }
        }
        if !sources.is_empty() {
            copy_buffers(device, sources.iter().zip(&mut targets)).map(drop)?;
        }
        Ok(())
    }

    fn into_tensors(self) -> Result<Vec<Tensor>, Error> {
        (self.slots.into_iter().zip(self.counts))
            .map(|(slot, count)| {
                let buffer = match slot {
                    Slot::Single(buffer) => buffer.expect("an encoder item has no output rows"),
                    Slot::Split(buffer) => buffer,
                };
                Rows::<bf16, Text>::new(&buffer, 0..count)?.into_tensor::<Chip>()
            })
            .collect()
    }
}
