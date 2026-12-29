//! One launch a call: the decoder roots a call may launch, and what each launch runs with.
//!
//! - A [`Root`] states its size, where its rows land and the adapters it takes.
//! - A call packs its operands on the host, stages them, and launches the root over one view of
//!   every layer's cache blocks.

use super::adapters::{self, Adapter, SLOTS};
use super::cache::Cache;
use super::{AdapterLimits, Limits, Output, Packed, cache};
use crate::Error;
use crate::checkpoint::{Checkpoint, Load, Transfer};
use crate::model::forward;
use crate::tensor::{Dtype, Lazy, Rows, Staged, alias, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::Geometry;
use furiosa_opt_kernels::models::decoder::qwen3::{self, LmHead, fp8};
use furiosa_opt_kernels::models::decoder::{
    self, BlockIndex, Columns, Decode, ForCausalLM, ForSequenceClassification, Head, KvHeads,
    Masks, RANK, Rank, States, Tiling, form, llama,
};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::{
    Classifier as LanguageClassifier, Input as LanguageInput, Selected,
};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::io;
use std::marker::PhantomData;

/// A root of the decoder family, which a call launches once: of the size `Size`, writing
/// each selected row's output in order, its projections running with the adapters `Adapting` gives.
pub(crate) trait Root: Send + Sync {
    type Size: 'static;
    /// The element type of a row's output.
    type Scalar: Scalar;
    /// The elements of one row's output.
    type Row: M;
    /// The rows a launch may select, each of `Row` elements.
    type Selected: M;
    type Adapting: Adapting<Self::Size>;

    /// What a call returns of each kept row.
    const OUTPUT: Output;
    /// Chips a call's launch runs on.
    const CHIPS: usize;
    /// The element type of the cached keys and values.
    const CACHE: Dtype = Dtype::Bf16;
    /// Adapters a call runs at most.
    const ADAPTERS: usize = <Self::Adapting as Adapting<Self::Size>>::ADAPTERS;

    /// What a call may hold, its rows' attention tiled as `tiling` says.
    fn limits(tiling: Tiling) -> Limits;

    /// Launches the call `batch` packs on `caches`, one for each spec of the limits, its rows'
    /// attention tiled as `tiling` says, returning the kept rows once the device accepted it.
    fn call(
        &self,
        device: &mut Device,
        caches: &[&Cache],
        batch: Packed<'_, Tree<Self>>,
        tiling: Tiling,
    ) -> impl Future<Output = Result<Rows<Self::Scalar, Self::Row>, Error>> + Send;
}

/// The loaded adapter tree a call of the root `R` runs its rows with.
pub(super) type Tree<R> = <<R as Root>::Adapting as Adapting<<R as Root>::Size>>::Adapter;

/// What each layer's projections of the root `R` run with in a call of adapters.
type Held<'t, R> = <<R as Root>::Adapting as Applying<<R as Root>::Size>>::States<'t>;

/// The outputs a launch of the root `R` writes, one for each row it may select.
type Place<R> = HbmTensor<<R as Root>::Scalar, Chip, <R as Root>::Selected>;

/// A slot `L` for each layer of the size `S`.
type Slots<S, L> = <S as Geometry>::Layers<L>;

/// A launch's arguments: its input, and its state of layer slots `L` and outputs `O`.
type Args<'i, 'a, 's, 'b, S, L, O> = (
    &'i mut decoder::Input<'a, S>,
    decoder::State<'s, S, decoder::Stack<'b, Slots<S, L>>, O>,
);

/// The items of a [`Root`] that its launch gives; each impl proves the launch's bounds itself.
macro_rules! launches {
    () => {
        const CHIPS: usize = <Self as Module<
            Args<'_, '_, '_, '_, Self::Size, decoder::Layer, Place<Self>>,
        >>::TOPOLOGY
            .chips as usize;

        fn limits(tiling: Tiling) -> Limits {
            limits::<Self::Size>(Self::ADAPTERS, tiling)
        }

        fn call(
            &self,
            device: &mut Device,
            caches: &[&Cache],
            batch: Packed<'_, Tree<Self>>,
            tiling: Tiling,
        ) -> impl Future<Output = Result<Rows<Self::Scalar, Self::Row>, Error>> + Send {
            run(self, device, caches, batch, tiling)
        }
    };
}

/// The causal model writes the selected rows' tokens; its projections' form runs its adapters.
impl<S: Geometry + Decode + 'static, B, P: Applying<S>> Root
    for ForCausalLM<S, decoder::Over<S, B, P>, LmHead<S, Hbm>, P>
where
    Self: DeviceSend + Send + Sync,
    Slots<S, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<S, decoder::Layer<P::States<'t>>>:
        TryFrom<Vec<decoder::Layer<P::States<'t>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, S, decoder::Layer, decoder::Tokens<S>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> Self: Module<
            Args<'i, 'a, 's, 'b, S, decoder::Layer<P::States<'t>>, decoder::Tokens<S>>,
            Output = (),
        >,
{
    type Size = S;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<S>> }];
    type Adapting = P;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

/// The causal model over its size's own schedule is that model to a caller.
impl<R: Root<Size: Geometry + Decode>> Root for furiosa_opt_kernels::Optimized<R>
where
    R::Adapting: Applying<R::Size>,
    Self: DeviceSend + Send + Sync,
    Slots<R::Size, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<R::Size, decoder::Layer<Held<'t, R>>>:
        TryFrom<Vec<decoder::Layer<Held<'t, R>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer, Place<R>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> Self:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer<Held<'t, R>>, Place<R>>, Output = ()>,
{
    type Size = R::Size;
    type Scalar = R::Scalar;
    type Row = R::Row;
    type Selected = R::Selected;
    type Adapting = R::Adapting;
    const OUTPUT: Output = R::OUTPUT;
    launches!();
}

/// The base model writes the selected rows' hidden values; its projections' form runs its
/// adapters.
impl<S: Geometry + Decode + 'static, B, P: Applying<S>> Root for decoder::Over<S, B, P>
where
    Self: DeviceSend + Send + Sync,
    Slots<S, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<S, decoder::Layer<P::States<'t>>>:
        TryFrom<Vec<decoder::Layer<P::States<'t>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, S, decoder::Layer, decoder::Values<S>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> Self: Module<
            Args<'i, 'a, 's, 'b, S, decoder::Layer<P::States<'t>>, decoder::Values<S>>,
            Output = (),
        >,
{
    type Size = S;
    type Scalar = bf16;
    type Row = m![{ Symbol<<S as Geometry>::Hidden> }];
    type Selected = m![{ Symbol<decoder::Capacity<S>> }, { Symbol<<S as Geometry>::Hidden> }];
    type Adapting = P;
    const OUTPUT: Output = Output::Hidden;
    launches!();
}

/// The sequence classifier writes the selected rows' scores, label columns first; it runs no
/// adapter.
impl<S: Geometry + Decode + 'static, B, P> Root
    for ForSequenceClassification<
        S,
        decoder::Over<S, B, P>,
        LanguageClassifier<<S as Geometry>::Hidden>,
        P,
    >
where
    Self: DeviceSend + Send + Sync,
    Slots<S, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, S, decoder::Layer, decoder::Scores<S>>, Output = ()>,
{
    type Size = S;
    type Scalar = f32;
    type Row = m![{ Symbol<Columns> }];
    type Selected = m![{ Symbol<decoder::Capacity<S>> }, { Symbol<Columns> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Scores;
    launches!();
}

/// Block-scaled FP8 Qwen3-8B writes the selected rows' tokens; it runs no adapter.
impl Root for fp8::ForCausalLM {
    type Size = Size8B;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<Size8B>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

/// NVFP4 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl Root for llama::nvfp4::ForCausalLM {
    type Size = llama::nvfp4::Size<"8B">;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<llama::nvfp4::Size<"8B">>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

/// FP8 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl Root for llama::fp8::ForCausalLM {
    type Size = llama::fp8::Size<"8B">;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<llama::fp8::Size<"8B">>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

type Size8B = qwen3::Size<"8B">;

/// The adapters a call of a root of the size `S` may run its rows with: LoRA terms of every dense
/// BF16 projection, or none.
pub(crate) trait Adapting<S: 'static> {
    /// An adapter: a PEFT checkpoint loaded as the root's adapter tree, or `Infallible`.
    type Adapter: Send + Sync + 'static;
    /// Adapters a call runs at most.
    const ADAPTERS: usize;

    /// Open `checkpoint` in `host::Storage` as a memory-typed adapter without opening a device.
    fn adapter(checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error>;
}

/// The states a launch of the size `S` runs its adapters with.
pub(crate) trait Applying<S: Geometry + Decode + 'static>: Adapting<S> {
    /// Each layer's projections' states in a call that runs [`SLOTS`] adapters.
    type States<'t>: States;

    /// Layer `layer`'s states with the call's adapters `held` and their `selections`.
    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t>;
}

/// Dense BF16 projections add each adapter's update of the rows it selects.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::Affine
where
    decoder::Adapter<S, Hbm>: Transfer<In<Hbm> = decoder::Adapter<S, Hbm>> + Send + Sync + 'static,
    <decoder::Adapter<S, Hbm> as Transfer>::In<Lazy>: Load,
    <decoder::Adapter<S, Hbm> as Transfer>::In<Staged>: Send + Sync + 'static,
    <S as Geometry>::Layers<decoder::Terms<S, Hbm>>: AsRef<[decoder::Terms<S, Hbm>]>,
{
    type Adapter = decoder::Adapter<S, Hbm>;
    const ADAPTERS: usize = SLOTS;

    fn adapter(checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        Adapter::<host::Storage>::stored::<decoder::Adapter<S, Hbm>>(checkpoint)
    }
}

impl<S: Geometry + Decode + 'static> Applying<S> for form::Affine
where
    Self: Adapting<S, Adapter = decoder::Adapter<S, Hbm>>,
    <S as Geometry>::Layers<decoder::Terms<S, Hbm>>: AsRef<[decoder::Terms<S, Hbm>]>,
{
    type States<'t> = decoder::Adapted<'t, S, SLOTS>;

    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        decoder::adapted(held, layer, selections)
    }
}

/// Channel-scaled projections add no update: their roots run no adapter.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::ChannelScaled {
    type Adapter = Infallible;
    const ADAPTERS: usize = 0;

    fn adapter(checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        <Infallible as Adapting<S>>::adapter(checkpoint)
    }
}

impl<S: Geometry + Decode + 'static> Applying<S> for form::ChannelScaled {
    type States<'t> = ();

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// A root that runs no adapter refuses a load of one; no call holds one.
impl<S: 'static> Adapting<S> for Infallible {
    type Adapter = Infallible;
    const ADAPTERS: usize = 0;

    fn adapter(_: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        Err(Error::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }
}

impl<S: Geometry + Decode + 'static> Applying<S> for Infallible {
    type States<'t> = ();

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// Block IDs of a call of `R` rows whose every row is a request spanning the whole context of `W`
/// windows.
#[derive(Clone, Debug)]
struct Tables<R, W>(PhantomData<fn() -> (R, W)>);

impl<R: AxisName, W: AxisName> AxisName for Tables<R, W> {
    const NAME: Ident = Ident::new("Tables");
    const SIZE: usize = R::SIZE * W::SIZE * BlockIndex::SIZE;
}

/// Packs the call's rows on the host, then launches `root` once over one view of every layer's
/// blocks; a call that runs adapters passes each layer's projections their terms and selections.
fn run<R>(
    root: &R,
    device: &mut Device,
    caches: &[&Cache],
    batch: Packed<'_, Tree<R>>,
    tiling: Tiling,
) -> impl Future<Output = Result<Rows<R::Scalar, R::Row>, Error>> + Send
where
    R: Root<Size: Geometry + Decode> + DeviceSend,
    R::Adapting: Applying<R::Size>,
    Slots<R::Size, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<R::Size, decoder::Layer<Held<'t, R>>>:
        TryFrom<Vec<decoder::Layer<Held<'t, R>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> R:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer, Place<R>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> R:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer<Held<'t, R>>, Place<R>>, Output = ()>,
{
    let kept = batch.kept().len();
    // The root is captured and launched in place, never held across an await: that `Send` check
    // erases lifetimes and cannot prove the root's higher-ranked bounds.
    async move {
        let &[cache] = caches else {
            unreachable!("a packed call holds the one cache its limits list");
        };
        let mut layers = cache.lend(|layers| {
            let layers = (layers.iter())
                .map(|layer| layer.clone().into_buffer())
                .collect::<Vec<_>>();
            CacheBlocks::<KvHeads, Head>::from_buffers(layers).map_err(Error::from)
        })?;
        let layers = &mut *layers;
        let mut reads = batch.operands::<
                decoder::Capacity<R::Size>,
                <R::Size as Decode>::Reach,
                <R::Size as Decode>::Sequences,
                KvHeads,
                <R::Size as Geometry>::Groups,
                Head,
                decoder::Waves<R::Size>,
                <R::Size as Decode>::Windows,
            >(0, tiling)?;
        if let Some(binding) = batch.adapters() {
            reads.extend(binding.selections::<decoder::Capacity<R::Size>, Rank<1>>());
            reads.extend(binding.selections::<decoder::Capacity<R::Size>, Rank<2>>());
        }
        let masks = Masks::<<R::Size as Decode>::Windows>::new(device).await?;
        // Staged last, so nothing of the size's axes is held across an await.
        let (staged, views) = batch
                .stage::<
                    decoder::Capacity<R::Size>,
                    Tables<decoder::Capacity<R::Size>, <R::Size as Decode>::Windows>,
                    Chip,
                >(device, &reads, 0)
                .await?;
        let mut views = views.into_iter();
        let mut next = || -> io::Result<_> {
            Ok((views.next()).unwrap_or_else(|| unreachable!("a view for each read array")))
        };
        let operands: decoder::Operands<R::Size> = key_value::Operands {
            batch: key_value::Batch {
                positions: alias(&next()?, ..)?,
                slot: alias(&next()?, ..)?,
            },
            work: decoder::Work::<R::Size>::bind(&mut next, &masks)?,
            selected: Selected {
                live: alias(&next()?, ..)?,
                rows: alias(&next()?, ..)?,
            },
            slots: PhantomData,
        };
        let tokens: decoder::Ids<R::Size> = alias(&staged.tokens, ..)?;
        let mut input: decoder::Input<'_, R::Size> =
            LanguageInput::new(tokens, staged.count, &operands);
        let place = DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
        let place = match batch.adapters() {
            None => {
                let slots = (0..<R::Size as Geometry>::LAYERS)
                    .map(|_| <decoder::Layer>::default())
                    .collect();
                submit(device, root, &mut input, (layers, slots), place)?
            }
            Some(binding) => {
                let selections = (
                    adapters::selected::<decoder::Capacity<R::Size>, Rank<1>>(&mut next)?,
                    adapters::selected::<decoder::Capacity<R::Size>, Rank<2>>(&mut next)?,
                );
                let held = binding.held();
                let slots = (0..<R::Size as Geometry>::LAYERS)
                    .map(|at| -> decoder::Layer<Held<'_, R>> {
                        let states =
                            <R::Adapting as Applying<R::Size>>::states(held, at, &selections);
                        (Default::default(), states)
                    })
                    .collect();
                submit(device, root, &mut input, (layers, slots), place)?
            }
        };
        Rows::new(&place.into_buffer(), 0..kept)
    }
}

/// What a launch of the size `S` holds, its rows tiled as `tiling` says: the context its size is
/// compiled for, one paged cache of every layer's blocks, `adapters` adapters, and the launch's
/// rows; a fixed tiling attends every row as a work item, so it holds the size's call rows, which
/// its items hold over the whole context.
pub(super) fn limits<S: Geometry + Decode + 'static>(adapters: usize, tiling: Tiling) -> Limits {
    let rows = match tiling {
        Tiling::Fixed => S::Rows::SIZE,
        Tiling::Adaptive => decoder::Capacity::<S>::SIZE,
    };
    Limits {
        window: decoder::Positions::<S>::SIZE,
        rows,
        prompt_slots: match tiling {
            Tiling::Adaptive => Some(S::Sequences::SIZE),
            Tiling::Fixed => None,
        },
        cache: vec![cache::Spec::Paged {
            layers: (0..S::LAYERS).collect(),
            block_size: Block::SIZE,
            block_bytes: CacheBlocks::<KvHeads, Head>::BLOCK_STRIDE as usize,
            window: cache::Window::Full,
        }],
        adapters: (adapters > 0).then_some(AdapterLimits {
            slots: adapters,
            rank: RANK,
        }),
    }
}

/// One launch of `root` over a call's `input`, its layers' cache `blocks` and their `slots`,
/// writing the selected rows' outputs into `place`, which it returns once the device accepted the
/// launch.
fn submit<'i, 'a, 'b, R, L>(
    device: &mut Device,
    root: &R,
    input: &'i mut decoder::Input<'a, R::Size>,
    (blocks, slots): (&'b mut CacheBlocks<KvHeads, Head>, Vec<L>),
    place: Place<R>,
) -> Result<Place<R>, Error>
where
    R: Root<Size: Geometry + Decode> + DeviceSend,
    R::Adapting: Applying<R::Size>,
    Slots<R::Size, L>: TryFrom<Vec<L>> + DeviceSend,
    for<'s> R: Module<Args<'i, 'a, 's, 'b, R::Size, L, Place<R>>, Output = ()>,
{
    let slots: Slots<R::Size, L> =
        (slots.try_into()).unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: decoder::State<'_, R::Size, _, Place<R>> = &mut places;
    launch(forward, (&mut *device, root, (input, state)))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)
        .map_err(Error::device("decoder"))?;
    Ok(places.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::decoder::{Batch, Cache, Input, Keep, Mask, Position, Sequence};
    use crate::tensor::{Dtype, Tensor, device};
    use std::num::NonZeroUsize;

    /// A launch of Qwen3-4B admits and packs a call past the 40960 positions a Qwen3 checkpoint
    /// declares, up to the context its size is compiled for: decode rows and a prompt that end at
    /// its last position, under a fixed tiling as many as the launch admits.
    #[test]
    fn launches_pack_the_compiled_context() -> Result<(), Error> {
        type S = qwen3::Size<"4B">;
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        // A sequence of `rows` rows ending at position `end`: its history reads block 0, and its
        // rows write their own blocks from `first`.
        let sequence = |rows: usize, end: usize, first: usize| -> Sequence {
            let cached = end - rows;
            let blocks = (0..end.div_ceil(Block::SIZE))
                .map(|at| (at.checked_sub(cached / Block::SIZE)).map_or(0, |own| first + own))
                .map(|block| block as u32)
                .collect();
            Sequence {
                len: NonZeroUsize::new(rows).unwrap(),
                past: cached,
                cache: vec![cache::Table::Paged(blocks)],
                mask: Mask::Causal,
                keep: Keep::Last,
                adapter: None,
            }
        };
        for tiling in [Tiling::Adaptive, Tiling::Fixed] {
            let limits = limits::<S>(0, tiling);
            let context = limits.window;
            assert!(context > 40960, "{tiling:?}: {context} positions");
            // The rows every row of which the items hold over the whole context.
            let rows = limits.rows.min(<S as Decode>::Rows::SIZE);
            let cache = Cache::new(&device, &limits.cache[0], 2 + rows)?;
            let mut sequences = vec![sequence(rows / 2, context, 0)];
            for row in 0..rows / 2 {
                sequences.push(sequence(1, context, 2 + row));
            }
            let total: usize = sequences.iter().map(|s| s.len.get()).sum();
            let ids = HbmBuffer::alloc(&device, total * size_of::<i32>())
                .map_err(Error::device("decoder"))?;
            let input = Input::Ids(Tensor::<device::Dram>::new(
                &device,
                ids,
                vec![total],
                Dtype::I32,
            )?);
            let batch = Batch::new(input, Position::Sequential, sequences)?;
            let packed = Packed::<Infallible>::new(&batch, &limits, &[&cache])?;
            packed.operands::<
                decoder::Capacity<S>,
                <S as Decode>::Reach,
                <S as Decode>::Sequences,
                KvHeads,
                <S as Geometry>::Groups,
                Head,
                decoder::Waves<S>,
                <S as Decode>::Windows,
            >(0, tiling)?;
        }
        Ok(())
    }
}
