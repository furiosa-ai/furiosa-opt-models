//! The weights of one decoder type, behind the erased decoder a root holds, and the launch of its
//! calls.
//!
//! - A decoder keeps its checkpoint, its staged host weights or its loaded weights, and moves
//!   between them; an update builds a new decoder or writes into the held weights.
//! - A call packs its operands on the host, stages them, and launches the decoder once over one
//!   view of every layer's cache blocks.
//! - [`Calls`] states what a decoder's calls return and run with; the registry names it beside
//!   each type it lists.

use super::adapters::{self, Adapter, SLOTS};
use super::batch::{Packed, Staged};
use super::cache::{self, Cache};
use super::{AdapterLimits, Batch, Kind, Limits};
use crate::Error;
use crate::checkpoint::{
    self, Checkpoint, Delta, Host, Load, Quantization, Storage, Transfer, View,
};
use crate::models::{Weights, forward};
use crate::tensor::{Rows, Tensor, alias, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{self, Head, KvHeads, Masks, RANK, Rank, Shape, Tiling};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::{Input as LanguageInput, Selected};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::io;
use std::marker::PhantomData;
use std::pin::Pin;

/// A decoder whose weights' type is erased, as a root holds it.
pub(crate) trait ErasedDecoder: Send + Sync {
    fn limits(&self) -> Limits;

    fn kind(&self) -> Kind;

    fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error>;

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn ErasedDecoder>, Error>;

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn ErasedDecoder>, Error>;

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: View<'_>,
    ) -> Result<Box<dyn ErasedDecoder>, Error>;

    fn overwrite(&mut self, device: Option<&mut Device>, updates: View<'_>) -> Result<(), Error>;

    fn forward<'a, 'c>(
        &'a self,
        device: &'a mut Device,
        caches: &'a mut [&'c mut Cache],
        batch: &'a Batch,
    ) -> Kept<'a>;
}

/// The rows a call keeps, once the device accepted its launch.
pub(crate) type Kept<'a> = Pin<Box<dyn Future<Output = Result<Tensor, Error>> + Send + 'a>>;

/// A decoder `D` of `checkpoint`'s weights under `scope`, none of them read yet.
pub(crate) fn serve<D>(
    calls: Calls<D>,
    tiling: Tiling,
    checkpoint: Checkpoint,
    scope: &'static str,
    quantization: Option<Quantization>,
) -> Box<dyn ErasedDecoder>
where
    D: Transfer<In<Dram> = D> + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
{
    Box::new(Backend {
        weights: Weights::Storage(checkpoint.into()),
        calls,
        tiling,
        scope,
        quantization,
    })
}

struct Backend<D: Transfer> {
    weights: Weights<D>,
    calls: Calls<D>,
    tiling: Tiling,
    scope: &'static str,
    quantization: Option<Quantization>,
}

impl<D> Backend<D>
where
    D: Transfer<In<Dram> = D>,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
{
    fn with(&self, weights: Weights<D>) -> Self {
        Self {
            weights,
            calls: self.calls,
            tiling: self.tiling,
            scope: self.scope,
            quantization: self.quantization,
        }
    }

    fn read(&self, checkpoint: &Checkpoint) -> Result<D::In<Storage>, Error> {
        checkpoint::read_quantized(checkpoint.view(), self.quantization, |source| {
            checkpoint::load_at(source, self.scope)
        })
    }
}

impl<D> ErasedDecoder for Backend<D>
where
    D: Transfer<In<Dram> = D> + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
{
    fn limits(&self) -> Limits {
        (self.calls.limits)(self.tiling)
    }

    fn kind(&self) -> Kind {
        self.calls.kind
    }

    fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        (self.calls.adapter)(checkpoint)
    }

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn ErasedDecoder>, Error> {
        let weights = self.weights.to_host(device, |stored| self.read(stored))?;
        Ok(Box::new(self.with(weights)))
    }

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn ErasedDecoder>, Error> {
        let weights = self.weights.to_device(device, |stored| self.read(stored))?;
        Ok(Box::new(self.with(weights)))
    }

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: View<'_>,
    ) -> Result<Box<dyn ErasedDecoder>, Error> {
        let weights = self.weights.replace(device, || {
            checkpoint::read_quantized(updates, self.quantization, |source| {
                checkpoint::load_delta_at(source, self.scope)
            })
        })?;
        Ok(Box::new(self.with(weights)))
    }

    fn overwrite(&mut self, device: Option<&mut Device>, updates: View<'_>) -> Result<(), Error> {
        let (scope, quantization) = (self.scope, self.quantization);
        self.weights.overwrite(device, || {
            checkpoint::read_quantized(updates, quantization, |source| {
                checkpoint::load_delta_at(source, scope)
            })
        })
    }

    fn forward<'a, 'c>(
        &'a self,
        device: &'a mut Device,
        caches: &'a mut [&'c mut Cache],
        batch: &'a Batch,
    ) -> Kept<'a> {
        match self.weights.loaded() {
            Ok(decoder) => (self.calls.run)(decoder, device, caches, batch, self.tiling),
            Err(error) => Box::pin(async move { Err(error) }),
        }
    }
}

/// What the calls of a decoder of weights `D` return and may hold, and how one runs.
pub(crate) struct Calls<D> {
    kind: Kind,
    /// Chips a launch runs on.
    pub(crate) chips: usize,
    limits: fn(Tiling) -> Limits,
    adapter: fn(&Checkpoint) -> Result<Adapter<host::Storage>, Error>,
    run: Run<D>,
}

type Run<D> =
    for<'a, 'c> fn(&'a D, &'a mut Device, &'a mut [&'c mut Cache], &'a Batch, Tiling) -> Kept<'a>;

impl<D> Clone for Calls<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Calls<D> {}

/// The outputs a launch writes, one for each row it may select.
type Place<T, Selected> = HbmTensor<T, m![1], Selected>;

/// A launch's arguments: its input, and its state of layers' slots `L` and outputs `O`.
pub(crate) type Args<'i, 'a, 's, 'b, S, L, O> = (
    &'i mut decoder::Input<'a, S>,
    decoder::State<'s, S, decoder::Stack<'b, L>, O>,
);

/// What each layer's projections over axes `S` run with in a call of adapters.
pub(crate) type Held<'t, S> = decoder::Adapted<'t, S, SLOTS>;

impl<D: DeviceSend + Send + Sync> Calls<D> {
    /// The calls of a decoder of `N` layers over axes `S` that run no adapter; each kept row gives
    /// the `T` elements `Row` maps, and `Selected` maps those of every row a launch may select.
    pub(crate) const fn plain<S, T, Row, Selected, const N: usize>(kind: Kind) -> Self
    where
        S: Shape,
        T: Scalar,
        Row: M + 'static,
        Selected: M + 'static,
        [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
        for<'i, 'a, 's, 'b> D:
            Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
    {
        Self {
            kind,
            chips: <D as Module<
                Args<'_, '_, '_, '_, S, [decoder::Layer; N], Place<T, Selected>>,
            >>::TOPOLOGY
                .chips as usize,
            limits: |tiling| limits::<S>(N, 0, tiling),
            adapter: |_| {
                Err(Error::Unsupported {
                    name: "adapters".into(),
                    reason: "the decoder's projections take no adapter".into(),
                })
            },
            run: |decoder, device, caches, batch, tiling| {
                Box::pin(plain::<S, D, T, Row, Selected, N>(
                    decoder, device, caches, batch, tiling,
                ))
            },
        }
    }

    /// [`Self::plain`] calls that may also run adapters: every projection of a layer adds the terms
    /// of the adapter its row names.
    pub(crate) const fn adapted<S, T, Row, Selected, const N: usize>(kind: Kind) -> Self
    where
        S: Shape,
        T: Scalar,
        Row: M + 'static,
        Selected: M + 'static,
        decoder::Adapter<S, N, Dram>:
            Transfer<In<Dram> = decoder::Adapter<S, N, Dram>> + Send + Sync + 'static,
        <decoder::Adapter<S, N, Dram> as Transfer>::In<Storage>: Load,
        <decoder::Adapter<S, N, Dram> as Transfer>::In<Host>: Send + Sync + 'static,
        [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
        for<'t> [decoder::Layer<Held<'t, S>>; N]:
            TryFrom<Vec<decoder::Layer<Held<'t, S>>>> + DeviceSend,
        for<'i, 'a, 's, 'b> D:
            Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
        for<'i, 'a, 's, 'b, 't> D: Module<
                Args<'i, 'a, 's, 'b, S, [decoder::Layer<Held<'t, S>>; N], Place<T, Selected>>,
                Output = (),
            >,
    {
        Self {
            kind,
            chips: <D as Module<
                Args<'_, '_, '_, '_, S, [decoder::Layer; N], Place<T, Selected>>,
            >>::TOPOLOGY
                .chips as usize,
            limits: |tiling| limits::<S>(N, SLOTS, tiling),
            adapter: |checkpoint| {
                Adapter::<host::Storage>::stored::<decoder::Adapter<S, N, Dram>>(checkpoint)
            },
            run: |decoder, device, caches, batch, tiling| {
                Box::pin(adapted::<S, D, T, Row, Selected, N>(
                    decoder, device, caches, batch, tiling,
                ))
            },
        }
    }
}

/// Runs a call of no adapter.
///
/// The decoder is captured and launched in place, never held across an await: that `Send` check
/// erases lifetimes and cannot prove its higher-ranked bounds.
fn plain<S, D, T, Row, Selected, const N: usize>(
    decoder: &D,
    device: &mut Device,
    caches: &mut [&mut Cache],
    batch: &Batch,
    tiling: Tiling,
) -> impl Future<Output = Result<Tensor, Error>> + Send
where
    S: Shape,
    D: DeviceSend + Send + Sync,
    T: Scalar,
    Row: M,
    Selected: M,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
{
    async move {
        let packed = Packed::<Infallible>::new(batch, &limits::<S>(N, 0, tiling), caches)?;
        let (staged, views, masks) = stage::<S, _>(&packed, device, tiling).await?;
        let mut next = views.into_iter();
        let operands = operands::<S>(&mut next, &masks)?;
        let mut input: decoder::Input<'_, S> =
            LanguageInput::new(alias(&staged.tokens, ..)?, staged.count, &operands);
        let blocks = blocks(caches)?;
        let slots = (0..N).map(|_| <decoder::Layer>::default()).collect();
        let place =
            submit::<S, D, T, Selected, _, N>(device, decoder, &mut input, (blocks, slots))?;
        Rows::<T, Row>::new(&place.into_buffer(), 0..packed.kept().len())?.into_tensor::<m![1]>()
    }
}

/// Runs a call whose rows may run with adapters, each layer's projections passed their terms and
/// selections. The decoder is captured as [`plain`] captures it.
fn adapted<S, D, T, Row, Selected, const N: usize>(
    decoder: &D,
    device: &mut Device,
    caches: &mut [&mut Cache],
    batch: &Batch,
    tiling: Tiling,
) -> impl Future<Output = Result<Tensor, Error>> + Send
where
    S: Shape,
    D: DeviceSend + Send + Sync,
    T: Scalar,
    Row: M,
    Selected: M,
    decoder::Adapter<S, N, Dram>: Send + Sync + 'static,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> [decoder::Layer<Held<'t, S>>; N]:
        TryFrom<Vec<decoder::Layer<Held<'t, S>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> D: Module<
            Args<'i, 'a, 's, 'b, S, [decoder::Layer<Held<'t, S>>; N], Place<T, Selected>>,
            Output = (),
        >,
{
    async move {
        let limits = limits::<S>(N, SLOTS, tiling);
        let packed = Packed::<decoder::Adapter<S, N, Dram>>::new(batch, &limits, caches)?;
        let (staged, views, masks) = stage::<S, _>(&packed, device, tiling).await?;
        let mut next = views.into_iter();
        let operands = operands::<S>(&mut next, &masks)?;
        let mut input: decoder::Input<'_, S> =
            LanguageInput::new(alias(&staged.tokens, ..)?, staged.count, &operands);
        let blocks = blocks(caches)?;
        let place = match packed.adapters() {
            None => {
                let slots = (0..N).map(|_| <decoder::Layer>::default()).collect();
                submit::<S, D, T, Selected, _, N>(device, decoder, &mut input, (blocks, slots))?
            }
            Some(binding) => {
                let selections = (
                    adapters::selected::<decoder::Capacity, Rank<1>>(&mut next)?,
                    adapters::selected::<decoder::Capacity, Rank<2>>(&mut next)?,
                );
                let slots = (0..N)
                    .map(|at| -> decoder::Layer<Held<'_, S>> {
                        let states =
                            decoder::adapted::<S, N, SLOTS>(binding.held(), at, &selections);
                        (Default::default(), states)
                    })
                    .collect();
                submit::<S, D, T, Selected, _, N>(device, decoder, &mut input, (blocks, slots))?
            }
        };
        Rows::<T, Row>::new(&place.into_buffer(), 0..packed.kept().len())?.into_tensor::<m![1]>()
    }
}

/// The attention masks of a launch over axes `S`.
type MasksOf<S> = Masks<<<S as Shape>::First as decoder::Attention>::Windows>;

/// The operands of `packed` on the device: its tokens and count, a view of each array its launch
/// reads, and its attention masks.
async fn stage<S: Shape, A: Sync>(
    packed: &Packed<'_, A>,
    device: &mut Device,
    tiling: Tiling,
) -> Result<(Staged<m![1]>, Vec<HbmBuffer>, MasksOf<S>), Error> {
    let mut reads = packed.operands::<
        decoder::Capacity,
        decoder::Reach,
        decoder::Sequences,
        KvHeads,
        <<S as Shape>::First as decoder::Attention>::Groups,
        Head,
        decoder::Waves<S>,
        <<S as Shape>::First as decoder::Attention>::Windows,
    >(0, tiling)?;
    if let Some(binding) = packed.adapters() {
        reads.extend(binding.selections::<decoder::Capacity, Rank<1>>());
        reads.extend(binding.selections::<decoder::Capacity, Rank<2>>());
    }
    let masks = MasksOf::<S>::new(device).await?;
    let (staged, views) = packed
        .stage::<decoder::Capacity, m![1]>(device, &reads)
        .await?;
    Ok((staged, views, masks))
}

/// The launch operands that the first of `views` hold, in the order `Packed::operands` lays them.
fn operands<S: Shape>(
    views: &mut impl Iterator<Item = HbmBuffer>,
    masks: &MasksOf<S>,
) -> Result<decoder::Operands<S>, Error> {
    let mut next = || -> io::Result<_> { Ok(viewed(views)) };
    Ok(key_value::Operands {
        batch: key_value::Batch {
            positions: alias(&next()?, ..)?,
            slot: alias(&next()?, ..)?,
        },
        work: decoder::Work::<S>::bind(&mut next, masks)?,
        selected: Selected {
            live: alias(&next()?, ..)?,
            rows: alias(&next()?, ..)?,
        },
        slots: PhantomData,
    })
}

/// The next of `views`, which hold one for each array a launch reads.
pub(super) fn viewed(views: &mut impl Iterator<Item = HbmBuffer>) -> HbmBuffer {
    (views.next()).unwrap_or_else(|| unreachable!("a view for each read array"))
}

/// The blocks of every layer of the one cache a packed call holds.
fn blocks<'c>(caches: &'c mut [&mut Cache]) -> Result<&'c mut CacheBlocks<KvHeads, Head>, Error> {
    let [cache] = caches else {
        unreachable!("a packed call holds the one cache its limits list");
    };
    cache.views_mut(|layers| {
        let layers = layers.iter().map(|layer| layer.clone().into_buffer());
        CacheBlocks::<KvHeads, Head>::from_buffers(layers).map_err(Error::from)
    })
}

/// One launch of `decoder` over a call's `input`, its layers' cache `blocks` and their `slots`. It
/// returns the selected rows' outputs once the device accepted the launch.
fn submit<'i, 'a, 'b, S, D, T, Selected, L, const N: usize>(
    device: &mut Device,
    decoder: &D,
    input: &'i mut decoder::Input<'a, S>,
    (blocks, slots): (&'b mut CacheBlocks<KvHeads, Head>, Vec<L>),
) -> Result<Place<T, Selected>, Error>
where
    S: Shape,
    D: DeviceSend,
    T: Scalar,
    Selected: M,
    [L; N]: TryFrom<Vec<L>> + DeviceSend,
    for<'s> D: Module<Args<'i, 'a, 's, 'b, S, [L; N], Place<T, Selected>>, Output = ()>,
{
    let slots = <[L; N]>::try_from(slots)
        .unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device)?;
    let place = DeviceOutput::alloc(device)?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: decoder::State<'_, S, _, Place<T, Selected>> = &mut places;
    launch(forward, (&mut *device, decoder, (input, state)))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)?;
    Ok(places.1)
}

/// What a launch over axes `S` holds, its rows tiled as `tiling` says: the context they are
/// compiled for, one paged cache of `layers` layers' blocks, `adapters` adapters, and the launch's
/// rows; a fixed tiling attends every row as a work item, so it holds the call rows, which
/// its items hold over the whole context.
fn limits<S: Shape>(layers: usize, adapters: usize, tiling: Tiling) -> Limits {
    let rows = match tiling {
        Tiling::Fixed => decoder::rows::<<S::First as decoder::Attention>::Windows>(),
        Tiling::Adaptive => decoder::Capacity::SIZE,
    };
    Limits {
        window: decoder::Positions::<S>::SIZE,
        rows,
        prompt_slots: match tiling {
            Tiling::Adaptive => Some(decoder::Sequences::SIZE),
            Tiling::Fixed => None,
        },
        cache: vec![cache::Spec::Paged {
            layers: (0..layers).collect(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device;
    use crate::models::decoder::{Input, Keep, Mask, Position, Sequence};
    use crate::tensor::Dtype;
    use furiosa_opt_kernels::models::decoder::qwen3;
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;

    axes![Width = 8];
    type Weight = HbmTensor<f32, m![1], m![Width]>;

    /// A delta refused before any transfer leaves the loaded weights readable and writable, from
    /// tensors of either host memory.
    #[test]
    fn a_refused_delta_does_not_poison_loaded_weights() -> Result<(), Error> {
        let checkpoint = |tensors: &[(&str, usize)]| {
            let tensors = tensors.iter().map(|&(name, len)| {
                let bytes = vec![0; len * size_of::<f32>()];
                let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![len], Dtype::F32)?;
                Ok((name.to_owned(), stored))
            });
            Ok::<_, Error>(Checkpoint {
                tensors: tensors.collect::<Result<_, Error>>()?,
                ..Default::default()
            })
        };
        // A decoder of one weight, which no test calls.
        let calls = Calls::<Weight> {
            kind: Kind::Tokens,
            chips: 1,
            limits: |_| unreachable!("no limit is asked"),
            adapter: |_| unreachable!("no adapter is opened"),
            run: |_, _, _, _, _| unreachable!("no call is launched"),
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let valid = checkpoint(&[("weight", Width::SIZE)])?;
        let mut decoder =
            serve(calls, Tiling::Adaptive, valid.clone(), "weight", None).to_device(&mut device)?;

        let misshapen = checkpoint(&[("weight", Width::SIZE / 2)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), misshapen.view()),
            Err(Error::InvalidData { name, .. }) if name == "weight"
        ));
        decoder.to_host(Some(&mut device))?;

        let unread = checkpoint(&[("weight", Width::SIZE), ("weight.extra", 1)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), unread.view()),
            Err(Error::Unexpected(names)) if names == ["weight.extra"]
        ));
        decoder.to_host(Some(&mut device))?;

        decoder.overwrite(Some(&mut device), valid.view())?;
        let staged = valid.tensors.iter();
        let staged = staged
            .map(|(name, stored)| Ok((name.clone(), stored.to_host()?.to_storage()?)))
            .collect::<Result<BTreeMap<_, _>, Error>>()?;
        decoder.overwrite(Some(&mut device), View::from_tensors(&staged))
    }

    /// A launch of Qwen3-4B admits and packs a call past the 40960 positions a Qwen3 checkpoint
    /// declares, up to the context its size is compiled for: decode rows and a prompt that end at
    /// its last position, under a fixed tiling as many as the launch admits.
    #[test]
    fn launches_pack_the_compiled_context() -> Result<(), Error> {
        type S = qwen3::Dimensions<2560, 9728, 32, 4, 4096, decoder::Windows<256>>;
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
            let limits = limits::<S>(36, 0, tiling);
            let context = limits.window;
            assert!(context > 40960, "{tiling:?}: {context} positions");
            // The rows every row of which the items hold over the whole context.
            let rows = limits.rows.min(decoder::rows::<
                <<S as Shape>::First as decoder::Attention>::Windows,
            >());
            let cache = Cache::new(&device, &limits.cache[0], 2 + rows)?;
            let mut sequences = vec![sequence(rows / 2, context, 0)];
            for row in 0..rows / 2 {
                sequences.push(sequence(1, context, 2 + row));
            }
            let total: usize = sequences.iter().map(|s| s.len.get()).sum();
            let ids = Tensor::<device::Dram>::empty(&device, vec![total], Dtype::I32)?;
            let batch = Batch::new(Input::Ids(ids), Position::Sequential, sequences)?;
            let packed = Packed::<Infallible>::new(&batch, &limits, &[&cache])?;
            packed.operands::<
                decoder::Capacity,
                decoder::Reach,
                decoder::Sequences,
                KvHeads,
                <<S as Shape>::First as decoder::Attention>::Groups,
                Head,
                decoder::Waves<S>,
                <<S as Shape>::First as decoder::Attention>::Windows,
            >(0, tiling)?;
        }
        Ok(())
    }
}
