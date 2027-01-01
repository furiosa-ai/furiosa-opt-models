//! The calls of each decoder type: what they return and may hold, and the launch of one.
//!
//! - [`Calls`] names no decoder type; the registry keeps one beside each decoder it lists.
//! - A call launches its decoder once over one view of every layer's cache blocks, and reads every
//!   operand from metadata the host packed and placed before.

use super::adapters::{self, Adapter, SLOTS};
use super::cache::{self, Cache};
use super::metadata::{Metadata, Packed};
use super::{AdapterLimits, Kind, Limits, Sequence};
use crate::Error;
use crate::checkpoint::transfer::block_on;
use crate::checkpoint::{Checkpoint, Delta, Host, Load, Quantization, Storage, Transfer};
use crate::models::{Parameters, forward, viewed};
use crate::registry::erased::{Arguments, Erased, Model};
use crate::tensor::{Rows, Tensor, alias, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{self, Config, Head, KvHeads, Masks, RANK, Rank};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::{Input as LanguageInput, Selected};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::any::Any;
use std::io;
use std::marker::PhantomData;
use std::sync::Arc;

/// What the calls of one decoder return and may hold, and the functions of its type that run them.
#[derive(Debug)]
pub(crate) struct Calls {
    pub(crate) kind: Kind,
    /// Chips a launch runs on.
    pub(crate) chips: usize,
    /// What a call may hold, batch-invariant or not.
    pub(super) limits: fn(bool) -> Limits,
    pub(super) adapter: fn(&Checkpoint) -> Result<Adapter<host::Storage>, Error>,
    pub(super) pack: Pack,
    /// Places what every launch reads alike.
    pub(super) constants: fn(&mut Device) -> Result<Constants, Error>,
    /// The decoder of a checkpoint's parameters under a prefix, none of them read yet.
    pub(super) open: fn(Checkpoint, &'static str, Option<Quantization>) -> Root,
}

/// Packs the sequences of a call on its caches, batch-invariant or not, on the host alone.
type Pack = fn(&[Sequence], &[&Cache], bool) -> Result<Metadata<host::Dram>, Error>;

/// A decoder whose type is erased, as a root holds it.
pub(crate) type Root = Box<dyn Erased<Call<'static>, Tensor>>;

/// The attention masks of a decoder's launches, whose type only its own calls name.
pub(super) type Constants = Arc<dyn Any + Send + Sync>;

/// What one launch reads and writes beside the decoder's parameters.
pub(crate) struct Call<'a> {
    /// The token ID of each row of the compiled envelope.
    pub(super) tokens: HbmBuffer,
    pub(super) metadata: &'a Metadata,
    pub(super) caches: Vec<&'a mut Cache>,
    pub(super) constants: &'a Constants,
}

impl Arguments for Call<'static> {
    type Of<'a> = Call<'a>;
}

/// The outputs a launch writes, one for each row it may select.
type Place<T, Selected> = HbmTensor<T, m![1], Selected>;

/// A launch's arguments: its input, and its state of layers' slots `L` and outputs `O`.
pub(crate) type Args<'i, 'a, 's, 'b, const C: Config, L, O> = (
    &'i mut decoder::Input<'a, C>,
    decoder::State<'s, C, decoder::Stack<'b, L>, O>,
);

/// What each layer's projections of dimensions `C` run with in a call of adapters.
pub(crate) type Held<'t, const C: Config> = decoder::Adapted<'t, C, SLOTS>;

impl Calls {
    /// The calls of a decoder `D` of dimensions `C` and `N` layers that run no adapter; each kept
    /// row gives the `T` elements `Row` maps, and `Selected` maps those of every row a launch may
    /// select.
    pub(crate) const fn plain<D, const C: Config, T, Row, Selected, const N: usize>(
        kind: Kind,
    ) -> Self
    where
        D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
        D::In<Storage>: Load,
        D::In<Delta>: Load,
        D::In<Host>: Send + Sync + 'static,
        T: Scalar,
        Row: M + 'static,
        Selected: M + 'static,
        [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
        for<'i, 'a, 's, 'b> D:
            Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
    {
        Self {
            kind,
            chips: <D as Module<
                Args<'_, '_, '_, '_, C, [decoder::Layer; N], Place<T, Selected>>,
            >>::TOPOLOGY
                .chips as usize,
            limits: limits::<C, N, 0>,
            adapter: |_| {
                Err(Error::Unsupported {
                    name: "adapters".into(),
                    reason: "the decoder's projections take no adapter".into(),
                })
            },
            pack: |sequences, caches, batch_invariant| {
                Packed::new(sequences, &limits::<C, N, 0>(batch_invariant), caches)?
                    .finish::<C>(batch_invariant)
            },
            constants: masks::<C>,
            open: |checkpoint, scope, quantization| {
                Box::new(Model {
                    parameters: Parameters::<D>::new(checkpoint, scope, quantization),
                    forward: plain::<D, C, T, Row, Selected, N>,
                })
            },
        }
    }

    /// [`Self::plain`] calls that may also run adapters: every projection of a layer adds the terms
    /// of the adapter its row names.
    pub(crate) const fn adapted<D, const C: Config, T, Row, Selected, const N: usize>(
        kind: Kind,
    ) -> Self
    where
        D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
        D::In<Storage>: Load,
        D::In<Delta>: Load,
        D::In<Host>: Send + Sync + 'static,
        T: Scalar,
        Row: M + 'static,
        Selected: M + 'static,
        decoder::Terms<C, Dram>: Transfer<
                In<Dram> = decoder::Terms<C, Dram>,
                In<Storage> = decoder::Terms<C, Storage>,
                In<Host> = decoder::Terms<C, Host>,
            > + Send
            + Sync
            + 'static,
        decoder::Terms<C, Storage>: Load,
        decoder::Terms<C, Host>: Send + Sync + 'static,
        [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
        for<'t> [decoder::Layer<Held<'t, C>>; N]:
            TryFrom<Vec<decoder::Layer<Held<'t, C>>>> + DeviceSend,
        for<'i, 'a, 's, 'b> D:
            Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
        for<'i, 'a, 's, 'b, 't> D: Module<
                Args<'i, 'a, 's, 'b, C, [decoder::Layer<Held<'t, C>>; N], Place<T, Selected>>,
                Output = (),
            >,
    {
        Self {
            kind,
            chips: <D as Module<
                Args<'_, '_, '_, '_, C, [decoder::Layer; N], Place<T, Selected>>,
            >>::TOPOLOGY
                .chips as usize,
            limits: limits::<C, N, SLOTS>,
            adapter: |checkpoint| {
                Adapter::<host::Storage>::stored::<decoder::Adapter<C, N, Dram>>(checkpoint)
            },
            pack: |sequences, caches, batch_invariant| {
                let limits = limits::<C, N, SLOTS>(batch_invariant);
                let packed = Packed::new(sequences, &limits, caches)?;
                for adapter in packed.adapters() {
                    adapter.of::<decoder::Adapter<C, N, Dram>>()?;
                }
                packed.finish::<C>(batch_invariant)
            },
            constants: masks::<C>,
            open: |checkpoint, scope, quantization| {
                Box::new(Model {
                    parameters: Parameters::<D>::new(checkpoint, scope, quantization),
                    forward: adapted::<D, C, T, Row, Selected, N>,
                })
            },
        }
    }
}

/// Launches a call of no adapter.
fn plain<D, const C: Config, T, Row, Selected, const N: usize>(
    decoder: &D,
    device: &mut Device,
    call: Call<'_>,
) -> Result<Tensor, Error>
where
    D: DeviceSend,
    T: Scalar,
    Row: M,
    Selected: M,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
{
    let mut caches = call.caches;
    let mut views = call.metadata.views()?.into_iter().skip(1);
    let count = alias(&viewed(&mut views)?, ..)?;
    let operands = operands::<C>(&mut views, call.constants)?;
    let mut input: decoder::Input<'_, C> =
        LanguageInput::new(alias(&call.tokens, ..)?, count, &operands);
    let blocks = blocks(&mut caches)?;
    let slots = (0..N).map(|_| <decoder::Layer>::default()).collect();
    let place = submit::<D, C, T, Selected, _, N>(device, decoder, &mut input, (blocks, slots))?;
    accepted_output(kept::<T, Row, Selected>(
        device,
        place,
        call.metadata.layout().kept,
    ))
}

/// Launches a call whose rows may run with adapters, each layer's projections passed their terms
/// and selections.
fn adapted<D, const C: Config, T, Row, Selected, const N: usize>(
    decoder: &D,
    device: &mut Device,
    call: Call<'_>,
) -> Result<Tensor, Error>
where
    D: DeviceSend,
    T: Scalar,
    Row: M,
    Selected: M,
    decoder::Adapter<C, N, Dram>: 'static,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> [decoder::Layer<Held<'t, C>>; N]:
        TryFrom<Vec<decoder::Layer<Held<'t, C>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer; N], Place<T, Selected>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> D: Module<
            Args<'i, 'a, 's, 'b, C, [decoder::Layer<Held<'t, C>>; N], Place<T, Selected>>,
            Output = (),
        >,
{
    let mut caches = call.caches;
    let mut views = call.metadata.views()?.into_iter().skip(1);
    let count = alias(&viewed(&mut views)?, ..)?;
    let operands = operands::<C>(&mut views, call.constants)?;
    let mut input: decoder::Input<'_, C> =
        LanguageInput::new(alias(&call.tokens, ..)?, count, &operands);
    let blocks = blocks(&mut caches)?;
    let bound = &call.metadata.layout().adapters;
    let place = match adapters::held::<decoder::Adapter<C, N, Dram>>(bound)? {
        None => {
            let slots = (0..N).map(|_| <decoder::Layer>::default()).collect();
            submit::<D, C, T, Selected, _, N>(device, decoder, &mut input, (blocks, slots))?
        }
        Some(held) => {
            let selections = (
                adapters::selected::<decoder::Capacity, Rank<1>>(&mut views)?,
                adapters::selected::<decoder::Capacity, Rank<2>>(&mut views)?,
            );
            let slots = (0..N)
                .map(|at| -> decoder::Layer<Held<'_, C>> {
                    let states = decoder::adapted::<C, N, SLOTS>(held, at, &selections);
                    (Default::default(), states)
                })
                .collect();
            submit::<D, C, T, Selected, _, N>(device, decoder, &mut input, (blocks, slots))?
        }
    };
    accepted_output(kept::<T, Row, Selected>(
        device,
        place,
        call.metadata.layout().kept,
    ))
}

/// Mark host-side result handling as post-accept so callers never roll back live cache writes.
fn accepted_output<T>(result: Result<T, Error>) -> Result<T, Error> {
    result.map_err(|error| Error::AfterAccept(Box::new(error)))
}

/// The outputs of the `count` rows a call returns, which lead `place`.
/// A call keeping no row finishes and retires its output backing before the next call.
fn kept<T: Scalar, Row: M, Selected: M>(
    device: &mut Device,
    place: Place<T, Selected>,
    count: usize,
) -> Result<Tensor, Error> {
    let buffer = place.into_buffer();
    if count == 0 {
        // Wait on the launch's full output before releasing it: an empty view may name no work.
        {
            let ready = buffer.ready();
            block_on(ready)?;
        }
        drop(buffer);
        let empty = HbmBuffer::alloc(device, 0)?;
        return Rows::<T, Row>::new(&empty, 0..0)?.into_tensor::<m![1]>();
    }
    Rows::<T, Row>::new(&buffer, 0..count)?.into_tensor::<m![1]>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    #[test]
    fn output_handling_failure_is_marked_post_accept() {
        let error = accepted_output::<()>(Err(Error::Internal("output mapping failed".into())))
            .unwrap_err();
        assert!(
            matches!(error, Error::AfterAccept(source) if matches!(*source, Error::Internal(_)))
        );
    }

    /// Keeping no row releases the launch envelope even while its empty result remains alive;
    /// useful rows continue to share the envelope until their result is dropped.
    #[test]
    fn empty_outputs_retire_the_launch_backing() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        type Output = m![65536];
        let bytes = 65536 * size_of::<i32>();
        let available = device.memory().usage().available;
        let place = HbmBuffer::alloc(&device, bytes)?.try_into()?;
        let useful = kept::<i32, m![1], Output>(&mut device, place, 1)?;
        assert_eq!(useful.shape(), [1]);
        assert!(available - device.memory().usage().available >= bytes);
        drop(useful);

        let available = device.memory().usage().available;
        const LARGE_BYTES: usize = 8 * 1024 * 1024;
        const LARGE_ROWS: usize = LARGE_BYTES / size_of::<i32>();
        type LargeOutput = Broadcast<{ LARGE_ROWS }>;
        let bytes = LARGE_BYTES;
        let mut backing = HbmBuffer::alloc(&device, bytes)?;
        let place = HbmTensor::<i32, m![1], LargeOutput>::try_from(backing.alias(..)?)?;
        let source_bytes = vec![0x5a; bytes];
        let source = HostBuffer::copy(&source_bytes)?;
        let copy = source
            .to_hbm(&mut device.pdma)
            .output(backing.slice_mut(.., ..)?)
            .submit();
        let empty = kept::<i32, m![1], LargeOutput>(&mut device, place, 0)?;
        assert_eq!(empty.shape(), [0]);
        let mut copy = pin!(copy);
        assert!(matches!(
            copy.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Ok(()))
        ));
        drop(backing);
        assert!(available - device.memory().usage().available < bytes);
        assert_eq!(empty.shape(), [0]);
        Ok(())
    }
}

/// The attention masks of a launch over dimensions `C`.
type MasksOf<const C: Config> = Masks<decoder::Windows<C>>;

/// Places the attention masks of launches over dimensions `C`, waiting on this thread for the copy.
fn masks<const C: Config>(device: &mut Device) -> Result<Constants, Error> {
    Ok(Arc::new(block_on(MasksOf::<C>::new(device))?))
}

/// The launch operands that the first of `views` hold, in the order `Packed::finish` packs them.
fn operands<const C: Config>(
    views: &mut impl Iterator<Item = HbmBuffer>,
    constants: &Constants,
) -> Result<decoder::Operands<C>, Error> {
    let masks = (constants.downcast_ref::<MasksOf<C>>())
        .unwrap_or_else(|| unreachable!("a root holds the masks of its own decoder"));
    let mut next = || viewed(views).map_err(io::Error::other);
    Ok(key_value::Operands {
        batch: key_value::Batch {
            positions: alias(&next()?, ..)?,
            slot: alias(&next()?, ..)?,
        },
        work: decoder::Work::<C>::bind(&mut next, masks)?,
        selected: Selected {
            live: alias(&next()?, ..)?,
            rows: alias(&next()?, ..)?,
        },
        slots: PhantomData,
    })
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
fn submit<'i, 'a, 'b, D, const C: Config, T, Selected, L, const N: usize>(
    device: &mut Device,
    decoder: &D,
    input: &'i mut decoder::Input<'a, C>,
    (blocks, slots): (&'b mut CacheBlocks<KvHeads, Head>, Vec<L>),
) -> Result<Place<T, Selected>, Error>
where
    D: DeviceSend,
    T: Scalar,
    Selected: M,
    [L; N]: TryFrom<Vec<L>> + DeviceSend,
    for<'s> D: Module<Args<'i, 'a, 's, 'b, C, [L; N], Place<T, Selected>>, Output = ()>,
{
    let slots = <[L; N]>::try_from(slots)
        .unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device)?;
    let place = DeviceOutput::alloc(device)?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: decoder::State<'_, C, _, Place<T, Selected>> = &mut places;
    launch(forward, (&mut *device, decoder, (input, state)))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)?;
    Ok(places.1)
}

/// What a launch over dimensions `C` holds: the context its rows are compiled for, one paged cache
/// of `LAYERS` layers' blocks, `ADAPTERS` adapters, and the launch's rows. A batch-invariant launch
/// attends every row as a work item, so it holds the rows its items hold over the whole context.
pub(super) fn limits<const C: Config, const LAYERS: usize, const ADAPTERS: usize>(
    batch_invariant: bool,
) -> Limits {
    Limits {
        window: decoder::Positions::<C>::SIZE,
        rows: match batch_invariant {
            true => decoder::rows::<decoder::Windows<C>>(),
            false => decoder::Capacity::SIZE,
        },
        prompt_slots: (!batch_invariant).then_some(decoder::Sequences::SIZE),
        cache: vec![cache::Spec::Paged {
            layers: (0..LAYERS).collect(),
            block_size: Block::SIZE,
            block_bytes: CacheBlocks::<KvHeads, Head>::BLOCK_BYTES,
            window: cache::Window::Full,
        }],
        adapters: (ADAPTERS > 0).then_some(AdapterLimits {
            slots: ADAPTERS,
            rank: RANK,
        }),
    }
}
