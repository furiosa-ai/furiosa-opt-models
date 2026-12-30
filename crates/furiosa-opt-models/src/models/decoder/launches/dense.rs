//! Decoders that run a call as one launch over one view of every layer's cache blocks.

use super::{Call, Constants, Launches};
use crate::Error;
use crate::checkpoint::{Checkpoint, Load, Staged, Stored, Transfer};
use crate::models::decoder::adapters::{self, Adapter, SLOTS};
use crate::models::decoder::metadata::{Metadata, Packed};
use crate::models::decoder::{AdapterLimits, Kind, Limits, cache};
use crate::models::{submit, viewed};
use crate::tensor::{Rows, Tensor, alias, block_on, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{self, Config, Head, KvHeads, Masks, RANK, Rank};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::{Input as LanguageInput, Selected};
use furiosa_opt_kernels::tensor::cache::Blocks;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::io;
use std::marker::PhantomData;
use std::sync::Arc;

/// A launch's arguments: its input, and its state of layers' slots `L` and outputs `O`.
pub(crate) type Args<'i, 'a, 's, 'b, const C: Config, L, O> = (
    &'i mut decoder::Input<'a, C>,
    decoder::State<'s, C, decoder::Stack<'b, L>, O>,
);

/// How a decoder of dimensions `C` is launched, as the registry chooses it: the kernel of a call
/// without adapters, which it is itself, and the kernel of a call that runs some.
pub(crate) trait Kernels<const C: Config> {
    /// What each layer's projections run with in a call without adapters.
    type Idle: DeviceSend + 'static;
    /// The same weights, launched as projections that add adapters' terms.
    type Adapting;

    fn idle() -> Self::Idle;
    fn adapting(&self) -> &Self::Adapting;
}

/// A layer's slot in a call without adapters.
pub(crate) type Idle<D, const C: Config> = decoder::Layer<<D as Kernels<C>>::Idle>;

/// What each layer's projections of dimensions `C` run with in a call of adapters.
pub(crate) type Held<'t, const C: Config> = decoder::Adapted<'t, C, SLOTS>;

/// What a launch writes of each row it may select, one after another.
pub(crate) trait Kept: DeviceOutput {
    const KIND: Kind;

    /// The leading `count` rows.
    fn rows(self, count: usize) -> Result<Tensor, Error>;
}

impl Kept for decoder::Tokens {
    const KIND: Kind = Kind::Tokens;

    fn rows(self, count: usize) -> Result<Tensor, Error> {
        Rows::<i32, m![1]>::new(&self.into_buffer(), 0..count)?.into_tensor::<m![1]>()
    }
}

impl<const C: Config> Kept for decoder::Values<C> {
    const KIND: Kind = Kind::Hidden;

    fn rows(self, count: usize) -> Result<Tensor, Error> {
        type Row<const C: Config> = m![{ Symbol<decoder::Hidden<C>> }];
        Rows::<bf16, Row<C>>::new(&self.into_buffer(), 0..count)?.into_tensor::<m![1]>()
    }
}

impl Kept for decoder::Scores {
    const KIND: Kind = Kind::Scores;

    fn rows(self, count: usize) -> Result<Tensor, Error> {
        type Row = m![{ Symbol<decoder::Columns> }];
        Rows::<f32, Row>::new(&self.into_buffer(), 0..count)?.into_tensor::<m![1]>()
    }
}

/// The launch of a decoder of dimensions `C` and `N` layers that writes `O` and runs no adapter.
pub(crate) struct Dense<O, const C: Config, const N: usize>(PhantomData<O>);

impl<D, O, const C: Config, const N: usize> Launches<D> for Dense<O, C, N>
where
    D: Kernels<C> + DeviceSend,
    O: Kept,
    [Idle<D, C>; N]: TryFrom<Vec<Idle<D, C>>> + DeviceSend,
    for<'i, 'a, 's, 'b> D: Module<Args<'i, 'a, 's, 'b, C, [Idle<D, C>; N], O>, Output = ()>,
{
    const KIND: Kind = O::KIND;
    const CHIPS: usize =
        <D as Module<Args<'_, '_, '_, '_, C, [Idle<D, C>; N], O>>>::TOPOLOGY.chips as usize;

    fn limits(batch_invariant: bool) -> Limits {
        limits::<C, N, 0>(batch_invariant)
    }

    fn constants(device: &mut Device) -> Result<Constants, Error> {
        masks::<C>(device)
    }

    fn pack(packed: &Packed<'_>, batch_invariant: bool) -> Result<Metadata<host::Dram>, Error> {
        packed.finish::<C>(batch_invariant)
    }

    fn forward(decoder: &D, device: &mut Device, call: Call<'_>) -> Result<Tensor, Error> {
        let slots = (0..N).map(|_| (Default::default(), D::idle())).collect();
        run::<D, O, _, C, N>(decoder, device, call, slots)
    }
}

/// [`Dense`] launches that may also run adapters: every projection of a layer adds the terms of the
/// adapter its row names.
pub(crate) struct Adapted<O, const C: Config, const N: usize>(PhantomData<O>);

impl<D, O, const C: Config, const N: usize> Launches<D> for Adapted<O, C, N>
where
    Dense<O, C, N>: Launches<D>,
    D: Kernels<C, Adapting: DeviceSend>,
    O: Kept,
    decoder::Adapter<C, N, Dram>:
        Transfer<In<Dram> = decoder::Adapter<C, N, Dram>> + Send + Sync + 'static,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<Stored>: Load,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<Staged>: Send + Sync + 'static,
    for<'t> [decoder::Layer<Held<'t, C>>; N]:
        TryFrom<Vec<decoder::Layer<Held<'t, C>>>> + DeviceSend,
    for<'i, 'a, 's, 'b, 't> D::Adapting:
        Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer<Held<'t, C>>; N], O>, Output = ()>,
{
    const KIND: Kind = O::KIND;
    const CHIPS: usize = <Dense<O, C, N> as Launches<D>>::CHIPS;

    fn limits(batch_invariant: bool) -> Limits {
        limits::<C, N, SLOTS>(batch_invariant)
    }

    fn adapter(checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        Adapter::<host::Storage>::stored::<decoder::Adapter<C, N, Dram>>(checkpoint)
    }

    fn constants(device: &mut Device) -> Result<Constants, Error> {
        Dense::<O, C, N>::constants(device)
    }

    fn pack(packed: &Packed<'_>, batch_invariant: bool) -> Result<Metadata<host::Dram>, Error> {
        for adapter in packed.adapters() {
            adapter.of::<decoder::Adapter<C, N, Dram>>()?;
        }
        Dense::<O, C, N>::pack(packed, batch_invariant)
    }

    /// A call that names no adapter runs the kernel without their terms.
    fn forward(decoder: &D, device: &mut Device, call: Call<'_>) -> Result<Tensor, Error> {
        let bound = &call.metadata.layout().adapters;
        let Some(held) = adapters::held::<decoder::Adapter<C, N, Dram>>(bound)? else {
            return Dense::<O, C, N>::forward(decoder, device, call);
        };
        // The slots' selections, one for each rank width, follow every other array.
        let views = call.metadata.views()?;
        let others = views.len() - 2 * SLOTS;
        let mut views = views.into_iter().skip(others);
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
        run::<D::Adapting, O, _, C, N>(decoder.adapting(), device, call, slots)
    }
}

/// Runs `call` as one launch of `decoder`, whose layers' slots are `slots`, and returns its kept rows
/// once the device accepted the launch.
fn run<D, O, L, const C: Config, const N: usize>(
    decoder: &D,
    device: &mut Device,
    mut call: Call<'_>,
    slots: Vec<L>,
) -> Result<Tensor, Error>
where
    D: DeviceSend,
    O: Kept,
    [L; N]: TryFrom<Vec<L>> + DeviceSend,
    for<'i, 'a, 's, 'b> D: Module<Args<'i, 'a, 's, 'b, C, [L; N], O>, Output = ()>,
{
    let mut views = call.metadata.views()?.into_iter().skip(1);
    let count = alias(&viewed(&mut views)?, ..)?;
    let operands = operands::<C>(&mut views, call.constants)?;
    let mut input: decoder::Input<'_, C> =
        LanguageInput::new(alias(&call.tokens[0], ..)?, count, &operands);
    let [cache] = call.caches();
    let blocks = cache.blocks_mut(Blocks::<KvHeads, Head>::from_buffers)?;
    let slots = <[L; N]>::try_from(slots)
        .unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let (hidden, kept) = (DeviceOutput::alloc(device)?, DeviceOutput::alloc(device)?);
    let mut places = (((hidden, (blocks, slots)), ()), kept);
    let state: decoder::State<'_, C, _, O> = &mut places;
    submit(device, decoder, (&mut input, state), &mut ())?;
    places.1.rows(call.metadata.layout().kept)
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

/// What a launch over dimensions `C` holds: the context its rows are compiled for, one paged cache
/// of `LAYERS` layers' blocks, `ADAPTERS` adapters, and the launch's rows. A batch-invariant launch
/// attends every row as a work item, so it holds the rows its items hold over the whole context.
pub(in crate::models::decoder) fn limits<
    const C: Config,
    const LAYERS: usize,
    const ADAPTERS: usize,
>(
    batch_invariant: bool,
) -> Limits {
    Limits {
        window: decoder::Positions::<C>::SIZE,
        rows: match batch_invariant {
            true => decoder::rows::<decoder::Windows<C>>(),
            false => decoder::Capacity::SIZE,
        },
        prompt_slots: (!batch_invariant).then_some(decoder::Sequences::SIZE),
        cache: vec![cache::Spec::paged(
            (0..LAYERS).collect(),
            Blocks::<KvHeads, Head>::BLOCK_BYTES,
            cache::Window::Full,
        )],
        adapters: (ADAPTERS > 0).then_some(AdapterLimits {
            slots: ADAPTERS,
            rank: RANK,
        }),
    }
}
