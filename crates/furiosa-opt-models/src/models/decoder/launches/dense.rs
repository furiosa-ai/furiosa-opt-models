//! Decoders that run a call as one launch over one view of every layer's cache blocks.

use super::{Call, Check, Entry};
use crate::Error;
use crate::checkpoint::{Load, Transfer};
use crate::models::decoder::adapters::{Adapter, SLOTS};
use crate::models::decoder::metadata::Metadata;
use crate::models::decoder::{AdapterLimits, Kind, Limits, cache};
use crate::models::{Constants, WeightOps, submit, typed};
use crate::registry::Candidate;
use crate::tensor::{Dtype, Rows, Tensor, alias, block_on, host};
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
type Args<'i, 'a, 's, 'b, const C: Config, L, O> = (
    &'i mut decoder::Input<'a, C>,
    decoder::State<'s, C, decoder::Stack<'b, L>, O>,
);

/// What each layer's projections of dimensions `C` run with in a call of adapters.
type Held<'t, const C: Config> = decoder::Adapted<'t, C, SLOTS>;

/// A decoder whose weights another kernel launches for the calls that run adapters, as the registry
/// chooses it.
pub(crate) trait Adapting {
    type Adapted;

    fn adapting(&self) -> &Self::Adapted;
}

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

impl Entry {
    /// A decoder of dimensions `C` and `N` layers: the kernel `D` runs a call as a launch that writes
    /// `O`.
    pub(crate) const fn dense<D, O, const C: Config, const N: usize>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
        <D as Transfer>::In<host::Storage>: Load + 'static,
        <D as Transfer>::In<host::Dram>: Send + Sync + 'static,
        Masks<decoder::Windows<C>>: Send + Sync + 'static,
        O: Kept,
        [decoder::Layer<()>; N]: DeviceSend,
        for<'i, 'a, 's, 'b> D:
            Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer<()>; N], O>, Output = ()>,
    {
        Self {
            candidate: Candidate {
                architecture,
                size,
                chips: <D as Module<Args<C, [decoder::Layer<()>; N], O>>>::TOPOLOGY.chips as usize,
                scope: "",
                check,
            },
            kind: O::KIND,
            kv_cache: Dtype::Bf16,
            limits: limits::<C, N, 0>,
            adapter: None,
            pack: |packed, batch_invariant| packed.finish::<C>(batch_invariant),
            ops: const { &WeightOps::tree::<D, Masks<decoder::Windows<C>>>() },
            forward: |weights, device, call| {
                let (decoder, masks) = typed::<Placed<D, C>>(weights);
                run::<D, O, _, C, N>(decoder, masks, device, call, |_| Default::default())
            },
        }
    }

    /// [`Entry::dense`] whose calls may also run adapters: every projection of a layer adds the terms of
    /// the adapter its row names, in the kernel `D` gives for them.
    pub(crate) const fn adapted<D, O, const C: Config, const N: usize>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
        <D as Transfer>::In<host::Storage>: Load + 'static,
        <D as Transfer>::In<host::Dram>: Send + Sync + 'static,
        Masks<decoder::Windows<C>>: Send + Sync + 'static,
        D: Adapting<Adapted: DeviceSend>,
        O: Kept,
        [decoder::Layer<()>; N]: DeviceSend,
        for<'i, 'a, 's, 'b> D:
            Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer<()>; N], O>, Output = ()>,
        for<'t> [decoder::Layer<Held<'t, C>>; N]: DeviceSend,
        for<'i, 'a, 's, 'b, 't> D::Adapted:
            Module<Args<'i, 'a, 's, 'b, C, [decoder::Layer<Held<'t, C>>; N], O>, Output = ()>,
        decoder::Adapter<C, N, Dram>:
            Transfer<In<Dram> = decoder::Adapter<C, N, Dram>> + Send + Sync + 'static,
        <decoder::Adapter<C, N, Dram> as Transfer>::In<host::Storage>: Load,
        <decoder::Adapter<C, N, Dram> as Transfer>::In<host::Dram>: Send + Sync + 'static,
    {
        Self {
            limits: limits::<C, N, SLOTS>,
            adapter: Some(Adapter::<host::Storage>::stored::<decoder::Adapter<C, N, Dram>>),
            pack: |packed, batch_invariant| {
                for adapter in packed.adapters() {
                    adapter.of::<decoder::Adapter<C, N, Dram>>()?;
                }
                packed.finish::<C>(batch_invariant)
            },
            forward: |weights, device, call| {
                let (decoder, masks) = typed::<Placed<D, C>>(weights);
                let bound = &call.metadata.layout().adapters;
                let Some(held) = Adapter::held::<decoder::Adapter<C, N, Dram>>(bound)? else {
                    return run::<D, O, _, C, N>(decoder, masks, device, call, |_| {
                        Default::default()
                    });
                };
                // The slots' selections, one for each rank width, follow every other array.
                let views = call.metadata.views()?;
                let others = views.len() - 2 * SLOTS;
                let mut views = views.into_iter().skip(others);
                let selections = (
                    Adapter::selected::<decoder::Capacity, Rank<1>>(&mut views)?,
                    Adapter::selected::<decoder::Capacity, Rank<2>>(&mut views)?,
                );
                let slot = |at| -> decoder::Layer<Held<'_, C>> {
                    let states = decoder::adapted::<C, N, SLOTS>(held, at, &selections);
                    (Default::default(), states)
                };
                run::<D::Adapted, O, _, C, N>(decoder.adapting(), masks, device, call, slot)
            },
            ..Self::dense::<D, O, C, N>(architecture, size, check)
        }
    }
}

/// Runs `call` as one launch of `decoder`, whose layers' slots `slot` makes, and returns its kept rows
/// once the device accepted the launch.
fn run<D, O, L, const C: Config, const N: usize>(
    decoder: &D,
    masks: &Masks<decoder::Windows<C>>,
    device: &mut Device,
    mut call: Call<'_>,
    slot: impl FnMut(usize) -> L,
) -> Result<Tensor, Error>
where
    D: DeviceSend,
    O: Kept,
    [L; N]: DeviceSend,
    for<'i, 'a, 's, 'b> D: Module<Args<'i, 'a, 's, 'b, C, [L; N], O>, Output = ()>,
{
    let mut views = call.metadata.views()?.into_iter().skip(1);
    let count = alias(&Metadata::next_view(&mut views)?, ..)?;
    let operands = operands::<C>(&mut views, masks)?;
    let mut input: decoder::Input<'_, C> =
        LanguageInput::new(alias(&call.tokens[0], ..)?, count, &operands);
    let [cache] = call.caches();
    let blocks = cache.blocks_mut(Blocks::<KvHeads, Head>::from_buffers)?;
    let slots: [L; N] = std::array::from_fn(slot);
    let (hidden, kept) = (DeviceOutput::alloc(device)?, DeviceOutput::alloc(device)?);
    let mut places = (((hidden, (blocks, slots)), ()), kept);
    let state: decoder::State<'_, C, _, O> = &mut places;
    submit(device, decoder, (&mut input, state), &mut ())?;
    places.1.rows(call.metadata.layout().kept)
}

/// A decoder on a device beside the attention masks of its launches over dimensions `C`.
type Placed<D, const C: Config> = (D, Arc<Masks<decoder::Windows<C>>>);

/// Waits on this thread for the copy of the masks.
impl<W: AxisName> Constants for Masks<W>
where
    Self: Send + Sync + 'static,
{
    fn place(device: &mut Device) -> Result<Self, Error> {
        Ok(block_on(Self::new(device))?)
    }
}

/// The launch operands that the first of `views` hold, in the order `Packed::finish` packs them.
fn operands<const C: Config>(
    views: &mut impl Iterator<Item = HbmBuffer>,
    masks: &Masks<decoder::Windows<C>>,
) -> Result<decoder::Operands<C>, Error> {
    let mut next = || Metadata::next_view(views).map_err(io::Error::other);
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
