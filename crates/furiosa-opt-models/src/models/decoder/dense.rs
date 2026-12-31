//! Decoders that run each part of a call as one launch over one view of every layer's cache blocks.

use super::adapters::{Adapter, SLOTS};
use super::metadata::Metadata;
use super::{AdapterLimits, Cache, Check, Entry, Kind, Limits, Program, cache};
use crate::Error;
use crate::checkpoint::{Load, Transfer};
use crate::models::packed::ArrayPack;
use crate::models::{Constants, parameters, submit, typed};
use crate::tensor::{Dtype, Tensor, alias, block_on, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{self, Config, Head, KvHeads, Masks, RANK, Rank};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::Selected;
use furiosa_opt_kernels::tensor::cache::Blocks;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::io;
use std::marker::PhantomData;
use std::sync::Arc;

/// A launch's arguments: its input, and its state of layers' slots `L` and outputs `O`.
type Args<'i, 'a, 's, 'b, const C: Config, L, O> = (
    &'i mut decoder::Input<&'a decoder::Operands<C>>,
    decoder::State<'s, C, decoder::Stack<'b, L>, O>,
);

/// What each layer's projections of dimensions `C` run with in a launch of adapters.
type Held<'t, const C: Config> = decoder::Adapted<'t, C, SLOTS>;

/// A decoder whose parameters another kernel launches for the parts that run adapters, as the
/// registry chooses it.
pub(crate) trait Adapting {
    type Adapted;

    fn adapting(&self) -> &Self::Adapted;
}

/// What a launch writes of each row it may select, one after another.
pub(crate) trait Kept: DeviceOutput {
    const KIND: Kind;

    /// A row holds these values.
    type Element: Scalar;
    /// In this order.
    type Row: M;

    fn into_buffer(self) -> HbmBuffer;
}

impl Kept for decoder::Tokens {
    const KIND: Kind = Kind::Tokens;

    type Element = i32;
    type Row = m![1];

    fn into_buffer(self) -> HbmBuffer {
        self.into_buffer()
    }
}

impl<const C: Config> Kept for decoder::Values<C> {
    const KIND: Kind = Kind::Hidden;

    type Element = bf16;
    type Row = m![{ Symbol<decoder::Hidden<C>> }];

    fn into_buffer(self) -> HbmBuffer {
        self.into_buffer()
    }
}

impl Kept for decoder::Scores {
    const KIND: Kind = Kind::Scores;

    type Element = f32;
    type Row = m![{ Symbol<decoder::Columns> }];

    fn into_buffer(self) -> HbmBuffer {
        self.into_buffer()
    }
}

impl Entry {
    /// A decoder of dimensions `C` and `N` layers: the kernel `D` runs a part of a call as a launch that
    /// writes `O`.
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
            architecture,
            size,
            chips: <D as Module<Args<C, [decoder::Layer<()>; N], O>>>::TOPOLOGY.chips as usize,
            scope: "",
            check,
            program: Program {
                kind: O::KIND,
                kv_cache: Dtype::Bf16,
                limits: limits::<C, N, 0>,
                adapter: None,
                pack: |packed, batch_invariant| Ok(vec![packed.finish::<C>(batch_invariant)?]),
                ops: const { &parameters::Ops::tree::<D, Masks<decoder::Windows<C>>>() },
                forward: |parameters, device, ids, metadata, caches| {
                    let (decoder, masks) = typed::<Placed<D, C>>(parameters);
                    run::<O, C>(
                        masks,
                        device,
                        ids,
                        metadata,
                        caches,
                        |device, input, blocks, _, _| {
                            start::<D, O, _, C, N>(decoder, device, input, blocks, |_| {
                                Default::default()
                            })
                        },
                    )
                },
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
        let dense = Self::dense::<D, O, C, N>(architecture, size, check);
        Self {
            program: Program {
                limits: limits::<C, N, SLOTS>,
                adapter: Some(Adapter::<host::Storage>::stored::<decoder::Adapter<C, N, Dram>>),
                pack: |packed, batch_invariant| {
                    for adapter in packed.adapters() {
                        adapter.of::<decoder::Adapter<C, N, Dram>>()?;
                    }
                    Ok(vec![packed.finish::<C>(batch_invariant)?])
                },
                forward: |parameters, device, ids, metadata, caches| {
                    let (decoder, masks) = typed::<Placed<D, C>>(parameters);
                    run::<O, C>(
                        masks,
                        device,
                        ids,
                        metadata,
                        caches,
                        |device, input, blocks, adapters, mut views| {
                            let Some(held) =
                                Adapter::held::<decoder::Adapter<C, N, Dram>>(adapters)?
                            else {
                                return start::<D, O, _, C, N>(
                                    decoder,
                                    device,
                                    input,
                                    blocks,
                                    |_| Default::default(),
                                );
                            };
                            // The slots' selections, one for each rank width, follow every other
                            // array.
                            let selections = (
                                Adapter::selected::<decoder::Capacity, Rank<1>>(&mut views)?,
                                Adapter::selected::<decoder::Capacity, Rank<2>>(&mut views)?,
                            );
                            let slot = |at| -> decoder::Layer<Held<'_, C>> {
                                let states = decoder::adapted::<C, N, SLOTS>(held, at, &selections);
                                (Default::default(), states)
                            };
                            start::<D::Adapted, O, _, C, N>(
                                decoder.adapting(),
                                device,
                                input,
                                blocks,
                                slot,
                            )
                        },
                    )
                },
                ..dense.program
            },
            ..dense
        }
    }
}

/// Runs each launch of the call of `metadata` by `launch`, over its input, the cache's blocks, its
/// adapters and the views of its arrays past the input's, and returns the kept rows.
fn run<O: Kept, const C: Config>(
    masks: &Masks<decoder::Windows<C>>,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
    mut launch: impl FnMut(
        &mut Device,
        &mut decoder::Input<&'_ decoder::Operands<C>>,
        &mut Blocks<KvHeads, Head>,
        &[Adapter],
        &mut dyn Iterator<Item = HbmBuffer>,
    ) -> Result<O, Error>,
) -> Result<Tensor, Error> {
    let [cache] = caches else {
        unreachable!("a packed call holds the caches its limits list")
    };
    // SAFETY: the metadata of a call holds no block ID outside its cache.
    let blocks =
        cache.blocks_mut(|layers| unsafe { Blocks::<KvHeads, Head>::from_buffers(layers) })?;
    metadata.run::<O::Element, O::Row>(device, ids, |device, tokens, adapters, mut views| {
        let live = alias(&ArrayPack::next_view(&mut views)?, ..)?;
        let operands = operands::<C>(&mut views, masks)?;
        let mut input = decoder::Input {
            tokens: alias(tokens, ..)?,
            live,
            attention: &operands,
        };
        Ok(launch(device, &mut input, blocks, adapters, views)?.into_buffer())
    })
}

/// Launches `decoder` over `input` and the cache's `blocks`, its layers' slots made by `slot`, and
/// returns what it writes of the rows it selects.
fn start<D, O, L, const C: Config, const N: usize>(
    decoder: &D,
    device: &mut Device,
    input: &mut decoder::Input<&'_ decoder::Operands<C>>,
    blocks: &mut Blocks<KvHeads, Head>,
    slot: impl FnMut(usize) -> L,
) -> Result<O, Error>
where
    D: DeviceSend,
    O: Kept,
    [L; N]: DeviceSend,
    for<'i, 'a, 's, 'b> D: Module<Args<'i, 'a, 's, 'b, C, [L; N], O>, Output = ()>,
{
    let slots: [L; N] = std::array::from_fn(slot);
    let (hidden, kept) = (DeviceOutput::alloc(device)?, DeviceOutput::alloc(device)?);
    let mut places = (((hidden, (blocks, slots)), ()), kept);
    let state: decoder::State<'_, C, _, O> = &mut places;
    submit(device, decoder, (input, state), &mut ())?;
    Ok(places.1)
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
    let mut next = || ArrayPack::next_view(views).map_err(io::Error::other);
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
