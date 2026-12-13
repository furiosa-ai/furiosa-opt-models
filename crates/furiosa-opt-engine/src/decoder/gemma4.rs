//! Gemma 4's batched text root: prepare both cache groups, run the shared body over all rows, then
//! read only the rows each request keeps through the softcapped vocabulary head.

use super::{Batch, CacheSpec, Group, Kind, Layers, Limits, Model, Output, Pool, Rows, Table};
use crate::{AsyncModule, Checkpoint, Function, Load, LoadError, forward};
use furiosa_opt_models::load::Context;
use furiosa_opt_models::models::decoder::attention::gemma4::{self, full, sliding};
use furiosa_opt_models::models::decoder::{Attention as AttentionGroup, Shape};
use furiosa_opt_models::models::{Family, Implements};
use furiosa_opt_models::modules::attention::key_value;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::ops::attention::gqa::Cache;
use furiosa_opt_models::ops::index::scatter::Store;
use furiosa_opt_models::ops::index::table::{BlockIndex, Derive};
use furiosa_opt_models::ops::index::{copy, gather};
use furiosa_opt_models::tensor::axis;
use furiosa_opt_models::tensor::cache::{Block, Blocks};
use furiosa_opt_models::tensor::live::Live;
use furiosa_opt_models::tensor::memory::{Hbm, alias};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_models::{Branch, Module};
use furiosa_opt_models::{Interleave, PerGroup, Then};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::{convert::Infallible, io, marker::PhantomData};

type CallRows = axis::Rows<64>;
const SLIDING_GROUPS: usize = 5;
type First = sliding::Group;
type Second = full::Group;
type FirstHeads = <First as AttentionGroup>::Heads;
type FirstHead = <First as AttentionGroup>::Head;
type FirstGroups = <First as AttentionGroup>::Groups;
type FirstWindows = <First as AttentionGroup>::Windows;
type FirstRotated = <First as AttentionGroup>::Rotated;
type SecondHeads = <Second as AttentionGroup>::Heads;
type SecondHead = <Second as AttentionGroup>::Head;
type SecondGroups = <Second as AttentionGroup>::Groups;
type SecondWindows = <Second as AttentionGroup>::Windows;
type SecondRotated = <Second as AttentionGroup>::Rotated;
type FirstBlocks = Blocks<FirstHeads, FirstHead>;
type SecondBlocks = Blocks<SecondHeads, SecondHead>;
type FirstPaging =
    key_value::Paging<FirstHeads, FirstHead, CallRows, FirstWindows, bf16, Hbm, Chip, FirstRotated>;
type SecondPaging = key_value::Paging<
    SecondHeads,
    SecondHead,
    CallRows,
    SecondWindows,
    bf16,
    Hbm,
    Chip,
    SecondRotated,
>;
type FirstPreparation = key_value::Preparation<CallRows, FirstPaging, Chip, Hbm>;
type SecondPreparation = key_value::Preparation<CallRows, SecondPaging, Chip, Hbm>;
type TokenRows = m![1];
type Hidden = <gemma4::Sizes as Shape>::Hidden;

/// The flat block table capacities of one pair of attention groups.
#[derive(Clone, Debug)]
struct Tables<R, W>(PhantomData<fn() -> (R, W)>);

impl<R: AxisName, W: AxisName> AxisName for Tables<R, W> {
    const NAME: Ident = Ident::new("Tables");
    const SIZE: usize = R::SIZE * W::SIZE * BlockIndex::SIZE;
}

/// The text model plus the two load-bound paged contexts for its sliding and full layers.
pub struct Gemma4 {
    model: gemma4::ForCausalLM,
    config: gemma4::Config,
    first: FirstPreparation,
    second: SecondPreparation,
}

type FirstHistory = key_value::History<CallRows, Tables<CallRows, FirstWindows>, CallRows>;
type SecondHistory = key_value::History<CallRows, Tables<CallRows, SecondWindows>, CallRows>;
type CallContext<R, W> = furiosa_opt_models::modules::attention::Context<
    furiosa_opt_models::ops::rotary::Rotation<R, Chip, CallRows>,
    HbmTensor<i32, Chip, m![CallRows]>,
    furiosa_opt_models::ops::attention::gqa::Pages<CallRows, W>,
>;
type FirstContext = CallContext<FirstRotated, FirstWindows>;
type SecondContext = CallContext<SecondRotated, SecondWindows>;

/// Runtime-allocated HBM return slots for one attention context.
type PreparedRows<R, W> = (
    HbmTensor<bf16, Chip, m![CallRows, R]>,
    HbmTensor<bf16, Chip, m![CallRows, R]>,
    HbmTensor<i32, Chip, m![CallRows]>,
    HbmTensor<i32, Chip, m![CallRows, W, BlockIndex]>,
    HbmTensor<i32, Chip, m![W, CallRows]>,
    HbmTensor<f32, Chip, m![CallRows, W, Cache]>,
    Value<Chip>,
);

/// Prepare on the device and return IO-backed operands for rolled layer selection.
#[derive(DeviceSend)]
struct Prepare<P, R, W> {
    module: P,
    shape: PhantomData<fn() -> (R, W)>,
}

impl<'i, 'h, 's, P, R: AxisName, W: AxisName, C>
    Module<(&'i Value<Chip>, &'h mut C), (), &'s mut ()> for Prepare<P, R, W>
where
    P: Module<(Live<(), CallRows>, &'h mut C), (), &'s mut (), Output = CallContext<R, W>>,
{
    type Output = PreparedRows<R, W>;

    fn forward(
        &self,
        device: &mut Device,
        (): (),
        state: &'s mut (),
        (count, history): (&'i Value<Chip>, &'h mut C),
    ) -> Self::Output {
        let context = self
            .module
            .forward(device, (), state, (Live::read(count), history));
        (
            context.positions.low,
            context.positions.high,
            context.write,
            context.read.table,
            context.read.lengths,
            context.read.bias,
            context.read.rest,
        )
    }
}

/// Reassemble descriptors only; all returned tensors stay in device memory.
fn context<R: AxisName, W: AxisName>(
    (low, high, write, table, lengths, bias, rest): PreparedRows<R, W>,
) -> CallContext<R, W> {
    furiosa_opt_models::modules::attention::Context {
        positions: furiosa_opt_models::ops::rotary::Rotation { low, high },
        write,
        read: furiosa_opt_models::ops::attention::gqa::Pages {
            table,
            lengths,
            bias,
            rest,
        },
    }
}

/// Derives this call's live rows inside the function entry that binds its count.
#[derive(DeviceSend)]
struct LiveBound<M>(M);

impl<'i, 'f, 's, M, First, Second, S, O>
    Module<
        (
            &'i gemma4::OverrideInput<'i, CallRows, Hidden>,
            &'i Value<Chip>,
        ),
        (&'f First, &'s Second),
        S,
    > for LiveBound<M>
where
    M: for<'l> Module<
            (
                &'i gemma4::OverrideInput<'i, CallRows, Hidden>,
                Live<(), CallRows>,
            ),
            (
                (&'l First, &'l Live<(), CallRows>),
                (&'l Second, &'l Live<(), CallRows>),
            ),
            S,
            Output = O,
        >,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (&'f First, &'s Second),
        state: S,
        (input, count): (
            &'i gemma4::OverrideInput<'i, CallRows, Hidden>,
            &'i Value<Chip>,
        ),
    ) -> Self::Output {
        let live = Live::<(), CallRows>::read(count);
        self.0.forward(
            device,
            ((first, &live), (second, &live)),
            state,
            (input, live),
        )
    }
}

impl<'a> Load<&'a Checkpoint> for Gemma4 {
    fn load(context: &mut Context<'_>, source: &'a Checkpoint) -> Result<Self, LoadError> {
        let config = <gemma4::Config>::parse(source.config()).map_err(gemma4::config_load_error)?;
        let (first_frequencies, second_frequencies) = config.rotary.clone();
        let (first_window, second_window) = (config.window, config.positions);
        context.checkpoint(source, |cx| {
            for ignored in [
                "model.vision_embedder",
                "model.embed_vision",
                "model.embed_audio",
            ] {
                cx.ignore(ignored);
            }
            let model = gemma4::ForCausalLM::load(cx, source)?;
            let first = cx.field("first", "", |cx| {
                Ok(FirstPreparation {
                    derive: Derive::load(cx, source)?,
                    geometry: Load::load(cx, (&first_frequencies, first_window))?,
                })
            })?;
            let second = cx.field("second", "", |cx| {
                Ok(SecondPreparation {
                    derive: Derive::load(cx, source)?,
                    geometry: Load::load(cx, (&second_frequencies, second_window))?,
                })
            })?;
            Ok(Self {
                model,
                config,
                first,
                second,
            })
        })
    }
}

impl Implements for Gemma4 {
    const SIZE: &'static str = "12B";
    const CLASS: furiosa_opt_models::models::Class = furiosa_opt_models::models::Class {
        family: "gemma4",
        name: "ForCausalLM",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        <gemma4::ForCausalLM as Implements>::scope(source)
    }
}

impl Model for Gemma4 {
    const OUTPUT: Output = Output::Tokens;
    const EMBEDDING_WIDTH: Option<usize> = Some(Hidden::SIZE);
    type Output = Rows<i32, TokenRows>;
    type Layers = ([FirstBlocks; gemma4::SLIDING], [SecondBlocks; gemma4::FULL]);
    type Adapter = Infallible;

    fn limits(tiling: Tiling) -> Limits {
        model_limits(
            SecondWindows::SIZE * Cache::SIZE,
            (FirstWindows::SIZE - 1) * Cache::SIZE,
            tiling,
        )
    }

    fn config_limits(source: &Checkpoint, tiling: Tiling) -> Result<Limits, LoadError> {
        let config = <gemma4::Config>::parse(source.config()).map_err(gemma4::config_load_error)?;
        Ok(model_limits(config.positions, config.window, tiling))
    }

    fn loaded_limits(&self, tiling: Tiling) -> Limits {
        model_limits(self.config.positions, self.config.window, tiling)
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        if storage.len() != gemma4::SLIDING + gemma4::FULL {
            return Err(io::Error::other(
                "a cache of the decoder's spec holds each Gemma 4 layer",
            ));
        }
        let first = (0..gemma4::SLIDING)
            .map(|index| {
                let stored = index % SLIDING_GROUPS * gemma4::FULL + index / SLIDING_GROUPS;
                FirstBlocks::from_buffers([storage[stored].alias(..).map_err(io::Error::other)?])
            })
            .collect::<io::Result<Vec<_>>>()?;
        let second = storage[gemma4::SLIDING..]
            .iter()
            .map(|layer| SecondBlocks::from_buffers([layer.alias(..).map_err(io::Error::other)?]))
            .collect::<io::Result<Vec<_>>>()?;
        Ok((
            first
                .try_into()
                .unwrap_or_else(|_| unreachable!("the sliding group has its compiled layer count")),
            second
                .try_into()
                .unwrap_or_else(|_| unreachable!("the full group has its compiled layer count")),
        ))
    }

    async fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Infallible>,
        _tiling: Tiling,
    ) -> io::Result<Self::Output> {
        let mut groups = Vec::with_capacity(SLIDING_GROUPS);
        for group in 0..SLIDING_GROUPS {
            let (staged, _) = batch
                .stage_pair_at::<
                    CallRows,
                    Tables<CallRows, FirstWindows>,
                    Tables<CallRows, SecondWindows>,
                    Chip,
                >(device, &[], Table::Blocks, Table::Blocks, group, SLIDING_GROUPS)
                .await?;
            groups.push(staged);
        }
        let staged = groups.remove(0);
        let zeroed_payload = HostTensor::<bf16, m![CallRows, Hidden]>::zero();
        let override_payload = zeroed_payload
            .to_hbm::<Chip, m![CallRows, Hidden]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_buffer();
        let row_bytes = Hidden::SIZE
            .checked_mul(size_of::<bf16>())
            .ok_or_else(|| io::Error::other("override row size overflows"))?;
        let mut sources = Vec::with_capacity(staged.overrides.len());
        let mut targets = Vec::with_capacity(staged.overrides.len());
        for replacement in &staged.overrides {
            if replacement.width() != Hidden::SIZE
                || !replacement.rows().size().is_multiple_of(row_bytes)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "media replacement is not whole rows of the Gemma hidden width",
                ));
            }
            let rows = replacement.rows().size() / row_bytes;
            let stop = replacement
                .offset()
                .checked_add(rows)
                .filter(|&stop| stop <= CallRows::SIZE)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "media replacement exceeds the call rows",
                    )
                })?;
            let start_bytes = replacement
                .offset()
                .checked_mul(row_bytes)
                .ok_or_else(|| io::Error::other("override target offset overflows"))?;
            let stop_bytes = stop
                .checked_mul(row_bytes)
                .ok_or_else(|| io::Error::other("override target extent overflows"))?;
            let source = replacement.rows().alias(..).map_err(io::Error::other)?;
            let mut target = override_payload
                .alias(start_bytes..stop_bytes)
                .map_err(io::Error::other)?;
            sources.push(source);
            targets.push(target);
        }
        if !sources.is_empty() {
            copy(device, sources.iter().zip(targets.iter_mut()))?;
        }
        let (first_history, second_history) = staged.histories;
        let mut first_caches: [((), FirstHistory); SLIDING_GROUPS] = std::iter::once(first_history)
            .chain(groups.into_iter().map(|group| group.histories.0))
            .map(|history| ((), history))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| unreachable!("one history per sliding scheduler group"));
        let first_prepare = Prepare::<_, FirstRotated, FirstWindows> {
            module: &self.first,
            shape: PhantomData,
        };
        let mut first_contexts = Vec::with_capacity(SLIDING_GROUPS);
        for history in &mut first_caches {
            let rows = Function::new(&first_prepare, forward)
                .forward(device, (), &mut (), (&staged.count, history))
                .await?;
            first_contexts.push(context(rows));
        }
        let first_contexts: [FirstContext; SLIDING_GROUPS] = first_contexts
            .try_into()
            .unwrap_or_else(|_| unreachable!("one context per sliding scheduler group"));
        let mut second_cache: ((), SecondHistory) = ((), second_history);
        let second_prepare = Prepare::<_, SecondRotated, SecondWindows> {
            module: &self.second,
            shape: PhantomData,
        };
        let second_context: SecondContext = context(
            Function::new(&second_prepare, forward)
                .forward(device, (), &mut (), (&staged.count, &mut second_cache))
                .await?,
        );
        let token_ids =
            furiosa_opt_models::ops::embedding::Ids::<CallRows>::try_from(staged.tokens)
                .map_err(io::Error::other)?;
        // SAFETY: `Batch::new` validates nonempty, disjoint target ranges within the call's
        // appended rows. The staged descriptor has one active bit per target row; each active
        // payload row was copied to the same row offset in this fixed 64-row buffer.
        let override_input = unsafe {
            gemma4::OverrideInput::<CallRows, Hidden>::new(
                token_ids,
                staged.override_descriptors,
                &override_payload,
            )
        }?;
        let first_slots: [LayerState<'_, FirstBlocks>; gemma4::SLIDING] =
            layers.0.each_mut().map(|blocks| {
                let attention = (qkv_state(), blocks, ());
                let mlp = mlp_state();
                (((attention, ()), (mlp, ())), ())
            });
        let second_slots: [LayerState<'_, SecondBlocks>; gemma4::FULL] =
            layers.1.each_mut().map(|blocks| {
                let attention = (qkv_state(), blocks, ());
                let mlp = mlp_state();
                (((attention, ()), (mlp, ())), ())
            });
        let store = Store;
        let normalized = &self.model.model.0;
        let backbone = &normalized.0;
        let grouped_backbone = furiosa_opt_models::modules::language::Backbone {
            embedding: &backbone.embedding,
            body: Interleave::<_, { gemma4::ORDER }> {
                layers: (PerGroup(&backbone.body.layers.0), &backbone.body.layers.1),
            },
        };
        let grouped_model = Then(&grouped_backbone, &normalized.1);
        let body = Then(&grouped_model, &store);
        let contexts = (&first_contexts, &second_context);
        let module = LiveBound(body);
        let mut hidden: HbmTensor<bf16, Chip, m![CallRows, Hidden]> =
            DeviceOutput::alloc(device).map_err(io::Error::other)?;
        let mut state = ((((), (first_slots, second_slots)), ()), hidden);
        Function::new(&module, forward)
            .forward(
                device,
                contexts,
                &mut state,
                (&override_input, &staged.count),
            )
            .await?;
        let hidden = state.1.into_buffer();
        let kept = batch.kept();
        if kept.is_empty() {
            return Rows::new(&hidden, 0..0);
        }
        let kept_count = kept.len();
        let row_bytes = size_of::<bf16>() * Hidden::SIZE;
        let storage: gather::RowStorage<Hidden, bf16> = kept
            .iter()
            .map(|&row| alias(&hidden, row * row_bytes..(row + 1) * row_bytes))
            .collect::<io::Result<_>>()?;
        let mut rows = gather::Rows::<bf16, Hidden, CallRows>::new(device, &storage).await?;
        let tokens = Function::new(&self.model.lm_head, forward)
            .forward(device, (), &mut (), &mut rows)
            .await?;
        Rows::new(&tokens.into_buffer(), 0..kept_count)
    }
}

fn model_limits(positions: usize, window: usize, tiling: Tiling) -> Limits {
    Limits {
        window: positions,
        rows: CallRows::SIZE,
        prompt_slots: match tiling {
            Tiling::Fixed => None,
            Tiling::Adaptive => Some(CallRows::SIZE),
        },
        cache: CacheSpec {
            pools: vec![
                Pool {
                    block: Block::SIZE,
                    bytes: FirstBlocks::BLOCK_STRIDE as usize,
                },
                Pool {
                    block: Block::SIZE,
                    bytes: SecondBlocks::BLOCK_STRIDE as usize,
                },
            ],
            groups: scheduled_layer_groups()
                .into_iter()
                .enumerate()
                .map(|(index, layers)| Group {
                    pool: usize::from(index == SLIDING_GROUPS),
                    layers: Layers::Listed(layers),
                    kind: Kind::Paged,
                    window: (index < SLIDING_GROUPS).then_some(window),
                })
                .collect(),
        },
        adapters: 0,
    }
}

fn layer_groups() -> (Vec<usize>, Vec<usize>) {
    let mut first = Vec::with_capacity(gemma4::SLIDING);
    let mut second = Vec::with_capacity(gemma4::FULL);
    for (layer, branch) in gemma4::ORDER.iter().enumerate() {
        match branch {
            Branch::First => first.push(layer),
            Branch::Second => second.push(layer),
            Branch::Third => unreachable!("Gemma 4 has only sliding and full attention layers"),
        }
    }
    (first, second)
}

fn scheduled_layer_groups() -> [Vec<usize>; SLIDING_GROUPS + 1] {
    std::array::from_fn(|group| {
        (group..gemma4::SLIDING + gemma4::FULL)
            .step_by(SLIDING_GROUPS + 1)
            .collect()
    })
}

type QkvState = (((), ()), (((), ()), ()), (((), ()), ()));
type MlpState = ((((), ()), ()), ((), ()));
type AttentionState<'a, B> = (QkvState, &'a mut B, ());
type LayerState<'a, B> = (((AttentionState<'a, B>, ()), (MlpState, ())), ());

fn qkv_state() -> QkvState {
    (((), ()), (((), ()), ()), (((), ()), ()))
}

fn mlp_state() -> MlpState {
    ((((), ()), ()), ((), ()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_groups_form_the_exact_disjoint_layer_partition() {
        let (first, second) = layer_groups();
        let expected_second = [5, 11, 17, 23, 29, 35, 41, 47];
        let expected_first = (0..48)
            .filter(|layer| !expected_second.contains(layer))
            .collect::<Vec<_>>();
        assert_eq!(first, expected_first);
        assert_eq!(second, expected_second);
        let mut all = first;
        all.extend(second);
        all.sort_unstable();
        assert_eq!(all, (0..48).collect::<Vec<_>>());
        let scheduled = scheduled_layer_groups();
        assert!(scheduled.iter().all(|layers| layers.len() == gemma4::FULL));
        assert_eq!(scheduled[SLIDING_GROUPS], expected_second);
        for (index, layer) in expected_first.iter().enumerate() {
            assert_eq!(
                scheduled[index % SLIDING_GROUPS][index / SLIDING_GROUPS],
                *layer
            );
        }
    }

    /// Nine live rows of a batched body are covered as one full eight-row packet and one row.
    #[test]
    fn nine_rows_use_one_eight_row_tile_and_a_single_row_tail() {
        let live = Live::<(), CallRows>::over(9);
        let mut work = Vec::new();
        live.cover::<axis::Lanes<CallRows>, _>(
            &mut work,
            (
                |work| work.push((0, CallRows::SIZE)),
                |work, tile| {
                    work.push((
                        tile * axis::Lanes::<CallRows>::SIZE,
                        axis::Lanes::<CallRows>::SIZE,
                    ))
                },
                |work, row| work.push((row, 1)),
            ),
        );
        assert_eq!(work, [(0, 8), (8, 1)]);
        assert_eq!(live.count::<axis::Lanes<CallRows>>(), 2);
    }
}
