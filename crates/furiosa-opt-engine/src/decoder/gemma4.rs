//! Gemma 4's batched text root: prepare both cache groups, run the shared body over all rows, then
//! read only the rows each request keeps through the softcapped vocabulary head.

use super::{Batch, CacheSpec, Decoder, Group, Kind, Layers, Limits, Output, Pool, Rows, Table};
use crate::{AsyncModule, Checkpoint, Function, Load, LoadError, forward};
use furiosa_opt_models::Branch;
use furiosa_opt_models::load::Context;
use furiosa_opt_models::models::decoder::attention::gemma4::{self, full, sliding};
use furiosa_opt_models::models::decoder::{Attention as AttentionGroup, Shape};
use furiosa_opt_models::models::{Family, Implements};
use furiosa_opt_models::modules::attention::key_value;
use furiosa_opt_models::modules::generic::schedule::Scheduled;
use furiosa_opt_models::modules::language::Call;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::ops::index::gather;
use furiosa_opt_models::ops::index::scatter::Store;
use furiosa_opt_models::ops::index::table::{BlockIndex, Derive};
use furiosa_opt_models::tensor::axis;
use furiosa_opt_models::tensor::cache::{Block, Blocks};
use furiosa_opt_models::tensor::live::Live;
use furiosa_opt_models::tensor::memory::{Hbm, alias};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::{Module, Sequential};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::{convert::Infallible, io, marker::PhantomData};

type CallRows = axis::Rows<64>;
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

impl<'a> Load<&'a Checkpoint> for Gemma4 {
    fn load(context: &mut Context<'_>, source: &'a Checkpoint) -> Result<Self, LoadError> {
        let config = gemma4::Config::parse(source.config()).map_err(gemma4::config_load_error)?;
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

impl Decoder for Gemma4 {
    const OUTPUT: Output = Output::Tokens;
    const EMBEDDING_WIDTH: Option<usize> = Some(Hidden::SIZE);
    type Output = Rows<i32, TokenRows>;
    type Layers = ([FirstBlocks; gemma4::SLIDING], [SecondBlocks; gemma4::FULL]);
    type Adapter = Infallible;

    fn limits(&self, _: Tiling) -> Limits {
        let (first, second) = layer_groups();
        Limits {
            window: self.config.positions,
            rows: CallRows::SIZE,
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
                groups: vec![
                    Group {
                        pool: 0,
                        layers: Layers::Listed(first),
                        kind: Kind::Paged,
                        window: Some(self.config.window),
                    },
                    Group {
                        pool: 1,
                        layers: Layers::Listed(second),
                        kind: Kind::Paged,
                        window: None,
                    },
                ],
            },
            adapters: 0,
        }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        if storage.len() != gemma4::SLIDING + gemma4::FULL {
            return Err(io::Error::other(
                "a cache of the decoder's spec holds each Gemma 4 layer",
            ));
        }
        let first = storage[..gemma4::SLIDING]
            .iter()
            .map(|layer| FirstBlocks::from_buffer(layer.alias(..).map_err(io::Error::other)?))
            .collect::<io::Result<Vec<_>>>()?;
        let second = storage[gemma4::SLIDING..]
            .iter()
            .map(|layer| SecondBlocks::from_buffer(layer.alias(..).map_err(io::Error::other)?))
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
        let (staged, _) = batch
            .stage_pair::<CallRows, Tables<CallRows, FirstWindows>, Tables<CallRows, SecondWindows>, Chip>(
                device,
                &[],
                Table::Blocks,
                Table::Blocks,
            )
            .await?;
        let (first_history, second_history) = staged.histories;
        let live = Live::<(), CallRows>::read(&staged.count);
        let mut first_cache = ((), first_history);
        let first_context: furiosa_opt_models::modules::attention::Context<
            _,
            _,
            furiosa_opt_models::ops::attention::gqa::Pages<CallRows, FirstWindows>,
        > = self
            .first
            .forward(&mut *device, (), &mut (), (live, &mut first_cache));
        let mut second_cache = ((), second_history);
        let second_context: furiosa_opt_models::modules::attention::Context<
            _,
            _,
            furiosa_opt_models::ops::attention::gqa::Pages<CallRows, SecondWindows>,
        > = self
            .second
            .forward(&mut *device, (), &mut (), (live, &mut second_cache));
        let token_buffer = staged.tokens;
        let empty_filler = if staged.overrides.is_empty() {
            Some(token_buffer.alias(..).map_err(io::Error::other)?)
        } else {
            None
        };
        let token_ids = furiosa_opt_models::ops::embedding::Ids::<CallRows>::try_from(token_buffer)
            .map_err(io::Error::other)?;
        let filler = staged
            .overrides
            .first()
            .map(|replacement| replacement.rows())
            .or(empty_filler.as_ref())
            .expect("empty calls use the token buffer as their filler");
        let override_input =
            gemma4::OverrideInput::<CallRows, Hidden>::new(token_ids, &staged.overrides, filler)?;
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
        let body = Sequential(&self.model.model.0, &store);
        let mut hidden: HbmTensor<bf16, Chip, m![CallRows, Hidden]> =
            DeviceOutput::alloc(device).map_err(io::Error::other)?;
        let first_call_context: (
            furiosa_opt_models::modules::attention::Context<
                _,
                _,
                furiosa_opt_models::ops::attention::gqa::Pages<CallRows, FirstWindows>,
            >,
            (),
        ) = (
            furiosa_opt_models::modules::attention::Context {
                positions: first_context.positions,
                write: &first_context.write,
                read: first_context.read,
            },
            (),
        );
        let second_call_context = (
            furiosa_opt_models::modules::attention::Context {
                positions: second_context.positions,
                write: &second_context.write,
                read: second_context.read,
            },
            (),
        );
        let calls = (
            Call::new(&first_call_context, &override_input, live),
            Call::new(&second_call_context, &override_input, live),
        );
        let mut state = ((((), (first_slots, second_slots)), ()), hidden);
        let scheduled = Scheduled(body);
        Function::new(&scheduled, forward)
            .forward(device, calls, &mut state, ())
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

type QkvState = ((((), ()), ()), (((), ()), ()), (((), ()), ()));
type MlpState = ((((), ()), ()), ((), ()));
type AttentionState<'a, B> = (QkvState, &'a mut B, ());
type LayerState<'a, B> = (((AttentionState<'a, B>, ()), (MlpState, ())), ());

fn qkv_state() -> QkvState {
    ((((), ()), ()), (((), ()), ()), (((), ()), ()))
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
