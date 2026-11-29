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
use furiosa_opt_models::ops::attention::full::paged::{self, Tiling, chunks::Masks};
use furiosa_opt_models::ops::attention::gqa::Cache as KvBlock;
use furiosa_opt_models::ops::index::gather;
use furiosa_opt_models::ops::index::scatter::Store;
use furiosa_opt_models::ops::index::table::{BlockIndex, Derive};
use furiosa_opt_models::tensor::axis;
use furiosa_opt_models::tensor::cache::{Block, Blocks};
use furiosa_opt_models::tensor::live::Live;
use furiosa_opt_models::tensor::memory::{Hbm, alias};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::{Module, Then};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::{convert::Infallible, io, marker::PhantomData};

type CallRows = axis::Rows<64>;
type Sequences = axis::Rows<32>;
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
type FirstWork = paged::Work<Sequences, FirstHeads, FirstGroups, FirstHead, { waves::<First>() }>;
type SecondWork =
    paged::Work<Sequences, SecondHeads, SecondGroups, SecondHead, { waves::<Second>() }>;
type TokenRows = m![1];
type Hidden = <gemma4::Sizes as Shape>::Hidden;

const fn waves<G: AttentionGroup>() -> usize {
    paged::Plan::waves::<G::Groups>(CallRows::SIZE, G::Windows::SIZE * KvBlock::SIZE)
}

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
        let config =
            gemma4::Config::parse(source.config()).map_err(|error| LoadError::InvalidData {
                name: "config.json:text_config".into(),
                reason: error.to_string(),
            })?;
        let ((first_frequencies, first_window), (second_frequencies, second_window)) =
            config.groups();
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

    fn limits(&self) -> Limits {
        let mut first = Vec::with_capacity(gemma4::SLIDING);
        let mut second = Vec::with_capacity(gemma4::FULL);
        for (layer, branch) in gemma4::ORDER.iter().enumerate() {
            match branch {
                Branch::First => first.push(layer),
                Branch::Second => second.push(layer),
            }
        }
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
        tiling: Tiling,
    ) -> io::Result<Self::Output> {
        if tiling == Tiling::Fixed {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Gemma 4 paged prompt chunks attend apart from their history",
            ));
        }
        let mut reads = batch.operands::<
            CallRows,
            CallRows,
            Sequences,
            FirstHeads,
            FirstGroups,
            FirstHead,
            { waves::<First>() },
        >(0)?;
        reads.extend(batch.operands::<
            CallRows,
            CallRows,
            Sequences,
            SecondHeads,
            SecondGroups,
            SecondHead,
            { waves::<Second>() },
        >(1)?);
        let (staged, views) = batch
            .stage_pair::<CallRows, Tables<CallRows, FirstWindows>, Tables<CallRows, SecondWindows>, Chip>(
                device,
                &reads,
                Table::Blocks,
                Table::Blocks,
            )
            .await?;
        let masks = Masks::new(device).await?;
        let mut views = views.into_iter();
        let mut next = || {
            views
                .next()
                .ok_or_else(|| io::Error::other("a read array is missing"))
        };
        let first_work = FirstWork::bind(&mut next, &masks)?;
        let second_work = SecondWork::bind(&mut next, &masks)?;
        let (first_history, second_history) = staged.histories;
        let live = Live::<(), CallRows>::read(&staged.count);
        let mut first_cache = ((), (first_history, &first_work));
        let first_context = self
            .first
            .forward(&mut *device, (), &mut (), (live, &mut first_cache));
        let mut second_cache = ((), (second_history, &second_work));
        let second_context =
            self.second
                .forward(&mut *device, (), &mut (), (live, &mut second_cache));
        let override_input = gemma4::OverrideInput::<CallRows, Hidden>::new(
            alias(&staged.tokens, ..)?,
            staged.overrides,
        )?;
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
        let body = Then(&self.model.model.0, &store);
        let scheduled = Scheduled(&body);
        let mut hidden: HbmTensor<bf16, Chip, m![CallRows, Hidden]> =
            DeviceOutput::alloc(device).map_err(io::Error::other)?;
        let mut state = ((((), (first_slots, second_slots)), ()), &mut hidden);
        let calls = (
            Call::new(&first_context, &override_input, live),
            Call::new(&second_context, &override_input, live),
        );
        Function::new(&scheduled, forward)
            .forward(device, calls, &mut state, ())
            .await?;
        let kept = keep(device, &hidden.buffer, batch.kept())?;
        if kept.len() == 0 {
            return Rows::new(kept.buffer(), 0..0);
        }
        let row_bytes = Rows::<bf16, Hidden>::bytes();
        let storage: gather::RowStorage<Hidden, bf16> = (0..kept.len())
            .map(|row| alias(kept.buffer(), row * row_bytes..(row + 1) * row_bytes))
            .collect::<io::Result<_>>()?;
        let mut rows = gather::Rows::<bf16, Hidden, CallRows>::new(device, &storage).await?;
        let tokens = Function::new(&self.model.lm_head, forward)
            .forward(device, (), &mut (), &mut rows)
            .await?;
        Rows::new(&tokens.into_buffer(), 0..kept.len())
    }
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

/// The kept rows in order, a view when they are contiguous and a device-side gather otherwise.
fn keep<W: AxisName>(
    device: &mut Device,
    hidden: &HbmBuffer,
    kept: &[usize],
) -> io::Result<Rows<bf16, W>> {
    let first = kept.first().copied().unwrap_or(0);
    if kept.iter().enumerate().all(|(at, &row)| row == first + at) {
        return Rows::new(hidden, first..first + kept.len());
    }
    let bytes = Rows::<bf16, W>::bytes();
    let target = HbmBuffer::alloc(device, kept.len() * bytes).map_err(io::Error::other)?;
    let row = |buffer: &HbmBuffer, at: usize| {
        buffer
            .alias(at * bytes..(at + 1) * bytes)
            .map_err(io::Error::other)
    };
    let mut pairs = kept
        .iter()
        .enumerate()
        .map(|(at, &source)| Ok((row(hidden, source)?, row(&target, at)?)))
        .collect::<io::Result<Vec<_>>>()?;
    furiosa_opt_models::ops::index::copy(
        &mut *device,
        pairs.iter_mut().map(|(from, to)| (&*from, to)),
    )?;
    Rows::new(&target, 0..kept.len())
}

#[cfg(test)]
mod tests {
    use super::*;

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
