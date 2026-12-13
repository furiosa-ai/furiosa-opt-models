//! The Qwen3-TTS code predictor gathers a frame's previous codes before its decoder launch.

use super::{Batch, Decoder, Instance, Limits, Output, Rows};
use crate::AsyncModule;
use crate::function::{Function, forward};
use crate::registry::{Listed, Model};
use furiosa_opt_models::Then;
use furiosa_opt_models::load::{LoadError, Named};
use furiosa_opt_models::models::decoder::attention::{self, Geometry, qwen3_tts};
use furiosa_opt_models::models::decoder::{form, launch};
use furiosa_opt_models::modules::language::Backbone;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::ops::index::{
    copy,
    gather::{self, Gather},
    table::ByteOffset,
};
use furiosa_opt_models::ops::linear::affine::Affine;
use furiosa_opt_models::specialize::attention::Decode;
use furiosa_opt_models::tensor::axis;
use furiosa_opt_models::tensor::cache::Blocks;
use furiosa_opt_models::tensor::mapping::Packets;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::{AxisName, *};
use std::io;

type Predictor = qwen3_tts::Predictor<"1.7B">;
type Base = launch::Base<Predictor, form::Affine>;
type ModelTree = qwen3_tts::CodePredictor<Predictor, form::Affine>;
type Hidden = <Predictor as Geometry>::Hidden;
type Text = qwen3_tts::Text;
type ProjectionRows = axis::Rows<128>;

/// The code predictor and an alias of its otherwise unused token table.
struct CodePredictor {
    model: ModelTree,
    table: HbmBuffer,
}

/// Retain another owner of the table buffer so a call can write projected rows into it.
fn shared_table(model: Base) -> (Base, HbmBuffer) {
    let attention::Model {
        size,
        form,
        body:
            Then(
                Backbone {
                    embedding: Named(table),
                    body,
                },
                norm,
            ),
        rotary_emb,
    } = model;
    let (table, storage) = table
        .shared()
        .unwrap_or_else(|_| unreachable!("a buffer aliases itself"));
    let model = attention::Model {
        size,
        form,
        body: Then(
            Backbone {
                embedding: Named(table),
                body,
            },
            norm,
        ),
        rotary_emb,
    };
    (model, storage)
}

impl Listed for ModelTree {
    fn reads(part: furiosa_opt_models::load::Part) -> Result<(), LoadError> {
        match part {
            furiosa_opt_models::load::Part::Whole => Ok(()),
            furiosa_opt_models::load::Part::Encoder => Err(LoadError::Unsupported {
                name: "encoder".into(),
                reason: "a decoder holds no media encoder that loads alone".into(),
            }),
        }
    }

    fn served(mut self, tiling: Tiling) -> Model {
        let (base, table) = shared_table(self.model);
        self.model = base;
        Model::Decoder(Box::new(Instance::new(
            CodePredictor { model: self, table },
            tiling,
        )))
    }
}

impl Decoder for CodePredictor {
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Blocks<attention::KvHeads, attention::Head>;
    type Adapter = <Base as Decoder>::Adapter;

    fn limits(&self, tiling: Tiling) -> Limits {
        let mut limits = <Base as Decoder>::limits(&self.model.model, tiling);
        limits.adapters = 0;
        limits.overrides = Text::SIZE;
        limits
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        <Base as Decoder>::layers(storage)
    }

    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        let this = self;
        async move {
            let unsupported = |message| io::Error::new(io::ErrorKind::Unsupported, message);
            let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
            let other = io::Error::other;
            let positions = batch.positions();
            if positions.len() > ProjectionRows::SIZE {
                return Err(invalid(
                    "a predictor call has more rows than its projection tile",
                ));
            }
            let mut steps = batch.kept().iter().map(|&row| positions[row]);
            let step = steps.next().unwrap_or(1);
            if steps.any(|other| other != step) {
                return Err(unsupported(
                    "the kept rows of a predictor call share one position",
                ));
            }
            if !(1..=qwen3_tts::GROUPS).contains(&step) {
                return Err(invalid(
                    "a kept row picks an entry of a later codebook, at 1 to 15",
                ));
            }
            if positions
                .iter()
                .any(|&position| position > qwen3_tts::GROUPS)
            {
                return Err(invalid("a frame's sequence holds 16 rows"));
            }

            let text_bytes = Rows::<bf16, Symbol<Text>>::bytes();
            let inputs =
                HbmBuffer::alloc(device, ProjectionRows::SIZE * text_bytes).map_err(other)?;
            let input_row = |buffer: &HbmBuffer, at: usize| {
                buffer
                    .alias(at * text_bytes..(at + 1) * text_bytes)
                    .map_err(io::Error::other)
            };
            let mut given = vec![false; positions.len()];
            let mut pairs = Vec::new();
            for (rows, values) in batch.overrides() {
                for (at, call) in rows.enumerate() {
                    given[call] = true;
                    pairs.push((input_row(values, at)?, input_row(&inputs, call)?));
                }
            }
            if positions
                .iter()
                .zip(&given)
                .any(|(&position, &given)| position == 0 && !given)
            {
                return Err(invalid(
                    "a frame's first row is the talker's hidden row, an override",
                ));
            }

            let lanes = <axis::Lanes<ProjectionRows> as AxisName>::SIZE;
            let word = Rows::<i32, m![1]>::bytes();
            let ids_bytes = HbmTensor::<i32, Chip, Packets<ProjectionRows>>::size();
            for table in 1..=qwen3_tts::GROUPS {
                let rows: Vec<usize> = (0..positions.len())
                    .filter(|&call| !given[call] && positions[call] == table)
                    .collect();
                if rows.is_empty() {
                    continue;
                }
                let zeros = vec![0; ids_bytes];
                let ids = HostBufferSlice::from(&zeros[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?;
                let mut tokens = rows
                    .iter()
                    .enumerate()
                    .map(|(at, &call)| {
                        let at = (at / lanes) * 8 + at % lanes;
                        Ok((
                            batch.token(call)?,
                            ids.alias(at * word..(at + 1) * word).map_err(other)?,
                        ))
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                copy(device, tokens.iter_mut().map(|(from, to)| (&*from, to)))?;
                let ids: HbmTensor<i32, Chip, Packets<ProjectionRows>> = alias(&ids, ..)?;
                let offsets: HbmTensor<i32, Chip, m![ProjectionRows]> = Function::new(
                    &ByteOffset::<bf16, m![Text], m![ProjectionRows]>::default(),
                    forward,
                )
                .forward(device, (), &mut (), &ids)
                .await?;
                let values = if table == 1 {
                    Function::new(&Gather, forward)
                        .forward(device, (), &mut (), (&this.model.talker_table, &offsets))
                        .await?
                } else {
                    Function::new(&Gather, forward)
                        .forward(
                            device,
                            (),
                            &mut (),
                            (&this.model.tables[table - 2], &offsets),
                        )
                        .await?
                };
                let values = values.into_buffer();
                for (at, &call) in rows.iter().enumerate() {
                    pairs.push((input_row(&values, at)?, input_row(&inputs, call)?));
                }
            }
            copy(device, pairs.iter_mut().map(|(from, to)| (&*from, to)))?;

            let inputs: HbmTensor<bf16, Chip, m![ProjectionRows, Text]> = alias(&inputs, ..)?;
            let projection = &this.model.small_to_mtp_projection;
            let projection = Affine::new(&projection.weight, &projection.bias);
            let projected: HbmTensor<bf16, Chip, m![ProjectionRows, Hidden]> =
                Function::new(&projection, forward)
                    .forward(device, (), &mut (), &inputs)
                    .await?;
            let first = qwen3_tts::Codebook::SIZE;
            let width = Rows::<bf16, Symbol<Hidden>>::bytes();
            let mut placed = this
                .table
                .alias(first * width..(first + ProjectionRows::SIZE) * width)
                .map_err(other)?;
            let projected = projected.into_buffer();
            copy(device, [(&projected, &mut placed)])?;

            let batch = batch.named(device, first).await?;
            let hidden =
                <Base as Decoder>::call(&this.model.model, device, layers, batch, tiling).await?;
            if hidden.len() == 0 {
                return Rows::new(hidden.buffer(), 0..0);
            }
            let bytes = Rows::<bf16, Symbol<Hidden>>::bytes();
            let views: gather::RowStorage<Hidden, bf16> = (0..hidden.len())
                .map(|row| alias(hidden.buffer(), row * bytes..(row + 1) * bytes))
                .collect::<io::Result<_>>()?;
            let mut rows =
                gather::Rows::<bf16, Hidden, <Predictor as Decode>::Rows>::new(device, &views)
                    .await?;
            let tokens = Function::new(&this.model.lm_head[step - 1], forward)
                .forward(device, (), &mut (), &mut rows)
                .await?;
            Rows::new(&tokens.into_buffer(), 0..hidden.len())
        }
    }
}
