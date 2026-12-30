//! [`Load`] implementations for the heads that read a decoder's kept rows.

use super::embedding::embedding_table;
use crate::Error;
use crate::checkpoint::config::common::classifier::Tokens;
use crate::checkpoint::load::{HostReader, RawReader, Target, padded};
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::kernels::linear::affine::COLUMNS;
use furiosa_opt_kernels::modules::language::{Argmax, Classifier, Greedy};
use furiosa_opt_kernels::modules::linear::Affine;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl<H: AxisName, V: AxisName, Chips: M, W, B, I> Load
    for Greedy<H, V, Affine<W, B>, Argmax<V, Chips, I>>
where
    W: Target<HostReader<bf16, m![V, H]>>,
    B: Target<HostReader<f32, m![V]>>,
    Argmax<V, Chips, I>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("head", "", |l| {
                l.field("weight", "weight", |l| l.leaf(embedding_table::<V, H>))
            }))?;
            // Zero for live tokens and f32::MIN for padded rows so bias differences never form NaN.
            let bias = children.ask(l.field("head", "", |l| {
                l.field("bias", "bias", |l| {
                    l.constant(|l| {
                        let tokens = l.vocab_size(V::SIZE)?;
                        let values = (0..V::SIZE)
                            .map(|row| if row < tokens { 0.0 } else { f32::MIN })
                            .collect::<Vec<_>>();
                        Ok(Reader::ready(values).host::<m![V]>())
                    })
                })
            }))?;
            let argmax = children.ask(l.field("argmax", "argmax", Argmax::<V, Chips, I>::load))?;
            children
                .node(weight.zip(bias).zip(argmax))
                .map(|((weight, bias), argmax)| Greedy::new(Affine::new(weight, bias), argmax))
        })
    }
}

impl<V: AxisName, Chips: M, Indices: Target<RawReader<i32>>> Load for Argmax<V, Chips, Indices> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let indices = l.field("indices", "indices", |l| {
                l.constant(|_| {
                    let ranks: Vec<i32> = (0..V::SIZE)
                        .map(|index| (V::SIZE - 1 - index) as i32)
                        .collect();
                    Ok(Reader::ready(ranks.repeat(Chips::SIZE)))
                })
            })?;
            Ok(Self {
                indices,
                vocabulary: PhantomData,
            })
        })
    }
}

/// The document that gives a vocabulary's tokens their IDs.
const TOKENIZER: &str = "tokenizer.json";

/// The ID `tokenizer` gives `token`, an added token or one of its model's.
fn token_id(tokenizer: &serde_json::Value, token: &str) -> Option<usize> {
    let added = tokenizer["added_tokens"].as_array().into_iter().flatten();
    added
        .filter(|entry| entry["content"] == token)
        .find_map(|entry| entry["id"].as_u64())
        .or_else(|| tokenizer["model"]["vocab"][token].as_u64())
        .and_then(|id| usize::try_from(id).ok())
}

/// Readers of the score head's rows, one a label.
fn rows<H: AxisName>(loader: &mut Loader<'_>) -> Result<Vec<RawReader<f32>>, Error> {
    let source = loader.source();
    let tokens = Tokens::read(source.config())?;
    let name = match (&tokens, source.config()["tie_word_embeddings"].as_bool()) {
        (None, _) => loader.field("weight", "weight", |l| l.name()),
        (Some(_), Some(true)) => loader.sibling("model.embed_tokens.weight"),
        (Some(_), _) => loader.sibling("lm_head.weight"),
    };
    loader.read(&name);
    let (dtype, shape) = source
        .header(&name)
        .ok_or_else(|| Error::Missing(vec![name.clone()]))?;
    let invalid = |name: &str, reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    if !dtype.is_float() {
        return Err(invalid(&name, format!("stored as {dtype}")));
    }
    let stored = match shape {
        &[stored, width] if width == H::SIZE => stored,
        _ => {
            return Err(invalid(
                &name,
                format!("shape {shape:?}, rows of {} features", H::SIZE),
            ));
        }
    };
    let row = |index: usize| loader.row(&name, index, H::SIZE);
    let of = |token: &str| {
        let tokenizer = source
            .document(TOKENIZER)
            .ok_or_else(|| Error::Missing(vec![TOKENIZER.into()]))?;
        let id = token_id(tokenizer, token)
            .ok_or_else(|| invalid(TOKENIZER, format!("holds no ID of {token:?}")))?;
        match id < stored {
            true => Ok(row(id)),
            false => Err(invalid(
                Tokens::KEY,
                format!("{token:?}, ID {id}, has no head row"),
            )),
        }
    };
    let rows = match tokens {
        None => (0..stored).map(row).collect(),
        Some(Tokens::Each(tokens)) => tokens.into_iter().map(of).collect::<Result<_, _>>()?,
        Some(Tokens::Margin([no, yes])) => {
            let (no, yes) = (of(no)?, of(yes)?);
            vec![Reader::new(move || {
                let rows = yes.read()?.into_iter().zip(no.read()?);
                Ok(rows.map(|(yes, no)| yes - no).collect())
            })]
        }
    };
    if !(1..=COLUMNS).contains(&rows.len()) {
        return Err(Error::Unsupported {
            name,
            reason: format!("{} labels, a head compiles 1 to {COLUMNS}", rows.len()),
        });
    }
    Ok(rows)
}

/// Readers of the score head's biases at `loader`'s current name, each in lane 0 of 4, or `None`
/// when the checkpoint holds none.
fn biases(
    loader: &mut Loader<'_>,
    expected: Option<usize>,
) -> Result<Option<Vec<RawReader<f32>>>, Error> {
    let name = loader.name();
    let Some((dtype, shape)) = loader.source().header(&name) else {
        return Ok(None);
    };
    loader.read(&name);
    let invalid = |reason: String| Error::InvalidData {
        name: name.clone(),
        reason,
    };
    let labels = match (expected, shape) {
        (Some(expected), &[labels]) if labels == expected => labels,
        (Some(expected), _) => {
            return Err(invalid(format!(
                "shape {shape:?}, one bias per score label ({expected})"
            )));
        }
        (None, &[labels]) if (1..=COLUMNS).contains(&labels) => labels,
        (None, _) => {
            return Err(invalid(format!(
                "shape {shape:?}, expected 1 to {COLUMNS} score biases"
            )));
        }
    };
    if !dtype.is_float() {
        return Err(invalid(format!("stored as {dtype}, not a float")));
    }
    let lane = |label| loader.row(&name, label, 1).map(padded::<4>);
    Ok(Some((0..labels).map(lane).collect()))
}

impl<H: AxisName, X: Memory> Load for Classifier<H, X>
where
    X::Tensor<f32, m![1], m![H]>: Target<HostReader<f32, m![H]>>,
    X::Tensor<f32, m![1], m![4]>: Target<HostReader<f32, m![4]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        /// One leaf a label.
        fn labels<E: M + 'static, T: Target<HostReader<f32, E>>>(
            loader: &mut Loader<'_>,
            rows: Vec<RawReader<f32>>,
        ) -> Result<Slice<T>, Error> {
            let leaves = rows.into_iter().enumerate().map(|(label, row)| {
                loader.field(&label.to_string(), "", |l| {
                    l.leaf(|_| Ok(row.clone().host::<E>()))
                })
            });
            Ok(Slice::from(leaves.collect::<Result<Vec<_>, _>>()?))
        }

        loader.strict(|l| {
            let rows = match l.is_optional() {
                true => l.optional(rows::<H>)?,
                false => Some(rows::<H>(l)?),
            };
            let count = rows.as_ref().map(Vec::len);
            let weights = labels(l, rows.unwrap_or_default())?;
            // Vocabulary-head conversion adds no bias, whatever `score.bias` holds.
            let biases = match Tokens::read(l.source().config())? {
                Some(_) => {
                    l.ignore("bias");
                    labels(l, Vec::new())?
                }
                None => l.field("bias", "bias", |l| {
                    let biases = biases(l, count)?.unwrap_or_default();
                    labels(l, biases)
                })?,
            };
            Ok(Self(Affine::new(weights, biases)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::{Dtype, Tensor, host};
    use serde_json::json;

    /// A head read from vocabulary tokens takes their rows by the IDs `tokenizer.json` gives them,
    /// an added token's first; a token it lacks is `InvalidData`, and its absence `Missing`.
    #[test]
    fn scores_with_the_rows_of_tokens() -> Result<(), Error> {
        axes![Width = 2];
        let read = |tokens: &[&str], tokenizer: Option<serde_json::Value>| {
            let config = json!({"classifier_from_token": tokens, "tie_word_embeddings": true});
            let values = (0..8u8).flat_map(|value| f32::from(value).to_le_bytes());
            let table =
                Tensor::<host::Storage>::from_bytes(values.collect(), vec![4, 2], Dtype::F32)?;
            let documents = [("config.json", Some(config)), (TOKENIZER, tokenizer)];
            let checkpoint = Checkpoint {
                configs: documents
                    .into_iter()
                    .filter_map(|(name, document)| Some((name.to_owned(), document?)))
                    .collect(),
                tensors: [("model.embed_tokens.weight".to_owned(), table)].into(),
            };
            rows::<Width>(&mut Loader::new(checkpoint.view()))?
                .iter()
                .map(Reader::read)
                .collect::<Result<Vec<_>, _>>()
        };
        let tokenizer = json!({
            "added_tokens": [{"id": 3, "content": "yes"}],
            "model": {"vocab": {"no": 1, "yes": 2, "far": 4}},
        });
        let rows = read(&["no", "yes"], Some(tokenizer.clone()))?;
        assert_eq!(rows, [[2., 3.], [6., 7.]]);
        for (token, refused) in [
            ("maybe", TOKENIZER),
            ("far", "config.json:classifier_from_token"),
        ] {
            let error = read(&[token], Some(tokenizer.clone())).unwrap_err();
            assert!(
                matches!(&error, Error::InvalidData { name, .. } if name == refused),
                "{token}: {error:?}"
            );
        }
        let error = read(&["no"], None).unwrap_err();
        assert!(
            matches!(&error, Error::Missing(names) if names == &[TOKENIZER]),
            "{error:?}"
        );
        Ok(())
    }
}
