//! [`Load`] implementations for the heads that read a decoder's kept rows.

use super::embedding::embedding_table;
use crate::Error;
use crate::checkpoint::config::common::classifier::Tokens;
use crate::checkpoint::load::{Target, padded};
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::decoder::COLUMNS;
use furiosa_opt_kernels::modules::language::{Argmax, Classifier, Greedy};
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl<H: AxisName, V: AxisName, Chips: M, W, B, I> Load
    for Greedy<H, V, Linear<W, B>, Argmax<V, Chips, I>>
where
    W: Target<Reader<HostTensor<bf16, m![V, H]>>>,
    B: Target<Reader<HostTensor<f32, m![V]>>>,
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
                .map(|((weight, bias), argmax)| Greedy::new(Linear::new(weight, bias), argmax))
        })
    }
}

impl<V: AxisName, Chips: M, Indices: Target<Reader<Vec<i32>>>> Load for Argmax<V, Chips, Indices> {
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

impl<H: AxisName, X: Memory> Load for Classifier<H, X>
where
    X::Tensor<f32, m![1], m![H]>: Target<Reader<HostTensor<f32, m![H]>>>,
    X::Tensor<f32, m![1], m![4]>: Target<Reader<HostTensor<f32, m![4]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        /// One leaf a label.
        fn labels<E: M + 'static, T: Target<Reader<HostTensor<f32, E>>>>(
            loader: &mut Loader<'_>,
            rows: Vec<Reader<Vec<f32>>>,
        ) -> Result<Slice<T>, Error> {
            let leaves = rows.into_iter().enumerate().map(|(label, row)| {
                loader.field(&label.to_string(), "", |l| {
                    l.leaf(|_| Ok(row.clone().host::<E>()))
                })
            });
            Ok(Slice::from(leaves.collect::<Result<Vec<_>, _>>()?))
        }

        loader.strict(|l| {
            // Readers of the head's rows, one a label.
            let read = |l: &mut Loader<'_>| {
                let (checkpoint, (_, config)) = (l.checkpoint(), l.document());
                let tokens = Tokens::read(config)?;
                let name = match (&tokens, config["tie_word_embeddings"].as_bool()) {
                    (None, _) => l.field("weight", "weight", |l| l.name()),
                    (Some(_), Some(true)) => l.sibling("model.embed_tokens.weight"),
                    (Some(_), _) => l.sibling("lm_head.weight"),
                };
                l.read(&name);
                let (dtype, shape) = (checkpoint.tensors.get(&name))
                    .map(|stored| (stored.dtype(), stored.shape()))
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
                let row = |index: usize| l.row(&name, index, H::SIZE);
                let of = |token: &str| {
                    let tokenizer = (checkpoint.configs.get(TOKENIZER))
                        .ok_or_else(|| Error::Missing(vec![TOKENIZER.into()]))?;
                    // An added token's ID comes before one of the tokenizer's model.
                    let added = tokenizer["added_tokens"].as_array().into_iter().flatten();
                    let id = added
                        .filter(|entry| entry["content"] == token)
                        .find_map(|entry| entry["id"].as_u64())
                        .or_else(|| tokenizer["model"]["vocab"][token].as_u64())
                        .and_then(|id| usize::try_from(id).ok())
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
                    Some(Tokens::Each(tokens)) => {
                        tokens.into_iter().map(of).collect::<Result<_, _>>()?
                    }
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
            };
            let rows = match l.is_optional() {
                true => l.optional(read)?,
                false => Some(read(l)?),
            };
            let count = rows.as_ref().map(Vec::len);
            let weights = labels(l, rows.unwrap_or_default())?;
            // Vocabulary-head conversion adds no bias, whatever `score.bias` holds.
            let biases = match Tokens::read(l.document().1)? {
                Some(_) => {
                    l.ignore("bias");
                    labels(l, Vec::new())?
                }
                // Each bias in lane 0 of 4; none when the checkpoint holds none.
                None => l.field("bias", "bias", |l| {
                    let name = l.name();
                    let Some(stored) = l.checkpoint().tensors.get(&name) else {
                        return labels(l, Vec::new());
                    };
                    let (dtype, shape) = (stored.dtype(), stored.shape());
                    l.read(&name);
                    let invalid = |reason: String| Error::InvalidData {
                        name: name.clone(),
                        reason,
                    };
                    let stored = match (count, shape) {
                        (Some(expected), &[stored]) if stored == expected => stored,
                        (Some(expected), _) => {
                            return Err(invalid(format!(
                                "shape {shape:?}, one bias per score label ({expected})"
                            )));
                        }
                        (None, &[stored]) if (1..=COLUMNS).contains(&stored) => stored,
                        (None, _) => {
                            return Err(invalid(format!(
                                "shape {shape:?}, expected 1 to {COLUMNS} score biases"
                            )));
                        }
                    };
                    if !dtype.is_float() {
                        return Err(invalid(format!("stored as {dtype}, not a float")));
                    }
                    let lane = |label| l.row(&name, label, 1).map(padded::<4>);
                    let biases = (0..stored).map(lane).collect();
                    labels(l, biases)
                })?,
            };
            Ok(Self(Linear::new(weights, biases)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::checkpoint::load::test::values;
    use crate::{Dtype, Tensor, host};
    use serde_json::json;

    /// A head read from vocabulary tokens takes their rows by the IDs `tokenizer.json` gives them,
    /// an added token's first; a token it lacks is `InvalidData`, and its absence `Missing`.
    #[test]
    fn scores_with_the_rows_of_tokens() -> Result<(), Error> {
        axes![Width = 2];
        let read = |tokens: &[&str], tokenizer: Option<serde_json::Value>| {
            let config = json!({"classifier_from_token": tokens, "tie_word_embeddings": true});
            let bytes = (0..8u8).flat_map(|value| f32::from(value).to_le_bytes());
            let table =
                Tensor::<host::Storage>::from_bytes(bytes.collect(), vec![4, 2], Dtype::F32)?;
            let documents = [("config.json", Some(config)), (TOKENIZER, tokenizer)];
            let checkpoint = Checkpoint {
                configs: documents
                    .into_iter()
                    .filter_map(|(name, document)| Some((name.to_owned(), document?)))
                    .collect(),
                tensors: [("model.embed_tokens.weight".to_owned(), table)].into(),
            };
            let head = Loader::new(&checkpoint).load_at::<Classifier<Width, host::Storage>>("")?;
            Ok::<_, Error>(head.0.weight.iter().map(values).collect::<Vec<_>>())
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
