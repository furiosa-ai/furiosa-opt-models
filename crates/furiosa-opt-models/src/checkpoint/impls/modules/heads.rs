//! Stage-1 [`Load`] and Stage-2 [`Transfer`] implementations for custom-load
//! head, LoRA, and MoE routing modules.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::borrow::Cow;
use std::sync::Arc;

use furiosa_opt_kernels::modules::feedforward::moe::{Normalize, Reduce, TopK};
use furiosa_opt_kernels::modules::language::{Classifier, Greedy};
use furiosa_opt_kernels::modules::lora::{GateUp, RANK, Term};
use furiosa_opt_kernels::ops::functional::linear::Affine;
use furiosa_opt_kernels::ops::functional::linear::affine::COLUMNS;
use furiosa_opt_kernels::ops::functional::linear::argmax::Argmax;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

use super::super::{HostReader, Target, load_host, load_host_const, ready_vec};
use crate::Error;
use crate::checkpoint::{
    Checkpoint, Children, LeafOp, Load, Loader, PatchOp, Path, Transfer, View, lay_out,
};
use crate::tensor::{Delta, Lazy, Source, TensorView};

// Valid classifier label counts are 1..=COLUMNS, so COLUMNS + 1 marks an untouched delta slice.
const UNTOUCHED_LABELS: usize = COLUMNS + 1;

const LORA_FACTORS: [&str; 2] = ["lora_A.weight", "lora_B.weight"];

// Greedy

fn vocab_table<V: AxisName, H: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![V, H]>, Error> {
    loader.compare()?;
    let (name, (dtype, shape)) = loader.header()?;
    let rows = loader.vocab_rows(shape, V::SIZE)?;
    Checkpoint::admit_bf16(dtype, &name)?;
    if shape != [rows, H::SIZE] {
        return Err(Error::InvalidData {
            name,
            reason: format!("shape {shape:?}, the leaf holds {rows} rows of {}", H::SIZE),
        });
    }
    let stored = loader.stored(&name);
    Ok(Arc::new(move || {
        let view = stored.view(&name)?;
        let total = V::SIZE * H::SIZE * size_of::<bf16>();
        let table = match Checkpoint::bf16(&view, &name)? {
            Cow::Owned(mut table) => {
                table.resize(total, 0);
                table
            }
            Cow::Borrowed(src) if src.len() == total => src.to_vec(),
            Cow::Borrowed(src) => {
                let mut table = vec![0_u8; total];
                table[..src.len()].copy_from_slice(src);
                table
            }
        };
        HostTensor::try_from(HostBuffer::from_vec(table)).map_err(|error| Error::InvalidData {
            name: name.clone(),
            reason: error.to_string(),
        })
    }))
}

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
                l.field("weight", "weight", |l| load_host(l, vocab_table::<V, H>))
            }))?;
            // Zero for live tokens and f32::MIN for padded rows so bias differences never form NaN.
            let bias = children.ask(l.field("head", "", |l| {
                l.field("bias", "bias", |l| {
                    load_host_const(l, |l| {
                        let tokens = l.vocab_size(V::SIZE)?;
                        let values = (0..V::SIZE)
                            .map(|row| if row < tokens { 0.0 } else { f32::MIN })
                            .collect();
                        Ok(ready_vec::<f32, m![V]>(values))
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

leaves! {
    [Head, Select; H: AxisName, V: AxisName] Greedy<H, V, Head, Select>;
    In<X> = Greedy<H, V, Head::In<X>, Select::In<X>>;
    Greedy::new { head: Head, argmax: Select }
}

// Classifier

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

fn classifier_rows<H: AxisName>(loader: &mut Loader<'_>) -> Result<Vec<Vec<f32>>, Error> {
    let source = loader.source();
    let config = source.config();
    let tokens = config.get("classifier_from_token");
    let name = match (tokens, config["tie_word_embeddings"].as_bool()) {
        (None, _) => loader.field("weight", "weight", |l| l.name()),
        (Some(_), Some(true)) => loader.sibling("model.embed_tokens.weight"),
        (Some(_), _) => loader.sibling("lm_head.weight"),
    };
    loader.read(&name);
    let view = source
        .get(&name)?
        .ok_or_else(|| Error::Missing(vec![name.clone()]))?;
    let invalid = |name: &str, reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    let values = Checkpoint::floats(&view)
        .ok_or_else(|| invalid(&name, format!("stored as {}", view.dtype())))?;
    if view.shape().len() != 2 || view.shape()[1] != H::SIZE {
        return Err(invalid(
            &name,
            format!("shape {:?}, rows of {} features", view.shape(), H::SIZE),
        ));
    }
    let row = |index: usize| values[index * H::SIZE..][..H::SIZE].to_vec();
    let rows: Vec<Vec<f32>> = match tokens {
        None => (0..view.shape()[0]).map(row).collect(),
        Some(tokens) => {
            let key = "config.json:classifier_from_token";
            let tokens = tokens
                .as_array()
                .ok_or_else(|| invalid(key, format!("{tokens} is no list of tokens")))?;
            let tokenizer = source
                .document(TOKENIZER)
                .ok_or_else(|| Error::Missing(vec![TOKENIZER.into()]))?;
            let rows = tokens
                .iter()
                .map(|token| {
                    let text = token
                        .as_str()
                        .ok_or_else(|| invalid(key, format!("{token} is no token")))?;
                    let id = token_id(tokenizer, text)
                        .ok_or_else(|| invalid(TOKENIZER, format!("holds no ID of {text:?}")))?;
                    if id >= view.shape()[0] {
                        return Err(invalid(key, format!("{text:?}, ID {id}, has no head row")));
                    }
                    Ok(row(id))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let original = config["is_original_qwen3_reranker"].as_bool() == Some(true);
            let method = match config["method"].as_str() {
                Some(method) => method,
                None if original => "from_2_way_softmax",
                None => "no_post_processing",
            };
            match (method, rows.as_slice()) {
                ("no_post_processing", _) => rows,
                ("from_2_way_softmax", [no, yes]) => {
                    vec![yes.iter().zip(no).map(|(yes, no)| yes - no).collect()]
                }
                (method, _) => {
                    return Err(Error::Unsupported {
                        name: "config.json:method".into(),
                        reason: format!("{method} of {} tokens", rows.len()),
                    });
                }
            }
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

fn classifier_bias(
    source: View<'_>,
    name: &str,
    expected: Option<usize>,
) -> Result<Option<Vec<Vec<f32>>>, Error> {
    let Some(view) = source.get(name)? else {
        return Ok(None);
    };
    let invalid = |reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    match expected {
        Some(labels) if view.shape() != [labels] => {
            return Err(invalid(format!(
                "shape {:?}, one bias per score label ({labels})",
                view.shape()
            )));
        }
        None if view.shape().len() != 1 || !(1..=COLUMNS).contains(&view.shape()[0]) => {
            return Err(invalid(format!(
                "shape {:?}, expected 1 to {COLUMNS} score biases",
                view.shape()
            )));
        }
        _ => {}
    }
    let values = Checkpoint::floats(&view)
        .ok_or_else(|| invalid(format!("stored as {}, not a float", view.dtype())))?;
    Ok(Some(
        values
            .into_iter()
            .map(|value| vec![value, 0.0, 0.0, 0.0])
            .collect(),
    ))
}

impl<H: AxisName> Load for Classifier<H, Lazy> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let rows = classifier_rows::<H>(l)?;
            let labels = rows.len();
            let weights = rows
                .into_iter()
                .enumerate()
                .map(|(label, row)| {
                    l.field(&label.to_string(), "", |l| {
                        load_host::<f32, m![H], Source<f32, m![1], m![H]>>(l, |_| {
                            Ok(ready_vec(row.clone()))
                        })
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            // Vocabulary-head conversion adds no bias, whatever `score.bias` holds.
            let biases = match l.source().config().get("classifier_from_token") {
                Some(_) => {
                    l.ignore("bias");
                    Vec::new()
                }
                None => l.field("bias", "bias", |l| {
                    let name = l.name();
                    let Some(rows) = classifier_bias(l.source(), &name, Some(labels))? else {
                        return Ok(Vec::new());
                    };
                    l.read(&name);
                    rows.into_iter()
                        .enumerate()
                        .map(|(label, row)| {
                            l.field(&label.to_string(), "", |l| {
                                load_host::<f32, m![4], Source<f32, m![1], m![4]>>(l, |_| {
                                    Ok(ready_vec(row.clone()))
                                })
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()
                })?,
            };
            Ok(Self(Affine::new(Slice::from(weights), Slice::from(biases))))
        })
    }
}

impl<H: AxisName> Load for Classifier<H, Delta> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (weights, expected) = match l.optional(classifier_rows::<H>)? {
                Some(rows) => {
                    let labels = rows.len();
                    let built = rows
                        .into_iter()
                        .enumerate()
                        .map(|(label, row)| {
                            l.field(&label.to_string(), "", |l| {
                                load_host::<f32, m![H], Source<f32, m![1], m![H]>>(l, |_| {
                                    Ok(ready_vec(row.clone()))
                                })
                                .map(Some)
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    (built, Some(labels))
                }
                None => (vec![None; UNTOUCHED_LABELS], None),
            };
            let biases = match l.source().config().get("classifier_from_token") {
                Some(_) => {
                    l.ignore("bias");
                    vec![None; UNTOUCHED_LABELS]
                }
                None => l.field("bias", "bias", |l| {
                    let name = l.name();
                    let Some(rows) = classifier_bias(l.source(), &name, expected)? else {
                        return Ok(vec![None; UNTOUCHED_LABELS]);
                    };
                    l.read(&name);
                    rows.into_iter()
                        .enumerate()
                        .map(|(label, row)| {
                            l.field(&label.to_string(), "", |l| {
                                load_host::<f32, m![4], Source<f32, m![1], m![4]>>(l, |_| {
                                    Ok(ready_vec(row.clone()))
                                })
                                .map(Some)
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()
                })?,
            };
            Ok(Self(Affine::new(Slice::from(weights), Slice::from(biases))))
        })
    }
}

impl<H: AxisName> Transfer for Classifier<H, Hbm> {
    type In<X: Memory> = Classifier<H, X>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, Error> {
        let weight = from
            .0
            .weight
            .iter()
            .enumerate()
            .map(|(label, row)| {
                path.push(&label.to_string(), |p| op.leaf::<f32, m![1], m![H]>(row, p))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bias = path.push("bias", |p| {
            from.0
                .bias
                .iter()
                .enumerate()
                .map(|(label, row)| {
                    p.push(&label.to_string(), |p| op.leaf::<f32, m![1], m![4]>(row, p))
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        Ok(Classifier(Affine::new(
            Slice::from(weight),
            Slice::from(bias),
        )))
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), Error> {
        let weight_len = patch.0.weight.len();
        if weight_len != UNTOUCHED_LABELS {
            if weight_len != target.0.weight.len() {
                return Err(Error::InvalidData {
                    name: path.join(),
                    reason: format!(
                        "{weight_len} labels, the loaded head holds {}",
                        target.0.weight.len()
                    ),
                });
            }
            for (label, (t, d)) in target
                .0
                .weight
                .iter_mut()
                .zip(patch.0.weight.iter())
                .enumerate()
            {
                path.push(&label.to_string(), |p| {
                    op.leaf::<f32, m![1], m![H]>(t, d, p)
                })?;
            }
        }
        path.push("bias", |p| {
            let bias_len = patch.0.bias.len();
            if bias_len == UNTOUCHED_LABELS {
                return Ok(());
            }
            if bias_len != target.0.bias.len() {
                return Err(Error::InvalidData {
                    name: p.join(),
                    reason: format!(
                        "{bias_len} labels, the loaded bias holds {}",
                        target.0.bias.len()
                    ),
                });
            }
            for (label, (t, d)) in target
                .0
                .bias
                .iter_mut()
                .zip(patch.0.bias.iter())
                .enumerate()
            {
                p.push(&label.to_string(), |p| {
                    op.leaf::<f32, m![1], m![4]>(t, d, p)
                })?;
            }
            Ok(())
        })
    }
}

// LoRA Term and GateUp

struct StoredLora {
    rank: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl StoredLora {
    fn read(
        loader: &mut Loader<'_>,
        (inputs, outputs): (usize, usize),
        columns: usize,
    ) -> Result<Option<Self>, Error> {
        let [a, b] = [
            ("lora_a.weight", LORA_FACTORS[0]),
            ("lora_b.weight", LORA_FACTORS[1]),
        ]
        .map(|(tree, factor)| loader.field(tree, factor, Loader::tensor));
        let ((a_name, a), (b_name, b)) = match (a, b) {
            (Err(Error::Missing(_)), Err(Error::Missing(_))) => return Ok(None),
            (a, b) => {
                let mut children = Children::default();
                let a = children.ask(a)?;
                let b = children.ask(b)?;
                children.node(a.zip(b))?
            }
        };
        let invalid = |name: String, reason: String| Error::InvalidData { name, reason };
        let rank = match a.shape() {
            &[rank, stored] if stored == inputs && (1..=columns).contains(&rank) => rank,
            &[rank, stored] if stored == inputs => {
                let reason = format!("of rank {rank}, not 1 to the {columns} a term holds");
                return Err(invalid(a_name, reason));
            }
            shape => {
                let reason = format!("shape {shape:?}, the module has {inputs} inputs");
                return Err(invalid(a_name, reason));
            }
        };
        if b.shape() != [outputs, rank] {
            let reason = format!(
                "shape {:?}, the module has {outputs} outputs and lora_A rank {rank}",
                b.shape()
            );
            return Err(invalid(b_name, reason));
        }
        let floats = |name: String, view: &TensorView<'_>| {
            Checkpoint::floats(view)
                .ok_or_else(|| invalid(name, format!("stored as {}, not a float", view.dtype())))
        };
        Ok(Some(Self {
            rank,
            a: floats(a_name, &a)?,
            b: floats(b_name, &b)?,
        }))
    }
}

fn lora_term<In: AxisName, Out: AxisName, K: AxisName>(
    a: Vec<bf16>,
    b: Vec<bf16>,
) -> Term<Source<bf16, Chip, m![K, In]>, Source<bf16, Chip, m![Out, K]>> {
    let lora_a = Source::new(move || {
        Ok(lay_out::<bf16, Chip, m![K, In], m![K, In]>(
            HostTensor::from_vec(a.clone()),
        ))
    });
    let lora_b = Source::new(move || {
        Ok(lay_out::<bf16, Chip, m![Out, K], m![Out, K]>(
            HostTensor::from_vec(b.clone()),
        ))
    });
    Term {
        lora_a: Affine::new(lora_a, ()),
        lora_b: Affine::new(lora_b, ()),
    }
}

impl<In: AxisName, Out: AxisName, K: AxisName> Load
    for Term<Source<bf16, Chip, m![K, In]>, Source<bf16, Chip, m![Out, K]>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let zero = bf16::from_f32(0.0);
            let (mut a, mut b) = (
                vec![zero; K::SIZE * In::SIZE],
                vec![zero; Out::SIZE * K::SIZE],
            );
            if let Some(stored) = StoredLora::read(l, (In::SIZE, Out::SIZE), K::SIZE)? {
                a.iter_mut()
                    .zip(&stored.a)
                    .for_each(|(into, value)| *into = bf16::from_f32(*value));
                for (row, values) in b
                    .chunks_exact_mut(K::SIZE)
                    .zip(stored.b.chunks_exact(stored.rank))
                {
                    row.iter_mut()
                        .zip(values)
                        .for_each(|(into, value)| *into = bf16::from_f32(*value));
                }
            }
            Ok(lora_term(a, b))
        })
    }
}

impl<A: Transfer, B: Transfer> Transfer for Term<A, B> {
    type In<X: Memory> = Term<A::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, Error> {
        let lora_a = path.push("lora_a", |p| {
            A::map::<From, To, O>(&from.lora_a.weight, op, p)
        })?;
        let lora_b = path.push("lora_b", |p| {
            B::map::<From, To, O>(&from.lora_b.weight, op, p)
        })?;
        Ok(Term {
            lora_a: Affine::new(lora_a, ()),
            lora_b: Affine::new(lora_b, ()),
        })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), Error> {
        path.push("lora_a", |p| {
            A::patch::<Target, Patch, O>(&mut target.lora_a.weight, &patch.lora_a.weight, op, p)
        })?;
        path.push("lora_b", |p| {
            B::patch::<Target, Patch, O>(&mut target.lora_b.weight, &patch.lora_b.weight, op, p)
        })
    }
}

impl<In: AxisName, Out: AxisName, K: AxisName> Load
    for GateUp<Term<Source<bf16, Chip, m![K, In]>, Source<bf16, Chip, m![Out, K]>>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const { assert!(K::SIZE == 2 * RANK && Out::SIZE.is_multiple_of(2)) };
        let rows = Out::SIZE / 2;
        loader.strict(|l| {
            let mut stored = Vec::with_capacity(2);
            for part in ["gate_proj", "up_proj"] {
                stored.push(l.field(part, part, |l| StoredLora::read(l, (In::SIZE, rows), RANK))?);
            }
            let zero = bf16::from_f32(0.0);
            let (mut a, mut b) = (
                vec![zero; K::SIZE * In::SIZE],
                vec![zero; Out::SIZE * K::SIZE],
            );
            for (part, stored) in stored.iter().enumerate() {
                let Some(StoredLora {
                    rank,
                    a: shrink,
                    b: expand,
                }) = stored
                else {
                    continue;
                };
                a[part * RANK * In::SIZE..]
                    .iter_mut()
                    .zip(shrink)
                    .for_each(|(into, value)| *into = bf16::from_f32(*value));
                for row in 0..rows {
                    let into = &mut b[(part * rows + row) * K::SIZE + part * RANK..][..*rank];
                    for (into, value) in into.iter_mut().zip(&expand[row * rank..]) {
                        *into = bf16::from_f32(*value);
                    }
                }
            }
            Ok(GateUp(lora_term(a, b)))
        })
    }
}

leaves! {
    GateUp<T> { 0 as "": T }
}

// MoE TopK, Normalize, and Reduce

impl<Experts: AxisName, Selected, C: M + 'static, Ranks> Load for TopK<Experts, Selected, C, Ranks>
where
    Ranks: Target<HostReader<i32, m![{ C }, { m![Experts] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("ranks", "ranks", |l| {
                load_host_const(l, |_| {
                    let ranks = (0..Experts::SIZE)
                        .map(|index| (Experts::SIZE - 1 - index) as i32)
                        .collect::<Vec<_>>()
                        .repeat(C::SIZE);
                    Ok(ready_vec::<i32, m![{ C }, { m![Experts] }]>(ranks))
                })
            })
            .map(Self::new)
        })
    }
}

leaves! {
    [Ranks; Experts, Selected, C] TopK<Experts, Selected, C, Ranks>;
    In<X> = TopK<Experts, Selected, C, Ranks::In<X>>;
    TopK::new { ranks: Ranks }
}

parameters! {
    Normalize => Self,
    [P] Reduce<P> => Self::default(),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dtype, Tensor};
    use serde_json::json;

    /// A head read from vocabulary tokens takes their rows by the IDs `tokenizer.json` gives them,
    /// an added token's first; a token it lacks is `InvalidData`, and its absence `Missing`.
    #[test]
    fn scores_with_the_rows_of_tokens() -> Result<(), Error> {
        axes![Width = 2];
        let read = |tokens: &[&str], tokenizer: Option<serde_json::Value>| {
            let config = json!({"classifier_from_token": tokens, "tie_word_embeddings": true});
            let values = (0..8u8).flat_map(|value| f32::from(value).to_le_bytes());
            let table = Tensor::from_bytes(values.collect(), vec![4, 2], Dtype::F32)?;
            let documents = [("config.json", Some(config)), (TOKENIZER, tokenizer)];
            let checkpoint = Checkpoint {
                configs: documents
                    .into_iter()
                    .filter_map(|(name, document)| Some((name.to_owned(), document?)))
                    .collect(),
                tensors: [("model.embed_tokens.weight".to_owned(), table)].into(),
            };
            classifier_rows::<Width>(&mut Loader::new(checkpoint.view()))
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
