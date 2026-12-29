//! Stage-1 [`Load`] and Stage-2 [`Transfer`] implementations for custom-load
//! head, LoRA, and MoE routing modules.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::borrow::Cow;
use std::sync::Arc;

use furiosa_opt_kernels::modules::feedforward::moe::{Normalize, Reduce, TopK};
use furiosa_opt_kernels::modules::language::{Classifier, Greedy};
use furiosa_opt_kernels::modules::lora::{GateUp, Layer, RANK, Term};
use furiosa_opt_kernels::ops::functional::linear::Affine;
use furiosa_opt_kernels::ops::functional::linear::affine::COLUMNS;
use furiosa_opt_kernels::ops::functional::linear::argmax::Argmax;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

use super::super::{
    HostReader, RawReader, Target, host_vec, load_host, load_host_const, mapped, ready_vec,
};
use crate::Error;
use crate::checkpoint::{
    Checkpoint, Children, LeafOp, Load, Loader, PatchOp, Path, Transfer, lay_out,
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
    In<Space> = Greedy<H, V, Head::In<Space>, Select::In<Space>>;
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

/// A reader of row `index`, `width` values long, of the float tensor `name`, whose header `loader`
/// checked.
fn float_row(loader: &Loader<'_>, name: &str, index: usize, width: usize) -> RawReader<f32> {
    let (name, stored) = (name.to_owned(), loader.stored(name));
    Arc::new(move || {
        let view = stored.view(&name)?;
        let bytes = width * view.dtype().size();
        let row = &view.data()[index * bytes..][..bytes];
        let row = TensorView::new(view.dtype(), vec![width], row)?;
        Ok(Checkpoint::floats(&row).expect("a float dtype was admitted"))
    })
}

/// Readers of the score head's rows, one a label.
fn classifier_rows<H: AxisName>(loader: &mut Loader<'_>) -> Result<Vec<RawReader<f32>>, Error> {
    let source = loader.source();
    let config = source.config();
    let tokens = config.get("classifier_from_token");
    let name = match (tokens, config["tie_word_embeddings"].as_bool()) {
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
    let row = |index: usize| float_row(loader, &name, index, H::SIZE);
    let rows: Vec<RawReader<f32>> = match tokens {
        None => (0..stored).map(row).collect(),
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
                    if id >= stored {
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
                    let (no, yes) = (Arc::clone(no), Arc::clone(yes));
                    let margin: RawReader<f32> = Arc::new(move || {
                        let rows = yes()?.into_iter().zip(no()?);
                        Ok(rows.map(|(yes, no)| yes - no).collect())
                    });
                    vec![margin]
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

/// Readers of the score head's biases at `loader`'s current name, each in lane 0 of 4, or `None`
/// when the checkpoint holds none.
fn classifier_bias(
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
    let lane = |label| {
        mapped(float_row(loader, &name, label, 1), |bias: Vec<f32>| {
            vec![bias[0], 0.0, 0.0, 0.0]
        })
    };
    Ok(Some((0..labels).map(lane).collect()))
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
                            Ok(host_vec(Arc::clone(&row)))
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
                    let Some(rows) = classifier_bias(l, Some(labels))? else {
                        return Ok(Vec::new());
                    };
                    rows.into_iter()
                        .enumerate()
                        .map(|(label, row)| {
                            l.field(&label.to_string(), "", |l| {
                                load_host::<f32, m![4], Source<f32, m![1], m![4]>>(l, |_| {
                                    Ok(host_vec(Arc::clone(&row)))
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
                                    Ok(host_vec(Arc::clone(&row)))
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
                    let Some(rows) = classifier_bias(l, expected)? else {
                        return Ok(vec![None; UNTOUCHED_LABELS]);
                    };
                    rows.into_iter()
                        .enumerate()
                        .map(|(label, row)| {
                            l.field(&label.to_string(), "", |l| {
                                load_host::<f32, m![4], Source<f32, m![1], m![4]>>(l, |_| {
                                    Ok(host_vec(Arc::clone(&row)))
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
    type In<Space: Memory> = Classifier<H, Space>;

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

/// One adapter module's factors: `[rank, inputs]` and `[outputs, rank]` values.
#[derive(Clone)]
struct StoredLora {
    rank: usize,
    a: RawReader<f32>,
    b: RawReader<f32>,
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
        .map(|(tree, factor)| loader.field(tree, factor, Loader::header));
        let ((a_name, (a_dtype, a)), (b_name, (b_dtype, b))) = match (a, b) {
            (Err(Error::Missing(_)), Err(Error::Missing(_))) => return Ok(None),
            (a, b) => {
                let mut children = Children::default();
                let a = children.ask(a)?;
                let b = children.ask(b)?;
                children.node(a.zip(b))?
            }
        };
        let invalid = |name: String, reason: String| Error::InvalidData { name, reason };
        let rank = match a {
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
        if b != [outputs, rank] {
            let reason =
                format!("shape {b:?}, the module has {outputs} outputs and lora_A rank {rank}");
            return Err(invalid(b_name, reason));
        }
        for (name, dtype) in [(&a_name, a_dtype), (&b_name, b_dtype)] {
            if !dtype.is_float() {
                let reason = format!("stored as {dtype}, not a float");
                return Err(invalid(name.clone(), reason));
            }
        }
        Ok(Some(Self {
            rank,
            a: float_row(loader, &a_name, 0, rank * inputs),
            b: float_row(loader, &b_name, 0, outputs * rank),
        }))
    }
}

/// The term whose rank columns hold those of each of `parts` in turn, `columns` a part, and whose
/// output rows are split evenly among them; an absent part is zero.
fn joined_term<In: AxisName, Out: AxisName, K: AxisName, const N: usize>(
    parts: [Option<StoredLora>; N],
    columns: usize,
) -> Term<Source<bf16, Chip, m![K, In]>, Source<bf16, Chip, m![Out, K]>> {
    let expands = parts.clone();
    let a: RawReader<bf16> = Arc::new(move || {
        let mut a = vec![bf16::from_f32(0.0); K::SIZE * In::SIZE];
        for (part, stored) in parts.iter().enumerate() {
            let Some(stored) = stored else { continue };
            for (into, value) in a[part * columns * In::SIZE..].iter_mut().zip((stored.a)()?) {
                *into = bf16::from_f32(value);
            }
        }
        Ok(a)
    });
    let b: RawReader<bf16> = Arc::new(move || {
        let mut b = vec![bf16::from_f32(0.0); Out::SIZE * K::SIZE];
        let rows = Out::SIZE / N;
        for (part, stored) in expands.iter().enumerate() {
            let Some(stored) = stored else { continue };
            for (row, values) in (stored.b)()?.chunks_exact(stored.rank).enumerate() {
                let into = &mut b[(part * rows + row) * K::SIZE + part * columns..];
                for (into, &value) in into.iter_mut().zip(values) {
                    *into = bf16::from_f32(value);
                }
            }
        }
        Ok(b)
    });
    lora_term(a, b)
}

fn lora_term<In: AxisName, Out: AxisName, K: AxisName>(
    a: RawReader<bf16>,
    b: RawReader<bf16>,
) -> Term<Source<bf16, Chip, m![K, In]>, Source<bf16, Chip, m![Out, K]>> {
    let lora_a = Source::new(move || {
        Ok(lay_out::<bf16, Chip, m![K, In], m![K, In]>(
            HostTensor::from_vec(a()?),
        ))
    });
    let lora_b = Source::new(move || {
        Ok(lay_out::<bf16, Chip, m![Out, K], m![Out, K]>(
            HostTensor::from_vec(b()?),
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
            let stored = StoredLora::read(l, (In::SIZE, Out::SIZE), K::SIZE)?;
            Ok(joined_term([stored], K::SIZE))
        })
    }
}

impl<A: Transfer, B: Transfer> Transfer for Term<A, B> {
    type In<Space: Memory> = Term<A::In<Space>, B::In<Space>>;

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
            let mut part =
                |name| l.field(name, name, |l| StoredLora::read(l, (In::SIZE, rows), RANK));
            let stored = [part("gate_proj")?, part("up_proj")?];
            Ok(GateUp(joined_term(stored, RANK)))
        })
    }
}

leaves! {
    GateUp<T> { 0 as "": T }
}

parameters! {
    Layer<Query, Key, Value, Output, GateUp, Down> {
        query: Query = "self_attn.q_proj",
        key: Key = "self_attn.k_proj",
        value: Value = "self_attn.v_proj",
        output: Output = "self_attn.o_proj",
        gate_up: GateUp = "mlp",
        down: Down = "mlp.down_proj",
    }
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
    In<Space> = TopK<Experts, Selected, C, Ranks::In<Space>>;
    TopK::new { ranks: Ranks }
}

parameters! {
    Normalize => Self,
    [P] Reduce<P> => Self::default(),
}

#[cfg(test)]
mod tests {
    use super::*;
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
            classifier_rows::<Width>(&mut Loader::new(checkpoint.view()))?
                .iter()
                .map(|row| row())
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
