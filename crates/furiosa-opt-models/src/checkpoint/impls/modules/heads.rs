//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for custom-load
//! head, LoRA, and MoE routing modules.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::borrow::Cow;
use std::sync::Arc;

use furiosa_opt_kernels::modules::feedforward::moe::{Normalize, Reduce, TopK};
use furiosa_opt_kernels::modules::language::{Classifier, Greedy};
use furiosa_opt_kernels::modules::lora::{GateUp, RANK, Term};
use furiosa_opt_kernels::ops::linear::Affine;
use furiosa_opt_kernels::ops::linear::affine::COLUMNS;
use furiosa_opt_kernels::ops::reduction::Argmax;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use safetensors::tensor::TensorView;

use super::super::{HostReader, HostTarget, ready_vec};
use crate::checkpoint::{
    Checkpoint, Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer,
    ZipOp, lay_out,
};
use crate::tensor::{Delta, Source, Storage};

// Valid classifier label counts are 1..=COLUMNS, so COLUMNS + 1 marks an untouched delta slice.
const UNTOUCHED_LABELS: usize = COLUMNS + 1;

const LORA_FACTORS: [&str; 2] = ["lora_A.weight", "lora_B.weight"];

// Greedy

fn vocab_tokens<V: AxisName>(loader: &mut Loader<'_>) -> Result<usize, LoadError> {
    let (name, tokens) = loader.config_value("vocab_size")?;
    tokens
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        .filter(|count| (1..=V::SIZE).contains(count))
        .ok_or_else(|| LoadError::InvalidData {
            name,
            reason: format!("{tokens} is not a token count of at most {}", V::SIZE),
        })
}

fn vocab_table<V: AxisName, H: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![V, H]>, LoadError> {
    loader.compare()?;
    let (name, (dtype, shape)) = loader.header()?;
    let rows = vocab_tokens::<V>(loader)?;
    Checkpoint::admit_bf16(dtype, &name)?;
    if shape != [rows, H::SIZE] {
        return Err(LoadError::InvalidData {
            name,
            reason: format!(
                "shape {shape:?}, the leaf holds the config's {rows} rows of {}",
                H::SIZE
            ),
        });
    }
    let stored = loader
        .source()
        .tensor(&name)
        .expect("header found this tensor");
    Ok(Arc::new(move || {
        let view = stored.view(&name);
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
        HostTensor::try_from(HostBuffer::from_vec(table)).map_err(|error| LoadError::InvalidData {
            name: name.clone(),
            reason: error.to_string(),
        })
    }))
}

impl<H: AxisName, V: AxisName, Head: Footprint, Select: Footprint> Footprint
    for Greedy<H, V, Head, Select>
{
    const SIZE: usize = Head::SIZE + Select::SIZE;
}

impl<H: AxisName, V: AxisName, W, B, I> Load for Greedy<H, V, Affine<W, B>, Argmax<V, Chip, I>>
where
    W: HostTarget<bf16, m![V, H]>,
    B: HostTarget<f32, m![V]>,
    Argmax<V, Chip, I>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("head", "", |l| {
                l.field("weight", "weight", |l| {
                    W::from_builder(l, vocab_table::<V, H>)
                })
            }))?;
            // Zero for live tokens and f32::MIN for padded rows so bias differences never form NaN.
            let bias = children.ask(l.field("head", "", |l| {
                l.field("bias", "bias", |l| {
                    B::from_const(l, |l| {
                        let tokens = vocab_tokens::<V>(l)?;
                        let values = (0..V::SIZE)
                            .map(|row| if row < tokens { 0.0 } else { f32::MIN })
                            .collect();
                        Ok(ready_vec::<f32, m![V]>(values))
                    })
                })
            }))?;
            let argmax = children.ask(l.field("argmax", "argmax", Argmax::<V, Chip, I>::load))?;
            children
                .node(weight.zip(bias).zip(argmax))
                .map(|((weight, bias), argmax)| Greedy::new(Affine::new(weight, bias), argmax))
        })
    }
}

impl<H: AxisName, V: AxisName, Head: Transfer, Select: Transfer> Transfer
    for Greedy<H, V, Head, Select>
{
    type In<X: Memory> = Greedy<H, V, Head::In<X>, Select::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let head = path.push("head", |p| Head::map::<From, To, O>(&from.head, op, p))?;
        let argmax = path.push("argmax", |p| {
            Select::map::<From, To, O>(&from.argmax, op, p)
        })?;
        Ok(Greedy::new(head, argmax))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let head = path.push("head", |p| {
            Head::zip::<Base, Patch, Out, O>(&base.head, &patch.head, op, p)
        })?;
        let argmax = path.push("argmax", |p| {
            Select::zip::<Base, Patch, Out, O>(&base.argmax, &patch.argmax, op, p)
        })?;
        Ok(Greedy::new(head, argmax))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("head", |p| {
            Head::overwrite::<Target, Patch, O>(&mut target.head, &patch.head, op, p)
        })?;
        path.push("argmax", |p| {
            Select::overwrite::<Target, Patch, O>(&mut target.argmax, &patch.argmax, op, p)
        })
    }
}

// Classifier

fn classifier_rows<H: AxisName>(loader: &mut Loader<'_>) -> Result<Vec<Vec<f32>>, LoadError> {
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
        .get(&name)
        .ok_or_else(|| LoadError::Missing(vec![name.clone()]))?;
    let invalid = |name: &str, reason: String| LoadError::InvalidData {
        name: name.into(),
        reason,
    };
    let values = Checkpoint::floats(&view)
        .ok_or_else(|| invalid(&name, format!("stored as {:?}", view.dtype())))?;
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
            loader.read(key);
            let tokens = tokens
                .as_array()
                .ok_or_else(|| invalid(key, format!("{tokens} is no list of tokens")))?;
            let rows = tokens
                .iter()
                .map(|token| {
                    let token = token
                        .as_str()
                        .ok_or_else(|| invalid(key, format!("{token} is no token")))?;
                    let id = source.token(token)? as usize;
                    match id < view.shape()[0] {
                        true => Ok(row(id)),
                        false => Err(invalid(key, format!("{token} has no head row"))),
                    }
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
                    return Err(LoadError::Unsupported {
                        name: "config.json:method".into(),
                        reason: format!("{method} of {} tokens", rows.len()),
                    });
                }
            }
        }
    };
    if !(1..=COLUMNS).contains(&rows.len()) {
        return Err(LoadError::Unsupported {
            name,
            reason: format!("{} labels, a head compiles 1 to {COLUMNS}", rows.len()),
        });
    }
    Ok(rows)
}

fn classifier_bias(
    source: &Checkpoint,
    name: &str,
    expected: Option<usize>,
) -> Result<Option<Vec<Vec<f32>>>, LoadError> {
    let Some(view) = source.get(name) else {
        return Ok(None);
    };
    let invalid = |reason: String| LoadError::InvalidData {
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
        .ok_or_else(|| invalid(format!("stored as {:?}, not a float", view.dtype())))?;
    Ok(Some(
        values
            .into_iter()
            .map(|value| vec![value, 0.0, 0.0, 0.0])
            .collect(),
    ))
}

impl<H: AxisName> Footprint for Classifier<H, Hbm> {
    const SIZE: usize =
        COLUMNS * (HbmTensor::<f32, m![1], m![H]>::size() + HbmTensor::<f32, m![1], m![4]>::size());
}

impl<H: AxisName> Load for Classifier<H, Storage> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let rows = classifier_rows::<H>(l)?;
            let labels = rows.len();
            let weights = rows
                .into_iter()
                .enumerate()
                .map(|(label, row)| {
                    l.field(&label.to_string(), "", |l| {
                        Source::<f32, m![1], m![H]>::from_builder(l, |_| {
                            Ok(ready_vec::<f32, m![H]>(row.clone()))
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
                                Source::<f32, m![1], m![4]>::from_builder(l, |_| {
                                    Ok(ready_vec::<f32, m![4]>(row.clone()))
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
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let (weights, expected) = match l.optional(classifier_rows::<H>)? {
                Some(rows) => {
                    let labels = rows.len();
                    let built = rows
                        .into_iter()
                        .enumerate()
                        .map(|(label, row)| {
                            l.field(&label.to_string(), "", |l| {
                                Source::<f32, m![1], m![H]>::from_builder(l, |_| {
                                    Ok(ready_vec::<f32, m![H]>(row.clone()))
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
                                Source::<f32, m![1], m![4]>::from_builder(l, |_| {
                                    Ok(ready_vec::<f32, m![4]>(row.clone()))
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
    ) -> Result<Self::In<To>, LoadError> {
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

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight_len = patch.0.weight.len();
        if weight_len != UNTOUCHED_LABELS && weight_len != base.0.weight.len() {
            return Err(LoadError::InvalidData {
                name: path.join(),
                reason: format!(
                    "{weight_len} labels, the loaded head holds {}",
                    base.0.weight.len()
                ),
            });
        }
        let weight = base
            .0
            .weight
            .iter()
            .zip(patch.0.weight.iter())
            .enumerate()
            .map(|(label, (b, d))| {
                path.push(&label.to_string(), |p| {
                    op.leaf::<f32, m![1], m![H]>(b, d, p)
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bias = path.push("bias", |p| {
            let bias_len = patch.0.bias.len();
            if bias_len != UNTOUCHED_LABELS && bias_len != base.0.bias.len() {
                return Err(LoadError::InvalidData {
                    name: p.join(),
                    reason: format!(
                        "{bias_len} labels, the loaded bias holds {}",
                        base.0.bias.len()
                    ),
                });
            }
            base.0
                .bias
                .iter()
                .zip(patch.0.bias.iter())
                .enumerate()
                .map(|(label, (b, d))| {
                    p.push(&label.to_string(), |p| {
                        op.leaf::<f32, m![1], m![4]>(b, d, p)
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        Ok(Classifier(Affine::new(
            Slice::from(weight),
            Slice::from(bias),
        )))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        let weight_len = patch.0.weight.len();
        if weight_len != UNTOUCHED_LABELS {
            if weight_len != target.0.weight.len() {
                return Err(LoadError::InvalidData {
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
                return Err(LoadError::InvalidData {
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
    ) -> Result<Option<Self>, LoadError> {
        let [a, b] = [
            ("lora_a.weight", LORA_FACTORS[0]),
            ("lora_b.weight", LORA_FACTORS[1]),
        ]
        .map(|(tree, factor)| loader.field(tree, factor, Loader::tensor));
        let ((a_name, a), (b_name, b)) = match (a, b) {
            (Err(LoadError::Missing(_)), Err(LoadError::Missing(_))) => return Ok(None),
            (a, b) => {
                let mut children = Children::default();
                let a = children.ask(a)?;
                let b = children.ask(b)?;
                children.node(a.zip(b))?
            }
        };
        let invalid = |name: String, reason: String| LoadError::InvalidData { name, reason };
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
                .ok_or_else(|| invalid(name, format!("stored as {:?}, not a float", view.dtype())))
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

impl<A: Footprint, B: Footprint> Footprint for Term<A, B> {
    const SIZE: usize = A::SIZE + B::SIZE;
}

impl<In: AxisName, Out: AxisName, K: AxisName> Load
    for Term<Source<bf16, Chip, m![K, In]>, Source<bf16, Chip, m![Out, K]>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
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
    ) -> Result<Self::In<To>, LoadError> {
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

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let lora_a = path.push("lora_a", |p| {
            A::zip::<Base, Patch, Out, O>(&base.lora_a.weight, &patch.lora_a.weight, op, p)
        })?;
        let lora_b = path.push("lora_b", |p| {
            B::zip::<Base, Patch, Out, O>(&base.lora_b.weight, &patch.lora_b.weight, op, p)
        })?;
        Ok(Term {
            lora_a: Affine::new(lora_a, ()),
            lora_b: Affine::new(lora_b, ()),
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("lora_a", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.lora_a.weight, &patch.lora_a.weight, op, p)
        })?;
        path.push("lora_b", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.lora_b.weight, &patch.lora_b.weight, op, p)
        })
    }
}

impl<T: Footprint> Footprint for GateUp<T> {
    const SIZE: usize = T::SIZE;
}

impl<In: AxisName, Out: AxisName, K: AxisName> Load
    for GateUp<Term<Source<bf16, Chip, m![K, In]>, Source<bf16, Chip, m![Out, K]>>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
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

impl<T: Transfer> Transfer for GateUp<T> {
    type In<X: Memory> = GateUp<T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        T::map::<From, To, O>(&from.0, op, path).map(GateUp)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        T::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, path).map(GateUp)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        T::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
    }
}

// MoE TopK, Normalize, and Reduce

impl<Experts, Selected, C, Ranks: Footprint> Footprint for TopK<Experts, Selected, C, Ranks> {
    const SIZE: usize = Ranks::SIZE;
}

impl<Experts: AxisName, Selected, C: M + 'static, Ranks> Load for TopK<Experts, Selected, C, Ranks>
where
    Ranks: HostTarget<i32, m![{ C }, { m![Experts] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("ranks", "ranks", |l| {
                Ranks::from_const(l, |_| {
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

impl<Experts, Selected, C, Ranks: Transfer> Transfer for TopK<Experts, Selected, C, Ranks> {
    type In<X: Memory> = TopK<Experts, Selected, C, Ranks::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("ranks", |p| Ranks::map::<From, To, O>(&from.ranks, op, p))
            .map(TopK::new)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("ranks", |p| {
            Ranks::zip::<Base, Patch, Out, O>(&base.ranks, &patch.ranks, op, p)
        })
        .map(TopK::new)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("ranks", |p| {
            Ranks::overwrite::<Target, Patch, O>(&mut target.ranks, &patch.ranks, op, p)
        })
    }
}

impl Footprint for Normalize {
    const SIZE: usize = 0;
}

impl Load for Normalize {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Normalize {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl<P> Footprint for Reduce<P> {
    const SIZE: usize = 0;
}

impl<P> Load for Reduce<P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self::default()))
    }
}

impl<P> Transfer for Reduce<P> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}
