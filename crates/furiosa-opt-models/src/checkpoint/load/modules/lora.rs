//! [`Load`] implementations for the terms of LoRA adapters.

use crate::Error;
use crate::checkpoint::load::RawReader;
use crate::checkpoint::tree::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::modules::linear::Affine;
use furiosa_opt_kernels::modules::lora::{GateUp, Layer, RANK, Term};
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_std::prelude::*;

const FACTORS: [&str; 2] = ["lora_A.weight", "lora_B.weight"];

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
        let [a, b] = [("lora_a.weight", FACTORS[0]), ("lora_b.weight", FACTORS[1])]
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
            a: loader.row(&a_name, 0, rank * inputs),
            b: loader.row(&b_name, 0, outputs * rank),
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
    let a = Reader::new(move || {
        let mut a = vec![bf16::from_f32(0.0); K::SIZE * In::SIZE];
        for (part, stored) in parts.iter().enumerate() {
            let Some(stored) = stored else { continue };
            for (into, value) in a[part * columns * In::SIZE..]
                .iter_mut()
                .zip(stored.a.read()?)
            {
                *into = bf16::from_f32(value);
            }
        }
        Ok(a)
    });
    let b = Reader::new(move || {
        let mut b = vec![bf16::from_f32(0.0); Out::SIZE * K::SIZE];
        let rows = Out::SIZE / N;
        for (part, stored) in expands.iter().enumerate() {
            let Some(stored) = stored else { continue };
            for (row, values) in stored.b.read()?.chunks_exact(stored.rank).enumerate() {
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
    let lora_a = Source::new([Some(a.bytes())]);
    let lora_b = Source::new([Some(b.bytes())]);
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

impl<Query: Load, Key: Load, Value: Load, Output: Load, GateUp: Load, Down: Load> Load
    for Layer<Query, Key, Value, Output, GateUp, Down>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[
                ("q_proj", "self_attn.q_proj"),
                ("k_proj", "self_attn.k_proj"),
                ("v_proj", "self_attn.v_proj"),
                ("o_proj", "self_attn.o_proj"),
                ("gate_up", "mlp"),
                ("down_proj", "mlp.down_proj"),
            ],
            Self::build,
        )
    }
}
