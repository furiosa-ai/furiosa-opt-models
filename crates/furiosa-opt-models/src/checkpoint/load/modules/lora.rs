//! [`Load`] implementations for the terms of LoRA adapters.

use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::modules::lora::{Layer, RANK, Rank, Term};
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_std::prelude::*;

const FACTORS: [&str; 2] = ["lora_A.weight", "lora_B.weight"];

/// The columns of a term for `N` modules.
type Columns<const N: usize> = Symbol<Rank<N>>;

/// One adapter module's factors: `[rank, inputs]` and `[outputs, rank]` values.
#[derive(Clone)]
struct StoredLora {
    rank: usize,
    a: Reader<Vec<f32>>,
    b: Reader<Vec<f32>>,
}

impl StoredLora {
    fn read(
        loader: &mut Loader<'_>,
        (inputs, outputs): (usize, usize),
    ) -> Result<Option<Self>, Error> {
        let [a, b] = FACTORS.map(|factor| loader.field(factor, Loader::header));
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
            &[rank, stored] if stored == inputs && (1..=RANK).contains(&rank) => rank,
            &[rank, stored] if stored == inputs => {
                let reason = format!("of rank {rank}, not 1 to the {RANK} a term holds");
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

    /// The term whose rank columns hold those of each of `parts` in turn, [`RANK`] a part, and
    /// whose output rows are split evenly among them; an absent part is zero.
    fn join<In: AxisName, Out: AxisName, const N: usize>(
        parts: [Option<Self>; N],
    ) -> Term<Source<bf16, Chip, m![{ Columns<N> }, In]>, Source<bf16, Chip, m![Out, { Columns<N> }]>>
    {
        let expands = parts.clone();
        let a = Reader::new(move || {
            let mut a = vec![bf16::from_f32(0.0); Rank::<N>::SIZE * In::SIZE];
            for (part, stored) in parts.iter().enumerate() {
                let Some(stored) = stored else { continue };
                for (into, value) in a[part * RANK * In::SIZE..].iter_mut().zip(stored.a.read()?) {
                    *into = bf16::from_f32(value);
                }
            }
            Ok(a)
        });
        let b = Reader::new(move || {
            let mut b = vec![bf16::from_f32(0.0); Out::SIZE * Rank::<N>::SIZE];
            let rows = Out::SIZE / N;
            for (part, stored) in expands.iter().enumerate() {
                let Some(stored) = stored else { continue };
                for (row, values) in stored.b.read()?.chunks_exact(stored.rank).enumerate() {
                    let into = &mut b[(part * rows + row) * Rank::<N>::SIZE + part * RANK..];
                    for (into, &value) in into.iter_mut().zip(values) {
                        *into = bf16::from_f32(value);
                    }
                }
            }
            Ok(b)
        });
        Term {
            lora_a: Linear::new(Source::parsed(vec![Some(a)], None), ()),
            lora_b: Linear::new(Source::parsed(vec![Some(b)], None), ()),
        }
    }
}

impl<In: AxisName, Out: AxisName> Load
    for Term<
        Source<bf16, Chip, m![{ Columns<1> }, In]>,
        Source<bf16, Chip, m![Out, { Columns<1> }]>,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let stored = StoredLora::read(l, (In::SIZE, Out::SIZE))?;
            Ok(StoredLora::join::<_, _, 1>([stored]))
        })
    }
}

/// A feed-forward's gate and up projections, which the model computes as one.
impl<In: AxisName, Out: AxisName> Load
    for Term<
        Source<bf16, Chip, m![{ Columns<2> }, In]>,
        Source<bf16, Chip, m![Out, { Columns<2> }]>,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const { assert!(Out::SIZE.is_multiple_of(2)) };
        loader.strict(|l| {
            let mut part = |name| l.field(name, |l| StoredLora::read(l, (In::SIZE, Out::SIZE / 2)));
            let stored = [part("gate_proj")?, part("up_proj")?];
            Ok(StoredLora::join::<_, _, 2>(stored))
        })
    }
}

impl<Query: Load, Key: Load, Value: Load, Output: Load, GateUp: Load, Down: Load> Load
    for Layer<Query, Key, Value, Output, GateUp, Down>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(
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
