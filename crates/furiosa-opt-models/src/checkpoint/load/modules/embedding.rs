//! [`Load`] of a vocabulary's table, for its embedding and the head that shares its form.

use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader, TensorView};
use furiosa_opt_kernels::modules::language::{Embedding, Engram};
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, C: M + 'static, S: M + 'static> Load
    for Embedding<Vocabulary, Hidden, Chips, Source<bf16, C, S>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", |l| l.leaf(embedding_table::<Vocabulary, Hidden>))
                .map(Self::new)
        })
    }
}

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, E: M, H: M, C: M + 'static, S: M + 'static>
    Load for Embedding<Vocabulary, Hidden, Chips, Parameter<E, H, Source<bf16, C, S>>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", |l| l.leaf(embedding_table::<Vocabulary, Hidden>))
                .map(|table| Self::new(Parameter::new(table)))
        })
    }
}

impl<P: Load, G: Load> Load for Engram<P, G> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            // Host DRAM maps `embed.weight` and `embed.scale` separately via `engram::Table::open`.
            l.ignore("embed");
            let mut children = Children::default();
            let wkv = children.ask(l.field("wkv", P::load))?;
            let q_weight = children.ask(l.field("q_weight", G::load))?;
            let k_weight = children.ask(l.field("k_weight", G::load))?;
            let ((wkv, q_weight), k_weight) = children.node(wkv.zip(q_weight).zip(k_weight))?;
            Ok(Self {
                wkv,
                q_weight,
                k_weight,
            })
        })
    }
}

/// The BF16 rows of a vocabulary's tokens, then zero rows up to `Vocabulary`.
pub(in crate::checkpoint::load) fn embedding_table<Vocabulary: AxisName, Hidden: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<Reader<HostTensor<bf16, m![Vocabulary, Hidden]>>, Error> {
    // Check the tensor header before reading config so absent delta leaves stay cleanly optional.
    let (_, (_, shape)) = loader.header()?;
    let rows = vocab_rows(loader, shape, Vocabulary::SIZE)?;
    let (name, dtype) = loader.expect_shape(&[rows, Hidden::SIZE])?;
    TensorView::admit_bf16(dtype, &name)?;
    let stored = loader.stored(&name);
    Ok(Reader::new(move || {
        let view = stored.view();
        let total = Vocabulary::SIZE * Hidden::SIZE * size_of::<bf16>();
        let mut table = view.bf16(&name)?.into_owned();
        table.resize(total, 0);
        TensorView::typed(HostBuffer::from_vec(table), &name)
    }))
}

/// The rows a vocabulary's table of `shape` holds, at most `capacity`: the config's `vocab_size`, or
/// those stored in an update, which has no config.
fn vocab_rows(loader: &mut Loader<'_>, shape: &[usize], capacity: usize) -> Result<usize, Error> {
    if !loader.is_optional() || !loader.document().1.is_null() {
        return vocab_size(loader, capacity);
    }
    let rows = shape.first().copied();
    rows.filter(|rows| (1..=capacity).contains(rows))
        .ok_or_else(|| Error::InvalidData {
            name: loader.name(),
            reason: format!("shape {shape:?} holds no token count of at most {capacity}"),
        })
}

/// The config's `vocab_size`, a token count of at most `capacity`.
pub(super) fn vocab_size(loader: &mut Loader<'_>, capacity: usize) -> Result<usize, Error> {
    let (name, tokens) = loader.config_value("vocab_size")?;
    tokens
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        .filter(|count| (1..=capacity).contains(count))
        .ok_or_else(|| Error::InvalidData {
            name,
            reason: format!("{tokens} is not a token count of at most {capacity}"),
        })
}

#[cfg(test)]
mod tests {
    use super::vocab_rows;
    use crate::Error;
    use crate::checkpoint::{Checkpoint, Loader};

    /// A vocabulary table of an update, which has no config, holds the rows it stores, at most the
    /// leaf's; one of a whole checkpoint needs the config's count.
    #[test]
    fn counts_the_vocabulary_rows_of_an_update() {
        let empty = Checkpoint::default();
        let rows = |mut loader: Loader<'_>, rows| vocab_rows(&mut loader, &[rows, 4], 8);
        assert_eq!(rows(Loader::delta(&empty), 6).unwrap(), 6);
        assert!(matches!(
            rows(Loader::delta(&empty), 9),
            Err(Error::InvalidData { .. })
        ));
        assert!(matches!(
            rows(Loader::new(&empty), 6),
            Err(Error::Missing(names)) if names == ["config.json:vocab_size"]
        ));
    }
}
