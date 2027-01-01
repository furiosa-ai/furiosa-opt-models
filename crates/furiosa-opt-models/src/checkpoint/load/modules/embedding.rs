//! [`Load`] of a vocabulary's table, for its embedding and the head that shares its form.

use crate::Error;
use crate::checkpoint::codec::TensorView;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Load, Loader, Reader};
use furiosa_opt_kernels::modules::language::Embedding;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;

/// The BF16 rows of a vocabulary's tokens, then zero rows up to `Vocabulary`.
pub(in crate::checkpoint::load) fn embedding_table<Vocabulary: AxisName, Hidden: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<Reader<HostTensor<bf16, m![Vocabulary, Hidden]>>, Error> {
    // Check the tensor header before reading config so absent delta leaves stay cleanly optional.
    let (_, (_, shape)) = loader.header()?;
    let rows = loader.vocab_rows(shape, Vocabulary::SIZE)?;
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

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, P> Load
    for Embedding<Vocabulary, Hidden, Chips, P>
where
    P: Target<Reader<HostTensor<bf16, m![Vocabulary, Hidden]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                l.leaf(embedding_table::<Vocabulary, Hidden>)
            })
            .map(Self::new)
        })
    }
}
