//! Grouped-query attention over the windows of each row's paged history.

use crate::Module;
use crate::functional::attention;
use crate::functional::attention::gqa::paged::{Pages, Query, Read};
use crate::functional::attention::gqa::{Attended, History, Paged, Source, paged};
use crate::functional::attention::{Strategy, gqa};
use crate::functional::elementwise::cast::CastTo;
use crate::modules::attention::dot_product::Attention;
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::live::Live;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Grouped-query attention of `KvHeads` KV heads of `Groups` query heads of `Head` channels over
/// the windows of each row's paged history, every score multiplied by the FP32 of bits `SCALE`.
pub(crate) type Windowed<KvHeads, Groups, Head, const SCALE: usize> =
    Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>, { Strategy::Windows }>;

impl<
    'a,
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    S,
    const SCALE: usize,
> Module<History<'a, Rows, KvHeads, Groups, Head, Windows, S>>
    for Windowed<KvHeads, Groups, Head, SCALE>
where
    S: Source<Rows, KvHeads, Head>,
{
    type Output = Attended<Rows, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        input: History<'a, Rows, KvHeads, Groups, Head, Windows, S>,
    ) -> Self::Output {
        gqa::scaled_dot_product_attention::<Rows, KvHeads, Groups, Head, Windows, S, SCALE>(
            device, input,
        )
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Queries: AxisName,
    const SCALE: usize,
    D: MaterializableScalar + FetchCast<f32>,
    Chip: M,
>
    Module<(
        &Query<Queries, Head, Chip>,
        &Blocks<Heads, Head, Block, D, Chip>,
        &Read<Windows, Chip>,
    )> for Windowed<Heads, Groups, Head, SCALE>
where
    D: CastTo<bf16>,
{
    type Output = Query<Queries, Head, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        (query, cache, read): (
            &Query<Queries, Head, Chip>,
            &Blocks<Heads, Head, Block, D, Chip>,
            &Read<Windows, Chip>,
        ),
    ) -> Self::Output {
        paged::scaled_dot_product_attention::<Heads, Groups, Head, Windows, Queries, SCALE, D, Chip>(
            device, query, cache, read,
        )
    }
}

/// Each live row's queries, as attention projects them, attend over the pages its row of the
/// read operand names in the layer's blocks; a row group past the live rows reads nothing.
impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    const SCALE: usize,
>
    Module<(
        &Live<attention::Heads<Rows, Heads, Groups, Head>, Rows>,
        &Blocks<Heads, Head>,
        &Pages<Rows, Windows>,
    )> for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = Live<Attended<Rows, Heads, Groups, Head>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (query, blocks, read): (
            &Live<attention::Heads<Rows, Heads, Groups, Head>, Rows>,
            &Blocks<Heads, Head>,
            &Pages<Rows, Windows>,
        ),
    ) -> Self::Output {
        let mut heads = DmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (query.value().view(), heads.view_mut()),
        );
        let history = Paged {
            blocks,
            table: &read.table,
            lengths: &read.lengths,
        };
        query.with(self.forward(
            device,
            (&heads, &history, &read.bias, &read.rest, query.with(())),
        ))
    }
}
