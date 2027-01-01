//! Grouped-query attention over the windows of each row's paged history.

use crate::Module;
use crate::functional::attention;
use crate::functional::attention::Strategy;
use crate::functional::attention::gqa::paged::{Pages, Query, Read};
use crate::functional::attention::gqa::{Attended, History, Paged, Window};
use crate::functional::attention::{ScaledDotProductAttention, scaled_dot_product_attention};
use crate::modules::attention::dot_product::DotProduct;
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::scalar::{F32, Readable};
use crate::tensor::{dm, live::Live, prelude::*};
use std::marker::PhantomData;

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
    for DotProduct<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>, { Strategy::Windows }>
where
    S: Window<Rows, KvHeads, Head>,
{
    type Output = Attended<Rows, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        input: History<'a, Rows, KvHeads, Groups, Head, Windows, S>,
    ) -> Self::Output {
        scaled_dot_product_attention(device, (input, self.scale))
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Queries: AxisName,
    const SCALE: usize,
    D: Readable,
    Chip: M,
>
    Module<(
        &Query<Queries, Head, Chip>,
        &Blocks<Heads, Head, Block, D, Chip>,
        &Read<Windows, Chip>,
    )> for DotProduct<PhantomData<(Heads, Groups, Head)>, F32<SCALE>, { Strategy::Windows }>
where
    for<'r> (
        &'r Query<Queries, Head, Chip>,
        &'r Blocks<Heads, Head, Block, D, Chip>,
        &'r Read<Windows, Chip>,
        PhantomData<Groups>,
        F32<SCALE>,
    ): ScaledDotProductAttention<Output = Query<Queries, Head, Chip>>,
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
        scaled_dot_product_attention(
            device,
            (query, cache, read, PhantomData::<Groups>, self.scale),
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
    )> for DotProduct<PhantomData<(Heads, Groups, Head)>, F32<SCALE>, { Strategy::Windows }>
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
        let mut heads = dm();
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
