//! Bidirectional attention in a single pass over the keys.

use crate::Module;
use crate::functional::attention::flash::single_pass::Visibility;
use crate::functional::attention::flash::{KeyCount, Queries, Tokens};
use crate::functional::attention::scaled_dot_product_attention;
use crate::functional::attention::{Flash, Strategy};
use crate::modules::attention::dot_product::DotProduct;
use crate::tensor::live::Live;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

impl<
    R: AxisName,
    Spans: AxisName,
    Pairs: AxisName,
    Heads: AxisName,
    Chips: M,
    V: Visibility<Spans, Chips>,
    const BITS: usize,
>
    Module<(
        &Queries<R, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        (&V, &KeyCount<Spans, Chips>),
    )>
    for DotProduct<
        std::marker::PhantomData<Heads>,
        F32<BITS>,
        { Strategy::Items },
        { Flash::SinglePass },
    >
{
    type Output = Queries<R, Pairs, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (visible, spans)): (
            &Queries<R, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            (&V, &KeyCount<Spans, Chips>),
        ),
    ) -> Self::Output {
        self.forward(
            device,
            (Live::all().with(query), key, value, (visible, spans)),
        )
        .into_value()
    }
}

impl<
    R: AxisName,
    Spans: AxisName,
    Pairs: AxisName,
    Heads: AxisName,
    Chips: M,
    V: Visibility<Spans, Chips>,
    const BITS: usize,
>
    Module<(
        Live<&Queries<R, Pairs, Chips>, R>,
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        (&V, &KeyCount<Spans, Chips>),
    )>
    for DotProduct<
        std::marker::PhantomData<Heads>,
        F32<BITS>,
        { Strategy::Items },
        { Flash::SinglePass },
    >
{
    type Output = Live<Queries<R, Pairs, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, visibility): (
            Live<&Queries<R, Pairs, Chips>, R>,
            &Tokens<Spans, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            (&V, &KeyCount<Spans, Chips>),
        ),
    ) -> Self::Output {
        const {
            assert!(
                Heads::SIZE == 2 * Pairs::SIZE,
                "a chip attends its heads in pairs"
            )
        };
        scaled_dot_product_attention(device, (query, key, value, visibility, self.scale))
    }
}
