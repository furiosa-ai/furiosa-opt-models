//! Attention over a launch's packed work.

use crate::Module;
use crate::functional::attention;
use crate::functional::attention::full::paged;
use crate::functional::attention::full::paged::{Cache, Context, Retained, Rows};
use crate::functional::attention::gqa::Attended;
use crate::modules::attention::dot_product::Attention;
use crate::tensor::Chip;
use crate::tensor::cache::{Blocks, Layer};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl<
    Reach: AxisName,
    Sequences: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Scale: Copy + Into<f32>,
    Waves: AxisName,
    W: AxisName,
    L: AxisName,
    H,
>
    Module<(
        &Rows<Reach, Heads, Groups, Head>,
        &Retained<'_, Reach, Heads, Head>,
        &Context<'_, Sequences, Heads, Groups, Head, Waves, W, L>,
        &mut H,
        &mut Rows<Reach, Heads, Groups, Head>,
    )> for Attention<PhantomData<(Heads, Groups, Head)>, Scale>
where
    H: FnMut(&mut Device),
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (query, history, work, boundary, attended): (
            &Rows<Reach, Heads, Groups, Head>,
            &Retained<'_, Reach, Heads, Head>,
            &Context<'_, Sequences, Heads, Groups, Head, Waves, W, L>,
            &mut H,
            &mut Rows<Reach, Heads, Groups, Head>,
        ),
    ) {
        paged::scaled_dot_product_attention_retained(
            device,
            query,
            history,
            work,
            boundary,
            attended,
            self.scale.into(),
        )
    }
}

/// Every live row's query attends its visible keys, as the 5-tuple form does with no boundary,
/// into attended rows it returns.
impl<
    'a,
    Reach: AxisName,
    Sequences: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Scale: Copy + Into<f32>,
    Waves: AxisName,
    W: AxisName,
    L: AxisName,
>
    Module<(
        &Rows<Reach, Heads, Groups, Head>,
        Retained<'a, Reach, Heads, Head>,
        &Context<'_, Sequences, Heads, Groups, Head, Waves, W, L>,
    )> for Attention<PhantomData<(Heads, Groups, Head)>, Scale>
{
    type Output = Rows<Reach, Heads, Groups, Head>;

    fn forward(
        &self,
        context: &mut Device,
        (query, history, work): (
            &Rows<Reach, Heads, Groups, Head>,
            Retained<'a, Reach, Heads, Head>,
            &Context<'_, Sequences, Heads, Groups, Head, Waves, W, L>,
        ),
    ) -> Self::Output {
        let mut attended = Rows::new();
        self.forward(
            context,
            (
                query,
                &history,
                work,
                &mut |_: &mut Device| {},
                &mut attended,
            ),
        );
        attended
    }
}

impl<
    R: AxisName,
    Sequences: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Scale: Copy + Into<f32>,
    Waves: AxisName,
    W: AxisName,
>
    Module<(
        &Live<attention::Heads<R, Heads, Groups, Head>, R>,
        Layer<&Blocks<Heads, Head>>,
        &Context<'_, Sequences, Heads, Groups, Head, Waves, W, R>,
    )> for Attention<PhantomData<(Heads, Groups, Head)>, Scale>
{
    type Output = Live<Attended<R, Heads, Groups, Head>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (query, pool, work): (
            &Live<attention::Heads<R, Heads, Groups, Head>, R>,
            Layer<&Blocks<Heads, Head>>,
            &Context<'_, Sequences, Heads, Groups, Head, Waves, W, R>,
        ),
    ) -> Self::Output {
        paged::scaled_dot_product_attention(device, query, pool, work, self.scale.into())
    }
}

impl<
    'a,
    's,
    'q,
    'k,
    'v,
    'c,
    'w,
    Reach: AxisName,
    Sequences: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    Cap: AxisName,
    const SCALE: usize,
>
    Module<(
        &'a Cache<'s, Heads, Head, Reach, Cap>,
        (
            &'q Rows<Reach, Heads, Groups, Head>,
            &'k HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
            &'v HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
        ),
        &'c Context<'w, Sequences, Heads, Groups, Head, Waves, W, Cap>,
        usize,
    )> for Attention<PhantomData<(Heads, Groups, Head)>, crate::tensor::scalar::F32<SCALE>>
{
    type Output = Rows<Reach, Heads, Groups, Head>;

    fn forward(
        &self,
        context: &mut Device,
        (cache, (query, key, value), work, layer): (
            &'a Cache<'s, Heads, Head, Reach, Cap>,
            (
                &'q Rows<Reach, Heads, Groups, Head>,
                &'k HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
                &'v HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
            ),
            &'c Context<'w, Sequences, Heads, Groups, Head, Waves, W, Cap>,
            usize,
        ),
    ) -> Self::Output {
        let history = Retained {
            pool: Layer {
                blocks: cache.blocks,
                entry: layer * cache.stride,
            },
            key,
            value,
        };
        self.forward(context, (query, history, work))
    }
}
