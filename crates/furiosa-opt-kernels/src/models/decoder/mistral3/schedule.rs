//! Mistral 3's schedule: the program of the layer Llama shares with Qwen3, its queries turned by the
//! tempered rotation.

use super::{CONFIG, DEPTH, Mistral3ForCausalLM};
use crate::models::decoder::qwen3::dense;
use crate::models::decoder::{self, launch, llama, mistral};
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Mistral3ForCausalLM>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), tokens)): (
            &'i mut decoder::Input<'a, CONFIG>,
            decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = launch::run_body::<CONFIG, _, DEPTH, { mistral::NORM_EPSILON }>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                dense::forward::<CONFIG, llama::Dense<CONFIG>, DEPTH, { mistral::NORM_EPSILON }>(
                    device, stack, None, hidden, launch,
                )
            },
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}
