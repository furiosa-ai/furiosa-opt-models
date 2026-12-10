//! Host [`Trace`] and device [`Eval`] dispatchers for the ten real-`Module` catalog families.

use super::super::tagless::{Eval, Schedule, Trace};
use super::catalog::{
    adaptive_diffusion_block, audio_snake_codec, compressed_latent_hyper_moe, dense_bf16_decoder,
    dense_fp8_tp2_decoder, hybrid_gated_delta_decoder, hybrid_grouped_moe_tp2,
    hybrid_hyper_moe_tp4, nvfp4_sandwich_decoder, sparse_moe_decoder,
};
use super::mappings::M_HBM_IO;
use crate::Op;
use crate::modules::residual::hyper::HyperMix;
use crate::ops::convolution::windowed::{PadMode, WindowedConv};
use crate::ops::linear::grouped_moe::GroupedMoe;
use crate::ops::normalization::sandwich::Sandwich;
use crate::ops::pointwise::snake::Snake;
use crate::ops::recurrent::gated_delta::GatedDelta;
use furiosa_opt_std::prelude::Device;

#[derive(Clone, Copy)]
struct Mix(f32);

impl Op<f32> for Mix {
    type Output = f32;

    fn forward(&self, _: &mut Device, x: f32) -> f32 {
        x * self.0 + 0.25
    }
}

impl Op<&f32> for Mix {
    type Output = f32;

    fn forward(&self, _: &mut Device, x: &f32) -> f32 {
        x * self.0 + 0.25
    }
}

impl Op<(&f32, &f32)> for Mix {
    type Output = f32;

    fn forward(&self, _: &mut Device, (a, b): (&f32, &f32)) -> f32 {
        (a + b) * self.0
    }
}

/// Runs [`Trace`] over the named real-`Module` catalog family and returns its reified AST.
pub fn trace_catalog_family(family: &str) -> Option<Trace> {
    let mut trace = Trace::new(family);
    let x = trace.param::<f32>("x", M_HBM_IO);
    let out = run_catalog_family(family, &mut trace, x)?;
    trace.finish(out);
    Some(trace)
}

/// Executes the named real-`Module` catalog family on `device` under [`Eval`].
pub fn eval_catalog_family(device: &mut Device, family: &str, x: f32) -> Option<f32> {
    let mut eval = Eval::new(device);
    run_catalog_family(family, &mut eval, x)
}

fn run_catalog_family<S: Schedule>(family: &str, s: &mut S, x: S::Val<f32>) -> Option<S::Val<f32>> {
    let m = Mix(0.5);
    let sw = Sandwich::new(m, m, m, m);
    let gdn = GatedDelta::<4, 16, 128, 4, _, _, _>::new(m, m, m);
    let hmix = HyperMix::<4, 1, _, _, _>::new(m, m, m);
    let moe8 = GroupedMoe::<8, 2, _, _>::new(m, m, ());
    let moe16 = GroupedMoe::<16, 4, _, _>::new(m, m, ());
    let stem = WindowedConv::<7, 1, 1, _>::new(m, PadMode::Causal);
    let conv = WindowedConv::<7, 2, 1, _>::new(m, PadMode::Reflect);
    let snake = Snake::new(1.0_f32, 4.0_f32);
    let out = match family {
        "dense_bf16_decoder" => dense_bf16_decoder(s, x, (&m, &m, &m), (&m, &m)),
        "dense_fp8_tp2_decoder" => dense_fp8_tp2_decoder(s, x, (&m, &m, &m), (&m, &m, &m)),
        "nvfp4_sandwich_decoder" => nvfp4_sandwich_decoder(s, x, (&m, &m, &m), [&sw, &sw]),
        "audio_snake_codec" => audio_snake_codec(s, x, (&m, &m, &m), (&stem, &conv), &snake),
        "hybrid_gated_delta_decoder" => {
            hybrid_gated_delta_decoder(s, x, (&m, &m, &m), &gdn, (&m, &m))
        }
        "hybrid_hyper_moe_tp4" => hybrid_hyper_moe_tp4(s, x, (&m, &m, &m), &gdn, (&hmix, &moe8)),
        "hybrid_grouped_moe_tp2" => hybrid_grouped_moe_tp2(s, x, (&m, &m, &m), (&gdn, &moe8)),
        "compressed_latent_hyper_moe" => {
            compressed_latent_hyper_moe(s, x, (&m, &m, &m), &m, (&hmix, &moe16))
        }
        "adaptive_diffusion_block" => adaptive_diffusion_block(s, x, (&m, &m, &m), [&sw, &sw]),
        "sparse_moe_decoder" => sparse_moe_decoder(s, x, (&m, &m, &m), (&m, &moe8)),
        _ => return None,
    };
    Some(out)
}
