//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for MiniMax H3 audio
//! decoder and BigVGAN structs.

use furiosa_opt_kernels::Named;
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::input::{
    BiasLayout, C1024, Folded, K7, Layout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::{StageChain, WaveformHead};
use furiosa_opt_kernels::models::diffusion::{AmpBlock, AmpUnit, BigVGAN, BigVganStage};
use furiosa_opt_kernels::ops::convolution::Coefficients;
use furiosa_opt_kernels::ops::convolution::input::{Latent, Lifted};
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::{AxisName, M, bf16, m};

use super::super::{HostReader, HostTarget, ready_vec};
use crate::checkpoint::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};

const PROJECTED: usize = 2048;

// StageChain

impl<
    S0: Footprint,
    S1: Footprint,
    S2: Footprint,
    S3: Footprint,
    S4: Footprint,
    S5: Footprint,
    S6: Footprint,
> Footprint for StageChain<S0, S1, S2, S3, S4, S5, S6>
{
    const SIZE: usize = S0::SIZE + S1::SIZE + S2::SIZE + S3::SIZE + S4::SIZE + S5::SIZE + S6::SIZE;
}

impl<S0: Load, S1: Load, S2: Load, S3: Load, S4: Load, S5: Load, S6: Load> Load
    for StageChain<S0, S1, S2, S3, S4, S5, S6>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let stage0 = children.ask(l.field("stage0", "", S0::load))?;
            let stage1 = children.ask(l.field("stage1", "", S1::load))?;
            let stage2 = children.ask(l.field("stage2", "", S2::load))?;
            let stage3 = children.ask(l.field("stage3", "", S3::load))?;
            let stage4 = children.ask(l.field("stage4", "", S4::load))?;
            let stage5 = children.ask(l.field("stage5", "", S5::load))?;
            let stage6 = children.ask(l.field("stage6", "", S6::load))?;
            let node = match (stage0, stage1, stage2, stage3, stage4, stage5, stage6) {
                (
                    Some(stage0),
                    Some(stage1),
                    Some(stage2),
                    Some(stage3),
                    Some(stage4),
                    Some(stage5),
                    Some(stage6),
                ) => Some(Self {
                    stage0,
                    stage1,
                    stage2,
                    stage3,
                    stage4,
                    stage5,
                    stage6,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<
    S0: Transfer,
    S1: Transfer,
    S2: Transfer,
    S3: Transfer,
    S4: Transfer,
    S5: Transfer,
    S6: Transfer,
> Transfer for StageChain<S0, S1, S2, S3, S4, S5, S6>
{
    type In<X: Memory> =
        StageChain<S0::In<X>, S1::In<X>, S2::In<X>, S3::In<X>, S4::In<X>, S5::In<X>, S6::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let stage0 = path.push("stage0", |p| S0::map::<From, To, O>(&from.stage0, op, p))?;
        let stage1 = path.push("stage1", |p| S1::map::<From, To, O>(&from.stage1, op, p))?;
        let stage2 = path.push("stage2", |p| S2::map::<From, To, O>(&from.stage2, op, p))?;
        let stage3 = path.push("stage3", |p| S3::map::<From, To, O>(&from.stage3, op, p))?;
        let stage4 = path.push("stage4", |p| S4::map::<From, To, O>(&from.stage4, op, p))?;
        let stage5 = path.push("stage5", |p| S5::map::<From, To, O>(&from.stage5, op, p))?;
        let stage6 = path.push("stage6", |p| S6::map::<From, To, O>(&from.stage6, op, p))?;
        Ok(StageChain {
            stage0,
            stage1,
            stage2,
            stage3,
            stage4,
            stage5,
            stage6,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let stage0 = path.push("stage0", |p| {
            S0::zip::<Base, Patch, Out, O>(&base.stage0, &patch.stage0, op, p)
        })?;
        let stage1 = path.push("stage1", |p| {
            S1::zip::<Base, Patch, Out, O>(&base.stage1, &patch.stage1, op, p)
        })?;
        let stage2 = path.push("stage2", |p| {
            S2::zip::<Base, Patch, Out, O>(&base.stage2, &patch.stage2, op, p)
        })?;
        let stage3 = path.push("stage3", |p| {
            S3::zip::<Base, Patch, Out, O>(&base.stage3, &patch.stage3, op, p)
        })?;
        let stage4 = path.push("stage4", |p| {
            S4::zip::<Base, Patch, Out, O>(&base.stage4, &patch.stage4, op, p)
        })?;
        let stage5 = path.push("stage5", |p| {
            S5::zip::<Base, Patch, Out, O>(&base.stage5, &patch.stage5, op, p)
        })?;
        let stage6 = path.push("stage6", |p| {
            S6::zip::<Base, Patch, Out, O>(&base.stage6, &patch.stage6, op, p)
        })?;
        Ok(StageChain {
            stage0,
            stage1,
            stage2,
            stage3,
            stage4,
            stage5,
            stage6,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("stage0", |p| {
            S0::overwrite::<Target, Patch, O>(&mut target.stage0, &patch.stage0, op, p)
        })?;
        path.push("stage1", |p| {
            S1::overwrite::<Target, Patch, O>(&mut target.stage1, &patch.stage1, op, p)
        })?;
        path.push("stage2", |p| {
            S2::overwrite::<Target, Patch, O>(&mut target.stage2, &patch.stage2, op, p)
        })?;
        path.push("stage3", |p| {
            S3::overwrite::<Target, Patch, O>(&mut target.stage3, &patch.stage3, op, p)
        })?;
        path.push("stage4", |p| {
            S4::overwrite::<Target, Patch, O>(&mut target.stage4, &patch.stage4, op, p)
        })?;
        path.push("stage5", |p| {
            S5::overwrite::<Target, Patch, O>(&mut target.stage5, &patch.stage5, op, p)
        })?;
        path.push("stage6", |p| {
            S6::overwrite::<Target, Patch, O>(&mut target.stage6, &patch.stage6, op, p)
        })
    }
}

// WaveformHead

impl<Activation: Footprint, Waveform: Footprint> Footprint for WaveformHead<Activation, Waveform> {
    const SIZE: usize = Activation::SIZE + Waveform::SIZE;
}

impl<Activation: Load, Waveform: Load> Load for WaveformHead<Activation, Waveform> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let activation_post =
                children.ask(l.field("activation_post", "activation_post", Activation::load))?;
            let conv_post = children.ask(l.field("conv_post", "conv_post", Waveform::load))?;
            let (activation_post, conv_post) = children.node(activation_post.zip(conv_post))?;
            Ok(Self {
                activation_post,
                conv_post,
            })
        })
    }
}

impl<Activation: Transfer, Waveform: Transfer> Transfer for WaveformHead<Activation, Waveform> {
    type In<X: Memory> = WaveformHead<Activation::In<X>, Waveform::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let activation_post = path.push("activation_post", |p| {
            Activation::map::<From, To, O>(&from.activation_post, op, p)
        })?;
        let conv_post = path.push("conv_post", |p| {
            Waveform::map::<From, To, O>(&from.conv_post, op, p)
        })?;
        Ok(WaveformHead {
            activation_post,
            conv_post,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let activation_post = path.push("activation_post", |p| {
            Activation::zip::<Base, Patch, Out, O>(
                &base.activation_post,
                &patch.activation_post,
                op,
                p,
            )
        })?;
        let conv_post = path.push("conv_post", |p| {
            Waveform::zip::<Base, Patch, Out, O>(&base.conv_post, &patch.conv_post, op, p)
        })?;
        Ok(WaveformHead {
            activation_post,
            conv_post,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("activation_post", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation_post,
                &patch.activation_post,
                op,
                p,
            )
        })?;
        path.push("conv_post", |p| {
            Waveform::overwrite::<Target, Patch, O>(&mut target.conv_post, &patch.conv_post, op, p)
        })
    }
}

// Folded

impl<C: M, T: Footprint, B: Footprint> Footprint for Folded<C, T, B> {
    const SIZE: usize = Coefficients::<Lifted, C1024, K7, C, T>::SIZE + B::SIZE;
}

impl<C: M + 'static, T, B> Load for Folded<C, T, B>
where
    T: HostTarget<bf16, m![{ C }, { Layout }]>,
    B: HostTarget<f32, m![{ C }, { BiasLayout }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", |l| {
                Coefficients::<Lifted, C1024, K7, C, T>::from_builder(l, folded_coefficients::<C>)
            }))?;
            let bias = children.ask(l.field("bias", "decoder.conv_pre.bias", |l| {
                B::from_builder(l, folded_bias::<C>)
            }))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self { weight, bias })
        })
    }
}

impl<C: M, T: Transfer, B: Transfer> Transfer for Folded<C, T, B> {
    type In<X: Memory> = Folded<C, T::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Coefficients::<Lifted, C1024, K7, C, T>::map::<From, To, O>(&from.weight, op, p)
        })?;
        let bias = path.push("bias", |p| B::map::<From, To, O>(&from.bias, op, p))?;
        Ok(Folded { weight, bias })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            Coefficients::<Lifted, C1024, K7, C, T>::zip::<Base, Patch, Out, O>(
                &base.weight,
                &patch.weight,
                op,
                p,
            )
        })?;
        let bias = path.push("bias", |p| {
            B::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(Folded { weight, bias })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Coefficients::<Lifted, C1024, K7, C, T>::overwrite::<Target, Patch, O>(
                &mut target.weight,
                &patch.weight,
                op,
                p,
            )
        })?;
        path.push("bias", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

fn folded_coefficients<C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![{ C }, { Layout }]>, LoadError> {
    let mut children = Children::default();
    let projection = children.ask(loader.field(
        "dec_in_proj.weight",
        "dec_in_proj.weight",
        |l| l.floats(&[PROJECTED, Latent::SIZE, 1]),
    ))?;
    let bias = children.ask(loader.field("dec_in_proj.bias", "dec_in_proj.bias", |l| {
        l.floats(&[PROJECTED])
    }))?;
    let pre = children.ask(loader.field("decoder.conv_pre", "decoder.conv_pre", |l| {
        normed(l, &[C1024::SIZE, PROJECTED, K7::SIZE])
    }))?;
    let ((projection, bias), pre) = children.node(projection.zip(bias).zip(pre))?;
    let folded = Fold { projection, bias }.apply(pre);
    let coefficients: Vec<bf16> = folded.into_iter().map(bf16::from_f32).collect();
    Ok(ready_vec(coefficients.repeat(C::SIZE)))
}

fn folded_bias<C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { BiasLayout }]>, LoadError> {
    let bias = loader.floats(&[C1024::SIZE])?;
    Ok(ready_vec(bias.repeat(C::SIZE)))
}

fn normed(loader: &mut Loader<'_>, shape: &[usize]) -> Result<Vec<f64>, LoadError> {
    let rows = shape[0];
    let mut children = Children::default();
    let magnitude =
        children.ask(loader.field("weight_g", "weight_g", |l| l.floats(&[rows, 1, 1])))?;
    let direction = children.ask(loader.field("weight_v", "weight_v", |l| l.floats(shape)))?;
    let (magnitude, direction) = children.node(magnitude.zip(direction))?;
    let row = direction.len() / rows;
    let normed = direction
        .chunks_exact(row)
        .zip(magnitude)
        .flat_map(|(row, g)| {
            let norm = row
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            row.iter().map(move |&v| f64::from(g) * f64::from(v) / norm)
        });
    Ok(normed.collect())
}

struct Fold {
    projection: Vec<f32>,
    bias: Vec<f32>,
}

impl Fold {
    fn apply(&self, pre: Vec<f64>) -> Vec<f32> {
        let mut lifted = vec![0.0_f64; PROJECTED * Lifted::SIZE];
        for row in 0..PROJECTED {
            let weights = &self.projection[row * Latent::SIZE..][..Latent::SIZE];
            for channel in 0..Latent::SIZE {
                lifted[row * Lifted::SIZE + channel] = f64::from(weights[channel]);
            }
            lifted[row * Lifted::SIZE + Latent::SIZE] = f64::from(self.bias[row]);
        }
        let mut folded = vec![0.0_f64; C1024::SIZE * K7::SIZE * Lifted::SIZE];
        for out in 0..C1024::SIZE {
            for tap in 0..K7::SIZE {
                let to = &mut folded[(out * K7::SIZE + tap) * Lifted::SIZE..][..Lifted::SIZE];
                for middle in 0..PROJECTED {
                    let weight = pre[(out * PROJECTED + middle) * K7::SIZE + tap];
                    for (sum, &value) in to[..=Latent::SIZE]
                        .iter_mut()
                        .zip(&lifted[middle * Lifted::SIZE..][..=Latent::SIZE])
                    {
                        *sum += weight * value;
                    }
                }
            }
        }
        folded.iter().map(|&value| value as f32).collect()
    }
}

// BigVGAN

impl<Normalization: Footprint, Convolution: Footprint, Stages: Footprint, Waveform: Footprint>
    Footprint for BigVGAN<Normalization, Convolution, Stages, Waveform>
{
    const SIZE: usize = Normalization::SIZE + Convolution::SIZE + Stages::SIZE + Waveform::SIZE;
}

impl<Normalization: Load, Convolution: Load, Stages: Load, Waveform: Load> Load
    for BigVGAN<Normalization, Convolution, Stages, Waveform>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let normalization = children.ask(l.field("normalization", "", Normalization::load))?;
            let convolution = children.ask(l.field("convolution", "", Convolution::load))?;
            let stages = children.ask(l.field("stages", "", Stages::load))?;
            let waveform = children.ask(l.field("waveform", "", Waveform::load))?;
            let node = match (normalization, convolution, stages, waveform) {
                (Some(normalization), Some(convolution), Some(stages), Some(waveform)) => {
                    Some(Self {
                        normalization,
                        convolution,
                        stages,
                        waveform,
                    })
                }
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Normalization: Transfer, Convolution: Transfer, Stages: Transfer, Waveform: Transfer> Transfer
    for BigVGAN<Normalization, Convolution, Stages, Waveform>
{
    type In<X: Memory> =
        BigVGAN<Normalization::In<X>, Convolution::In<X>, Stages::In<X>, Waveform::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let normalization = path.push("normalization", |p| {
            Normalization::map::<From, To, O>(&from.normalization, op, p)
        })?;
        let convolution = path.push("convolution", |p| {
            Convolution::map::<From, To, O>(&from.convolution, op, p)
        })?;
        let stages = path.push("stages", |p| {
            Stages::map::<From, To, O>(&from.stages, op, p)
        })?;
        let waveform = path.push("waveform", |p| {
            Waveform::map::<From, To, O>(&from.waveform, op, p)
        })?;
        Ok(BigVGAN {
            normalization,
            convolution,
            stages,
            waveform,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let normalization = path.push("normalization", |p| {
            Normalization::zip::<Base, Patch, Out, O>(
                &base.normalization,
                &patch.normalization,
                op,
                p,
            )
        })?;
        let convolution = path.push("convolution", |p| {
            Convolution::zip::<Base, Patch, Out, O>(&base.convolution, &patch.convolution, op, p)
        })?;
        let stages = path.push("stages", |p| {
            Stages::zip::<Base, Patch, Out, O>(&base.stages, &patch.stages, op, p)
        })?;
        let waveform = path.push("waveform", |p| {
            Waveform::zip::<Base, Patch, Out, O>(&base.waveform, &patch.waveform, op, p)
        })?;
        Ok(BigVGAN {
            normalization,
            convolution,
            stages,
            waveform,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("normalization", |p| {
            Normalization::overwrite::<Target, Patch, O>(
                &mut target.normalization,
                &patch.normalization,
                op,
                p,
            )
        })?;
        path.push("convolution", |p| {
            Convolution::overwrite::<Target, Patch, O>(
                &mut target.convolution,
                &patch.convolution,
                op,
                p,
            )
        })?;
        path.push("stages", |p| {
            Stages::overwrite::<Target, Patch, O>(&mut target.stages, &patch.stages, op, p)
        })?;
        path.push("waveform", |p| {
            Waveform::overwrite::<Target, Patch, O>(&mut target.waveform, &patch.waveform, op, p)
        })
    }
}

// BigVganStage

impl<Upsample: Footprint, Narrow: Footprint, Medium: Footprint, Wide: Footprint, Average: Footprint>
    Footprint for BigVganStage<Upsample, Narrow, Medium, Wide, Average>
{
    const SIZE: usize = Upsample::SIZE + Narrow::SIZE + Medium::SIZE + Wide::SIZE + Average::SIZE;
}

impl<Upsample: Load, Narrow: Load, Medium: Load, Wide: Load, Average: Load> Load
    for BigVganStage<Upsample, Narrow, Medium, Wide, Average>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let upsample = children.ask(l.field("upsample", "", Upsample::load))?;
            let narrow = children.ask(l.field("narrow", "", Narrow::load))?;
            let medium = children.ask(l.field("medium", "", Medium::load))?;
            let wide = children.ask(l.field("wide", "", Wide::load))?;
            let average = children.ask(l.field("average", "", Average::load))?;
            let node = match (upsample, narrow, medium, wide, average) {
                (Some(upsample), Some(narrow), Some(medium), Some(wide), Some(average)) => {
                    Some(Self {
                        upsample,
                        narrow,
                        medium,
                        wide,
                        average,
                    })
                }
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Upsample: Transfer, Narrow: Transfer, Medium: Transfer, Wide: Transfer, Average: Transfer>
    Transfer for BigVganStage<Upsample, Narrow, Medium, Wide, Average>
{
    type In<X: Memory> =
        BigVganStage<Upsample::In<X>, Narrow::In<X>, Medium::In<X>, Wide::In<X>, Average::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let upsample = path.push("upsample", |p| {
            Upsample::map::<From, To, O>(&from.upsample, op, p)
        })?;
        let narrow = path.push("narrow", |p| {
            Narrow::map::<From, To, O>(&from.narrow, op, p)
        })?;
        let medium = path.push("medium", |p| {
            Medium::map::<From, To, O>(&from.medium, op, p)
        })?;
        let wide = path.push("wide", |p| Wide::map::<From, To, O>(&from.wide, op, p))?;
        let average = path.push("average", |p| {
            Average::map::<From, To, O>(&from.average, op, p)
        })?;
        Ok(BigVganStage {
            upsample,
            narrow,
            medium,
            wide,
            average,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let upsample = path.push("upsample", |p| {
            Upsample::zip::<Base, Patch, Out, O>(&base.upsample, &patch.upsample, op, p)
        })?;
        let narrow = path.push("narrow", |p| {
            Narrow::zip::<Base, Patch, Out, O>(&base.narrow, &patch.narrow, op, p)
        })?;
        let medium = path.push("medium", |p| {
            Medium::zip::<Base, Patch, Out, O>(&base.medium, &patch.medium, op, p)
        })?;
        let wide = path.push("wide", |p| {
            Wide::zip::<Base, Patch, Out, O>(&base.wide, &patch.wide, op, p)
        })?;
        let average = path.push("average", |p| {
            Average::zip::<Base, Patch, Out, O>(&base.average, &patch.average, op, p)
        })?;
        Ok(BigVganStage {
            upsample,
            narrow,
            medium,
            wide,
            average,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("upsample", |p| {
            Upsample::overwrite::<Target, Patch, O>(&mut target.upsample, &patch.upsample, op, p)
        })?;
        path.push("narrow", |p| {
            Narrow::overwrite::<Target, Patch, O>(&mut target.narrow, &patch.narrow, op, p)
        })?;
        path.push("medium", |p| {
            Medium::overwrite::<Target, Patch, O>(&mut target.medium, &patch.medium, op, p)
        })?;
        path.push("wide", |p| {
            Wide::overwrite::<Target, Patch, O>(&mut target.wide, &patch.wide, op, p)
        })?;
        path.push("average", |p| {
            Average::overwrite::<Target, Patch, O>(&mut target.average, &patch.average, op, p)
        })
    }
}

// AmpBlock

impl<
    Activation: Footprint,
    First: Footprint,
    Second: Footprint,
    Third: Footprint,
    Undilated: Footprint,
    Add: Footprint,
> Footprint for AmpBlock<Activation, First, Second, Third, Undilated, Add>
{
    const SIZE: usize = 6 * Activation::SIZE
        + First::SIZE
        + Second::SIZE
        + Third::SIZE
        + 3 * Undilated::SIZE
        + 3 * Add::SIZE;
}

impl<Activation: Load, First: Load, Second: Load, Third: Load, Undilated: Load, Add: Load> Load
    for AmpBlock<Activation, First, Second, Third, Undilated, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("first", "", AmpUnit::load))?;
            let second = children.ask(l.field("second", "", AmpUnit::load))?;
            let third = children.ask(l.field("third", "", AmpUnit::load))?;
            let node = match (first, second, third) {
                (Some(first), Some(second), Some(third)) => Some(Self {
                    first,
                    second,
                    third,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<
    Activation: Transfer,
    First: Transfer,
    Second: Transfer,
    Third: Transfer,
    Undilated: Transfer,
    Add: Transfer,
> Transfer for AmpBlock<Activation, First, Second, Third, Undilated, Add>
{
    type In<X: Memory> = AmpBlock<
        Activation::In<X>,
        First::In<X>,
        Second::In<X>,
        Third::In<X>,
        Undilated::In<X>,
        Add::In<X>,
    >;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let first = path.push("first", |p| {
            AmpUnit::<
                Named<"activations.0", Activation>,
                Named<"convs1.0", First>,
                Named<"activations.1", Activation>,
                Named<"convs2.0", Undilated>,
                Add,
            >::map::<From, To, O>(&from.first, op, p)
        })?;
        let second = path.push("second", |p| {
            AmpUnit::<
                Named<"activations.2", Activation>,
                Named<"convs1.1", Second>,
                Named<"activations.3", Activation>,
                Named<"convs2.1", Undilated>,
                Add,
            >::map::<From, To, O>(&from.second, op, p)
        })?;
        let third = path.push("third", |p| {
            AmpUnit::<
                Named<"activations.4", Activation>,
                Named<"convs1.2", Third>,
                Named<"activations.5", Activation>,
                Named<"convs2.2", Undilated>,
                Add,
            >::map::<From, To, O>(&from.third, op, p)
        })?;
        Ok(AmpBlock {
            first,
            second,
            third,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let first = path.push("first", |p| {
            AmpUnit::<
                Named<"activations.0", Activation>,
                Named<"convs1.0", First>,
                Named<"activations.1", Activation>,
                Named<"convs2.0", Undilated>,
                Add,
            >::zip::<Base, Patch, Out, O>(&base.first, &patch.first, op, p)
        })?;
        let second = path.push("second", |p| {
            AmpUnit::<
                Named<"activations.2", Activation>,
                Named<"convs1.1", Second>,
                Named<"activations.3", Activation>,
                Named<"convs2.1", Undilated>,
                Add,
            >::zip::<Base, Patch, Out, O>(&base.second, &patch.second, op, p)
        })?;
        let third = path.push("third", |p| {
            AmpUnit::<
                Named<"activations.4", Activation>,
                Named<"convs1.2", Third>,
                Named<"activations.5", Activation>,
                Named<"convs2.2", Undilated>,
                Add,
            >::zip::<Base, Patch, Out, O>(&base.third, &patch.third, op, p)
        })?;
        Ok(AmpBlock {
            first,
            second,
            third,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("first", |p| {
            AmpUnit::<
                Named<"activations.0", Activation>,
                Named<"convs1.0", First>,
                Named<"activations.1", Activation>,
                Named<"convs2.0", Undilated>,
                Add,
            >::overwrite::<Target, Patch, O>(&mut target.first, &patch.first, op, p)
        })?;
        path.push("second", |p| {
            AmpUnit::<
                Named<"activations.2", Activation>,
                Named<"convs1.1", Second>,
                Named<"activations.3", Activation>,
                Named<"convs2.1", Undilated>,
                Add,
            >::overwrite::<Target, Patch, O>(&mut target.second, &patch.second, op, p)
        })?;
        path.push("third", |p| {
            AmpUnit::<
                Named<"activations.4", Activation>,
                Named<"convs1.2", Third>,
                Named<"activations.5", Activation>,
                Named<"convs2.2", Undilated>,
                Add,
            >::overwrite::<Target, Patch, O>(&mut target.third, &patch.third, op, p)
        })
    }
}

// AmpUnit

impl<
    Activation: Footprint,
    Dilated: Footprint,
    Next: Footprint,
    Undilated: Footprint,
    Add: Footprint,
> Footprint for AmpUnit<Activation, Dilated, Next, Undilated, Add>
{
    const SIZE: usize = Activation::SIZE + Dilated::SIZE + Next::SIZE + Undilated::SIZE + Add::SIZE;
}

impl<Activation: Load, Dilated: Load, Next: Load, Undilated: Load, Add: Load> Load
    for AmpUnit<Activation, Dilated, Next, Undilated, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let dilated = children.ask(l.field("dilated", "", Dilated::load))?;
            let next = children.ask(l.field("next", "", Next::load))?;
            let undilated = children.ask(l.field("undilated", "", Undilated::load))?;
            let add = children.ask(l.field("add", "", Add::load))?;
            let node = match (activation, dilated, next, undilated, add) {
                (Some(activation), Some(dilated), Some(next), Some(undilated), Some(add)) => {
                    Some(Self {
                        activation,
                        dilated,
                        next,
                        undilated,
                        add,
                    })
                }
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Activation: Transfer, Dilated: Transfer, Next: Transfer, Undilated: Transfer, Add: Transfer>
    Transfer for AmpUnit<Activation, Dilated, Next, Undilated, Add>
{
    type In<X: Memory> =
        AmpUnit<Activation::In<X>, Dilated::In<X>, Next::In<X>, Undilated::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let dilated = path.push("dilated", |p| {
            Dilated::map::<From, To, O>(&from.dilated, op, p)
        })?;
        let next = path.push("next", |p| Next::map::<From, To, O>(&from.next, op, p))?;
        let undilated = path.push("undilated", |p| {
            Undilated::map::<From, To, O>(&from.undilated, op, p)
        })?;
        let add = path.push("add", |p| Add::map::<From, To, O>(&from.add, op, p))?;
        Ok(AmpUnit {
            activation,
            dilated,
            next,
            undilated,
            add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let activation = path.push("activation", |p| {
            Activation::zip::<Base, Patch, Out, O>(&base.activation, &patch.activation, op, p)
        })?;
        let dilated = path.push("dilated", |p| {
            Dilated::zip::<Base, Patch, Out, O>(&base.dilated, &patch.dilated, op, p)
        })?;
        let next = path.push("next", |p| {
            Next::zip::<Base, Patch, Out, O>(&base.next, &patch.next, op, p)
        })?;
        let undilated = path.push("undilated", |p| {
            Undilated::zip::<Base, Patch, Out, O>(&base.undilated, &patch.undilated, op, p)
        })?;
        let add = path.push("add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.add, &patch.add, op, p)
        })?;
        Ok(AmpUnit {
            activation,
            dilated,
            next,
            undilated,
            add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("activation", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation,
                &patch.activation,
                op,
                p,
            )
        })?;
        path.push("dilated", |p| {
            Dilated::overwrite::<Target, Patch, O>(&mut target.dilated, &patch.dilated, op, p)
        })?;
        path.push("next", |p| {
            Next::overwrite::<Target, Patch, O>(&mut target.next, &patch.next, op, p)
        })?;
        path.push("undilated", |p| {
            Undilated::overwrite::<Target, Patch, O>(&mut target.undilated, &patch.undilated, op, p)
        })?;
        path.push("add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.add, &patch.add, op, p)
        })
    }
}
