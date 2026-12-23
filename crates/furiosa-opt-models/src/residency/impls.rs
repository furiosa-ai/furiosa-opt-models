//! Declarative [`Residency`] implementations for the MiniMax H3 weight tree and its transitive
//! kernel modules, without a proc-macro.

use crate::diffusion::minimax_h3::weights::Components;
use crate::residency::tree::Residency;
use furiosa_opt_kernels::Named;
use furiosa_opt_kernels::models::decoder::ProjectedHeads;
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::Hidden as VideoHidden;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio, denoiser, embeddings, text, transformer, video,
};
use furiosa_opt_kernels::models::diffusion::{AmpBlock, AmpUnit, BigVGAN, BigVganStage};
use furiosa_opt_kernels::modules::{
    attention, convolution::AntiAliased, diffusion, feedforward, generic, language, parallel,
    residual, transformer as block,
};
use furiosa_opt_kernels::ops::attention::{Attention, full, gqa::causal::Causal};
use furiosa_opt_kernels::ops::convolution::{
    self, Convolution,
    activation::Snake,
    input::{Lift, Lifted},
    output::Waveform,
    residual as conv_residual,
    transpose::ConvolutionTranspose,
};
use furiosa_opt_kernels::ops::embedding::Embedding;
use furiosa_opt_kernels::ops::index::scatter::{RegisterShape, Registers};
use furiosa_opt_kernels::ops::linear::{Affine, Blocked, Linear, PerHead, modulation, split};
use furiosa_opt_kernels::ops::normalization::{AdaptiveRms, FinalNorm, LayerNorm, PerRow, RmsNorm};
use furiosa_opt_kernels::ops::pointwise::{
    SwiGlu, activation::Silu, add, gated, multiply::Multiply,
};
use furiosa_opt_kernels::ops::rotary::Rotary;
use furiosa_opt_kernels::specialize::attention::{Flash, Strategy};
use furiosa_opt_kernels::tensor::form::{
    Weight, grouped::Grouped, rounded::Bf16Rounded, sharded::Sharded,
};
use furiosa_opt_kernels::tensor::mapping::Reshape;
use furiosa_opt_kernels::tensor::parallel::Parallelism;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_std::prelude::{AxisName, M, Scalar, Symbol, m};
use std::marker::PhantomData;

/// Implement [`Residency`] for a struct or weightless type without a proc-macro.
macro_rules! residency_struct {
    // Non-generic weightless unit or marker struct.
    (
        weightless $ty:path => $construct:expr
    ) => {
        impl crate::residency::tree::Residency for $ty {
            type In<__R: ::furiosa_opt_kernels::tensor::memory::Memory> = Self;

            fn map<
                't,
                __From: ::furiosa_opt_kernels::tensor::memory::Memory,
                __To: ::furiosa_opt_kernels::tensor::memory::Memory,
                __L: crate::residency::tree::Leaves<'t, __From, __To>,
            >(
                _: &'t Self::In<__From>,
                _: &mut __L,
                _: crate::residency::tree::Path<'_>,
            ) -> Result<Self::In<__To>, __L::Error> {
                Ok($construct)
            }

            fn visit<
                __R: ::furiosa_opt_kernels::tensor::memory::Memory,
                __V: crate::residency::tree::Visit<__R>,
            >(
                _: &Self::In<__R>,
                _: &mut __V,
                _: crate::residency::tree::Path<'_>,
            ) -> Result<(), __V::Error> {
                Ok(())
            }
        }
    };

    // Generic weightless unit or marker struct whose representation does not depend on `Memory`.
    (
        weightless [$($generics:tt)*] $ty:ty => $construct:expr
    ) => {
        impl<$($generics)*> crate::residency::tree::Residency for $ty {
            type In<__R: ::furiosa_opt_kernels::tensor::memory::Memory> = Self;

            fn map<
                't,
                __From: ::furiosa_opt_kernels::tensor::memory::Memory,
                __To: ::furiosa_opt_kernels::tensor::memory::Memory,
                __L: crate::residency::tree::Leaves<'t, __From, __To>,
            >(
                _: &'t Self::In<__From>,
                _: &mut __L,
                _: crate::residency::tree::Path<'_>,
            ) -> Result<Self::In<__To>, __L::Error> {
                Ok($construct)
            }

            fn visit<
                __R: ::furiosa_opt_kernels::tensor::memory::Memory,
                __V: crate::residency::tree::Visit<__R>,
            >(
                _: &Self::In<__R>,
                _: &mut __V,
                _: crate::residency::tree::Path<'_>,
            ) -> Result<(), __V::Error> {
                Ok(())
            }
        }
    };

    // Named-field struct with optional trailing `PhantomData` marker fields.
    (
        [$($generics:tt)*]
        $($name:ident)::+ [$($args:tt)*] => |$mem:ident| [$($proj:tt)*]
        {
            $( $(@$attr:ident)? $field:ident : $fty:ty ),* $(,)?
        }
        $(+ phantom: $($phantom:ident),+ $(,)?)?
    ) => {
        impl<$($generics)*> crate::residency::tree::Residency for $($name)::+<$($args)*> {
            type In<$mem: ::furiosa_opt_kernels::tensor::memory::Memory> = $($name)::+<$($proj)*>;

            fn map<
                't,
                __From: ::furiosa_opt_kernels::tensor::memory::Memory,
                __To: ::furiosa_opt_kernels::tensor::memory::Memory,
                __L: crate::residency::tree::Leaves<'t, __From, __To>,
            >(
                tree: &'t Self::In<__From>,
                leaves: &mut __L,
                path: crate::residency::tree::Path<'_>,
            ) -> Result<Self::In<__To>, __L::Error> {
                Ok($($name)::+ {
                    $(
                        $field: <$fty as crate::residency::tree::Residency>::map(
                            &tree.$field,
                            leaves,
                            residency_struct!(@field path, $field $(, $attr)?),
                        )?,
                    )*
                    $($( $phantom: ::core::marker::PhantomData, )+)?
                })
            }

            fn visit<
                __R: ::furiosa_opt_kernels::tensor::memory::Memory,
                __V: crate::residency::tree::Visit<__R>,
            >(
                tree: &Self::In<__R>,
                visitor: &mut __V,
                path: crate::residency::tree::Path<'_>,
            ) -> Result<(), __V::Error> {
                $(
                    <$fty as crate::residency::tree::Residency>::visit(
                        &tree.$field,
                        visitor,
                        residency_struct!(@field path, $field $(, $attr)?),
                    )?;
                )*
                Ok(())
            }
        }
    };

    // Single-field transparent newtype tuple struct.
    (
        transparent [$($generics:tt)*]
        $($name:ident)::+ [$($args:tt)*] => |$mem:ident| [$($proj:tt)*]
        ($fty:ty)
    ) => {
        impl<$($generics)*> crate::residency::tree::Residency for $($name)::+<$($args)*> {
            type In<$mem: ::furiosa_opt_kernels::tensor::memory::Memory> = $($name)::+<$($proj)*>;

            fn map<
                't,
                __From: ::furiosa_opt_kernels::tensor::memory::Memory,
                __To: ::furiosa_opt_kernels::tensor::memory::Memory,
                __L: crate::residency::tree::Leaves<'t, __From, __To>,
            >(
                tree: &'t Self::In<__From>,
                leaves: &mut __L,
                path: crate::residency::tree::Path<'_>,
            ) -> Result<Self::In<__To>, __L::Error> {
                Ok($($name)::+ (<$fty as crate::residency::tree::Residency>::map(
                    &tree.0,
                    leaves,
                    path,
                )?))
            }

            fn visit<
                __R: ::furiosa_opt_kernels::tensor::memory::Memory,
                __V: crate::residency::tree::Visit<__R>,
            >(
                tree: &Self::In<__R>,
                visitor: &mut __V,
                path: crate::residency::tree::Path<'_>,
            ) -> Result<(), __V::Error> {
                <$fty as crate::residency::tree::Residency>::visit(&tree.0, visitor, path)
            }
        }
    };

    // Indexed tuple struct with optional trailing `PhantomData` markers.
    (
        tuple [$($generics:tt)*]
        $($name:ident)::+ [$($args:tt)*] => |$mem:ident| [$($proj:tt)*]
        ( $($index:tt : $fty:ty),+ $(,)? )
        $(+ $($phantom:ident)+)?
    ) => {
        impl<$($generics)*> crate::residency::tree::Residency for $($name)::+<$($args)*> {
            type In<$mem: ::furiosa_opt_kernels::tensor::memory::Memory> = $($name)::+<$($proj)*>;

            fn map<
                't,
                __From: ::furiosa_opt_kernels::tensor::memory::Memory,
                __To: ::furiosa_opt_kernels::tensor::memory::Memory,
                __L: crate::residency::tree::Leaves<'t, __From, __To>,
            >(
                tree: &'t Self::In<__From>,
                leaves: &mut __L,
                path: crate::residency::tree::Path<'_>,
            ) -> Result<Self::In<__To>, __L::Error> {
                Ok($($name)::+ (
                    $(
                        <$fty as crate::residency::tree::Residency>::map(
                            &tree.$index,
                            leaves,
                            path.index($index),
                        )?,
                    )+
                    $($( residency_struct!(@phantom $phantom), )+)?
                ))
            }

            fn visit<
                __R: ::furiosa_opt_kernels::tensor::memory::Memory,
                __V: crate::residency::tree::Visit<__R>,
            >(
                tree: &Self::In<__R>,
                visitor: &mut __V,
                path: crate::residency::tree::Path<'_>,
            ) -> Result<(), __V::Error> {
                $(
                    <$fty as crate::residency::tree::Residency>::visit(
                        &tree.$index,
                        visitor,
                        path.index($index),
                    )?;
                )+
                Ok(())
            }
        }
    };

    // Single-child struct traversed through its public accessor and constructor.
    (
        via [$($generics:tt)*]
        $($name:ident)::+ [$($args:tt)*] => |$mem:ident| [$($proj:tt)*]
        {
            ty: $fty:ty,
            path: |$path:ident| $next:expr,
            get: |$tree:ident| $get:expr,
            build: |$mapped:ident| $build:expr $(,)?
        }
    ) => {
        impl<$($generics)*> crate::residency::tree::Residency for $($name)::+<$($args)*> {
            type In<$mem: ::furiosa_opt_kernels::tensor::memory::Memory> = $($name)::+<$($proj)*>;

            fn map<
                't,
                __From: ::furiosa_opt_kernels::tensor::memory::Memory,
                __To: ::furiosa_opt_kernels::tensor::memory::Memory,
                __L: crate::residency::tree::Leaves<'t, __From, __To>,
            >(
                $tree: &'t Self::In<__From>,
                leaves: &mut __L,
                $path: crate::residency::tree::Path<'_>,
            ) -> Result<Self::In<__To>, __L::Error> {
                let $mapped = <$fty as crate::residency::tree::Residency>::map(
                    $get,
                    leaves,
                    $next,
                )?;
                Ok($build)
            }

            fn visit<
                __R: ::furiosa_opt_kernels::tensor::memory::Memory,
                __V: crate::residency::tree::Visit<__R>,
            >(
                $tree: &Self::In<__R>,
                visitor: &mut __V,
                $path: crate::residency::tree::Path<'_>,
            ) -> Result<(), __V::Error> {
                <$fty as crate::residency::tree::Residency>::visit($get, visitor, $next)
            }
        }
    };

    (@field $path:ident, $field:ident) => { $path.field(stringify!($field)) };
    (@field $path:ident, $field:ident, transparent) => { $path };
    (@phantom phantom) => { ::core::marker::PhantomData };
}

pub(crate) use residency_struct;

// Pipeline root

residency_struct! {
    [D: Residency, V: Residency, A: Residency]
    Components [D, V, A] => |X| [D::In<X>, V::In<X>, A::In<X>] {
        denoiser: D,
        video: V,
        audio: A,
    }
}

// MiniMax H3 denoiser, embeddings and transformer

residency_struct! {
    [E: Residency, R: Residency, B: Residency, H: Residency]
    denoiser::Model [E, R, B, H] => |X| [E::In<X>, R::In<X>, B::In<X>, H::In<X>] {
        embeddings: E,
        refiner: R,
        blocks: B,
        heads: H,
    }
}

residency_struct! {
    transparent [T: Residency]
    denoiser::TiedHeads [T] => |X| [T::In<X>] (T)
}

residency_struct! {
    transparent [M: Residency]
    denoiser::WithSpans [M] => |X| [M::In<X>] (M)
}

residency_struct! {
    [Text: Residency, Video: Residency, Audio: Residency, Time: Residency]
    embeddings::Embeddings [Text, Video, Audio, Time]
        => |X| [Text::In<X>, Video::In<X>, Audio::In<X>, Time::In<X>]
    {
        text: Text,
        video: Video,
        audio: Audio,
        time: Time,
    }
}

residency_struct! {
    transparent [M: Residency]
    transformer::LiveNormalizedQkv [M] => |X| [M::In<X>] (M)
}

residency_struct! {
    tuple [Blocks: Residency, Norm: Residency]
    transformer::RefinerStack [Blocks, Norm] => |X| [Blocks::In<X>, Norm::In<X>]
    (0: Blocks, 1: Norm)
}

residency_struct! {
    [Attn: Residency, Ff: Residency, Norm: Residency, Add: Residency]
    transformer::RefinerBlock [Attn, Ff, Norm, Add]
        => |X| [Attn::In<X>, Ff::In<X>, Norm::In<X>, Add::In<X>]
    {
        norm1: Norm,
        attn: Attn,
        attention_add: Add,
        norm2: Norm,
        mlp: Ff,
        mlp_add: Add,
    }
}

residency_struct! {
    transparent [Qkv: Residency]
    transformer::Unpositioned [Qkv] => |X| [Qkv::In<X>] (Qkv)
}

residency_struct! {
    transparent [M: Residency]
    transformer::Prefix [M] => |X| [M::In<X>] (M)
}

residency_struct! {
    weightless transformer::UnrolledRange => transformer::UnrolledRange
}

// MiniMax H3 video decoder

residency_struct! {
    [E: Residency, L: Residency, N: Residency, H: Residency]
    video::VideoDecoder [E, L, N, H] => |X| [E::In<X>, L::In<X>, N::In<X>, H::In<X>] {
        embedding: E,
        layers: L,
        norm: N,
        head: H,
    }
}

residency_struct! {
    [I: Residency, R: Residency]
    video::VideoEmbedding [I, R] => |X| [I::In<X>, R::In<X>] {
        input: I,
        registers: R,
    }
}

residency_struct! {
    [A: Residency, F: Residency, N: Residency, S: Residency]
    video::VideoLayer [A, F, N, S] => |X| [A::In<X>, F::In<X>, N::In<X>, S::In<X>] {
        norm1: N,
        attn: A,
        scale1: S,
        norm2: N,
        ff: F,
        scale2: S,
    }
}

residency_struct! {
    [C: M, T: Residency, B: Residency]
    video::input::Folded [C, T, B] => |X| [C, T::In<X>, B::In<X>] {
        weight: T,
        bias: B,
    } + phantom: shape
}

residency_struct! {
    [In: AxisName, Out: AxisName, C: M, T: Residency, B: Residency]
    video::parameters::Dense [In, Out, C, T, B] => |X| [In, Out, C, T::In<X>, B::In<X>] {
        weight: T,
        bias: Bf16Rounded<C, m![Out], B>,
    } + phantom: shape
}

residency_struct! {
    tuple [In: AxisName, Out: AxisName, C: M, T: Residency, B: Residency]
    video::parameters::Readout [In, Out, C, T, B] => |X| [In, Out, C, T::In<X>, B::In<X>]
    (0: video::parameters::Dense<In, Out, C, T, B>)
}

residency_struct! {
    [C: M, T: Residency]
    video::parameters::Scale [C, T] => |X| [C, T::In<X>] {
        weight: Bf16Rounded<C, m![VideoHidden], T, video::parameters::Gate>,
    }
}

residency_struct! {
    [C: M, T: Residency, E: Residency]
    video::parameters::FinalNorm [C, T, E] => |X| [C, T::In<X>, E::In<X>] {
        norm: LayerNorm<T, E, { video::EPSILON }>,
    } + phantom: shape
}

residency_struct! {
    [C: M, T: Residency, B: Residency]
    video::qkv::Fused [C, T, B] => |X| [C, T::In<X>, B::In<X>] {
        projection: attention::Projection<
            PerHead<VideoHidden, video::AttentionWidth, video::HeadWidth, C, T, B>,
        >,
    }
}

// MiniMax H3 audio decoder

residency_struct! {
    [
        S0: Residency,
        S1: Residency,
        S2: Residency,
        S3: Residency,
        S4: Residency,
        S5: Residency,
        S6: Residency,
    ]
    audio::StageChain [S0, S1, S2, S3, S4, S5, S6]
        => |X| [S0::In<X>, S1::In<X>, S2::In<X>, S3::In<X>, S4::In<X>, S5::In<X>, S6::In<X>]
    {
        stage0: S0,
        stage1: S1,
        stage2: S2,
        stage3: S3,
        stage4: S4,
        stage5: S5,
        stage6: S6,
    }
}

residency_struct! {
    [A: Residency, W: Residency]
    audio::WaveformHead [A, W] => |X| [A::In<X>, W::In<X>] {
        activation_post: A,
        conv_post: W,
    }
}

residency_struct! {
    [C: M, T: Residency, B: Residency]
    audio::input::Folded [C, T, B] => |X| [C, T::In<X>, B::In<X>] {
        weight: convolution::Coefficients<Lifted, audio::C1024, audio::K7, C, T>,
        bias: B,
    }
}

// MiniMax H3 text encoder

residency_struct! {
    tuple [Qkv: Residency]
    text::DeferredQkv [Qkv] => |X| [Qkv::In<X>]
    (0: Qkv)
}

residency_struct! {
    [P: Residency, View]
    text::BlockedHeadProjection [P, View] => |X| [P::In<X>, View] {
        projection: P,
        reshape: Reshape<View>,
    }
}

// Shared model and module compositions

residency_struct! {
    [P: Residency, View]
    ProjectedHeads [P, View] => |X| [P::In<X>, View] {
        projection: P,
    } + phantom: view
}

residency_struct! {
    [Qkv: Residency, Attend: Residency, Project: Residency]
    attention::Full [Qkv, Attend, Project] => |X| [Qkv::In<X>, Attend::In<X>, Project::In<X>] {
        qkv: Qkv,
        attend: Attend,
        output: Project,
    }
}

residency_struct! {
    [P: Residency, Qn: Residency, Kn: Residency]
    attention::NormalizedQkv [P, Qn, Kn] => |X| [P::In<X>, Qn::In<X>, Kn::In<X>] {
        projection: P,
        query_norm: Qn,
        key_norm: Kn,
    }
}

residency_struct! {
    [Q: Residency, K: Residency, V: Residency]
    attention::Projection [Q, K, V] => |X| [Q::In<X>, K::In<X>, V::In<X>] {
        query: Q,
        key: K,
        value: V,
    }
}

residency_struct! {
    [P: Residency, Pos: Residency]
    attention::Positioned [P, Pos] => |X| [P::In<X>, Pos::In<X>] {
        projection: P,
        positions: Pos,
    }
}

residency_struct! {
    [U: Residency, A: Residency, D: Residency]
    feedforward::Mlp [U, A, D] => |X| [U::In<X>, A::In<X>, D::In<X>] {
        up: U,
        activation: A,
        down: D,
    }
}

residency_struct! {
    [G: Residency, A: Residency, U: Residency, Mul: Residency, D: Residency]
    feedforward::glu::Glu [G, A, U, Mul, D]
        => |X| [G::In<X>, A::In<X>, U::In<X>, Mul::In<X>, D::In<X>]
    {
        gate_proj: G,
        activation: A,
        up_proj: U,
        multiply: Mul,
        down_proj: D,
    }
}

residency_struct! {
    [C: Residency, K: Residency]
    generic::Layers [C, K] => |X| [C::In<X>, K::In<X>] {
        layers: C,
        kind: K,
    }
}

residency_struct! {
    weightless generic::Rolled => generic::Rolled
}

residency_struct! {
    [
        Mod: Residency,
        Attn: Residency,
        Ff: Residency,
        Norm: Residency,
        Gate: Residency,
        FfNorm: Residency,
    ]
    diffusion::Adaptive [Mod, Attn, Ff, Norm, Gate, FfNorm]
        => |X| [Mod::In<X>, Attn::In<X>, Ff::In<X>, Norm::In<X>, Gate::In<X>, FfNorm::In<X>]
    {
        modulation: Mod,
        attention: Attn,
        feedforward: Ff,
        norm: Norm,
        feedforward_norm: FfNorm,
        gate: Gate,
    }
}

residency_struct! {
    [Mod: Residency, Norm: Residency, Proj: Residency]
    diffusion::Head [Mod, Norm, Proj] => |X| [Mod::In<X>, Norm::In<X>, Proj::In<X>] {
        modulation: Mod,
        norm: Norm,
        projection: Proj,
    }
}

residency_struct! {
    [V: Residency, A: Residency]
    diffusion::PairedHead [V, A] => |X| [V::In<X>, A::In<X>] {
        video: V,
        audio: A,
    }
}

residency_struct! {
    via [L: Residency, P: Parallelism, S]
    parallel::Gathered [L, P, S] => |X| [L::In<X>, P, S] {
        ty: L,
        path: |p| p.field("operation"),
        get: |tree| &tree.operation,
        build: |operation| parallel::Gathered::new(operation),
    }
}

residency_struct! {
    via [L: Residency, P: Parallelism]
    parallel::Exchanged [L, P] => |X| [L::In<X>, P] {
        ty: L,
        path: |p| p.field("operation"),
        get: |tree| &tree.operation,
        build: |operation| parallel::Exchanged::new(operation),
    }
}

residency_struct! {
    via [L: Residency, P: Parallelism]
    parallel::RowParallel [L, P] => |X| [L::In<X>, P] {
        ty: L,
        path: |p| p.field("operation"),
        get: |tree| &tree.operation,
        build: |operation| parallel::RowParallel::new(operation),
    }
}

residency_struct! {
    [Attn: Residency, Ff: Residency, Norm: Residency, Add: Residency]
    block::PreNorm [Attn, Ff, Norm, Add]
        => |X| [Attn::In<X>, Ff::In<X>, Norm::In<X>, Add::In<X>]
    {
        input_layernorm: Norm,
        self_attn: Attn,
        attention_add: Add,
        post_attention_layernorm: Norm,
        mlp: Ff,
        mlp_add: Add,
    }
}

residency_struct! {
    tuple [Norm: Residency, Branch: Residency, Add: Residency]
    residual::Residual [Norm, Branch, Add] => |X| [Norm::In<X>, Branch::In<X>, Add::In<X>]
    (0: Norm, 1: Branch, 2: Add)
}

residency_struct! {
    [E: Residency, B: Residency]
    language::Backbone [E, B] => |X| [E::In<X>, B::In<X>] {
        embedding: E,
        body: B,
    }
}

residency_struct! {
    [C: AxisName, X: M, U: Residency, D: Residency, I: Residency, F: Residency]
    AntiAliased [C, X, U, D, I, F] => |R| [C, X, U::In<R>, D::In<R>, I::In<R>, F::In<R>] {
        up: ConvolutionTranspose<U, (), 2>,
        snake: Snake<C, X, I, F>,
        down: Convolution<D, (), 2>,
    }
}

residency_struct! {
    [N: Residency, C: Residency, S: Residency, W: Residency]
    BigVGAN [N, C, S, W] => |X| [N::In<X>, C::In<X>, S::In<X>, W::In<X>] {
        normalization: N,
        convolution: C,
        stages: S,
        waveform: W,
    }
}

residency_struct! {
    [U: Residency, N: Residency, M: Residency, W: Residency, A: Residency]
    BigVganStage [U, N, M, W, A] => |X| [U::In<X>, N::In<X>, M::In<X>, W::In<X>, A::In<X>] {
        upsample: U,
        narrow: N,
        medium: M,
        wide: W,
        average: A,
    }
}

residency_struct! {
    [A: Residency, F: Residency, S: Residency, T: Residency, U: Residency, Add: Residency]
    AmpBlock [A, F, S, T, U, Add]
        => |X| [A::In<X>, F::In<X>, S::In<X>, T::In<X>, U::In<X>, Add::In<X>]
    {
        first: AmpUnit<
            Named<"activations.0", A>,
            Named<"convs1.0", F>,
            Named<"activations.1", A>,
            Named<"convs2.0", U>,
            Add,
        >,
        second: AmpUnit<
            Named<"activations.2", A>,
            Named<"convs1.1", S>,
            Named<"activations.3", A>,
            Named<"convs2.1", U>,
            Add,
        >,
        third: AmpUnit<
            Named<"activations.4", A>,
            Named<"convs1.2", T>,
            Named<"activations.5", A>,
            Named<"convs2.2", U>,
            Add,
        >,
    }
}

residency_struct! {
    [A: Residency, D: Residency, N: Residency, U: Residency, Add: Residency]
    AmpUnit [A, D, N, U, Add] => |X| [A::In<X>, D::In<X>, N::In<X>, U::In<X>, Add::In<X>] {
        activation: A,
        dilated: D,
        next: N,
        undilated: U,
        add: Add,
    }
}

// Linear, modulation and embedding ops

residency_struct! {
    [In: AxisName, Out: AxisName, Chips: M, T: Residency]
    Linear [In, Out, Chips, T] => |X| [In, Out, Chips, T::In<X>] {
        affine: Affine<T, ()>,
    } + phantom: shape
}

residency_struct! {
    [Matrix: Residency, Offset: Residency]
    Affine [Matrix, Offset] => |X| [Matrix::In<X>, Offset::In<X>] {
        weight: Matrix,
        bias: Offset,
    }
}

residency_struct! {
    tuple [In: AxisName, Out: AxisName, H: AxisName, Chips: M, W: Residency, B: Residency]
    PerHead [In, Out, H, Chips, W, B] => |X| [In, Out, H, Chips, W::In<X>, B::In<X>]
    (0: Affine<W, B>) + phantom
}

residency_struct! {
    [L: Residency, Block]
    Blocked [L, Block] => |X| [L::In<X>, Block] {
        operation: L,
    } + phantom: block
}

residency_struct! {
    [In: AxisName, Out: AxisName, C: M, Matrix: Residency, Offset: Residency]
    split::Biased [In, Out, C, Matrix, Offset] => |X| [In, Out, C, Matrix::In<X>, Offset::In<X>] {
        weight: Matrix,
        bias: Offset,
    } + phantom: shape
}

residency_struct! {
    [In: AxisName, Out: AxisName, C: M, Matrix: Residency, Offset: Residency]
    split::ResidentEmbedding [In, Out, C, Matrix, Offset]
        => |X| [In, Out, C, Matrix::In<X>, Offset::In<X>]
    {
        weight: Matrix,
        bias: Offset,
    } + phantom: shape
}

residency_struct! {
    [
        Hidden: AxisName,
        Out: AxisName,
        C: M,
        First: Residency,
        Second: Residency,
        Frequencies: Residency,
    ]
    split::TimeEmbedding [Hidden, Out, C, First, Second, Frequencies]
        => |X| [Hidden, Out, C, First::In<X>, Second::In<X>, Frequencies::In<X>]
    {
        frequencies: Frequencies,
        first: First,
        second: Second,
    } + phantom: shape
}

residency_struct! {
    [In: AxisName, Out: AxisName, C: M, Matrix: Residency, Offset: Residency]
    split::Embedding [In, Out, C, Matrix, Offset]
        => |X| [In, Out, C, Matrix::In<X>, Offset::In<X>]
    {
        weight: Matrix,
        bias: Offset,
    } + phantom: shape
}

residency_struct! {
    [In: AxisName, Out: AxisName, C: M, Matrix: Residency, Offset: Residency]
    split::Precise [In, Out, C, Matrix, Offset] => |X| [In, Out, C, Matrix::In<X>, Offset::In<X>] {
        weight: Matrix,
        bias: Offset,
    } + phantom: shape
}

residency_struct! {
    [In: AxisName, W: AxisName, Chips: M, L: AxisName, T: Residency, B: Residency]
    modulation::Projection [In, W, Chips, L, T, B]
        => |X| [In, W, Chips, L, T::In<X>, B::In<X>]
    {
        weight: T,
        bias: B,
    } + phantom: shape
}

residency_struct! {
    [
        In: AxisName,
        W: AxisName,
        const TIMESTEP: usize,
        Chips: M,
        T: Residency,
        B: Residency,
    ]
    modulation::HeadModulation [In, W, TIMESTEP, Chips, T, B]
        => |X| [In, W, TIMESTEP, Chips, T::In<X>, B::In<X>]
    {
        weight: T,
        bias: B,
    } + phantom: shape
}

residency_struct! {
    [Vocabulary: AxisName, Hidden: AxisName, Chips: M, Parameter: Residency]
    Embedding [Vocabulary, Hidden, Chips, Parameter]
        => |X| [Vocabulary, Hidden, Chips, Parameter::In<X>]
    {
        weight: Parameter,
    } + phantom: features
}

// Normalization ops

residency_struct! {
    via [Width: AxisName, const EPSILON: usize, Chips: M, Parameter: Residency]
    RmsNorm [Width, EPSILON, Chips, Parameter]
        => |X| [Width, EPSILON, Chips, Parameter::In<X>]
    {
        ty: Parameter,
        path: |p| p.field("weight"),
        get: |tree| tree.weight(),
        build: |weight| RmsNorm::new(weight),
    }
}

residency_struct! {
    [Width: AxisName, const EPSILON: usize, Chips: M, T: Residency]
    AdaptiveRms [Width, EPSILON, Chips, T] => |X| [Width, EPSILON, Chips, T::In<X>] {
        weight: Weight<m![Width], Chips, T>,
    }
}

residency_struct! {
    [Width: AxisName, const EPSILON: usize, C: M, T: Residency]
    FinalNorm [Width, EPSILON, C, T] => |X| [Width, EPSILON, C, T::In<X>] {
        weight: Weight<m![Width], C, T>,
    }
}

residency_struct! {
    [W: Residency, E: Residency, const EPSILON: usize]
    LayerNorm [W, E, EPSILON] => |X| [W::In<X>, E::In<X>, EPSILON] {
        weight: W,
        bias: W,
        epsilon: E,
    }
}

residency_struct! {
    tuple [Norm: Residency]
    PerRow [Norm] => |X| [Norm::In<X>]
    (0: Norm)
}

// Attention, rotary, scatter and pointwise ops

residency_struct! {
    [Heads: Residency, Scale: Residency, const STRATEGY: Strategy, const FLASH: Flash]
    Attention [Heads, Scale, STRATEGY, FLASH]
        => |X| [Heads::In<X>, Scale::In<X>, STRATEGY, FLASH]
    {
        heads: Heads,
        scale: Scale,
    }
}

residency_struct! {
    via [L: Residency, Head, Rotated, const SOURCE: full::QkvSource]
    full::Projection [L, Head, Rotated, SOURCE] => |X| [L::In<X>, Head, Rotated, SOURCE] {
        ty: L,
        path: |p| p.index(0),
        get: |tree| &tree.0,
        build: |projection| full::Projection::new(projection),
    }
}

residency_struct! {
    [
        Head: AxisName,
        Chips: M,
        Parameter: Residency,
        Epsilon: Residency,
        const EPSILON: usize,
        Rotated,
    ]
    full::HeadNorm [Head, Chips, Parameter, Epsilon, EPSILON, Rotated]
        => |X| [Head, Chips, Parameter::In<X>, Epsilon::In<X>, EPSILON, Rotated]
    {
        weight: Parameter,
        epsilon: Epsilon,
    } + phantom: head
}

residency_struct! {
    weightless [Head: AxisName, const EPSILON: usize]
    full::UnitDivision<Head, EPSILON> => full::UnitDivision(PhantomData)
}

residency_struct! {
    transparent [P: Residency]
    full::Joined [P] => |X| [P::In<X>] (P)
}

residency_struct! {
    weightless [
        Placement: M,
        Query: AxisName,
        LocalKv: AxisName,
        Groups: AxisName,
        Head: AxisName,
        const SCALE: usize,
    ]
    Causal<Placement, Query, LocalKv, Groups, Head, SCALE> => Causal::default()
}

residency_struct! {
    weightless [Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M]
    Rotary<Head, Rotated, D, Chips> => Rotary::new()
}

residency_struct! {
    [
        W: AxisName,
        const AT: usize,
        const N: usize,
        Chips: M,
        T: Residency,
        const SHAPE: RegisterShape,
    ]
    Registers [W, AT, N, Chips, T, SHAPE] => |X| [W, AT, N, Chips, T::In<X>, SHAPE] {
        rows: T,
    } + phantom: shape
}

residency_struct! {
    weightless SwiGlu => SwiGlu
}

residency_struct! {
    weightless add::Add => add::Add
}

residency_struct! {
    weightless gated::Add => gated::Add
}

residency_struct! {
    weightless Silu => Silu
}

residency_struct! {
    weightless Multiply => Multiply
}

// Convolution ops

residency_struct! {
    [W: Residency, B: Residency, const STRIDE: usize, const DILATION: usize, P]
    Convolution [W, B, STRIDE, DILATION, P]
        => |X| [W::In<X>, B::In<X>, STRIDE, DILATION, P]
    {
        weight: W,
        bias: B,
    } + phantom: pads
}

residency_struct! {
    [W: Residency, B: Residency, const STRIDE: usize, P]
    ConvolutionTranspose [W, B, STRIDE, P] => |X| [W::In<X>, B::In<X>, STRIDE, P] {
        weight: W,
        bias: B,
    } + phantom: pads
}

residency_struct! {
    weightless Lift => Lift
}

residency_struct! {
    via [C: AxisName, X: M, T: Residency]
    Waveform [C, X, T] => |R| [C, X, T::In<R>] {
        ty: T,
        path: |p| p.field("band"),
        get: |tree| &tree.band,
        build: |band| Waveform::new(Weight::new(band)),
    }
}

residency_struct! {
    weightless conv_residual::Sum => conv_residual::Sum
}

residency_struct! {
    weightless [P: Default] conv_residual::Mean<P> => conv_residual::Mean::default()
}

residency_struct! {
    [C: AxisName, X: M, I: Residency, F: Residency]
    Snake [C, X, I, F] => |R| [C, X, I::In<R>, F::In<R>] {
        periods: I,
        offset: I,
        weight: F,
    } + phantom: shape
}

// Tensor forms, mappings and scalars

residency_struct! {
    via [S: M, Chips: M, T: Residency]
    Weight [S, Chips, T] => |X| [S, Chips, T::In<X>] {
        ty: T,
        path: |p| p.field("tensor"),
        get: |tree| tree.held(),
        build: |tensor| Weight::new(tensor),
    }
}

residency_struct! {
    [In: AxisName, Out: AxisName, Chips: M, T: Residency]
    Grouped [In, Out, Chips, T] => |X| [In, Out, Chips, T::In<X>] {
        @transparent weight: T,
    } + phantom: shape
}

residency_struct! {
    tuple [C: M, S: M, T: Residency, E: M]
    Bf16Rounded [C, S, T, E] => |X| [C, S, T::In<X>, E]
    (0: T) + phantom
}

residency_struct! {
    [
        In: AxisName,
        Out: AxisName,
        WholeIn: AxisName,
        WholeOut: AxisName,
        C: M,
        T: Residency,
    ]
    Sharded [In, Out, WholeIn, WholeOut, C, T]
        => |X| [In, Out, WholeIn, WholeOut, C, T::In<X>]
    {
        tensor: T,
    } + phantom: shape
}

residency_struct! {
    weightless [const BITS: usize] F32<BITS> => F32
}

residency_struct! {
    weightless [Output] Reshape<Output> => Reshape::default()
}
