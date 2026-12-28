//! Hugging Face configuration schemas and [`Family`] implementations for decoder model families.

pub(crate) mod qwen3 {
    use crate::checkpoint::config::{self, Family, scaling::Spectrum};
    use furiosa_opt_kernels::models::decoder::{catalog::Geometry, qwen3::Size};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What a Qwen3 checkpoint's config declares that its size fixes, and the features Qwen3 does
    /// not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        vocab_size: usize,
        rms_norm_eps: f64,
        #[serde(flatten, deserialize_with = "config::flattened")]
        rope: Spectrum,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(default)]
        use_sliding_window: bool,
        #[serde(default)]
        attention_bias: bool,
        #[serde(default)]
        quantization_config: Option<serde_json::Value>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows, a spectrum the rotary op holds and none of the features Qwen3 does not
        /// serve. A longer declared context is served up to the compiled one, the window the
        /// paging constants hold.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let heads = <Self as Geometry>::KvHeads::SIZE;
            let fixed = [
                (
                    "hidden_size",
                    config.hidden_size,
                    <Self as Geometry>::Hidden::SIZE,
                ),
                (
                    "intermediate_size",
                    config.intermediate_size,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
                ("num_key_value_heads", config.num_key_value_heads, heads),
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                ("head_dim", config.head_dim, <Self as Geometry>::Head::SIZE),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            if (config.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {}, another than the size's",
                    config.rms_norm_eps
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            if config.quantization_config.is_some() {
                return Err(unsupported(
                    "quantization_config: the size's lines here read BF16 checkpoints",
                ));
            }
            // The load binds this spectrum, so one it cannot bind is refused before a weight is
            // read.
            config
                .rope
                .bind::<<Self as Geometry>::Head, <Self as Geometry>::Head>()?;
            match (config.use_sliding_window, config.attention_bias) {
                (true, _) => Err(unsupported(
                    "use_sliding_window: Qwen3 attends the whole history",
                )),
                (_, true) => Err(unsupported("attention_bias: Qwen3 projects without biases")),
                (false, false) => Ok(Size),
            }
        }
    }

    pub(crate) mod fp8 {
        use crate::checkpoint::config::decoder::Rotary;
        use crate::checkpoint::config::{
            self, Exclusions, Family, Quantization, Scheme, compiled, decoder, scaling::Spectrum,
        };
        use furiosa_opt_kernels::models::decoder::{Positions, catalog::Geometry, qwen3::Size};
        use furiosa_opt_std::prelude::AxisName;
        use std::io;

        /// The checkpoint contract of the compiled block-scaled E4M3 FP8 Qwen3-8B decoder.
        #[derive(Clone, Copy)]
        pub(crate) struct Config {
            pub(crate) theta: f32,
            pub(crate) tied: bool,
            pub(crate) window: usize,
        }

        impl TryFrom<&decoder::Config<Spectrum>> for Config {
            type Error = io::Error;

            fn try_from(config: &decoder::Config<Spectrum>) -> io::Result<Self> {
                if !matches!(
                    &config.quantization_config,
                    Some(Quantization {
                        scheme: Scheme::Block,
                        excluded: Exclusions(excluded),
                        kv_cache: false,
                    }) if excluded.is_empty()
                ) {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "quantization_config: dense serving supports only block-scaled E4M3 FP8 Qwen3-8B",
                    ));
                }
                let Rotary(theta) = Rotary::try_from(config.rotary).map_err(config::refusal)?;
                let geometry = &config.geometry;
                for (field, found, expected) in [
                    ("hidden_size", geometry.hidden_size.get(), 4096),
                    ("intermediate_size", geometry.intermediate_size, 12288),
                    (
                        "num_hidden_layers",
                        geometry.num_hidden_layers.get(),
                        <Size<"8B"> as Geometry>::LAYERS,
                    ),
                    (
                        "num_attention_heads",
                        geometry.num_attention_heads.get(),
                        32,
                    ),
                    ("num_key_value_heads", geometry.num_key_value_heads.get(), 8),
                    ("head_dim", geometry.head_dim(), 128),
                    ("vocab_size", geometry.vocab_size.get(), 151936),
                ] {
                    compiled(field, found, expected)?;
                }
                compiled(
                    "rms_norm_eps",
                    config.geometry.rms_norm_eps.unwrap_or(1e-6),
                    1e-6,
                )?;
                compiled("sliding_window", config.sliding_window, None)?;
                Ok(Self {
                    theta: theta.get(),
                    tied: config.tie_word_embeddings.unwrap_or(false),
                    window: config.capacity(Positions::<Size<"8B">>::SIZE),
                })
            }
        }

        impl Family for Config {
            type Hf = decoder::Config<Spectrum>;

            fn narrow(hf: Self::Hf) -> io::Result<Self> {
                Self::try_from(&hf)
            }
        }
    }
}

pub(crate) mod llama {
    use crate::checkpoint::config::{self, Family};
    use furiosa_opt_kernels::models::decoder::{catalog::Geometry, llama::Size};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What a Llama checkpoint's config declares that its size fixes, and the features the sizes do
    /// not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: Option<usize>,
        vocab_size: usize,
        rms_norm_eps: f64,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(flatten, deserialize_with = "config::flattened")]
        _rotary: config::decoder::Rotary,
        #[serde(default)]
        attention_bias: bool,
        #[serde(default)]
        mlp_bias: bool,
        #[serde(default)]
        sliding_window: Option<usize>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows, and none of the features the size does not serve. A longer declared
        /// context is served up to the compiled one, the window the paging constants hold.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let heads = <Self as Geometry>::KvHeads::SIZE;
            // Transformers derives an absent `head_dim` from the hidden width.
            let head =
                (config.head_dim).unwrap_or(config.hidden_size / config.num_attention_heads.max(1));
            let fixed = [
                (
                    "hidden_size",
                    config.hidden_size,
                    <Self as Geometry>::Hidden::SIZE,
                ),
                (
                    "intermediate_size",
                    config.intermediate_size,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
                ("num_key_value_heads", config.num_key_value_heads, heads),
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                ("head_dim", head, <Self as Geometry>::Head::SIZE),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            if (config.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {}, another than the size's",
                    config.rms_norm_eps
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            match (
                config.attention_bias || config.mlp_bias,
                config.sliding_window,
            ) {
                (true, _) => Err(unsupported(
                    "attention_bias, mlp_bias: Llama projects without biases",
                )),
                (_, Some(_)) => Err(unsupported(
                    "sliding_window: the size attends the whole history",
                )),
                (false, None) => Ok(Size),
            }
        }
    }

    pub(crate) mod fp8 {
        use crate::checkpoint::config::{
            Exclusion, Exclusions, Family, Scheme, compiled, decoder, scaling::Spectrum,
        };
        use furiosa_opt_kernels::models::decoder::{
            Head,
            llama::fp8::{DEPTH, Size},
        };
        use serde::Deserialize;
        use std::io;

        #[derive(Deserialize)]
        #[serde(transparent)]
        pub(crate) struct Config(decoder::Config<Spectrum>);

        impl Family for Size {
            type Hf = Config;

            fn narrow(Config(config): Self::Hf) -> io::Result<Self> {
                let quantization = config.quantization_config.as_ref().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::Unsupported,
                        "expected channel-scaled FP8 quantization_config",
                    )
                })?;
                if quantization.scheme != Scheme::ChannelToken
                    || quantization.kv_cache
                    || quantization.excluded
                        != Exclusions(vec![Exclusion::Module("lm_head".into())])
                {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "expected native channel-scaled E4M3 weights, dynamic token activations, an unquantized lm_head, and BF16 KV",
                    ));
                }
                let geometry = &config.geometry;
                for (field, actual, expected) in [
                    ("hidden_size", geometry.hidden_size.get(), 4096),
                    ("intermediate_size", geometry.intermediate_size, 14336),
                    ("num_hidden_layers", geometry.num_hidden_layers.get(), DEPTH),
                    (
                        "num_attention_heads",
                        geometry.num_attention_heads.get(),
                        32,
                    ),
                    ("num_key_value_heads", geometry.num_key_value_heads.get(), 8),
                    ("head_dim", geometry.head_dim(), 128),
                    ("vocab_size", geometry.vocab_size.get(), 128256),
                ] {
                    compiled(field, actual, expected)?;
                }
                compiled("rms_norm_eps", geometry.rms_norm_eps.unwrap_or(1e-5), 1e-5)?;
                compiled(
                    "tie_word_embeddings",
                    config.tie_word_embeddings.unwrap_or(false),
                    false,
                )?;
                compiled("sliding_window", config.sliding_window, None)?;
                config.rotary.bind::<Head, Head>()?;
                Ok(Self)
            }
        }
    }

    pub(crate) mod nvfp4 {
        use crate::checkpoint::config::{
            Exclusion, Exclusions, Family, Scheme, compiled, decoder, scaling::Spectrum,
        };
        use furiosa_opt_kernels::models::decoder::{
            Head,
            llama::nvfp4::{DEPTH, Size},
        };
        use serde::Deserialize;
        use std::io;

        #[derive(Deserialize)]
        #[serde(transparent)]
        pub(crate) struct Config(decoder::Config<Spectrum>);

        impl Family for Size {
            type Hf = Config;

            fn narrow(Config(config): Self::Hf) -> io::Result<Self> {
                let quantization = config.quantization_config.as_ref().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::Unsupported,
                        "expected NVFP4 quantization_config",
                    )
                })?;
                if quantization.scheme != Scheme::Nvfp4Bf16
                    || !quantization.kv_cache
                    || quantization.excluded
                        != Exclusions(vec![Exclusion::Module("lm_head".into())])
                {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "expected W4A16_NVFP4 projections, an unquantized lm_head, and checkpoint FP8 cache calibration (served with BF16 KV)",
                    ));
                }
                let geometry = &config.geometry;
                for (field, actual, expected) in [
                    ("hidden_size", geometry.hidden_size.get(), 4096),
                    ("intermediate_size", geometry.intermediate_size, 14336),
                    ("num_hidden_layers", geometry.num_hidden_layers.get(), DEPTH),
                    (
                        "num_attention_heads",
                        geometry.num_attention_heads.get(),
                        32,
                    ),
                    ("num_key_value_heads", geometry.num_key_value_heads.get(), 8),
                    ("head_dim", geometry.head_dim(), 128),
                    ("vocab_size", geometry.vocab_size.get(), 128256),
                ] {
                    compiled(field, actual, expected)?;
                }
                compiled("rms_norm_eps", geometry.rms_norm_eps.unwrap_or(1e-5), 1e-5)?;
                compiled(
                    "tie_word_embeddings",
                    config.tie_word_embeddings.unwrap_or(false),
                    false,
                )?;
                compiled("sliding_window", config.sliding_window, None)?;
                config.rotary.bind::<Head, Head>()?;
                Ok(Self)
            }
        }
    }
}

pub(crate) mod mistral {
    use crate::checkpoint::config::decoder::{Required, Requirement};
    use crate::checkpoint::config::{
        self, Absent, Constant, Disabled, Family, Quantization, Scheme, Size, compiled, flattened,
        scaling,
    };
    use furiosa_opt_kernels::models::decoder::mistral::{
        LAYERS, NORM_EPSILON, Quantized, SCORE_SCALE, Sizes,
    };
    use furiosa_opt_kernels::models::decoder::{Attention, Envelope, Query, Shape};
    use furiosa_opt_kernels::ops::functional::rotary::PairFrequencies;
    use furiosa_opt_kernels::tensor::{axis::Single, parallel::Parallel};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::{io, marker::PhantomData};

    /// The coordinates of each head that geometry `G`'s layers rotate.
    type Rotated<G> = <<G as Shape>::First as Attention>::Rotated;

    /// Compiled projection options and rotary limits parsed from the checkpoint, of a composition
    /// that compiles the placements `T` and whose calls run the rows of `R`.
    pub(crate) struct Config<
        G: Shape = Sizes,
        F = Quantized,
        const N: usize = LAYERS,
        const EPSILON: usize = NORM_EPSILON,
        const SCALE: usize = SCORE_SCALE,
        Q: Query = (),
        T = (Parallel<1>, Parallel<2>, Parallel<4>),
        R = Single,
    > {
        /// Maximum rotary token positions.
        positions: usize,
        /// Rotary frequency base.
        theta: f32,
        /// The frequency of each rotated pair.
        frequencies: PairFrequencies<Rotated<G>>,
        /// What each row's rotated queries read: nothing, or the temperature a scaled `Q` reads.
        query: Q::Parameter,
        /// The quantized projections the checkpoint declares, which declared forms require.
        quantization: Option<Quantization>,
        compiled: PhantomData<fn() -> (G, F, Q, T, R)>,
    }

    impl<G: Shape, F, const N: usize, const EPSILON: usize, const SCALE: usize, Q: Query, T, R>
        Config<G, F, N, EPSILON, SCALE, Q, T, R>
    {
        pub(crate) fn positions(&self) -> usize {
            self.positions
        }

        pub(crate) fn theta(&self) -> f32 {
            self.theta
        }

        pub(crate) fn frequencies(&self) -> &PairFrequencies<Rotated<G>> {
            &self.frequencies
        }

        pub(crate) fn query(&self) -> Q::Parameter {
            self.query
        }

        pub(crate) fn quantization(&self) -> Option<&Quantization> {
            self.quantization.as_ref()
        }

        /// Refuses a rotation other than the unscaled one of base `theta`.
        pub(crate) fn unscaled(&self, theta: f32) -> io::Result<()> {
            type HeadOf<G> = <<G as Shape>::First as Attention>::Head;
            match self.frequencies == PairFrequencies::unscaled::<HeadOf<G>>(theta)? {
                true => Ok(()),
                false => Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("this composition rotates by the unscaled frequencies of base {theta}"),
                )),
            }
        }
    }

    impl<G: Shape, F, const N: usize, const EPSILON: usize, const SCALE: usize, Q: Query, T, R>
        Clone for Config<G, F, N, EPSILON, SCALE, Q, T, R>
    {
        fn clone(&self) -> Self {
            Self {
                positions: self.positions,
                theta: self.theta,
                frequencies: self.frequencies.clone(),
                query: self.query,
                quantization: self.quantization.clone(),
                compiled: PhantomData,
            }
        }
    }

    /// A NeMo checkpoint's configuration: the shared decoder schema and the values the composition
    /// compiles.
    #[derive(Deserialize)]
    #[serde(bound = "G: Shape")]
    pub(crate) struct Hf<G: Shape, const N: usize> {
        #[serde(flatten, deserialize_with = "flattened")]
        decoder: config::decoder::Config<scaling::Rope>,
        #[serde(flatten, deserialize_with = "flattened")]
        compiled: Compiled<G, N>,
    }

    #[derive(Deserialize)]
    #[serde(bound = "G: Shape")]
    struct Compiled<G: Shape, const N: usize> {
        hidden_size: Size<G::Hidden>,
        intermediate_size: Size<G::Intermediate>,
        num_hidden_layers: Constant<N>,
        num_attention_heads: Size<G::Queries>,
        num_key_value_heads: Size<<G::First as Attention>::Heads>,
        vocab_size: Size<G::Vocabulary>,
        // Transformers' Mistral configurations default to an untied head.
        #[serde(default)]
        tie_word_embeddings: Disabled,
        #[serde(default)]
        sliding_window: Absent,
    }

    impl<
        G: Shape,
        F: Required,
        const N: usize,
        const EPSILON: usize,
        const SCALE: usize,
        Q: Query,
        T,
        R: Envelope,
    > TryFrom<Hf<G, N>> for Config<G, F, N, EPSILON, SCALE, Q, T, R>
    {
        type Error = io::Error;

        fn try_from(hf: Hf<G, N>) -> io::Result<Self> {
            type First<G> = <G as Shape>::First;
            const {
                assert!(G::CONSISTENT);
                // The scores of a group of `D`-wide heads scale by 1 / sqrt(D), which the compiled
                // multiplier must be, rounded to FP32.
                let scale = f32::from_bits(SCALE as u32);
                let head = <First<G> as Attention>::Head::SIZE as f32;
                assert!((scale * scale * head - 1.0).abs() <= 4.0 * f32::EPSILON);
            };
            let Hf {
                decoder,
                compiled:
                    Compiled {
                        tie_word_embeddings: Disabled,
                        sliding_window: Absent,
                        hidden_size: Size { .. },
                        intermediate_size: Size { .. },
                        num_hidden_layers: Constant,
                        num_attention_heads: Size { .. },
                        num_key_value_heads: Size { .. },
                        vocab_size: Size { .. },
                    },
            } = hf;
            // A checkpoint may leave the head width to its default, so the width it implies
            // compares.
            compiled(
                "head_dim",
                decoder.geometry.head_dim(),
                <First<G> as Attention>::Head::SIZE,
            )?;
            compiled(
                "rms_norm_eps",
                decoder.geometry.rms_norm_eps,
                Some(f32::from_bits(
                    u32::try_from(EPSILON).expect("compiled f32 bits"),
                )),
            )?;
            let scaling::Rope {
                spectrum,
                temperature,
            } = decoder.rotary;
            let frequencies = spectrum.bind::<<First<G> as Attention>::Head, Rotated<G>>()?;
            let query = Q::bind(temperature).map_err(|error| {
                let (kind, reason) = match error {
                    furiosa_opt_kernels::Error::Unsupported(reason) => {
                        (io::ErrorKind::Unsupported, reason)
                    }
                    error => (io::ErrorKind::InvalidData, error.to_string()),
                };
                io::Error::new(kind, format!("{}: {reason}", scaling::TEMPERATURE))
            })?;
            let quantization = decoder.quantization_config;
            match (F::REQUIREMENT, &quantization) {
                (
                    Requirement::Declared(
                        scheme @ (Scheme::Tensor | Scheme::Block | Scheme::ChannelToken),
                    ),
                    Some(declared),
                ) if declared.scheme == scheme && !declared.kv_cache => {}
                // The NVFP4 parameters refuse cache scales: a declared E4M3 cache is at unit scale,
                // and a BF16 cache holds its values unrounded.
                (Requirement::Declared(Scheme::Nvfp4), Some(declared))
                    if declared.scheme == Scheme::Nvfp4 => {}
                (Requirement::Unquantized | Requirement::Undeclared, None) => {}
                (Requirement::Declared(_), None) => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "this composition expects declared quantized projections",
                    ));
                }
                (_, Some(_)) => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "checkpoint quantization does not match the projection and cache modules",
                    ));
                }
            }
            Ok(Self {
                positions: decoder.max_position_embeddings.get(),
                theta: spectrum.theta().get(),
                frequencies,
                query,
                quantization,
                compiled: PhantomData,
            })
        }
    }

    impl<
        G: Shape,
        F: Required,
        const N: usize,
        const EPSILON: usize,
        const SCALE: usize,
        Q: Query,
        T,
        R: Envelope,
    > Family for Config<G, F, N, EPSILON, SCALE, Q, T, R>
    {
        type Hf = Hf<G, N>;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }
}

pub(crate) mod mixtral {
    use crate::checkpoint::config::{self, Family};
    use furiosa_opt_kernels::models::decoder::{
        Chunks,
        catalog::Geometry,
        mixtral::{ExpertCount, Selected, Size},
    };
    use furiosa_opt_kernels::ops::functional::attention::gqa::Cache;
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What a Mixtral checkpoint's config declares that its size fixes, and the features Mixtral
    /// does not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        #[serde(default)]
        head_dim: Option<usize>,
        num_local_experts: usize,
        num_experts_per_tok: usize,
        vocab_size: usize,
        rms_norm_eps: f64,
        max_position_embeddings: usize,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(default)]
        hidden_act: Option<String>,
        #[serde(default)]
        sliding_window: Option<usize>,
        #[serde(flatten, deserialize_with = "config::flattened")]
        _rotary: config::decoder::Rotary,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows and context, and none of the features Mixtral does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let heads = <Self as Geometry>::KvHeads::SIZE;
            let head = <Self as Geometry>::Head::SIZE;
            let fixed = [
                (
                    "hidden_size",
                    config.hidden_size,
                    <Self as Geometry>::Hidden::SIZE,
                ),
                (
                    "intermediate_size",
                    config.intermediate_size,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
                ("num_key_value_heads", config.num_key_value_heads, heads),
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                ("head_dim", config.head_dim.unwrap_or(head), head),
                (
                    "num_local_experts",
                    config.num_local_experts,
                    ExpertCount::SIZE,
                ),
                (
                    "num_experts_per_tok",
                    config.num_experts_per_tok,
                    Selected::SIZE,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            if (config.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {}, another than the size's",
                    config.rms_norm_eps
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            let context = Chunks::SIZE * Cache::SIZE;
            if config.max_position_embeddings > context {
                return Err(unsupported(&format!(
                    "max_position_embeddings: past the compiled context of {context}"
                )));
            }
            match (
                config.hidden_act.as_deref().unwrap_or("silu"),
                config.sliding_window,
            ) {
                ("silu", None) => Ok(Size),
                ("silu", Some(_)) => Err(unsupported(
                    "sliding_window: Mixtral attends the whole history",
                )),
                (_, _) => Err(unsupported("hidden_act: Mixtral's experts gate with SiLU")),
            }
        }
    }
}

pub(crate) mod olmoe {
    use crate::checkpoint::config::{self, Family};
    use furiosa_opt_kernels::models::decoder::{
        Chunks,
        catalog::Geometry,
        olmoe::{ExpertCount, Selected, Size},
    };
    use furiosa_opt_kernels::ops::functional::attention::gqa::Cache;
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What an OLMoE checkpoint's config declares that its size fixes, and the features OLMoE does
    /// not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        #[serde(default)]
        head_dim: Option<usize>,
        num_experts: usize,
        num_experts_per_tok: usize,
        vocab_size: usize,
        /// Transformers reads an absent one as 1e-5.
        #[serde(default)]
        rms_norm_eps: Option<f64>,
        max_position_embeddings: usize,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(default)]
        hidden_act: Option<String>,
        #[serde(default)]
        norm_topk_prob: bool,
        #[serde(default)]
        attention_bias: bool,
        #[serde(default)]
        clip_qkv: Option<f64>,
        #[serde(flatten, deserialize_with = "config::flattened")]
        _rotary: config::decoder::Rotary,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows and context, and none of the features OLMoE does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let heads = <Self as Geometry>::KvHeads::SIZE;
            let head = <Self as Geometry>::Head::SIZE;
            let fixed = [
                (
                    "hidden_size",
                    config.hidden_size,
                    <Self as Geometry>::Hidden::SIZE,
                ),
                (
                    "intermediate_size",
                    config.intermediate_size,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
                ("num_key_value_heads", config.num_key_value_heads, heads),
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                ("head_dim", config.head_dim.unwrap_or(head), head),
                ("num_experts", config.num_experts, ExpertCount::SIZE),
                (
                    "num_experts_per_tok",
                    config.num_experts_per_tok,
                    Selected::SIZE,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            let epsilon = config.rms_norm_eps.unwrap_or(1e-5);
            if (epsilon as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {epsilon}, another than the size's"
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            let context = Chunks::SIZE * Cache::SIZE;
            if config.max_position_embeddings > context {
                return Err(unsupported(&format!(
                    "max_position_embeddings: past the compiled context of {context}"
                )));
            }
            let features = [
                (
                    config
                        .hidden_act
                        .as_deref()
                        .is_some_and(|act| act != "silu"),
                    "hidden_act: OLMoE's experts gate with SiLU",
                ),
                (
                    config.norm_topk_prob,
                    "norm_topk_prob: OLMoE weighs the selected experts without renormalizing",
                ),
                (
                    config.attention_bias,
                    "attention_bias: OLMoE projects without biases",
                ),
                (
                    config.clip_qkv.is_some(),
                    "clip_qkv: OLMoE projects without clipping",
                ),
            ];
            match features.into_iter().find(|(declared, _)| *declared) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }
}

pub(crate) mod qwen3_moe {
    use crate::checkpoint::config::{self, Family};
    use furiosa_opt_kernels::models::decoder::{
        Chunks,
        catalog::Geometry,
        qwen3_moe::{EXPERTS, ExpertCount, Selected, Size},
    };
    use furiosa_opt_kernels::ops::functional::attention::gqa::Cache;
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What a Qwen3 MoE checkpoint's config declares that its size fixes, and the features Qwen3
    /// MoE does not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        num_experts: usize,
        num_experts_per_tok: usize,
        vocab_size: usize,
        rms_norm_eps: f64,
        max_position_embeddings: usize,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(default)]
        hidden_act: Option<String>,
        #[serde(default)]
        norm_topk_prob: bool,
        #[serde(default)]
        mlp_only_layers: Vec<usize>,
        /// Transformers reads an absent one as 1.
        #[serde(default)]
        decoder_sparse_step: Option<usize>,
        #[serde(flatten, deserialize_with = "config::flattened")]
        _rotary: config::decoder::Rotary,
        #[serde(default)]
        use_sliding_window: bool,
        #[serde(default)]
        attention_bias: bool,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows and context, and none of the features Qwen3 MoE does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let heads = <Self as Geometry>::KvHeads::SIZE;
            let fixed = [
                (
                    "hidden_size",
                    config.hidden_size,
                    <Self as Geometry>::Hidden::SIZE,
                ),
                (
                    "moe_intermediate_size",
                    config.moe_intermediate_size,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
                ("num_key_value_heads", config.num_key_value_heads, heads),
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                ("head_dim", config.head_dim, <Self as Geometry>::Head::SIZE),
                (
                    "num_experts",
                    config.num_experts,
                    ExpertCount::<EXPERTS>::SIZE,
                ),
                (
                    "num_experts_per_tok",
                    config.num_experts_per_tok,
                    Selected::<8>::SIZE,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            if (config.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {}, another than the size's",
                    config.rms_norm_eps
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            let context = Chunks::SIZE * Cache::SIZE;
            if config.max_position_embeddings > context {
                return Err(unsupported(&format!(
                    "max_position_embeddings: past the compiled context of {context}"
                )));
            }
            let features = [
                (
                    config
                        .hidden_act
                        .as_deref()
                        .is_some_and(|act| act != "silu"),
                    "hidden_act: Qwen3 MoE's experts gate with SiLU",
                ),
                (
                    !config.norm_topk_prob,
                    "norm_topk_prob: Qwen3 MoE renormalizes the selected experts' probabilities",
                ),
                (
                    !config.mlp_only_layers.is_empty(),
                    "mlp_only_layers: every Qwen3 MoE layer is sparse",
                ),
                (
                    config.decoder_sparse_step.is_some_and(|step| step != 1),
                    "decoder_sparse_step: every Qwen3 MoE layer is sparse",
                ),
                (
                    config.use_sliding_window,
                    "use_sliding_window: Qwen3 MoE attends the whole history",
                ),
                (
                    config.attention_bias,
                    "attention_bias: Qwen3 MoE projects without biases",
                ),
            ];
            match features.into_iter().find(|(declared, _)| *declared) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }
}

pub(crate) mod deepseek_v2 {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::decoder::{
        catalog::Geometry,
        deepseek_v2::{
            Content, DENSE_LAYERS, ExpertCount, ExpertWidth, Latent, Rotary, Selected, SharedWidth,
            Size, Tokens,
        },
    };
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    const YARN_POSITIONS: usize = 4096;
    const YARN_THETA: f32 = 10000.0;
    const YARN_FACTOR: f64 = 40.0;
    const YARN_BETA_FAST: f64 = 32.0;
    const YARN_BETA_SLOW: f64 = 1.0;
    const YARN_MSCALE: f64 = 0.707;

    /// What a DeepSeek-V2 checkpoint's config declares that its size fixes, and the features
    /// DeepSeek-V2 does not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        intermediate_size: usize,
        moe_intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        n_routed_experts: usize,
        n_shared_experts: usize,
        num_experts_per_tok: usize,
        first_k_dense_replace: usize,
        vocab_size: usize,
        rms_norm_eps: f64,
        max_position_embeddings: usize,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(default)]
        q_lora_rank: Option<usize>,
        #[serde(default)]
        attention_bias: bool,
        #[serde(default)]
        mlp_bias: bool,
        #[serde(default)]
        hidden_act: Option<String>,
        #[serde(default)]
        scoring_func: Option<String>,
        #[serde(default)]
        topk_method: Option<String>,
        #[serde(default)]
        n_group: Option<usize>,
        #[serde(default)]
        topk_group: Option<usize>,
        #[serde(default)]
        norm_topk_prob: bool,
        #[serde(default)]
        routed_scaling_factor: Option<f64>,
        #[serde(default)]
        moe_layer_freq: Option<usize>,
        #[serde(default)]
        rope_theta: Option<f64>,
        /// Transformers 5 spells `rope_scaling` and `rope_theta` together as this.
        #[serde(default)]
        rope_parameters: Option<serde_json::Value>,
        #[serde(default)]
        rope_scaling: Option<serde_json::Value>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows and context, its compiled rotation, and none of the features
        /// DeepSeek-V2 does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let heads = <Self as Geometry>::KvHeads::SIZE;
            let fixed = [
                (
                    "hidden_size",
                    config.hidden_size,
                    <Self as Geometry>::Hidden::SIZE,
                ),
                (
                    "intermediate_size",
                    config.intermediate_size,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                (
                    "moe_intermediate_size",
                    config.moe_intermediate_size,
                    ExpertWidth::SIZE,
                ),
                ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
                ("num_key_value_heads", config.num_key_value_heads, heads),
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                ("kv_lora_rank", config.kv_lora_rank, Latent::SIZE),
                ("qk_nope_head_dim", config.qk_nope_head_dim, Content::SIZE),
                ("qk_rope_head_dim", config.qk_rope_head_dim, Rotary::SIZE),
                (
                    "v_head_dim",
                    config.v_head_dim,
                    <Self as Geometry>::Head::SIZE,
                ),
                (
                    "n_routed_experts",
                    config.n_routed_experts,
                    ExpertCount::SIZE,
                ),
                (
                    "n_shared_experts",
                    config.n_shared_experts,
                    SharedWidth::SIZE / ExpertWidth::SIZE,
                ),
                (
                    "num_experts_per_tok",
                    config.num_experts_per_tok,
                    Selected::SIZE,
                ),
                (
                    "first_k_dense_replace",
                    config.first_k_dense_replace,
                    DENSE_LAYERS,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            if (config.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {}, another than the size's",
                    config.rms_norm_eps
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            if config.max_position_embeddings > Tokens::SIZE {
                return Err(unsupported(&format!(
                    "max_position_embeddings: past the compiled context of {}",
                    Tokens::SIZE
                )));
            }
            let rope = config
                .rope_parameters
                .as_ref()
                .or(config.rope_scaling.as_ref());
            let yarn = rope.is_some_and(|rope| {
                let kind = (rope.get("rope_type").or_else(|| rope.get("type")))
                    .and_then(serde_json::Value::as_str);
                let holds = |key: &str, value: f64| {
                    rope.get(key).and_then(serde_json::Value::as_f64) == Some(value)
                };
                matches!(kind, Some("yarn" | "deepseek_yarn"))
                    && holds("factor", YARN_FACTOR)
                    && holds("beta_fast", YARN_BETA_FAST)
                    && holds("beta_slow", YARN_BETA_SLOW)
                    && holds("mscale", YARN_MSCALE)
                    && holds("mscale_all_dim", YARN_MSCALE)
                    && holds("original_max_position_embeddings", YARN_POSITIONS as f64)
            });
            let theta = (config.rope_theta)
                .or_else(|| rope.and_then(|rope| rope.get("rope_theta")?.as_f64()));
            let not =
                |declared: Option<&str>, served: &str| declared.is_some_and(|it| it != served);
            let other = |declared: Option<usize>| declared.is_some_and(|it| it != 1);
            let features = [
                (
                    !yarn,
                    "rope_scaling: DeepSeek-V2 rotates with its compiled YaRN",
                ),
                (
                    theta != Some(f64::from(YARN_THETA)),
                    "rope_theta: DeepSeek-V2 rotates its compiled YaRN at 10000",
                ),
                (
                    config.q_lora_rank.is_some(),
                    "q_lora_rank: DeepSeek-V2 projects its queries at full rank",
                ),
                (
                    config.attention_bias,
                    "attention_bias: DeepSeek-V2 projects without biases",
                ),
                (
                    config.mlp_bias,
                    "mlp_bias: DeepSeek-V2's experts project without biases",
                ),
                (
                    not(config.hidden_act.as_deref(), "silu"),
                    "hidden_act: DeepSeek-V2's experts gate with SiLU",
                ),
                (
                    not(config.scoring_func.as_deref(), "softmax"),
                    "scoring_func: DeepSeek-V2 routes by softmax probabilities",
                ),
                (
                    not(config.topk_method.as_deref(), "greedy"),
                    "topk_method: DeepSeek-V2 selects the top experts greedily",
                ),
                (
                    other(config.n_group),
                    "n_group: DeepSeek-V2 routes over one expert group",
                ),
                (
                    other(config.topk_group),
                    "topk_group: DeepSeek-V2 routes over one expert group",
                ),
                (
                    config.norm_topk_prob,
                    "norm_topk_prob: DeepSeek-V2 weighs the selected experts without renormalizing",
                ),
                (
                    config
                        .routed_scaling_factor
                        .is_some_and(|factor| factor != 1.0),
                    "routed_scaling_factor: DeepSeek-V2 weighs the routed experts unscaled",
                ),
                (
                    other(config.moe_layer_freq),
                    "moe_layer_freq: every DeepSeek-V2 layer past the dense ones is sparse",
                ),
            ];
            match features.into_iter().find(|(declared, _)| *declared) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }
}

pub(crate) mod gemma4 {
    use crate::checkpoint::config::decoder::{Language, Required, Requirement, bind_spectrum};
    use crate::checkpoint::config::{
        self, Constant, Disabled, Enabled, Family, Literal, Positive, Quantization, Scheme, Size,
        compiled, scaling::Spectra,
    };
    use furiosa_opt_kernels::models::decoder::gemma4::{FULL, ORDER, Quantized, SLIDING, Sizes};
    use furiosa_opt_kernels::models::decoder::{Attention, Shape};
    use furiosa_opt_kernels::modules::generic::Branch;
    use furiosa_opt_kernels::ops::functional::attention::gqa::Cache;
    use furiosa_opt_kernels::ops::functional::rotary::PairFrequencies;
    use furiosa_opt_std::prelude::{AxisName, bf16};
    use serde::Deserialize;
    use std::{io, marker::PhantomData, num::NonZeroUsize};

    const LAYER_TYPES: [&str; 2] = ["sliding_attention", "full_attention"];

    /// The sliding attention group of geometry `G`.
    type Sliding<G> = <G as Shape>::First;

    /// The full attention group of geometry `G`.
    type Full<G> = <G as Shape>::Second;

    /// The frequencies the rotation of group `A` binds.
    type Bound<A> = PairFrequencies<<A as Attention>::Rotated>;

    /// Supported context lengths, rotary frequencies and head constants for the two compiled
    /// attention groups of geometry `G`, projection forms `P` and layer order `O`.
    pub(crate) struct Config<
        G: Shape = Sizes,
        P = Quantized,
        const S: usize = SLIDING,
        const F: usize = FULL,
        const O: &'static [Branch] = ORDER,
    > {
        /// Maximum token positions for full attention.
        pub(crate) positions: usize,
        /// Sliding history width in tokens.
        pub(crate) window: usize,
        /// The frequencies each group's rotation binds, in sliding, full order.
        pub(crate) rotary: (Bound<Sliding<G>>, Bound<Full<G>>),
        /// Multiplier of every embedded token row: the BF16-rounded square root of the hidden
        /// width.
        pub(crate) embedding: f32,
        /// The bound `c` of the head's `c * tanh(z / c)` logits.
        pub(crate) softcap: f32,
        /// The NVFP4 projections the checkpoint declares, which NVFP4 forms require.
        pub(crate) quantization: Option<Quantization>,
        compiled: PhantomData<fn() -> (G, P)>,
    }

    impl<G: Shape, P, const S: usize, const F: usize, const O: &'static [Branch]> Clone
        for Config<G, P, S, F, O>
    {
        fn clone(&self) -> Self {
            Self {
                rotary: self.rotary.clone(),
                quantization: self.quantization.clone(),
                ..*self
            }
        }
    }

    /// A Gemma 4 checkpoint's language configuration.
    #[derive(Deserialize)]
    #[serde(bound = "G: Shape")]
    pub(crate) struct Hf<G: Shape> {
        #[serde(flatten, deserialize_with = "config::text")]
        text: Language<Text<G>>,
    }

    /// The fields only Gemma 4's language configuration has, and the sizes geometry `G` compiles.
    #[derive(Deserialize)]
    #[serde(bound = "G: Shape")]
    struct Text<G: Shape> {
        hidden_size: Size<G::Hidden>,
        intermediate_size: Size<G::Intermediate>,
        num_attention_heads: Size<G::Queries>,
        vocab_size: Size<G::Vocabulary>,
        hidden_activation: Literal<"gelu_pytorch_tanh">,
        attention_bias: Disabled,
        enable_moe_block: Disabled,
        use_double_wide_mlp: Disabled,
        num_kv_shared_layers: Constant<0>,
        hidden_size_per_layer_input: Constant<0>,
        attention_k_eq_v: Enabled,
        tie_word_embeddings: Enabled,
        final_logit_softcapping: Positive,
        #[serde(flatten, deserialize_with = "config::declared")]
        max_position_embeddings: NonZeroUsize,
        sliding_window: NonZeroUsize,
        #[serde(flatten, deserialize_with = "config::flattened")]
        spectra: Spectra,
        quantization_config: Option<serde_json::Value>,
    }

    impl<G: Shape, P: Required, const S: usize, const F: usize, const O: &'static [Branch]>
        TryFrom<Hf<G>> for Config<G, P, S, F, O>
    {
        type Error = io::Error;

        /// Refuses checkpoint geometry, layer order or rotary options outside the compiled
        /// composition.
        fn try_from(Hf { text }: Hf<G>) -> io::Result<Self> {
            const {
                assert!(G::CONSISTENT);
                assert!(O.len() == S + F);
            }
            let geometry = &text.geometry;
            let Text {
                hidden_activation: Literal,
                attention_bias: Disabled,
                enable_moe_block: Disabled,
                use_double_wide_mlp: Disabled,
                num_kv_shared_layers: Constant,
                hidden_size_per_layer_input: Constant,
                attention_k_eq_v: Enabled,
                tie_word_embeddings: Enabled,
                hidden_size: Size { .. },
                intermediate_size: Size { .. },
                num_attention_heads: Size { .. },
                vocab_size: Size { .. },
                ..
            } = text.extra;
            let [sliding, full] = LAYER_TYPES;
            let (own, global) = (text.group(sliding), text.group(full));
            for (field, found, expected) in [
                (
                    "num_hidden_layers",
                    geometry.num_hidden_layers.get(),
                    O.len(),
                ),
                (
                    "num_key_value_heads",
                    own.num_key_value_heads,
                    <Sliding<G> as Attention>::Heads::SIZE,
                ),
                (
                    "head_dim",
                    own.head_dim,
                    <Sliding<G> as Attention>::Head::SIZE,
                ),
                (
                    "num_global_key_value_heads",
                    global.num_key_value_heads,
                    <Full<G> as Attention>::Heads::SIZE,
                ),
                (
                    "global_head_dim",
                    global.head_dim,
                    <Full<G> as Attention>::Head::SIZE,
                ),
            ] {
                compiled(field, found, expected)?;
            }
            compiled("rms_norm_eps", geometry.rms_norm_eps, Some(1e-6))?;
            let order: Vec<String> = O
                .iter()
                .map(|branch| LAYER_TYPES[*branch as usize].to_owned())
                .collect();
            compiled("layer_types", text.layer_types(), order.as_slice())?;
            let positions = text.extra.max_position_embeddings.get();
            let window = text.extra.sliding_window.get();
            for (field, found, maximum) in [
                (
                    "max_position_embeddings",
                    positions,
                    <Full<G> as Attention>::Windows::SIZE * Cache::SIZE,
                ),
                (
                    "sliding_window",
                    window,
                    // An unaligned start reserves one cache window for the partial prefix.
                    (<Sliding<G> as Attention>::Windows::SIZE - 1) * Cache::SIZE,
                ),
            ] {
                if found > maximum {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("{field}: found {found}, compiled maximum {maximum}"),
                    ));
                }
            }
            let within = |layer: &'static str| {
                move |error: io::Error| {
                    io::Error::new(error.kind(), format!("rope_parameters.{layer}: {error}"))
                }
            };
            let rotary =
                (
                    bind_spectrum::<
                        <Sliding<G> as Attention>::Head,
                        <Sliding<G> as Attention>::Rotated,
                    >(text.extra.spectra.of(sliding)?)
                    .map_err(within(sliding))?,
                    bind_spectrum::<<Full<G> as Attention>::Head, <Full<G> as Attention>::Rotated>(
                        text.extra.spectra.of(full)?,
                    )
                    .map_err(within(full))?,
                );
            let unsupported = |message: &str| io::Error::new(io::ErrorKind::Unsupported, message);
            let quantization = match (P::REQUIREMENT, text.extra.quantization_config) {
                (Requirement::Unquantized | Requirement::Undeclared, _) => None,
                (Requirement::Declared(Scheme::Nvfp4), Some(declared)) => {
                    let declared: Quantization = config::parse(&declared)?;
                    if declared.scheme != Scheme::Nvfp4 {
                        return Err(unsupported(
                            "quantization_config: does not match the compiled NVFP4 projections",
                        ));
                    }
                    Some(declared)
                }
                (Requirement::Declared(Scheme::Nvfp4), None) => {
                    return Err(unsupported(
                        "quantization_config: missing, compiled NVFP4 projections",
                    ));
                }
                (
                    Requirement::Declared(
                        Scheme::Tensor | Scheme::Block | Scheme::ChannelToken | Scheme::Nvfp4Bf16,
                    ),
                    _,
                ) => {
                    return Err(unsupported(
                        "quantization_config: this family reads no FP8 or W4A16 declaration",
                    ));
                }
            };
            Ok(Self {
                positions,
                window,
                rotary,
                embedding: bf16::from_f32((G::Hidden::SIZE as f32).sqrt()).to_f32(),
                softcap: text.extra.final_logit_softcapping.get(),
                quantization,
                compiled: PhantomData,
            })
        }
    }

    impl<G: Shape, P: Required, const S: usize, const F: usize, const O: &'static [Branch]> Family
        for Config<G, P, S, F, O>
    {
        type Hf = Hf<G>;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }
}

pub(crate) mod muse_glimmer {
    use crate::checkpoint::config::decoder::{Language, bind_spectrum};
    use crate::checkpoint::config::{
        self, Disabled, Literal, Positive, Size, compiled, scaling::Spectra,
    };
    use furiosa_opt_kernels::models::decoder::muse_glimmer::{
        EPSILON, FullWindows, Head, Hidden, Intermediate, KvHeads, ORDER, Queries, THETA,
        Vocabulary, WINDOW,
    };
    use furiosa_opt_kernels::modules::generic::Branch;
    use furiosa_opt_kernels::ops::functional::attention::gqa::Cache;
    use furiosa_opt_kernels::ops::functional::rotary::PairFrequencies;
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    #[derive(Deserialize)]
    struct Hf {
        #[serde(flatten, deserialize_with = "config::text")]
        text: Language<Text>,
    }

    /// The fields only this language configuration has, and the sizes its kernel compiles.
    #[derive(Deserialize)]
    #[expect(dead_code, reason = "parsing a field checks it")]
    struct Text {
        hidden_size: Size<Hidden>,
        intermediate_size: Size<Intermediate>,
        num_attention_heads: Size<Queries>,
        vocab_size: Size<Vocabulary>,
        hidden_activation: Literal<"silu">,
        attention_bias: Disabled,
        tie_word_embeddings: Disabled,
        qk_scale_factor: Positive,
        post_norm_eps: Positive,
        /// Both keep the order of the logits, whose greatest alone a launch returns.
        output_multiplier: Positive,
        final_logit_softcapping: Positive,
        max_position_embeddings: usize,
        sliding_window: usize,
        layer_rope_theta: Vec<f32>,
        #[serde(flatten, deserialize_with = "config::flattened")]
        spectra: Spectra,
    }

    /// Refuses a configuration outside the compiled composition.
    pub(crate) fn check(document: &serde_json::Value) -> io::Result<()> {
        let Hf { text } = config::parse(document)?;
        let own = &text.extra;
        let (heads, head) = (KvHeads::SIZE, Head::SIZE);
        compiled(
            "num_hidden_layers",
            text.geometry.num_hidden_layers.get(),
            ORDER.len(),
        )?;
        compiled(
            "num_key_value_heads",
            text.geometry.num_key_value_heads.get(),
            heads,
        )?;
        compiled("head_dim", text.geometry.head_dim(), head)?;
        let epsilon = f32::from_bits(EPSILON as u32);
        compiled("rms_norm_eps", text.geometry.rms_norm_eps, Some(epsilon))?;
        compiled("sliding_window", own.sliding_window, WINDOW)?;
        let layer = |sliding: &str, full: &str| -> Vec<String> {
            let name = |branch: &Branch| match branch {
                Branch::First => sliding.to_owned(),
                Branch::Second => full.to_owned(),
            };
            ORDER.iter().map(name).collect()
        };
        let types = layer("sliding_attention", "full_attention");
        compiled("layer_types", text.layer_types(), &types[..])?;
        let bases: Vec<f32> = (ORDER.iter())
            .map(|branch| match branch {
                Branch::First => THETA,
                Branch::Second => 0.0,
            })
            .collect();
        compiled("layer_rope_theta", &own.layer_rope_theta, &bases)?;
        let rotary = bind_spectrum::<Head, Head>(own.spectra.of("sliding_attention")?)?;
        compiled(
            "rope_parameters",
            rotary,
            PairFrequencies::unscaled::<Head>(THETA)?,
        )?;
        let maximum = FullWindows::SIZE * Cache::SIZE;
        match own.max_position_embeddings <= maximum {
            true => Ok(()),
            false => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "max_position_embeddings: found {}, compiled maximum {maximum}",
                    own.max_position_embeddings
                ),
            )),
        }
    }
}

pub(crate) mod bamba {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::decoder::bamba::{
        ATTENTION_LAYERS, Size,
        nine_billion::{Groups, Head, Heads, Intermediate, Kernel, Rotated, State},
    };
    use furiosa_opt_kernels::models::decoder::catalog::{Chunks, Geometry};
    use furiosa_opt_kernels::ops::functional::attention::gqa;
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use serde_json::Value;
    use std::io;

    /// What a Bamba checkpoint's config declares that its size fixes, and the features Bamba does
    /// not serve; an absent key reads as Transformers reads it.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        attn_layer_indices: Vec<usize>,
        mamba_n_heads: usize,
        /// A count, or `"auto"`.
        #[serde(default)]
        mamba_d_head: Option<Value>,
        #[serde(default)]
        mamba_n_groups: Option<usize>,
        #[serde(default)]
        mamba_d_state: Option<usize>,
        #[serde(default)]
        mamba_d_conv: Option<usize>,
        #[serde(default)]
        mamba_expand: Option<usize>,
        /// The rotated features of a head, which Transformers fixes at half of them.
        #[serde(default)]
        attn_rotary_emb: Option<usize>,
        #[serde(default)]
        rms_norm_eps: Option<f64>,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(default)]
        max_position_embeddings: Option<usize>,
        #[serde(default)]
        hidden_act: Option<String>,
        #[serde(default)]
        mamba_proj_bias: bool,
        #[serde(default)]
        mamba_conv_bias: Option<bool>,
        #[serde(default)]
        rope_scaling: Option<Value>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values and layer order, at most its
        /// compiled vocabulary rows and context, and none of the features Bamba does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let heads = <Self as Geometry>::KvHeads::SIZE;
            let hidden = <Self as Geometry>::Hidden::SIZE;
            let head = match &config.mamba_d_head {
                Some(Value::String(auto)) if auto == "auto" => {
                    Some(Intermediate::SIZE / config.mamba_n_heads.max(1))
                }
                Some(declared) => declared
                    .as_u64()
                    .and_then(|count| usize::try_from(count).ok()),
                None => Some(Intermediate::SIZE / config.mamba_n_heads.max(1)),
            };
            let fixed = [
                ("hidden_size", Some(config.hidden_size), hidden),
                (
                    "intermediate_size",
                    Some(config.intermediate_size),
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                (
                    "num_hidden_layers",
                    Some(config.num_hidden_layers),
                    Self::LAYERS,
                ),
                (
                    "num_key_value_heads",
                    Some(config.num_key_value_heads),
                    heads,
                ),
                (
                    "num_attention_heads",
                    Some(config.num_attention_heads),
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                (
                    "attn_rotary_emb",
                    Some(config.attn_rotary_emb.unwrap_or(Rotated::SIZE)),
                    Rotated::SIZE,
                ),
                (
                    "mamba_expand",
                    Some(config.mamba_expand.unwrap_or(2)),
                    Intermediate::SIZE / hidden,
                ),
                ("mamba_n_heads", Some(config.mamba_n_heads), Heads::SIZE),
                ("mamba_d_head", head, Head::SIZE),
                (
                    "mamba_n_groups",
                    Some(config.mamba_n_groups.unwrap_or(1)),
                    Groups::SIZE,
                ),
                (
                    "mamba_d_state",
                    Some(config.mamba_d_state.unwrap_or(256)),
                    State::SIZE,
                ),
                (
                    "mamba_d_conv",
                    Some(config.mamba_d_conv.unwrap_or(4)),
                    Kernel::SIZE,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| *declared != Some(*held))
            {
                let declared = declared.map_or("not a count".into(), |count| count.to_string());
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            if config.attn_layer_indices != ATTENTION_LAYERS {
                return Err(invalid(format!(
                    "attn_layer_indices: {:?}, the size {N} holds {ATTENTION_LAYERS:?}",
                    config.attn_layer_indices
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            let epsilon = config.rms_norm_eps.unwrap_or(1e-5);
            if (epsilon as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {epsilon}, another than the size's"
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            let context = Chunks::SIZE * gqa::Cache::SIZE;
            if config.max_position_embeddings.unwrap_or(262144) > context {
                return Err(unsupported(&format!(
                    "max_position_embeddings: past the compiled context of {context}"
                )));
            }
            let features = [
                (
                    config
                        .hidden_act
                        .as_deref()
                        .is_some_and(|act| act != "silu"),
                    "hidden_act: Bamba gates its feed-forward and mixer with SiLU",
                ),
                (
                    config.mamba_proj_bias,
                    "mamba_proj_bias: Bamba's mixer projects without biases",
                ),
                (
                    config.mamba_conv_bias == Some(false),
                    "mamba_conv_bias: Bamba's convolution adds its bias",
                ),
                (
                    config.rope_scaling.is_some(),
                    "rope_scaling: Bamba rotates without scaling",
                ),
            ];
            match features.into_iter().find(|(declared, _)| *declared) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }
}

pub(crate) mod mamba {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::decoder::mamba::{Geometry, Size, axis};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use serde_json::Value;
    use std::io;

    /// What a Mamba checkpoint's config declares that its size fixes, and the features Mamba does
    /// not serve; an absent key reads as Transformers reads it.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        num_hidden_layers: usize,
        vocab_size: usize,
        #[serde(default)]
        expand: Option<usize>,
        #[serde(default)]
        state_size: Option<usize>,
        #[serde(default)]
        conv_kernel: Option<usize>,
        /// A count, or `"auto"`.
        #[serde(default)]
        time_step_rank: Option<Value>,
        #[serde(default)]
        layer_norm_epsilon: Option<f64>,
        #[serde(default)]
        tie_word_embeddings: Option<bool>,
        #[serde(default)]
        hidden_act: Option<String>,
        #[serde(default)]
        use_bias: bool,
        #[serde(default)]
        use_conv_bias: Option<bool>,
        #[serde(default)]
        residual_in_fp32: Option<bool>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows, and none of the features Mamba does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let hidden = <Self as Geometry>::Hidden::SIZE;
            let rank = axis::Rank::<<Self as Geometry>::Hidden>::SIZE;
            let declared_rank = match &config.time_step_rank {
                Some(Value::String(auto)) if auto == "auto" => Some(rank),
                Some(declared) => declared
                    .as_u64()
                    .and_then(|count| usize::try_from(count).ok()),
                None => Some(rank),
            };
            let fixed = [
                ("hidden_size", Some(config.hidden_size), hidden),
                (
                    "num_hidden_layers",
                    Some(config.num_hidden_layers),
                    Self::LAYERS,
                ),
                (
                    "expand",
                    Some(config.expand.unwrap_or(2)),
                    axis::Intermediate::<<Self as Geometry>::Hidden>::SIZE / hidden,
                ),
                (
                    "state_size",
                    Some(config.state_size.unwrap_or(16)),
                    axis::State::SIZE,
                ),
                (
                    "conv_kernel",
                    Some(config.conv_kernel.unwrap_or(4)),
                    axis::Kernel::SIZE,
                ),
                ("time_step_rank", declared_rank, rank),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| *declared != Some(*held))
            {
                let declared = declared.map_or("not a count".into(), |count| count.to_string());
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            let epsilon = config.layer_norm_epsilon.unwrap_or(1e-5);
            if (epsilon as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "layer_norm_epsilon: {epsilon}, another than the size's"
                )));
            }
            let tied = config.tie_word_embeddings.unwrap_or(true);
            if tied != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {tied}, the size ties: {}",
                    Self::TIED_EMBEDDINGS
                )));
            }
            let features = [
                (
                    config
                        .hidden_act
                        .as_deref()
                        .is_some_and(|act| act != "silu"),
                    "hidden_act: Mamba gates its mixer with SiLU",
                ),
                (config.use_bias, "use_bias: Mamba projects without biases"),
                (
                    config.use_conv_bias == Some(false),
                    "use_conv_bias: Mamba's convolution adds its bias",
                ),
                (
                    config.residual_in_fp32 == Some(false),
                    "residual_in_fp32: Mamba keeps its residual rows in FP32",
                ),
            ];
            match features.into_iter().find(|(declared, _)| *declared) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }
}

pub(crate) mod mamba2 {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::decoder::mamba::Geometry;
    use furiosa_opt_kernels::models::decoder::mamba2::{Size, TIME_STEP_LIMIT, axis};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What a Mamba2 checkpoint's config declares that its size fixes, and the features Mamba2 does
    /// not serve; an absent key reads as Transformers reads it.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        hidden_size: usize,
        num_hidden_layers: usize,
        num_heads: usize,
        vocab_size: usize,
        #[serde(default)]
        expand: Option<usize>,
        #[serde(default)]
        head_dim: Option<usize>,
        #[serde(default)]
        n_groups: Option<usize>,
        #[serde(default)]
        state_size: Option<usize>,
        #[serde(default)]
        conv_kernel: Option<usize>,
        #[serde(default)]
        layer_norm_epsilon: Option<f64>,
        #[serde(default)]
        tie_word_embeddings: bool,
        #[serde(default)]
        hidden_act: Option<String>,
        #[serde(default)]
        use_bias: bool,
        #[serde(default)]
        use_conv_bias: Option<bool>,
        #[serde(default)]
        residual_in_fp32: Option<bool>,
        #[serde(default)]
        rms_norm: Option<bool>,
        /// Read through each number's text, which also spells an infinite bound.
        #[serde(default)]
        time_step_limit: Option<[serde_json::Number; 2]>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, at most its compiled
        /// vocabulary rows, and none of the features Mamba2 does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let hidden = <Self as Geometry>::Hidden::SIZE;
            let fixed = [
                ("hidden_size", config.hidden_size, hidden),
                ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
                (
                    "expand",
                    config.expand.unwrap_or(2),
                    axis::Intermediate::SIZE / hidden,
                ),
                ("num_heads", config.num_heads, axis::Heads::SIZE),
                ("head_dim", config.head_dim.unwrap_or(64), axis::Head::SIZE),
                ("n_groups", config.n_groups.unwrap_or(8), axis::Groups::SIZE),
                (
                    "state_size",
                    config.state_size.unwrap_or(128),
                    axis::State::SIZE,
                ),
                (
                    "conv_kernel",
                    config.conv_kernel.unwrap_or(4),
                    axis::Kernel::SIZE,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&config.vocab_size) {
                return Err(invalid(format!(
                    "vocab_size: {}, the size compiles {rows} rows",
                    config.vocab_size
                )));
            }
            let epsilon = config.layer_norm_epsilon.unwrap_or(1e-5);
            if (epsilon as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "layer_norm_epsilon: {epsilon}, another than the size's"
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            let limit = config.time_step_limit.as_ref().map(|bounds| {
                bounds
                    .each_ref()
                    .map(|bound| bound.to_string().parse::<f32>().ok())
            });
            let features = [
                (
                    config
                        .hidden_act
                        .as_deref()
                        .is_some_and(|act| act != "silu"),
                    "hidden_act: Mamba2 gates its mixer with SiLU",
                ),
                (config.use_bias, "use_bias: Mamba2 projects without biases"),
                (
                    config.use_conv_bias == Some(false),
                    "use_conv_bias: Mamba2's convolution adds its bias",
                ),
                (
                    config.residual_in_fp32 == Some(false),
                    "residual_in_fp32: Mamba2 keeps its residual rows in FP32",
                ),
                (
                    config.rms_norm == Some(false),
                    "rms_norm: Mamba2 normalizes its gated mixer output",
                ),
                (
                    limit.is_some_and(|limit| limit != TIME_STEP_LIMIT.map(Some)),
                    "time_step_limit: Mamba2 clamps no time step",
                ),
            ];
            match features.into_iter().find(|(declared, _)| *declared) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }
}
