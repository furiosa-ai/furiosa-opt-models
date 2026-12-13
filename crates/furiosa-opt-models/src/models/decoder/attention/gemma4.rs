//! Gemma 4's served text function: a scaled token embedding, sliding and full attention layers
//! interleaved in checkpoint order, and a pass-streamed softcapped greedy head.
//!
//! - A size is a [`decoder::Geometry`] of the model axes with the sliding group first, and the
//!   projection forms are [`decoder::Projections`]; every default is the served 12B checkpoint,
//!   whose axes this module declares.

use crate::Sequential;
use crate::load::{Checkpoint, Context as LoadContext, Load, LoadError, Named};
use crate::models::Family;
use crate::models::config::decoder::Language;
use crate::models::config::{
    self, Constant, Disabled, Enabled, Literal, Positive, Quantization, Scheme, Size, compiled,
    scaling::Spectra,
};
use crate::models::decoder::{self, Attention, Forms, Requirement, Rotation, Shape, form};
use crate::modules::attention::{self, key_value};
use crate::modules::language::Cap;
use crate::modules::{language, multimodal, transformer};
use crate::ops::attention::gqa::Cache;
use crate::ops::embedding;
use crate::ops::index::scatter::{self, Scatter};
use crate::ops::index::table::History;
use crate::ops::linear::stream::{self, Logits};
use crate::ops::linear::{Affine, Groups, MappedOutput, OutputMapping};
use crate::ops::normalization::{Chunk, RmsNorm, Spread, UnitRmsNorm};
use crate::ops::pointwise::activation::NewGelu;
use crate::ops::pointwise::add;
use crate::ops::pointwise::multiply;
use crate::tensor::axis::Single;
use crate::tensor::cache::{Blocks, Layer};
use crate::tensor::live::{Live, Spill};
use crate::tensor::mapping::Rows as Layout;
use crate::tensor::memory::alias;
use crate::tensor::scalar::{self, Value};
use crate::{Branch, Module, Then};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::{io, marker::PhantomData, num::NonZeroUsize};

type Scale = multiply::Scale<HbmTensor<f32, Chip, m![1 # 8]>>;
type HeadSlices<Rows, Heads> = m![{ Layout<Rows>::Lanes } # 8, Heads # 8, 1 # 4];
type QueryClusters<Queries> = m![Queries / 8];
type QueryHeadSlices<Rows, Queries> = m![{ Layout<Rows>::Lanes } # 8, Queries % 8 # 8, 1 # 4];
type HeadRowElements<Rows> = m![{ Groups<Rows> }, Single];
type HeadElements<Rows, Head> = m![{ HeadRowElements<Rows> }, Head];
type ServedProbeRows = crate::tensor::axis::Rows<64>;
type ServedVocabulary = <Sizes as Shape>::Vocabulary;
type QueryTransferClusters<Out, Head> = m![Out / ({ Symbol<Head> }) / 8];
type QueryTransferSlices<Rows, Out, Head> =
    m![{ Layout<Rows>::Lanes } # 8, Out / ({ Symbol<Head> }) % 8 # 8, 1 # 4];
type QueryTransferElements<Rows, Out, Head> =
    m![{ HeadRowElements<Rows> }, Out % ({ Symbol<Head> })];

/// The query projection's cluster, slice and element ownership, selected at its output landing.
pub struct QueryProjectionMap<Queries, Head>(PhantomData<fn() -> (Queries, Head)>);

impl<Rows: AxisName, Queries: AxisName, Head: AxisName, Out: AxisName> OutputMapping<Rows, Out>
    for QueryProjectionMap<Queries, Head>
{
    const VALIDATE: () = {
        assert!(Queries::SIZE == 16 && Out::SIZE == Queries::SIZE * Head::SIZE);
        assert!(
            <QueryTransferClusters<Out, Head> as M>::SIZE == <QueryClusters<Queries> as M>::SIZE
        );
        assert!(
            <QueryTransferSlices<Rows, Out, Head> as M>::SIZE
                == <QueryHeadSlices<Rows, Queries> as M>::SIZE
        );
        assert!(
            <QueryTransferElements<Rows, Out, Head> as M>::SIZE
                == <HeadElements<Rows, Head> as M>::SIZE
        );
    };

    type Features = m![Queries, Head];
    type Clusters = QueryClusters<Queries>;
    type Slices = QueryHeadSlices<Rows, Queries>;
    type Elements = HeadElements<Rows, Head>;
    type TransferClusters = QueryTransferClusters<Out, Head>;
    type TransferSlices = QueryTransferSlices<Rows, Out, Head>;
    type TransferElements = QueryTransferElements<Rows, Out, Head>;
}

/// Gemma 4's greedy language head, applying the checkpoint softcap before argmax.
/// Served embedding and interleaved decoder layers followed by final RMS normalization.
pub type Body = Served::Body;

/// Token lookup scaled by the factor its configuration fixes.
pub type Embedding<Vocabulary, Hidden> =
    Then<embedding::Embedding<Vocabulary, Hidden>, EmbeddingScale>;

pub type ServedHead<Vocabulary, Hidden> = language::CappedGreedy<
    Hidden,
    Vocabulary,
    Affine<HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>, HbmTensor<f32, Chip, m![Vocabulary]>>,
    crate::ops::reduction::Argmax<Vocabulary>,
    Softcap,
>;

/// Gemma 4's served decoder, with media-row replacement and a pass-streamed greedy head.
pub type Served = Gemma4ForCausalLM<
    Named<
        "embed_tokens",
        OverrideEmbedding<Embedding<<Sizes as Shape>::Vocabulary, <Sizes as Shape>::Hidden>>,
    >,
    Qkv<<Sizes as Shape>::Hidden, <Sizes as Shape>::Queries, <Sizes as Shape>::First, Quantized>,
    decoder::Position<<Sizes as Shape>::First>,
    decoder::Attend<<Sizes as Shape>::First, UNSCALED>,
    Named<"o_proj", decoder::Output<Quantized, <Sizes as Shape>::Hidden, <Sizes as Shape>::First>>,
    Qkv<
        <Sizes as Shape>::Hidden,
        <Sizes as Shape>::Queries,
        <Sizes as Shape>::Second,
        Quantized,
        "k_proj",
    >,
    decoder::Position<<Sizes as Shape>::Second>,
    attention::SingleKvWindowed<UNSCALED, <<Sizes as Shape>::Second as Attention>::Groups>,
    Named<"o_proj", decoder::Output<Quantized, <Sizes as Shape>::Hidden, <Sizes as Shape>::Second>>,
    CacheWrite,
    key_value::Windowed<<<Sizes as Shape>::First as Attention>::Groups>,
    key_value::Windowed<<<Sizes as Shape>::Second as Attention>::Groups>,
    decoder::FeedForward<
        Quantized,
        <Sizes as Shape>::Hidden,
        <Sizes as Shape>::Intermediate,
        NewGelu,
    >,
    RmsNorm<<Sizes as Shape>::Hidden>,
    add::Add,
    Named<"layer_scalar", Scale>,
    ServedHead<<Sizes as Shape>::Vocabulary, <Sizes as Shape>::Hidden>,
    SLIDING,
    FULL,
    ORDER,
>;

/// Materializes projected K/V rows, then writes only the live rows to this layer's cache slots.
#[derive(DeviceSend, Load, crate::tensor::memory::residency::Residency)]
#[load(ignore = "k_scale", ignore = "v_scale")]
pub struct CacheWrite;

impl<'s, 'b, 'k, 'w, Rows, Heads, Head, Key, Value, Env>
    Module<
        (
            &'b mut Blocks<Heads, Head>,
            &'w HbmTensor<i32, Chip, m![Rows]>,
            (&'k Live<Key, Rows>, &'k Live<Value, Rows>),
        ),
        Env,
        &'s mut (),
    > for CacheWrite
where
    Rows: AxisName,
    Heads: AxisName,
    Head: AxisName,
    (
        HbmTensor<bf16, Chip, m![Rows, Heads, Head]>,
        HbmTensor<bf16, Chip, m![Rows, Heads, Head]>,
    ): for<'r> Spill<Device, (&'r Live<Key, Rows>, &'r Live<Value, Rows>), usize>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &'s mut (),
        (blocks, slot, (key, value)): (
            &'b mut Blocks<Heads, Head>,
            &'w HbmTensor<i32, Chip, m![Rows]>,
            (&'k Live<Key, Rows>, &'k Live<Value, Rows>),
        ),
    ) {
        let mut pair = (HbmTensor::new(), HbmTensor::new());
        pair.spill(&mut *device, (key, value), 0);
        let (keys, values) = pair;
        crate::Op::forward(
            &Scatter,
            device,
            scatter::Rows {
                pair: (&keys, &values),
                slot,
                rows: key.with(()),
                pool: Layer { blocks, entry: 0 },
            },
        );
    }
}

impl<
    'r,
    Rows: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    QueryGroups: AxisName,
    Queries: AxisName,
    Head: AxisName,
>
    Spill<
        furiosa_opt_std::prelude::Device,
        &'r Live<
            DmTensor<
                bf16,
                Chip,
                QueryClusters<Queries>,
                QueryHeadSlices<Rows, Queries>,
                HeadElements<Rows, Head>,
            >,
            Rows,
        >,
        usize,
    > for HbmTensor<bf16, Chip, m![Reach, KvHeads, QueryGroups, Head]>
{
    fn spill(
        &mut self,
        device: &mut furiosa_opt_std::prelude::Device,
        rows: &'r Live<
            DmTensor<
                bf16,
                Chip,
                QueryClusters<Queries>,
                QueryHeadSlices<Rows, Queries>,
                HeadElements<Rows, Head>,
            >,
            Rows,
        >,
        _: usize,
    ) {
        const {
            assert!(Rows::SIZE == Reach::SIZE);
            assert!(Queries::SIZE == KvHeads::SIZE * QueryGroups::SIZE);
        }
        spill_head_rows(device, rows, self, |target| {
            query_spill_view::<Reach, KvHeads, QueryGroups, Queries, Head>(target)
        });
    }
}

impl<'r, Rows: AxisName, Reach: AxisName, Heads: AxisName, Head: AxisName>
    Spill<
        furiosa_opt_std::prelude::Device,
        (
            &'r Live<
                DmTensor<bf16, Chip, m![1 # 2], HeadSlices<Rows, Heads>, HeadElements<Rows, Head>>,
                Rows,
            >,
            &'r Live<
                DmTensor<bf16, Chip, m![1 # 2], HeadSlices<Rows, Heads>, HeadElements<Rows, Head>>,
                Rows,
            >,
        ),
        usize,
    >
    for (
        HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
        HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
    )
{
    fn spill(
        &mut self,
        device: &mut furiosa_opt_std::prelude::Device,
        (keys, values): (
            &'r Live<
                DmTensor<bf16, Chip, m![1 # 2], HeadSlices<Rows, Heads>, HeadElements<Rows, Head>>,
                Rows,
            >,
            &'r Live<
                DmTensor<bf16, Chip, m![1 # 2], HeadSlices<Rows, Heads>, HeadElements<Rows, Head>>,
                Rows,
            >,
        ),
        _: usize,
    ) {
        const {
            assert!(Rows::SIZE == Reach::SIZE);
        }
        spill_head_rows(device, keys, &mut self.0, |target| target.view_mut());
        spill_head_rows(device, values, &mut self.1, |target| target.view_mut());
    }
}

/// A loadable Gemma 4 text model: its body under `model.language_model`, then the tied greedy head.
#[derive(DeviceSend, Load)]
#[load(
    config = "text_config",
    ignore = "model.vision_embedder",
    ignore = "model.embed_vision",
    ignore = "model.embed_audio"
)]
pub struct ForCausalLM {
    pub model: Named<"language_model", Served::Body>,
    #[load(tied = "model.language_model.embed_tokens")]
    pub lm_head: Served::Head,
}

impl crate::models::Implements for ForCausalLM {
    const SIZE: &'static str = "12B";
    const CLASS: crate::models::Class = crate::models::Class {
        family: "gemma4",
        name: "ForCausalLM",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        Config::<Sizes, Quantized, SLIDING, FULL, ORDER>::parse(source.config())
            .map_err(config_load_error)?;
        Ok("")
    }
}

/// Token embedding scale, derived from the checkpoint's hidden width.
#[derive(DeviceSend)]
pub struct EmbeddingScale(Scale);

impl<'a> Load<&'a Checkpoint> for EmbeddingScale
where
    HbmTensor<f32, Chip, m![1 # 8]>: Load<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
{
    fn load(context: &mut LoadContext<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let (_, hidden) = cx.config_number(from, "hidden_size")?;
            let factor = bf16::from_f32((hidden as f32).sqrt()).to_f32();
            let host: HostTensor<f32, m![{ Chip }, { m![1 # 8] }]> =
                HostTensor::from_vec([factor, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            cx.field("0", "", |cx| {
                cx.field("0", "", |cx| {
                    Load::load(cx, host).map(|factor| Self(multiply::Scale(factor)))
                })
            })
        })
    }
}

impl<I> crate::Op<I> for EmbeddingScale
where
    Scale: crate::Op<I>,
{
    type Output = <Scale as crate::Op<I>>::Output;

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        crate::Op::forward(&self.0, device, input)
    }
}

/// Gemma 4's final logit softcap, with the reciprocal and cap derived from `text_config`.
#[derive(DeviceSend)]
pub struct Softcap {
    reciprocal: Scale,
    cap: Scale,
}

impl<'a> Load<&'a Checkpoint> for Softcap
where
    HbmTensor<f32, Chip, m![1 # 8]>: Load<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
{
    fn load(context: &mut LoadContext<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let (_, configured_cap) = cx.config_number(from, "final_logit_softcapping")?;
            let cap = configured_cap as f32;
            let reciprocal = 1.0_f32 / cap;
            if cap <= 0.0
                || !cap.is_finite()
                || reciprocal <= 0.0
                || !reciprocal.is_finite()
            {
                return Err(LoadError::InvalidData {
                    name: "config.json:text_config.final_logit_softcapping".into(),
                    reason: format!(
                        "{configured_cap} must be positive and finite as f32, with a positive finite reciprocal"
                    ),
                });
            }
            let factor = |value: f32, field: &'static str, cx: &mut LoadContext<'_>| {
                let host: HostTensor<f32, m![{ Chip }, { m![1 # 8] }]> =
                    HostTensor::from_vec([value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                cx.field(field, field, |cx| Load::load(cx, host).map(multiply::Scale))
            };
            Ok(Self {
                reciprocal: factor(reciprocal, "reciprocal", cx)?,
                cap: factor(cap, "cap", cx)?,
            })
        })
    }
}

/// The two softcap scalars placed in the vocabulary pass registers.
#[derive(DeviceSend)]
struct SoftcapRegisters<Hidden: AxisName, Vocabulary: AxisName> {
    reciprocal: VrfTensor<
        f32,
        Chip,
        stream::Cluster<Vocabulary>,
        stream::Reduced<Hidden, Vocabulary>,
        m![1 # 8],
    >,
    cap: VrfTensor<
        f32,
        Chip,
        stream::Cluster<Vocabulary>,
        stream::Reduced<Hidden, Vocabulary>,
        m![1 # 8],
    >,
}

/// Vocabulary rows one softcap tensor-unit operation can handle within the vector-register budget.
#[derive(Clone, Debug)]
struct SoftcapTileRows<Hidden, Vocabulary, Rows>(PhantomData<(Hidden, Vocabulary, Rows)>);

impl<Hidden: AxisName, Vocabulary: AxisName, Rows: AxisName> AxisName
    for SoftcapTileRows<Hidden, Vocabulary, Rows>
{
    const NAME: Ident = Ident::new("SoftcapTileRows");
    const SIZE: usize = {
        let pass = stream::PassRows::<Hidden, Vocabulary>::SIZE;
        let budget = crate::specialize::VRF / (Rows::SIZE * std::mem::size_of::<f32>());
        assert!(budget > 0);
        let mut rows = if pass < 32 { pass } else { 32 };
        if budget < rows {
            rows = budget;
        }
        while pass % rows != 0 {
            rows -= 1;
            assert!(rows > 0);
        }
        assert!(rows * Rows::SIZE * std::mem::size_of::<f32>() <= crate::specialize::VRF);
        rows
    };
}

impl Softcap {
    /// Place the cap scalars once before the pass stream begins.
    #[inline(always)]
    fn to_vrf<Hidden: AxisName, Vocabulary: AxisName>(
        &self,
        device: &mut Device,
    ) -> SoftcapRegisters<Hidden, Vocabulary> {
        type Placed<Hidden, Vocabulary> = DmTensor<
            f32,
            Chip,
            stream::Cluster<Vocabulary>,
            stream::Reduced<Hidden, Vocabulary>,
            m![1 # 8],
        >;
        let reciprocal: Placed<Hidden, Vocabulary> = self.reciprocal.0.to_dm(&mut device.tdma);
        let cap: Placed<Hidden, Vocabulary> = self.cap.0.to_dm(&mut device.tdma);
        SoftcapRegisters {
            reciprocal: scalar::register(device, &reciprocal),
            cap: scalar::register(device, &cap),
        }
    }
}

/// Apply the Gemma cap to each transient vocabulary pass before argmax sees it.
impl<Hidden: AxisName, Vocabulary: AxisName, Rows: AxisName>
    crate::Op<&Logits<Hidden, Vocabulary, Rows>> for SoftcapRegisters<Hidden, Vocabulary>
{
    type Output = Logits<Hidden, Vocabulary, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        logits: &Logits<Hidden, Vocabulary, Rows>,
    ) -> Self::Output {
        type TileRows<Hidden, Vocabulary, Rows> = Symbol<SoftcapTileRows<Hidden, Vocabulary, Rows>>;
        type Pass<Hidden, Vocabulary> = m![Vocabulary % ({ stream::PassRows<Hidden, Vocabulary> })];
        type TileCount<Hidden, Vocabulary, Rows> =
            m![{ Pass<Hidden, Vocabulary> } / ({ TileRows<Hidden, Vocabulary, Rows> })];
        type Tile<Hidden, Vocabulary, Rows> =
            m![{ Pass<Hidden, Vocabulary> } % ({ TileRows<Hidden, Vocabulary, Rows> })];
        type Time<Hidden, Vocabulary, Rows> =
            m![{ Tile<Hidden, Vocabulary, Rows> }, { Groups<Rows> }];
        type Lanes<Rows> = m![{ Layout<Rows>::Lanes } # 8];
        type TileMap<Hidden, Vocabulary, Rows> = m![
            { TileCount<Hidden, Vocabulary, Rows> } = 1 # ({ TileCount<Hidden, Vocabulary, Rows> }),
            { Tile<Hidden, Vocabulary, Rows> },
            { Groups<Rows> } # ({ stream::PaddedGroups }),
            { Layout<Rows>::Lanes } # 8
        ];
        type TileOutputMap<Hidden, Vocabulary, Rows> = m![
            { TileCount<Hidden, Vocabulary, Rows> } = 1 #{!} ({ TileCount<Hidden, Vocabulary, Rows> }),
            { Tile<Hidden, Vocabulary, Rows> },
            { Groups<Rows> } # ({ stream::PaddedGroups }),
            { Layout<Rows>::Lanes } # 8
        ];

        const {
            assert!(
                stream::PassRows::<Hidden, Vocabulary>::SIZE
                    .is_multiple_of(SoftcapTileRows::<Hidden, Vocabulary, Rows>::SIZE)
            );
            assert!(
                TileCount::<Hidden, Vocabulary, Rows>::SIZE
                    == stream::PassRows::<Hidden, Vocabulary>::SIZE
                        / SoftcapTileRows::<Hidden, Vocabulary, Rows>::SIZE
            );
        }
        let mut output = DmTensor::new();
        #[unroll]
        for at in 0..TileCount::<Hidden, Vocabulary, Rows>::SIZE {
            let logits = logits
                .view()
                .tile::<TileCount<Hidden, Vocabulary, Rows>, 1, TileMap<Hidden, Vocabulary, Rows>>(
                    at,
                );
            device
                .main
                .begin(logits)
                .fetch::<Time<Hidden, Vocabulary, Rows>, Lanes<Rows>>()
                .collect::<Time<Hidden, Vocabulary, Rows>, Lanes<Rows>>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { TileRows<Hidden, Vocabulary, Rows> },
                    { Groups<Rows> },
                    { Layout<Rows>::Lanes } # 8 / 4
                ], m![{ Layout<Rows>::Lanes } # 8 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &self.reciprocal)
                .vector_fp_unary(FpUnaryOp::Tanh)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &self.cap)
                .vector_widen_concat::<Time<Hidden, Vocabulary, Rows>, Lanes<Rows>>()
                .vector_final()
                .commit_trim::<Lanes<Rows>>()
                .commit_view(
                    output
                        .view_mut()
                        .tile::<
                            TileCount<Hidden, Vocabulary, Rows>,
                            1,
                            TileOutputMap<Hidden, Vocabulary, Rows>,
                        >(at),
                );
        }
        output
    }
}

/// Stream Gemma logits through softcap without materializing the full vocabulary.
impl<Hidden: AxisName, Vocabulary: AxisName> Cap<Hidden, Vocabulary> for Softcap {
    #[inline(always)]
    fn project<Rows: AxisName, Env: Copy>(
        &self,
        device: &mut Device,
        _env: Env,
        (projection, input): (
            &Affine<
                &HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>,
                stream::Columns<Hidden, Vocabulary, f32>,
            >,
            &crate::ops::normalization::Spread<Hidden, Rows>,
        ),
        candidates: &mut crate::ops::reduction::Candidates<'_, Hidden, Vocabulary, Rows>,
    ) {
        let registers = self.to_vrf::<Hidden, Vocabulary>(device);
        stream::transformed_candidates(device, projection, input, candidates, &registers);
    }
}

/// Token IDs, a target-aligned media payload and one active bit per call row.
pub struct OverrideInput<'a, Rows: AxisName, Hidden: AxisName> {
    tokens: embedding::Ids<Rows>,
    /// Host-validated active-row mask; entries at target rows with media replacements are nonzero.
    descriptors: HbmTensor<i32, Chip, m![ReplacementWords]>,
    /// Media features aligned to target call rows; inactive rows are zero-filled and not stored.
    payload: HbmTensor<bf16, Chip, m![Rows, Hidden]>,
    lifetime: PhantomData<&'a HbmBuffer>,
}

/// The served Gemma call has 64 compiled rows, so disjoint nonempty spans can number at most 64.
const MAX_MEDIA_REPLACEMENTS: usize = language::MAX_EMBEDDING_OVERRIDES;
type ReplacementWords = crate::tensor::axis::Rows<{ MAX_MEDIA_REPLACEMENTS + 1 }>;

impl<Rows: AxisName, Hidden: AxisName> furiosa_opt_std::runtime::DeviceSend
    for OverrideInput<'_, Rows, Hidden>
{
    fn prepare(&self, device: &BindingDevice) -> Result<(), furiosa_opt_std::Error> {
        self.tokens.prepare(device)?;
        self.descriptors.prepare(device)?;
        self.payload.prepare(device)
    }

    fn arguments<'a>(
        &'a self,
        access: furiosa_opt_std::runtime::Access,
        bind: &mut furiosa_opt_std::runtime::Bind<'a, '_>,
    ) -> Result<(), furiosa_opt_std::Error> {
        self.tokens.arguments(access, bind)?;
        self.descriptors.arguments(access, bind)?;
        self.payload.arguments(access, bind)
    }
}

impl<'a, Rows: AxisName, Hidden: AxisName> OverrideInput<'a, Rows, Hidden> {
    /// A call's token IDs, target-aligned media features, and staged active-row mask.
    ///
    /// # Safety
    /// The device entry reads the descriptor and payload without validating their contents. The
    /// descriptor must use the fixed `ReplacementWords` layout, `Rows::SIZE` must be 64, its first
    /// 64 words must be zero or one, and word 64 must be one exactly when any row is active. Active
    /// payload rows contain the BF16 features aligned at their target indices; inactive rows are
    /// zero-filled. Violating these conditions can make device transfers read or write outside
    /// buffers.
    pub unsafe fn new(
        tokens: embedding::Ids<Rows>,
        descriptor_buffer: HbmBuffer,
        payload: &'a HbmBuffer,
    ) -> io::Result<Self> {
        let descriptors = alias::<i32, Chip, m![ReplacementWords]>(&descriptor_buffer, ..)
            .map_err(io::Error::other)?;
        let payload_bytes = Rows::SIZE
            .checked_mul(Hidden::SIZE)
            .and_then(|elements| elements.checked_mul(size_of::<bf16>()))
            .ok_or_else(|| io::Error::other("override payload size overflows"))?;
        let payload = alias::<bf16, Chip, m![Rows, Hidden]>(payload, 0..payload_bytes)
            .map_err(io::Error::other)?;
        Ok(Self {
            tokens,
            descriptors,
            payload,
            lifetime: PhantomData,
        })
    }
}

/// Gemma 4's token embedding with preprojected media rows copied over placeholder embeddings.
#[derive(DeviceSend)]
pub struct OverrideEmbedding<Embedding>(pub Embedding);

impl<'a, Embedding: Load<&'a Checkpoint>> Load<&'a Checkpoint> for OverrideEmbedding<Embedding> {
    fn load(context: &mut LoadContext<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        Embedding::load(context, from).map(Self)
    }
}

/// Embed all call tokens, then replace complete rows from encoder buffers in decoder memory.
impl<'c, Rows, Hidden, Embedding, Env>
    Module<(&'c OverrideInput<'c, Rows, Hidden>, Live<(), Rows>), Env, &mut ()>
    for OverrideEmbedding<Embedding>
where
    Rows: AxisName,
    Hidden: AxisName,
    Env: Copy,
    Embedding: for<'s> Module<
            (&'c embedding::Ids<Rows>, Live<(), Rows>),
            Env,
            &'s mut ((), ()),
            Output = Live<Spread<Hidden, Rows>, Rows>,
        >,
{
    type Output = Live<Spread<Hidden, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        _: &mut (),
        (input, live): (&'c OverrideInput<'c, Rows, Hidden>, Live<(), Rows>),
    ) -> Self::Output {
        let embedded = self
            .0
            .forward(device, env, &mut ((), ()), (&input.tokens, live));
        let live = embedded.with(());
        let mut hidden = embedded.into_value();
        // SAFETY: this only splits Hidden into its quotient and remainder; wire order is intact.
        let payload = unsafe {
            input.payload.view().reshape::<Chip, m![
                Rows,
                Hidden / ({ Symbol<Chunk<Hidden>> }),
                Hidden % ({ Symbol<Chunk<Hidden>> })
            ]>()
        };
        copy_replacement_row::<{ 0 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 1 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 2 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 3 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 4 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 5 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 6 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 7 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 8 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 9 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 10 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 11 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 12 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 13 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 14 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 15 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 16 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 17 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 18 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 19 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 20 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 21 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 22 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 23 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 24 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 25 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 26 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 27 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 28 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 29 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 30 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 31 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 32 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 33 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 34 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 35 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 36 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 37 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 38 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 39 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 40 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 41 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 42 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 43 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 44 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 45 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 46 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 47 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 48 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 49 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 50 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 51 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 52 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 53 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 54 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 55 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 56 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 57 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 58 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 59 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 60 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 61 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 62 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        copy_replacement_row::<{ 63 }, Rows, Hidden>(device, input, &payload, &mut hidden);
        live.with(hidden)
    }
}

type Chip = m![1];
type BindingDevice =
    <furiosa_opt_std::runtime::CurrentBackend as furiosa_opt_std::backend::Runtime>::Device;

/// Normalized queries and keys make scores need no multiplier.
const UNSCALED: usize = 1.0_f32.to_bits() as usize;

/// Group `A`'s query, key and value projections into heads: queries and keys normalized by learned
/// gains, values by unit gain.
pub type Qkv<Hidden, Queries, A, P, const VALUE_NAME: &'static str = "v_proj"> =
    attention::Projection<
        QueryHeads<
            <P as Forms>::Query,
            Hidden,
            <A as Attention>::QueryWidth,
            Queries,
            <A as Attention>::Head,
        >,
        Then<
            Named<
                "k_proj",
                decoder::Heads<
                    <P as Forms>::Key,
                    Hidden,
                    <A as Attention>::KvWidth,
                    decoder::HeadView<<A as Attention>::Heads, <A as Attention>::Head>,
                >,
            >,
            Named<"k_norm", RmsNorm<<A as Attention>::Head>>,
        >,
        Then<
            Named<
                VALUE_NAME,
                decoder::Heads<
                    <P as Forms>::Value,
                    Hidden,
                    <A as Attention>::KvWidth,
                    decoder::HeadView<<A as Attention>::Heads, <A as Attention>::Head>,
                >,
            >,
            UnitRmsNorm<<A as Attention>::Head>,
        >,
    >;

/// Queries land directly in their cluster and head-slice layout before per-head normalization.
type QueryHeads<F, Hidden, Width, Queries, Head> = Then<
    Named<
        "q_proj",
        MappedOutput<decoder::Projection<F, Hidden, Width>, QueryProjectionMap<Queries, Head>>,
    >,
    Named<"q_norm", RmsNorm<Head>>,
>;

/// Token id, semantic attention context and writable sliding/full layer-cache arrays.
pub type Context<
    'a,
    const ALIGNED: bool = true,
    G = Sizes,
    const S: usize = SLIDING,
    const F: usize = FULL,
> = (
    Value,
    attention::Context<&'a Value, &'a Value, History<'a, ALIGNED>>,
    (
        &'a mut [Blocks<
            <<G as Shape>::First as Attention>::Heads,
            <<G as Shape>::First as Attention>::Head,
            bf16,
            Chip,
        >; S],
        &'a mut [Blocks<
            <<G as Shape>::Second as Attention>::Heads,
            <<G as Shape>::Second as Attention>::Head,
            bf16,
            Chip,
        >; F],
    ),
);

/// Sliding and full attention layer counts of the served checkpoint.
pub const SLIDING: usize = 40;
pub const FULL: usize = 8;

/// Every sixth layer of the served checkpoint attends over its full history.
pub const ORDER: &[Branch] = &Branch::periodic::<{ SLIDING + FULL }>(6);

/// The layer types a checkpoint names its sliding and full attention layers by.
const LAYER_TYPES: [&str; 2] = ["sliding_attention", "full_attention"];

axes![
    Hidden = 3840,
    Intermediate = 15360,
    Vocabulary = 262144,
    Queries = 16
];

/// The served checkpoint's geometry.
pub type Sizes =
    decoder::Geometry<Hidden, Intermediate, Vocabulary, Queries, sliding::Group, full::Group>;

/// FP8 per-channel attention projections and an NVFP4 feed-forward, as the served checkpoint
/// stores them.
pub type Quantized = decoder::Projections<
    form::ChannelScaled,
    form::ChannelScaled,
    form::ChannelScaled,
    form::ChannelScaled,
    form::Nvfp4,
>;

/// Sliding attention geometry: 256-wide heads and three cache windows.
pub mod sliding {
    use crate::models::decoder;
    use furiosa_opt_std::prelude::*;

    axes![
        Head = 256,
        Heads = 8,
        Groups = 2,
        QueryWidth = 4096,
        KvWidth = 2048,
        Windows = 3
    ];

    pub type Group = decoder::Group<Heads, Head, Groups, QueryWidth, KvWidth, Head, Windows>;
}

/// Full attention geometry: 512-wide heads, 128 rotated coordinates and 512 cache windows.
pub mod full {
    use crate::models::decoder;
    use furiosa_opt_std::prelude::*;

    axes![
        Head = 512,
        Heads = 1,
        Groups = 16,
        QueryWidth = 8192,
        KvWidth = 512,
        Rotated = 128,
        Windows = 512
    ];

    pub type Group = decoder::Group<Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows>;
}

/// Supported context lengths, rotary frequencies and head constants for the two compiled attention
/// groups of geometry `G`, projection forms `P` and layer order `O`.
pub struct Config<
    G: Shape = Sizes,
    P = Quantized,
    const S: usize = SLIDING,
    const F: usize = FULL,
    const O: &'static [Branch] = ORDER,
> {
    /// Maximum token positions for full attention.
    pub positions: usize,
    /// Sliding history width in tokens.
    pub window: usize,
    /// The frequencies each group's rotation binds, in sliding, full order.
    pub rotary: (Bound<Sliding<G>>, Bound<Full<G>>),
    /// Multiplier of every embedded token row: the BF16-rounded square root of the hidden width.
    pub embedding: f32,
    /// The bound `c` of the head's `c * tanh(z / c)` logits.
    pub softcap: f32,
    /// The NVFP4 projections the checkpoint declares, which NVFP4 forms require.
    pub quantization: Option<Quantization>,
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

impl<G: Shape, P: Forms, const S: usize, const F: usize, const O: &'static [Branch]> Family
    for Config<G, P, S, F, O>
{
    type Hf = Hf<G>;
}

/// The sliding attention group of geometry `G`.
type Sliding<G> = <G as Shape>::First;

/// The full attention group of geometry `G`.
type Full<G> = <G as Shape>::Second;

/// The frequencies the rotation of group `A` binds.
type Bound<A> = <<A as Attention>::Rotated as Rotation>::Frequencies;

/// A Gemma 4 checkpoint's language configuration.
#[derive(Deserialize)]
#[serde(bound = "G: Shape")]
pub struct Hf<G: Shape> {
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

impl<G: Shape, P: Forms, const S: usize, const F: usize, const O: &'static [Branch]> TryFrom<Hf<G>>
    for Config<G, P, S, F, O>
{
    type Error = io::Error;

    /// Refuses checkpoint geometry, layer order or rotary options outside the compiled composition.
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
        let rotary = (
            <Sliding<G> as Attention>::Rotated::spectrum::<<Sliding<G> as Attention>::Head>(
                text.extra.spectra.of(sliding)?,
            )
            .map_err(within(sliding))?,
            <Full<G> as Attention>::Rotated::spectrum::<<Full<G> as Attention>::Head>(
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
                        "quantization_config: found FP8, compiled NVFP4 projections",
                    ));
                }
                Some(declared)
            }
            (Requirement::Declared(Scheme::Nvfp4), None) => {
                return Err(unsupported(
                    "quantization_config: missing, compiled NVFP4 projections",
                ));
            }
            (Requirement::Declared(Scheme::Tensor | Scheme::Block | Scheme::ChannelToken), _) => {
                return Err(unsupported(
                    "quantization_config: this family reads no FP8 declaration",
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

/// Source: Transformers `src/transformers/models/gemma4/modeling_gemma4.py`, line 1985.
pub(super) type Vision<
    Patch,
    PatchPosition,
    Qkv,
    QueryNorm,
    KeyNorm,
    ValueNorm,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Select,
    Standardize,
    const DEPTH: usize,
> = language::Encoder<
    Then<Patch, PatchPosition>,
    [transformer::SandwichNorm<
        attention::Full<
            Then<Sequential<Qkv, (QueryNorm, KeyNorm, ValueNorm)>, Position>,
            Attend,
            Project,
        >,
        Mlp,
        Norm,
        Add,
    >; DEPTH],
    Then<Pool, Then<Select, Standardize>>,
>;

/// Source: vLLM `vllm/model_executor/models/gemma4_mm.py`.
pub type Gemma4ForConditionalGeneration<
    Embedding,
    Patch,
    PatchPosition,
    VisionQkv,
    VisionQueryNorm,
    VisionKeyNorm,
    VisionValueNorm,
    VisionPosition,
    VisionAttend,
    VisionProject,
    VisionMlp,
    VisionNorm,
    VisionAdd,
    VisionPool,
    VisionSelect,
    VisionStandardize,
    ProjectMedia,
    MergeMedia,
    SlidingQkv,
    SlidingPosition,
    SlidingAttend,
    SlidingProject,
    FullQkv,
    FullPosition,
    FullAttend,
    FullProject,
    Write,
    SlidingRead,
    FullRead,
    Mlp,
    Norm,
    Add,
    Scale,
    Head,
    const SLIDING_LAYERS: usize,
    const FULL_LAYERS: usize,
    const ORDER: &'static [Branch],
    const VISION_DEPTH: usize,
> = language::Hybrid<
    multimodal::InputEmbedding<
        Embedding,
        Vision<
            Patch,
            PatchPosition,
            VisionQkv,
            VisionQueryNorm,
            VisionKeyNorm,
            VisionValueNorm,
            VisionPosition,
            VisionAttend,
            VisionProject,
            VisionMlp,
            VisionNorm,
            VisionAdd,
            VisionPool,
            VisionSelect,
            VisionStandardize,
            VISION_DEPTH,
        >,
        ProjectMedia,
        MergeMedia,
    >,
    [Then<
        transformer::SandwichNorm<
            attention::Cached<
                SlidingQkv,
                SlidingPosition,
                Write,
                SlidingRead,
                SlidingAttend,
                SlidingProject,
            >,
            Mlp,
            Norm,
            Add,
        >,
        Scale,
    >; SLIDING_LAYERS],
    [Then<
        transformer::SandwichNorm<
            attention::Cached<FullQkv, FullPosition, Write, FullRead, FullAttend, FullProject>,
            Mlp,
            Norm,
            Add,
        >,
        Scale,
    >; FULL_LAYERS],
    Norm,
    Head,
    ORDER,
>;

/// Source: vLLM `vllm/model_executor/models/gemma4.py`.
/// The dense decoder: sliding and full attention layers, each normalized before and after both
/// branches and scaled by its `layer_scalar`; per-layer inputs, shared KV and experts are absent.
pub type Gemma4ForCausalLM<
    Embedding,
    SlidingQkv,
    SlidingPosition,
    SlidingAttend,
    SlidingProject,
    FullQkv,
    FullPosition,
    FullAttend,
    FullProject,
    Write,
    SlidingRead,
    FullRead,
    Mlp,
    Norm,
    Add,
    Scale,
    Head,
    const SLIDING_LAYERS: usize,
    const FULL_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Hybrid<
    Embedding,
    [crate::Then<
        transformer::SandwichNorm<
            attention::Cached<
                SlidingQkv,
                SlidingPosition,
                Write,
                SlidingRead,
                SlidingAttend,
                SlidingProject,
            >,
            Mlp,
            Norm,
            Add,
        >,
        Scale,
    >; SLIDING_LAYERS],
    [crate::Then<
        transformer::SandwichNorm<
            attention::Cached<FullQkv, FullPosition, Write, FullRead, FullAttend, FullProject>,
            Mlp,
            Norm,
            Add,
        >,
        Scale,
    >; FULL_LAYERS],
    Norm,
    Head,
    ORDER,
>;

/// Classify an error from Gemma 4 config parsing for a model load boundary.
///
/// `error` is returned by [`Config::parse`]. Unsupported compiled configurations remain distinct
/// from malformed configuration data.
#[doc(hidden)]
pub fn config_load_error(error: io::Error) -> LoadError {
    let name = "config.json:text_config".into();
    let reason = error.to_string();
    match error.kind() {
        io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
        _ => LoadError::InvalidData { name, reason },
    }
}

/// Read one active-row bit from the HBM descriptor table as a device scalar.
fn replacement_descriptor<const WORD: usize, Rows: AxisName>(
    descriptors: &HbmTensor<i32, Chip, m![ReplacementWords]>,
) -> usize {
    const {
        assert!(WORD <= MAX_MEDIA_REPLACEMENTS);
    }
    let value = descriptors
        .view()
        .tile::<m![ReplacementWords], 1, m![ReplacementWords = 1 # ReplacementWords]>(WORD);
    // SAFETY: the tile is one contiguous i32 in a read-only descriptor table; the alias writes
    // nowhere and stays within its selected one-word view.
    unsafe { value.alias::<Chip, m![Single]>() }.extent::<m![Rows]>()
}

/// Copy a const-indexed active override row into its corresponding Spread row.
fn copy_replacement_row<const ROW: usize, Rows: AxisName, Hidden: AxisName>(
    device: &mut Device,
    input: &OverrideInput<'_, Rows, Hidden>,
    payload: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            Rows,
            Hidden / ({ Symbol<Chunk<Hidden>> }),
            Hidden % ({ Symbol<Chunk<Hidden>> })
        ],
    >,
    hidden: &mut Spread<Hidden, Rows>,
) {
    const {
        assert!(Rows::SIZE == MAX_MEDIA_REPLACEMENTS);
        assert!(ROW < MAX_MEDIA_REPLACEMENTS);
    }
    if replacement_descriptor::<ROW, Rows>(&input.descriptors) != 0 {
        let source = payload.tile::<m![Rows], 1, m![
            Rows = 1 # Rows,
            Hidden / ({ Symbol<Chunk<Hidden>> }),
            Hidden % ({ Symbol<Chunk<Hidden>> })
        ]>(ROW);
        let target = hidden.view_mut().tile::<m![Rows], 1, m![
            Rows = 1 #{!} Rows,
            Hidden % ({ Symbol<Chunk<Hidden>> })
        ]>(ROW);
        source.to_dm_view(&mut device.tdma, target);
    }
}

fn validate_override_ranges(ranges: &mut [std::ops::Range<usize>]) -> io::Result<()> {
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "embedding override rows overlap",
        ));
    }
    Ok(())
}

fn validate_replacement_count(count: usize) -> io::Result<()> {
    if count <= MAX_MEDIA_REPLACEMENTS {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "media replacement count exceeds the 64-row Gemma envelope",
        ))
    }
}

fn override_range(
    offset: usize,
    count: usize,
    capacity: usize,
) -> io::Result<std::ops::Range<usize>> {
    offset
        .checked_add(count)
        .filter(|&end| end <= capacity)
        .map(|end| offset..end)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "embedding override rows lie outside the call envelope",
            )
        })
}

fn override_rows(
    hidden_width: usize,
    source_width: usize,
    source_bytes: usize,
) -> io::Result<usize> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "embedding overrides are BF16 rows of the model width",
        )
    };
    if source_width != hidden_width {
        return Err(invalid());
    }
    let row_bytes = hidden_width
        .checked_mul(size_of::<bf16>())
        .ok_or_else(|| io::Error::other("embedding row size overflows usize"))?;
    if row_bytes == 0 || source_bytes == 0 || source_bytes % row_bytes != 0 {
        return Err(invalid());
    }
    Ok(source_bytes / row_bytes)
}

fn query_spill_view<
    Reach: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Queries: AxisName,
    Head: AxisName,
>(
    target: &mut HbmTensor<bf16, Chip, m![Reach, Heads, Groups, Head]>,
) -> HbmTensorViewMut<'_, bf16, Chip, m![Reach, Queries, Head]> {
    const { assert!(Queries::SIZE == Heads::SIZE * Groups::SIZE) };
    // SAFETY: the contiguous KV-head and group coordinates become their flat query index.
    // Rows and head features keep the same wire order and the same HBM address.
    unsafe { target.view_mut().reshape() }
}

/// Store a projected live tile in its row-major cache place without gathering the full envelope.
fn spill_head_rows<
    Rows: AxisName,
    Reach: AxisName,
    Space: M,
    Cluster: M,
    FeatureSlices: M,
    Head: AxisName,
    Destination: M,
    Target: M,
>(
    device: &mut furiosa_opt_std::prelude::Device,
    source: &Live<
        DmTensor<
            bf16,
            Space,
            Cluster,
            m![{ Layout<Rows>::Lanes } # 8, { FeatureSlices }],
            HeadElements<Rows, Head>,
        >,
        Rows,
    >,
    target: &mut HbmTensor<bf16, Space, Target>,
    view: impl for<'a> Fn(
        &'a mut HbmTensor<bf16, Space, Target>,
    ) -> HbmTensorViewMut<'a, bf16, Space, m![Reach, { Destination }]>,
) {
    const {
        assert!(Rows::SIZE == Reach::SIZE);
    }
    // Keep the projected DM mapping intact: its feature axes may span Cluster and Slice as well
    // as Element. Cache destinations are contiguous row-major feature mappings.
    source.cover::<crate::tensor::axis::Lanes<Rows>, _>(
        &mut (device, source.value(), target),
        (
            |(device, source, target)| {
                source.view().to_hbm_view(&mut device.tdma, view(target));
            },
            |(device, source, target), group| {
                let target = view(target)
                    .tile::<Layout<Rows>::Groups, 1, Layout<Rows>::GroupMut<Destination>>(group);
                let source = source
                    .view()
                    .tile::<Layout<Rows>::Groups, 1, m![{ Layout<Rows>::Selected }, Single, Head]>(
                        group,
                    );
                source.to_hbm_view(&mut device.tdma, target);
            },
            |(device, source, target), row| {
                // Fixed slice indices keep the tail DMA indices inside their loop scope.
                #[unroll]
                for lane in 0..crate::tensor::axis::Lanes::<Rows>::SIZE {
                    if row % crate::tensor::axis::Lanes::<Rows>::SIZE == lane {
                        let target = view(target)
                            .tile::<m![Reach], 1, m![Reach = 1 #{!} Reach, { Destination }]>(row);
                        let source = source
                            .view()
                            .tile::<
                                Layout<Rows>::Groups,
                                1,
                                m![{ Layout<Rows>::Selected }, Single, Head],
                            >(row / crate::tensor::axis::Lanes::<Rows>::SIZE)
                            .slice_tile::<
                                Layout<Rows>::Lanes,
                                1,
                                m![{ Layout<Rows>::Lanes } = 1 # 8, { FeatureSlices }],
                            >(lane);
                        source.to_hbm_view(&mut device.tdma, target);
                    }
                }
            },
        ),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Family;
    use crate::modules::language::CappedGreedy;
    use crate::ops::attention::geometry::{QueryGroups, QueryWidth};
    use crate::ops::index::scatter::Store;
    use crate::ops::linear::Affine;
    use crate::ops::reduction::Argmax;
    use crate::ops::rotary::PairFrequencies;
    use crate::tests::DEVICE;

    axes![
        OracleHidden = 3840,
        OracleVocabulary = 512,
        OracleRows = 8,
        OverrideRows = 64
    ];

    type SpillHead = super::sliding::Head;
    type SpillKvHeads = super::sliding::Heads;
    type SpillQueryHeads = super::Queries;
    type SpillSlidingGroups = super::sliding::Groups;
    type SpillFullHeads = super::full::Heads;
    type SpillFullGroups = super::full::Groups;
    type SpillFullHead = super::full::Head;

    macro_rules! spill_regression {
        (@write kv, $device:ident, $live:ident, $output:ident) => {
            spill_head_rows($device, &$live, $output, |target| target.view_mut());
        };
        (@write query, $device:ident, $live:ident, $output:ident) => {
            $output.spill($device, &$live, 0);
        };
        ($entry:ident, $test:ident, $heads:ident, $head:ident, $clusters:ty, $slices:ty,
            $destination:ty, $kind:ident) => {
            #[device(chip = 1)]
            fn $entry(
                device: &mut Device,
                input: &HbmTensor<bf16, Chip, m![ServedProbeRows, $heads, $head]>,
                count: &Value<Chip>,
                output: &mut HbmTensor<bf16, Chip, $destination>,
            ) {
                let projected: DmTensor<
                    bf16,
                    Chip,
                    $clusters,
                    $slices,
                    HeadElements<ServedProbeRows, $head>,
                > = input.to_dm(&mut device.tdma);
                let live = Live::<(), ServedProbeRows>::read(count).with(projected);
                spill_regression!(@write $kind, device, live, output);
            }

            #[tokio::test]
            async fn $test() {
                let _lease = DEVICE.lock().await;
                let mut device = Device::new($entry.topology()).unwrap();
                type InputShape = m![ServedProbeRows, $heads, $head];
                type OutputShape = $destination;
                let width = $heads::SIZE * $head::SIZE;
                let values: Vec<_> = (0..ServedProbeRows::SIZE)
                    .flat_map(|row| {
                        (0..$heads::SIZE).flat_map(move |head| {
                            (0..$head::SIZE).map(move |feature| {
                                bf16::from_f32((row * 8 + head + feature % 5) as f32)
                            })
                        })
                    })
                    .collect();
                let input: HbmTensor<bf16, Chip, InputShape> =
                    HostTensor::<bf16, InputShape>::from_vec(values.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                let sentinel = bf16::from_f32(-300.0);
                for rows in [0, 1, 7, 8, 9, 63, 64] {
                    let count: Value<Chip> = HostTensor::<i32, m![1]>::from_vec([rows as i32])
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                    let mut output: HbmTensor<bf16, Chip, OutputShape> =
                        HostTensor::<bf16, OutputShape>::from_vec(vec![sentinel; values.len()])
                            .to_hbm(&mut device.pdma)
                            .await
                            .unwrap();
                    launch($entry, (&mut device, &input, &count, &mut output))
                        .await
                        .unwrap();
                    let actual = output
                        .to_host::<OutputShape>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    let expected: Vec<_> = values
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(cell, value)| if cell / width < rows { value } else { sentinel })
                        .collect();
                    assert_eq!(actual, expected, "live rows: {rows}");
                }
            }
        };
    }

    type OracleHead<'a> = CappedGreedy<
        OracleHidden,
        OracleVocabulary,
        Affine<
            &'a HbmTensor<bf16, Chip, m![OracleVocabulary, OracleHidden]>,
            &'a HbmTensor<f32, Chip, m![OracleVocabulary]>,
        >,
        Argmax<OracleVocabulary, Chip, &'a HbmTensor<i32, Chip, m![OracleVocabulary]>>,
        Softcap,
    >;

    type OracleEmbedding = embedding::Embedding<OracleVocabulary, OracleHidden>;
    type OracleScaledEmbedding = Then<OracleEmbedding, EmbeddingScale>;
    type OracleOverride = OverrideEmbedding<OracleScaledEmbedding>;

    type ProbeRows = crate::tensor::axis::Rows<1024>;
    type FullQueryMap = QueryProjectionMap<Queries, <Full<super::Sizes> as Attention>::Head>;
    type FullQueryProjection = MappedOutput<
        decoder::Projection<
            form::ChannelScaled,
            Hidden,
            <Full<super::Sizes> as Attention>::QueryWidth,
        >,
        FullQueryMap,
    >;
    type FullQueryInput = Live<Spread<Hidden, ProbeRows>, ProbeRows>;
    type ServedQueryWidth = <Full<super::Sizes> as Attention>::QueryWidth;
    type ServedQueryHead = <Full<super::Sizes> as Attention>::Head;
    type ServedQueryClusters = QueryClusters<Queries>;
    type ServedQuerySlices = QueryHeadSlices<ServedProbeRows, Queries>;
    type ServedQueryElements = HeadElements<ServedProbeRows, ServedQueryHead>;
    type ServedQueryOutput = m![{ ServedQueryClusters }, { ServedQuerySlices }, {
        ServedQueryElements
    }];

    axes![
        Heads2 = 2,
        Heads4 = 4,
        Heads8 = 8,
        Heads16 = 16,
        Head = 128,
        Width = 1024,
        Windows = 16
    ];

    /// The key or value projection width of `H` heads.
    #[derive(Clone, Debug)]
    struct KvWidth<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for KvWidth<H> {
        const NAME: Ident = Ident::new("KvWidth");
        const SIZE: usize = H::SIZE * Head::SIZE;
    }

    type Group<Heads, Groups> =
        decoder::Group<Heads, Head, Groups, QueryWidth<2048>, KvWidth<Heads>, Head, Windows>;

    type Sizes<First, Second> = decoder::Geometry<Width, Width, Width, Sixteen, First, Second>;

    axes![Sixteen = 16];

    const ORDER: &[Branch] = &Branch::periodic::<6>(3);

    spill_regression!(
        spill_live_kv_rows,
        spills_live_kv_rows_and_preserves_padding,
        SpillKvHeads,
        SpillHead,
        m![1 # 2],
        HeadSlices<ServedProbeRows, SpillKvHeads>,
        m![ServedProbeRows, SpillKvHeads, SpillHead],
        kv
    );
    spill_regression!(
        spill_grouped_sliding_queries,
        spills_grouped_sliding_queries_and_preserves_padding,
        SpillQueryHeads,
        SpillHead,
        QueryClusters<SpillQueryHeads>,
        QueryHeadSlices<ServedProbeRows, SpillQueryHeads>,
        m![ServedProbeRows, SpillKvHeads, SpillSlidingGroups, SpillHead],
        query
    );
    spill_regression!(
        spill_grouped_full_queries,
        spills_grouped_full_queries_and_preserves_padding,
        SpillQueryHeads,
        SpillFullHead,
        QueryClusters<SpillQueryHeads>,
        QueryHeadSlices<ServedProbeRows, SpillQueryHeads>,
        m![ServedProbeRows, SpillFullHeads, SpillFullGroups, SpillFullHead],
        query
    );

    /// Query heads are split between clusters and slices, retaining their flat HBM order.
    #[test]
    fn maps_sixteen_query_heads_across_two_clusters() {
        type Queries = Heads16;
        type QueryProjection = MappedOutput<
            decoder::Projection<form::ChannelScaled, OracleHidden, QueryWidth<2048>>,
            QueryProjectionMap<Queries, Head>,
        >;
        type ProjectionInput =
            Live<DmTensor<bf16, Chip, m![1], m![1], m![OracleRows, OracleHidden]>, OracleRows>;
        type QueryRows = Live<
            DmTensor<
                bf16,
                Chip,
                QueryClusters<Queries>,
                QueryHeadSlices<OracleRows, Queries>,
                HeadElements<OracleRows, Head>,
            >,
            OracleRows,
        >;
        type KeyRows = Live<
            DmTensor<
                bf16,
                Chip,
                m![1 # 2],
                HeadSlices<OracleRows, Heads8>,
                HeadElements<OracleRows, Head>,
            >,
            OracleRows,
        >;
        type RotaryInput<'a> = (
            (QueryRows, KeyRows),
            &'a crate::ops::rotary::Rotation<Head, Chip, OracleRows>,
        );

        fn assert_rotary_type<Op, Input, Output>()
        where
            Op: crate::Op<Input, Output = Output>,
        {
        }

        assert_rotary_type::<QueryProjection, &ProjectionInput, QueryRows>();
        assert_rotary_type::<RmsNorm<Head>, &QueryRows, QueryRows>();

        assert_rotary_type::<
            crate::ops::rotary::Rotary<Head, Head, bf16, Chip>,
            RotaryInput<'static>,
            (QueryRows, KeyRows),
        >();

        assert_eq!(<QueryClusters<Queries> as M>::SIZE, 2);
        for row in 0..OracleRows::SIZE {
            for query in 0..Queries::SIZE {
                let cluster = <QueryClusters<Queries> as M>::map(query / 8);
                let slice = <QueryHeadSlices<OracleRows, Queries> as M>::map(
                    ((row % 8) * 8 + query % 8) * 4,
                );
                for feature in 0..Head::SIZE {
                    let element = <HeadElements<OracleRows, Head> as M>::map(
                        (row / 8) * Head::SIZE + feature,
                    );
                    let mapped = cluster.clone().combine(slice.clone()).combine(element);
                    let flat = <m![OracleRows, Queries, Head] as M>::map(
                        (row * Queries::SIZE + query) * Head::SIZE + feature,
                    );
                    assert_eq!(
                        mapped
                            .finalize(PaddingKind::Zero)
                            .expect("mapped query feature is live"),
                        flat.finalize(PaddingKind::Zero)
                            .expect("flat query feature is live"),
                    );
                }
            }
        }
    }

    /// Keep the split Hidden coordinates adjacent when flattening an HBM source row.
    #[test]
    fn maps_override_source_hidden_chunks_consecutively() {
        type HiddenChunks = m![OracleHidden / ({ Symbol<Chunk<OracleHidden>> })];
        type HiddenElements = m![OracleHidden % ({ Symbol<Chunk<OracleHidden>> })];
        let chunk_size = <Chunk<OracleHidden> as AxisName>::SIZE;

        for row in 0..OracleRows::SIZE {
            for feature in 0..OracleHidden::SIZE {
                let mapped = <m![OracleRows] as M>::map(row)
                    .combine(<HiddenChunks as M>::map(feature / chunk_size))
                    .combine(<HiddenElements as M>::map(feature % chunk_size));
                let flat =
                    <m![OracleRows, OracleHidden] as M>::map(row * OracleHidden::SIZE + feature);
                assert_eq!(
                    mapped
                        .finalize(PaddingKind::Zero)
                        .expect("mapped source feature is live"),
                    flat.finalize(PaddingKind::Zero)
                        .expect("flat source feature is live"),
                );
            }
        }
    }

    #[test]
    fn preserves_unsupported_configuration_error() {
        let error = config_load_error(io::Error::new(
            io::ErrorKind::Unsupported,
            "compiled geometry is unavailable",
        ));
        assert!(matches!(
            error,
            LoadError::Unsupported { name, reason }
                if name == "config.json:text_config" && reason == "compiled geometry is unavailable"
        ));
    }

    #[test]
    fn accepts_unordered_disjoint_and_adjacent_override_ranges() {
        let mut ranges = vec![8..10, 3..5, 0..3];
        validate_override_ranges(&mut ranges).unwrap();
        assert_eq!(ranges, [0..3, 3..5, 8..10]);
    }

    #[test]
    fn rejects_overlapping_override_ranges() {
        let mut ranges = vec![8..12, 3..9];
        let error = validate_override_ranges(&mut ranges).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "embedding override rows overlap");
    }

    #[test]
    fn bounds_media_replacement_slots_to_the_served_row_envelope() {
        validate_replacement_count(MAX_MEDIA_REPLACEMENTS).unwrap();
        let error = validate_replacement_count(MAX_MEDIA_REPLACEMENTS + 1).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            error.to_string(),
            "media replacement count exceeds the 64-row Gemma envelope"
        );
    }

    #[test]
    fn checks_override_offset_addition_and_call_envelope_bounds() {
        assert_eq!(override_range(14, 2, 16).unwrap(), 14..16);
        for (offset, count) in [(15, 2), (usize::MAX, 1)] {
            let error = override_range(offset, count, 16).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(
                error.to_string(),
                "embedding override rows lie outside the call envelope"
            );
        }
    }

    #[test]
    fn validates_override_source_width_before_counting_rows() {
        assert_eq!(override_rows(2, 2, 8).unwrap(), 2);
        let error = override_rows(2, 1, 4).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            error.to_string(),
            "embedding overrides are BF16 rows of the model width"
        );
        let error = override_rows(2, 2, 0).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            error.to_string(),
            "embedding overrides are BF16 rows of the model width"
        );
    }

    #[device(chip = 1)]
    fn replace(
        device: &mut Device,
        model: &OracleOverride,
        input: &OverrideInput<'_, OverrideRows, OracleHidden>,
        count: &Value<Chip>,
    ) -> HbmTensor<bf16, Chip, m![OverrideRows, OracleHidden]> {
        let live = Live::<(), OverrideRows>::read(count);
        let embedded = Module::forward(model, device, (), &mut (), (input, live));
        crate::Op::forward(&Store, device, &embedded)
    }

    #[device(chip = 1)]
    fn select(
        device: &mut Device,
        head: &OracleHead<'_>,
        input: &HbmTensor<bf16, Chip, m![OracleRows, OracleHidden]>,
    ) -> HbmTensor<i32, Chip, m![OracleRows]> {
        let input = input.to_dm(&mut device.tdma);
        let head = head.to_dm(&mut *device);
        let selected = Module::forward(&head, device, (), &mut (), &input);
        crate::Op::forward(&Store, device, &selected)
    }

    /// Compiles the full-attention Q projection before the decoder reaches GQA.
    #[device(chip = 1)]
    fn project_full_query(
        device: &mut Device,
        projection: &FullQueryProjection,
        input: &FullQueryInput,
    ) {
        let _ = crate::Op::forward(projection, device, input);
    }

    /// Compiles the served call-row shape at the full-attention Q projection boundary.
    #[device(chip = 1)]
    fn project_full_query_call_rows(
        device: &mut Device,
        projection: &FullQueryProjection,
        input: &HbmTensor<bf16, Chip, m![ServedProbeRows, Hidden]>,
    ) -> HbmTensor<bf16, Chip, ServedQueryOutput> {
        let input: Spread<Hidden, ServedProbeRows> = input.to_dm(&mut device.tdma);
        let input = Live::<(), ServedProbeRows>::all().with(input);
        let projected = crate::Op::forward(projection, device, &input);
        projected
            .into_value()
            .to_hbm::<ServedQueryOutput>(&mut device.tdma)
    }

    /// Compiles the exact served CappedGreedy, including streamed Softcap and Rows64 argmax.
    #[device(chip = 1)]
    fn project_served_head(
        device: &mut Device,
        head: &super::ServedHead<Vocabulary, Hidden>,
        input: &HbmTensor<bf16, Chip, m![ServedProbeRows, Hidden]>,
    ) -> HbmTensor<i32, Chip, m![ServedProbeRows]> {
        let input: Spread<Hidden, ServedProbeRows> = input.to_dm(&mut device.tdma);
        let head = head.to_dm(device);
        Module::forward(&head, device, (), &mut (), &input).to_hbm(&mut device.tdma)
    }

    /// The served vocabulary pass is split into VRF-sized tiles over the 64-row call envelope.
    #[test]
    fn softcap_tiles_served_vocabulary_pass() {
        assert_eq!(Hidden::SIZE, 3840);
        assert_eq!(ServedVocabulary::SIZE, 262144);
        assert_eq!(crate::specialize::vocabulary::chunk(Hidden::SIZE), 480);
        assert_eq!(stream::PassRows::<Hidden, ServedVocabulary>::SIZE, 128);
        assert_eq!(
            SoftcapTileRows::<Hidden, ServedVocabulary, ServedProbeRows>::SIZE,
            32
        );
    }

    /// A checkpoint document for geometry `G` with `O`'s layer types.
    fn document<G: Shape, const O: &'static [Branch]>() -> serde_json::Value {
        type First<G> = <G as Shape>::First;
        type Second<G> = <G as Shape>::Second;
        serde_json::json!({
            "hidden_size": G::Hidden::SIZE,
            "intermediate_size": G::Intermediate::SIZE,
            "num_hidden_layers": O.len(),
            "num_attention_heads": G::Queries::SIZE,
            "num_key_value_heads": <First<G> as Attention>::Heads::SIZE,
            "num_global_key_value_heads": <Second<G> as Attention>::Heads::SIZE,
            "head_dim": <First<G> as Attention>::Head::SIZE,
            "global_head_dim": <Second<G> as Attention>::Head::SIZE,
            "vocab_size": G::Vocabulary::SIZE,
            "layer_types": O
                .iter()
                .map(|branch| ["sliding_attention", "full_attention"][*branch as usize])
                .collect::<Vec<_>>(),
            "hidden_activation": "gelu_pytorch_tanh", "attention_bias": false,
            "enable_moe_block": false, "use_double_wide_mlp": false, "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0, "attention_k_eq_v": true,
            "tie_word_embeddings": true, "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0,
            "max_position_embeddings": 4096, "sliding_window": 512,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
                "full_attention": {
                    "rope_type": "proportional", "rope_theta": 1e6,
                    "partial_rotary_factor": <Second<G> as Attention>::Rotated::COORDINATES as f32
                        / <Second<G> as Attention>::Head::SIZE as f32,
                },
            },
        })
    }

    /// A geometry parses the checkpoint whose head counts and widths it compiles, and refuses one
    /// whose key/value heads differ in either group, naming the field, the count found and the
    /// compiled one.
    fn parses_own_heads<First: Attention, Second: Attention>() {
        type Compiled<First, Second> = Config<Sizes<First, Second>, Quantized, 4, 2, ORDER>;
        let accepted = document::<Sizes<First, Second>, ORDER>();
        let config = Compiled::<First, Second>::parse(&accepted).unwrap();
        assert_eq!((config.window, config.positions), (512, 4096));
        for (field, heads) in [
            ("num_key_value_heads", First::Heads::SIZE),
            ("num_global_key_value_heads", Second::Heads::SIZE),
        ] {
            let mut refused = accepted.clone();
            refused[field] = serde_json::json!(2 * heads);
            let error = Compiled::<First, Second>::parse(&refused).err().unwrap();
            assert_eq!(
                (error.kind(), error.to_string()),
                (
                    io::ErrorKind::Unsupported,
                    format!("{field}: found {}, compiled {heads}", 2 * heads)
                )
            );
        }
    }

    /// The frequencies each group of a checkpoint with `rope` binds, sliding then full, whose
    /// full group has geometry `Full`.
    fn rotary<Full: Attention>(
        rope: serde_json::Value,
    ) -> io::Result<(
        PairFrequencies<Head>,
        <Full::Rotated as Rotation>::Frequencies,
    )> {
        type Compiled<Full> =
            Config<Sizes<Group<Heads8, QueryGroups<2>>, Full>, Quantized, 4, 2, ORDER>;
        let mut document = document::<Sizes<Group<Heads8, QueryGroups<2>>, Full>, ORDER>();
        document["rope_parameters"] = rope;
        Compiled::<Full>::parse(&document).map(|config| config.rotary)
    }

    /// Each group binds the frequencies its layer type's spectrum gives; a group whose checkpoint
    /// rotates nothing is refused.
    #[test]
    fn binds_each_group_spectrum() {
        use crate::models::config::scaling::Spectrum;
        use serde_json::json;
        type Rotating = Group<Heads8, QueryGroups<2>>;
        let default = |theta: f32| json!({"rope_type": "default", "rope_theta": theta});
        let llama3 = json!({
            "rope_type": "llama3", "rope_theta": 1e6, "factor": 16.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192,
        });
        let rescaled = config::parse::<Spectrum>(&json!({"rope_parameters": llama3}))
            .and_then(|spectrum| spectrum.bind::<Head, Head>())
            .unwrap();
        let unscaled = |theta| PairFrequencies::<Head>::unscaled::<Head>(theta).unwrap();
        assert_eq!(
            rotary::<Rotating>(json!({
                "sliding_attention": default(1e4), "full_attention": default(1e6),
            }))
            .unwrap(),
            (unscaled(1e4), unscaled(1e6))
        );
        assert_eq!(
            rotary::<Rotating>(json!({
                "sliding_attention": llama3, "full_attention": default(1e6),
            }))
            .unwrap(),
            (rescaled, unscaled(1e6))
        );
        let error =
            rotary::<Rotating>(json!({"sliding_attention": llama3, "full_attention": null}))
                .map(drop)
                .unwrap_err();
        let reason = format!(
            "rope_parameters.full_attention: found layers that rotate nothing, compiled {} rotated",
            <Rotating as Attention>::Rotated::COORDINATES
        );
        assert_eq!(
            (error.kind(), error.to_string()),
            (io::ErrorKind::Unsupported, reason)
        );
        let error =
            rotary::<Rotating>(json!({"sliding_attention": null, "full_attention": default(1e6)}))
                .map(drop)
                .unwrap_err();
        let reason = format!(
            "rope_parameters.sliding_attention: found layers that rotate nothing, compiled {} \
             rotated",
            <Rotating as Attention>::Rotated::COORDINATES
        );
        assert_eq!(
            (error.kind(), error.to_string()),
            (io::ErrorKind::Unsupported, reason)
        );
    }

    /// NVFP4 projections read the ModelOpt declaration a nested checkpoint keeps at its root,
    /// with the E4M3 cache it declares, and refuse a missing or another declaration; forms that
    /// read no declaration leave it unread.
    #[test]
    fn reads_the_declared_nvfp4_projections() {
        use serde_json::json;
        type Geometry = Sizes<Group<Heads8, QueryGroups<2>>, Group<Heads4, QueryGroups<4>>>;
        type Nvfp4 = decoder::Projections<
            form::Affine,
            form::Affine,
            form::Affine,
            form::Affine,
            form::Nvfp4BlockScaled,
        >;
        type Declared = Config<Geometry, Nvfp4, 4, 2, ORDER>;
        type Unread = Config<Geometry, Quantized, 4, 2, ORDER>;
        let values = json!({"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16});
        let modelopt = json!({
            "quant_method": "modelopt", "quant_algo": "NVFP4",
            "config_groups": {
                "group_0": {"input_activations": values, "weights": values, "targets": ["Linear"]},
            },
            "ignore": ["lm_head", "model.language_model.layers.0.self_attn*"],
            "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"},
        });
        let compressed = json!({
            "quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
        });
        let nested = |quantization: Option<&serde_json::Value>| {
            let mut root = json!({"text_config": document::<Geometry, ORDER>()});
            if let Some(quantization) = quantization {
                root["quantization_config"] = quantization.clone();
            }
            config::language(&root).unwrap().into_owned()
        };
        let declared = Declared::parse(&nested(Some(&modelopt)))
            .unwrap()
            .quantization
            .unwrap();
        assert!(declared.excluded.excludes("lm_head"));
        assert!(
            declared
                .excluded
                .excludes("model.language_model.layers.0.self_attn.q_proj")
        );
        assert!(declared.kv_cache);
        let unread = Unread::parse(&nested(Some(&compressed))).unwrap();
        assert!(unread.quantization.is_none());
        for (refusal, reason) in [
            (
                Declared::parse(&nested(None)),
                "quantization_config: missing, compiled NVFP4 projections",
            ),
            (
                Declared::parse(&nested(Some(&compressed))),
                r#"found "nvfp4-pack-quantized", compiled "float-quantized" or "naive-quantized""#,
            ),
            (
                Declared::parse(&nested(Some(
                    &json!({"quant_method": "fp8", "activation_scheme": "static"}),
                ))),
                "quantization_config: found FP8, compiled NVFP4 projections",
            ),
        ] {
            let error = refusal.err().unwrap();
            assert_eq!(
                (error.kind(), error.to_string()),
                (io::ErrorKind::Unsupported, reason.into())
            );
        }
    }

    /// Each pairing of group geometries parses its own checkpoint and refuses the others' heads.
    #[test]
    fn parses_each_group_geometry() {
        for row in [
            parses_own_heads::<Group<Heads2, QueryGroups<8>>, Group<Heads16, QueryGroups<1>>>,
            parses_own_heads::<Group<Heads4, QueryGroups<4>>, Group<Heads8, QueryGroups<2>>>,
            parses_own_heads::<Group<Heads8, QueryGroups<2>>, Group<Heads4, QueryGroups<4>>>,
            parses_own_heads::<Group<Heads16, QueryGroups<1>>, Group<Heads2, QueryGroups<8>>>,
        ] {
            row();
        }
    }

    /// `document` with `fields` set apart at every layer of type `kind`, as Transformers'
    /// `per_layer_config` writes them.
    fn apart(
        mut document: serde_json::Value,
        kind: &str,
        fields: serde_json::Value,
    ) -> serde_json::Value {
        let types = document["layer_types"].as_array().unwrap().clone();
        let layers = types.iter().enumerate().filter(|(_, layer)| *layer == kind);
        let overrides = layers.map(|(layer, _)| (format!("{layer:02}"), fields.clone()));
        document["per_layer_config"] = serde_json::Value::Object(overrides.collect());
        document
    }

    /// The served checkpoint as Transformers 5.15 and later write it: its full layers' own head
    /// count and width in place of the `global_*` fields.
    fn transformers() -> serde_json::Value {
        let mut document = document::<super::Sizes, { super::ORDER }>();
        for field in ["num_global_key_value_heads", "global_head_dim"] {
            document.as_object_mut().unwrap().remove(field);
        }
        let own = serde_json::json!({
            "num_key_value_heads": full::Heads::SIZE, "head_dim": full::Head::SIZE,
        });
        apart(document, "full_attention", own)
    }

    /// The full layers' head geometry reads from the checkpoint's `global_*` fields, from the
    /// full layers' per-layer values that Transformers writes instead, and from both where they
    /// agree.
    #[test]
    fn reads_full_layers_in_either_spelling() {
        let both = {
            let mut document = transformers();
            document["num_global_key_value_heads"] = serde_json::json!(full::Heads::SIZE);
            document["global_head_dim"] = serde_json::json!(full::Head::SIZE);
            document
        };
        let checkpoint = document::<super::Sizes, { super::ORDER }>();
        for document in [checkpoint, transformers(), both] {
            <Config>::parse(&document).unwrap();
        }
    }

    /// Per-layer geometry that the compiled groups do not hold is refused, each case by its kind
    /// and reason.
    #[test]
    fn refuses_per_layer_geometry_outside_the_groups() {
        use serde_json::json;
        let checkpoint = document::<super::Sizes, { super::ORDER }>;
        let narrow = json!({"num_key_value_heads": full::Heads::SIZE, "head_dim": 256});
        let unheld = json!({
            "num_key_value_heads": full::Heads::SIZE, "head_dim": full::Head::SIZE,
            "intermediate_size": 1,
        });
        for (document, kind, reason) in [
            (
                apart(transformers(), "full_attention", narrow.clone()),
                io::ErrorKind::Unsupported,
                "global_head_dim: found 256, compiled 512",
            ),
            (
                apart(checkpoint(), "full_attention", narrow),
                io::ErrorKind::InvalidData,
                "global_head_dim: found 512, but the full_attention layers' head_dim is 256",
            ),
            (
                apart(checkpoint(), "sliding_attention", json!({"head_dim": 64})),
                io::ErrorKind::Unsupported,
                "head_dim: found 64, compiled 256",
            ),
            (
                apart(transformers(), "full_attention", unheld),
                io::ErrorKind::Unsupported,
                "per_layer_config: the full_attention layers set unknown field \
                 `intermediate_size`, expected `num_key_value_heads` or `head_dim`",
            ),
        ] {
            let error = <Config>::parse(&document).err().unwrap();
            assert_eq!((error.kind(), error.to_string()), (kind, reason.into()));
        }
    }

    /// A context or a sliding window past the compiled cache windows is refused by its field;
    /// the sliding window keeps one window for an unaligned prefix.
    #[test]
    fn refuses_contexts_past_the_compiled_windows() {
        let positions = <Full<super::Sizes> as Attention>::Windows::SIZE * Cache::SIZE;
        let window = (<Sliding<super::Sizes> as Attention>::Windows::SIZE - 1) * Cache::SIZE;
        for (field, maximum) in [
            ("max_position_embeddings", positions),
            ("sliding_window", window),
        ] {
            let mut document = document::<super::Sizes, { super::ORDER }>();
            document[field] = serde_json::json!(maximum);
            <Config>::parse(&document).unwrap();
            document[field] = serde_json::json!(maximum + 1);
            let error = <Config>::parse(&document).err().unwrap();
            let reason = format!("{field}: found {}, compiled maximum {maximum}", maximum + 1);
            assert_eq!(
                (error.kind(), error.to_string()),
                (io::ErrorKind::Unsupported, reason)
            );
        }
    }

    /// The configured cap matches `c * tanh(logit / c)`, and BF16-backed logits that cap to the
    /// same FP32 value leave the first vocabulary index as the greedy result.
    #[tokio::test(flavor = "current_thread")]
    async fn softcap_matches_oracle_and_preserves_tied_greedy_output() {
        let _lease = DEVICE.lock().await;
        let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::new(
            directory.path(),
            Some(serde_json::json!({
                "text_config": {"final_logit_softcapping": 30.0},
            })),
        )
        .unwrap();
        let cap = LoadContext::new(&mut device)
            .config("text_config", |cx| {
                cx.field("", "", |cx| Softcap::load(cx, &checkpoint))
            })
            .unwrap();

        let mut values = vec![bf16::from_f32(0.0); OracleVocabulary::SIZE * OracleHidden::SIZE];
        values[11 * OracleHidden::SIZE] = bf16::from_f32(300.0);
        values[47 * OracleHidden::SIZE] = bf16::from_f32(330.0);
        let weights = HostTensor::<bf16, m![OracleVocabulary, OracleHidden]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut bias = vec![f32::MIN; OracleVocabulary::SIZE];
        bias[11] = 0.0;
        bias[47] = 0.0;
        bias[7] = 0.0;
        let bias = HostTensor::<f32, m![OracleVocabulary]>::from_vec(bias)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let stored = Argmax::<OracleVocabulary>::load(
            &mut LoadContext::new(&mut device),
            &Checkpoint::default(),
        )
        .unwrap();
        let argmax: Argmax<OracleVocabulary, Chip, &HbmTensor<i32, Chip, m![OracleVocabulary]>> =
            Load::load(&mut LoadContext::new(None), &stored).unwrap();
        let head: OracleHead<'_> = CappedGreedy::new(Affine::new(&weights, &bias), argmax, cap);
        let mut values = vec![bf16::from_f32(0.0); OracleRows::SIZE * OracleHidden::SIZE];
        for row in 0..OracleRows::SIZE {
            values[row * OracleHidden::SIZE] = bf16::from_f32(1.0);
        }
        let input = HostTensor::<bf16, m![OracleRows, OracleHidden]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let selected = launch(select, (&mut device, &head, &input))
            .await
            .unwrap()
            .to_host::<m![OracleRows]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(
            30.0 * (300.0_f32 / 30.0).tanh(),
            30.0 * (330.0_f32 / 30.0).tanh()
        );
        assert_eq!(selected, [11; OracleRows::SIZE]);
    }

    /// Caps that cannot be represented along with their reciprocal in the FP32 pass are refused
    /// before loading device scalars.
    #[test]
    fn softcap_rejects_unrepresentable_config_values() {
        for cap in [1.0e-40, f64::MAX, 0.0, -1.0] {
            let directory = tempfile::tempdir().unwrap();
            let checkpoint = Checkpoint::new(
                directory.path(),
                Some(serde_json::json!({
                    "text_config": {"final_logit_softcapping": cap},
                })),
            )
            .unwrap();
            let Err(error) = LoadContext::new(None).config("text_config", |cx| {
                cx.field("", "", |cx| Softcap::load(cx, &checkpoint))
            }) else {
                panic!("{cap} must not load as a softcap")
            };
            let LoadError::InvalidData { name, reason } = error else {
                panic!("{cap} must fail as invalid configuration")
            };
            assert_eq!(name, "config.json:text_config.final_logit_softcapping");
            assert!(reason.contains("positive and finite as f32"));
        }
    }

    /// The embedding replacement copies source BF16 rows to placeholders, then exercises the
    /// production-sized full-attention query projection on the served 64-row envelope.
    #[tokio::test]
    async fn copies_encoder_rows_and_projects_served_call_rows() {
        let _lease = DEVICE.lock().await;
        let mut device = Device::new(replace.topology()).unwrap();
        let table = HostTensor::<bf16, m![OracleVocabulary, OracleHidden]>::from_vec(vec![
            bf16::from_f32(0.5);
            OracleVocabulary::SIZE * OracleHidden::SIZE
        ]);
        let table = table.to_hbm(&mut device.pdma).await.unwrap();
        let scale = HostTensor::<f32, m![{ Chip }, { m![1 # 8] }]>::from_vec([
            2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let model: OracleOverride = OverrideEmbedding(crate::Then(
            OracleEmbedding::new(crate::tensor::form::Weight::new(table)),
            EmbeddingScale(multiply::Scale(scale)),
        ));
        let token_ids: HbmTensor<i32, Chip, crate::tensor::mapping::Packets<OverrideRows>> =
            HostTensor::<i32, crate::tensor::mapping::Packets<OverrideRows>>::from_vec(
                vec![0; OverrideRows::SIZE],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let payload_values: Vec<_> = (0..OverrideRows::SIZE)
            .flat_map(|row| {
                let value = match row {
                    2..=10 => 18.0 + row as f32,
                    12 => 9.0,
                    13 => 10.0,
                    _ => 0.0,
                };
                vec![bf16::from_f32(value); OracleHidden::SIZE]
            })
            .collect();
        assert!(
            payload_values
                .chunks_exact(OracleHidden::SIZE)
                .enumerate()
                .all(|(row, values)| matches!(row, 2..=10 | 12..=13)
                    || values.iter().all(|&value| value == bf16::from_f32(0.0)))
        );
        let payload: HbmTensor<bf16, Chip, m![OverrideRows, OracleHidden]> =
            HostTensor::<bf16, m![OverrideRows, OracleHidden]>::from_vec(payload_values)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let payload = payload.into_buffer();
        let mut descriptor_words = vec![0; ReplacementWords::SIZE];
        descriptor_words[2..11].fill(1);
        descriptor_words[12..14].fill(1);
        descriptor_words[MAX_MEDIA_REPLACEMENTS] = 1;
        let descriptors: HbmTensor<i32, Chip, m![ReplacementWords]> =
            HostTensor::<i32, m![ReplacementWords]>::from_vec(descriptor_words)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let descriptors = descriptors.into_buffer();
        let count: Value<Chip> = HostTensor::<i32, m![1]>::from_vec([OverrideRows::SIZE as i32])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let token_ids = embedding::Ids::<OverrideRows>::try_from(token_ids.into_buffer()).unwrap();
        // SAFETY: the descriptor uses the fixed 64-row format, its active bits match the two
        // disjoint target spans, and each replacement payload row is aligned with its target.
        let input = unsafe { OverrideInput::new(token_ids, descriptors, &payload) }.unwrap();

        let actual = launch(replace, (&mut device, &model, &input, &count))
            .await
            .unwrap()
            .to_host::<m![OverrideRows, OracleHidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let expected: Vec<_> = (0..OverrideRows::SIZE)
            .flat_map(|row| {
                let value = match row {
                    2..=10 => 18.0 + row as f32,
                    12 => 9.0,
                    13 => 10.0,
                    _ => 1.0,
                };
                vec![bf16::from_f32(value); OracleHidden::SIZE]
            })
            .collect();
        assert_eq!(actual, expected);

        let query_codes = HostTensor::<f8e4m3, m![ServedQueryWidth, Hidden]>::from_vec(vec![
            f8e4m3::from_f32(0.0);
            ServedQueryWidth::SIZE * Hidden::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let query_scales = HostTensor::<f32, m![ServedQueryWidth, 1 # 8]>::from_vec(
            (0..ServedQueryWidth::SIZE).flat_map(|_| [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let projection: FullQueryProjection = MappedOutput::new(crate::tensor::form::BlockScaled {
            weight: query_codes,
            weight_scale: query_scales,
            contract: (),
            shape: PhantomData,
        });
        let query_input = HostTensor::<bf16, m![ServedProbeRows, Hidden]>::from_vec(vec![
            bf16::from_f32(0.0);
            ServedProbeRows::SIZE * Hidden::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let _projected = launch(
            project_full_query_call_rows,
            (&mut device, &projection, &query_input),
        )
        .await
        .unwrap();
    }

    #[test]
    fn full_query_projection_probe_uses_served_geometry() {
        assert_eq!(Hidden::SIZE, 3840);
        assert_eq!(Queries::SIZE, 16);
        assert_eq!(<Full<super::Sizes> as Attention>::QueryWidth::SIZE, 8192);
    }

    #[device(chip = 1)]
    fn rotate_served_sliding_heads(
        device: &mut Device,
        queries: &HbmTensor<bf16, Chip, m![ServedProbeRows, SpillQueryHeads, SpillHead]>,
        keys: &HbmTensor<bf16, Chip, m![ServedProbeRows, SpillKvHeads, SpillHead]>,
        rotation: &crate::ops::rotary::Rotation<SpillHead, Chip, ServedProbeRows>,
        count: &Value<Chip>,
        output_queries: &mut HbmTensor<
            bf16,
            Chip,
            m![ServedProbeRows, SpillKvHeads, SpillSlidingGroups, SpillHead],
        >,
        output_keys: &mut HbmTensor<bf16, Chip, m![ServedProbeRows, SpillKvHeads, SpillHead]>,
    ) {
        let queries: DmTensor<
            bf16,
            Chip,
            QueryClusters<SpillQueryHeads>,
            QueryHeadSlices<ServedProbeRows, SpillQueryHeads>,
            HeadElements<ServedProbeRows, SpillHead>,
        > = queries.to_dm(&mut device.tdma);
        let keys: DmTensor<
            bf16,
            Chip,
            m![1 # 2],
            HeadSlices<ServedProbeRows, SpillKvHeads>,
            HeadElements<ServedProbeRows, SpillHead>,
        > = keys.to_dm(&mut device.tdma);
        let live = Live::<(), ServedProbeRows>::read(count);
        let (queries, keys) = crate::Op::forward(
            &crate::ops::rotary::Rotary::<SpillHead>::new(),
            device,
            ((live.with(queries), live.with(keys)), rotation),
        );
        output_queries.spill(device, &queries, 0);
        spill_head_rows(device, &keys, output_keys, |target| target.view_mut());
    }

    /// The served sliding head crosses rotary batches and leaves every inactive row untouched.
    #[tokio::test]
    async fn rotates_served_sliding_heads_and_preserves_padding() {
        let _lease = DEVICE.lock().await;
        let mut device = Device::new(rotate_served_sliding_heads.topology()).unwrap();
        let values = |heads: usize,
                      row_factor: usize,
                      head_factor: usize,
                      feature_factor: usize,
                      modulus: usize| {
            (0..ServedProbeRows::SIZE)
                .flat_map(move |row| {
                    (0..heads).flat_map(move |head| {
                        (0..SpillHead::SIZE).map(move |feature| {
                            bf16::from_f32(
                                ((row * row_factor + head * head_factor + feature * feature_factor)
                                    % modulus) as f32
                                    / 32.0
                                    - 1.0,
                            )
                        })
                    })
                })
                .collect::<Vec<_>>()
        };
        let query_values = values(SpillQueryHeads::SIZE, 17, 7, 3, 61);
        let key_values = values(SpillKvHeads::SIZE, 19, 5, 11, 71);
        let queries =
            HostTensor::<bf16, m![ServedProbeRows, SpillQueryHeads, SpillHead]>::from_vec(
                query_values.clone(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let keys = HostTensor::<bf16, m![ServedProbeRows, SpillKvHeads, SpillHead]>::from_vec(
            key_values.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let low: Vec<_> = (0..ServedProbeRows::SIZE * SpillHead::SIZE)
            .map(|at| {
                let row = at / SpillHead::SIZE;
                bf16::from_f32(if at % SpillHead::SIZE < SpillHead::SIZE / 2 {
                    (12 + row % 4) as f32 / 16.0
                } else {
                    (6 + row % 3) as f32 / 16.0
                })
            })
            .collect();
        let high: Vec<_> = (0..ServedProbeRows::SIZE * SpillHead::SIZE)
            .map(|at| {
                let row = at / SpillHead::SIZE;
                bf16::from_f32(if at % SpillHead::SIZE < SpillHead::SIZE / 2 {
                    -((4 + row % 3) as f32) / 16.0
                } else {
                    (16 + row % 2) as f32 / 16.0
                })
            })
            .collect();
        let rotation = crate::ops::rotary::Rotation::<SpillHead, Chip, ServedProbeRows> {
            low: HostTensor::<bf16, m![ServedProbeRows, SpillHead]>::from_vec(low.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            high: HostTensor::<bf16, m![ServedProbeRows, SpillHead]>::from_vec(high.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        };
        let sentinel = bf16::from_f32(-300.0);
        for rows in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64] {
            let count = HostTensor::<i32, m![1]>::from_vec(vec![rows as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let mut output_queries = HostTensor::<
                bf16,
                m![ServedProbeRows, SpillKvHeads, SpillSlidingGroups, SpillHead],
            >::from_vec(vec![sentinel; query_values.len()])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let mut output_keys =
                HostTensor::<bf16, m![ServedProbeRows, SpillKvHeads, SpillHead]>::from_vec(
                    vec![sentinel; key_values.len()],
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            launch(
                rotate_served_sliding_heads,
                (
                    &mut device,
                    &queries,
                    &keys,
                    &rotation,
                    &count,
                    &mut output_queries,
                    &mut output_keys,
                ),
            )
            .await
            .unwrap();
            let query_output = output_queries
                .to_host::<m![ServedProbeRows, SpillKvHeads, SpillSlidingGroups, SpillHead]>(
                    &mut device.pdma,
                )
                .await
                .unwrap()
                .into_vec();
            let key_output = output_keys
                .to_host::<m![ServedProbeRows, SpillKvHeads, SpillHead]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (heads, input, output) in [
                (SpillQueryHeads::SIZE, &query_values, query_output),
                (SpillKvHeads::SIZE, &key_values, key_output),
            ] {
                for (at, got) in output.into_iter().enumerate() {
                    let row = at / (heads * SpillHead::SIZE);
                    if row >= rows {
                        assert_eq!(
                            got, sentinel,
                            "rotary padding at {at}, live={rows}, heads={heads}"
                        );
                        continue;
                    }
                    let feature = at % SpillHead::SIZE;
                    let base = at - feature;
                    let pair = feature % (SpillHead::SIZE / 2);
                    let coefficient = row * SpillHead::SIZE + feature;
                    let expected = bf16::from_f32(
                        input[base + pair].to_f32() * low[coefficient].to_f32()
                            + input[base + pair + SpillHead::SIZE / 2].to_f32()
                                * high[coefficient].to_f32(),
                    );
                    assert_eq!(
                        got, expected,
                        "rotary value at {at}, live={rows}, heads={heads}"
                    );
                }
            }
        }
    }

    /// BF16 cache writes leave only the checkpoint's FP8 cache calibrations unused.
    #[test]
    fn bf16_cache_ignores_only_declared_fp8_calibrations() {
        let mut checkpoint = Checkpoint::default();
        for name in ["cache.k_scale", "cache.v_scale", "elsewhere.weight"] {
            checkpoint
                .insert(name, safetensors::tensor::Dtype::BF16, &[1], vec![0, 0x3f])
                .unwrap();
        }
        let load = |checkpoint: &Checkpoint| {
            LoadContext::new(None).field("cache", "cache", |cx| CacheWrite::load(cx, checkpoint))
        };
        load(&checkpoint).unwrap();
        checkpoint
            .insert(
                "cache.unrecognized.weight",
                safetensors::tensor::Dtype::BF16,
                &[1],
                vec![0, 0x3f],
            )
            .unwrap();
        let Err(LoadError::Unexpected(names)) = load(&checkpoint) else {
            panic!("an unrelated cache leaf must remain unexpected");
        };
        assert_eq!(names, ["cache.unrecognized.weight"]);
    }

    /// The served traversal names each projection and reads language config below text_config.
    #[test]
    fn served_loader_uses_checkpoint_projection_names_and_text_config() {
        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::new(
            directory.path(),
            Some(serde_json::json!({"text_config": {}})),
        )
        .unwrap();
        let Err(LoadError::Missing(names)) =
            ForCausalLM::load(&mut LoadContext::new(Some(&mut device)), &checkpoint)
        else {
            panic!("an empty checkpoint must report its missing leaves")
        };
        for expected in [
            "config.json:text_config.vocab_size",
            "config.json:text_config.hidden_size",
            "config.json:text_config.final_logit_softcapping",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.k_proj.weight",
            "model.language_model.layers.0.self_attn.v_proj.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.0.self_attn.o_proj.weight",
            "model.language_model.layers.0.self_attn.o_proj.weight_scale",
            "model.language_model.layers.0.mlp.gate_proj.weight_packed",
            "model.language_model.layers.0.mlp.up_proj.weight_scale",
            "model.language_model.layers.0.mlp.down_proj.weight_global_scale",
        ] {
            assert!(
                names.iter().any(|name| name == expected),
                "missing {expected}: {names:?}"
            );
        }
        for layer in (5..ORDER.len()).step_by(6) {
            for leaf in ["weight", "weight_scale"] {
                let expected =
                    format!("model.language_model.layers.{layer}.self_attn.k_proj.{leaf}");
                assert!(names.contains(&expected), "missing {expected}: {names:?}");
            }
            let value = format!("model.language_model.layers.{layer}.self_attn.v_proj.");
            assert!(
                !names.iter().any(|name| name.starts_with(&value)),
                "full attention shares K projection weights: {names:?}"
            );
        }
        assert!(
            !names.iter().any(|name| name == "config.json:vocab_size"
                || name.contains(".weight.weight_")
                || name == "model.language_model.layers.0.self_attn.weight"),
            "unexpected checkpoint names: {names:?}"
        );
    }
}
