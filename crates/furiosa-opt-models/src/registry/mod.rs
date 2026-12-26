//! The registry: every upstream architecture name once, by family level, with the decoders,
//! media encoders and pipelines that implement it, or none when the name is refused.
//!
//! - `ARCHITECTURES` lists each name, and each alias as a name of its own, with its
//!   implementations: a decoder, media encoder or pipeline type at one size each.
//! - `Implementation::listed` finds the first of some architecture names that the list holds, with
//!   its implementations; `choose_decoder`, `choose_encoder` and `choose_diffusion` select the
//!   entry of that kind that matches a checkpoint, from its config and names alone.
//! - A refused name is `Unsupported`, an unknown one `InvalidData`.

pub(crate) mod erased;

pub(crate) use erased::{Decoder as ErasedDecoder, Encoder as ErasedEncoder};

use crate::checkpoint::{Checkpoint, Load, LoadError, Quantization, Transfer};
use crate::model::decoder;
use crate::model::diffusion::minimax_h3;
use crate::model::encoder;
use crate::tensor::{Delta, Host, Storage};
use furiosa_opt_kernels::models::decoder::catalog::Geometry;
use furiosa_opt_kernels::models::decoder::{form, launch, llama, qwen3};
use furiosa_opt_kernels::models::vision_language::gemma4_unified;
use furiosa_opt_kernels::ops::attention::full::paged::Tiling;
use furiosa_opt_kernels::tensor::memory::Hbm;
use serde_json::Value;
use std::num::NonZeroUsize;

/// Every upstream architecture name, by family level, with the decoders that implement it; a
/// refused name has none.
pub(crate) const ARCHITECTURES: &[(&str, &[Implementation])] = &[
    // # Attention decoders
    ("AXK1ForCausalLM", &[]),
    ("AfmoeForCausalLM", &[]),
    ("ApertusForCausalLM", &[]),
    ("ArceeForCausalLM", &[]),
    ("Audio8TTSSlowARForConditionalGeneration", &[]),
    ("BaichuanForCausalLM", &[]),
    ("BailingMoEForCausalLM", &[]),
    ("BailingMoeForCausalLM", &[]),
    ("BailingMoeForCausalLMNextN", &[]),
    ("BailingMoeV25MTPModel", &[]),
    ("BailingMoeV2ForCausalLM", &[]),
    ("BailingMoeV2_5ForCausalLM", &[]),
    ("BailingMoeV3MTPModel", &[]),
    ("BloomForCausalLM", &[]),
    ("BreezeForConditionalGeneration", &[]),
    ("ChatGLMForConditionalGeneration", &[]),
    ("ChatGLMModel", &[]),
    ("Cohere2ForCausalLM", &[]),
    ("Cohere2MoeForCausalLM", &[]),
    ("CohereForCausalLM", &[]),
    ("CwmForCausalLM", &[]),
    ("DFlash2DraftModel", &[]),
    ("DFlashDraftModel", &[]),
    ("DFlashLagunaForCausalLM", &[]),
    ("DFlashMuseGlimmerAssistantModel", &[]),
    ("DSparkDraftModel", &[]),
    ("DSparkV41DraftModel", &[]),
    ("DbrxForCausalLM", &[]),
    ("DeciLMForCausalLM", &[]),
    ("DeepSeekMTPModel", &[]),
    ("DeepSeekV4MTPModel", &[]),
    ("DeepseekForCausalLM", &[]),
    ("DeepseekV2ForCausalLM", &[]),
    ("DeepseekV32ForCausalLM", &[]),
    ("DeepseekV32MTPModel", &[]),
    ("DeepseekV3BidirectionalModel", &[]),
    ("DeepseekV3ForCausalLM", &[]),
    ("DeepseekV3ForCausalLMNextN", &[]),
    ("DeepseekV4ForCausalLM", &[]),
    ("DeepseekV4ForCausalLMDSpark", &[]),
    ("DeepseekV4ForCausalLMNextN", &[]),
    ("DiffusionGemmaForBlockDiffusion", &[]),
    ("Dots3NoteForCausalLMNextN", &[]),
    ("Dots3NoteMTPModel", &[]),
    ("Eagle3DeepseekV2ForCausalLM", &[]),
    ("Eagle3DeepseekV3ForCausalLM", &[]),
    ("Eagle3LlamaForCausalLM", &[]),
    ("Eagle3MiniMaxM2ForCausalLM", &[]),
    ("Eagle3Qwen2_5vlForCausalLM", &[]),
    ("Eagle3Qwen3ForCausalLM", &[]),
    ("Eagle3Qwen3vlForCausalLM", &[]),
    ("EagleCohereForCausalLM", &[]),
    ("EagleDeepSeekMTPModel", &[]),
    ("EagleLlama4ForCausalLM", &[]),
    ("EagleLlamaForCausalLM", &[]),
    ("EagleMiniCPMForCausalLM", &[]),
    ("EagleMistralForCausalLM", &[]),
    ("EagleMistralLarge3ForCausalLM", &[]),
    ("EmbeddingGemmaModel", &[]),
    ("Ernie4_5ForCausalLM", &[]),
    ("Ernie4_5_ForCausalLM", &[]),
    ("Ernie4_5_MoeForCausalLM", &[]),
    ("Ernie4_5_MoeForCausalLMMTP", &[]),
    ("ErnieMTPModel", &[]),
    ("Exaone4ForCausalLM", &[]),
    ("Exaone4_5_MTP", &[]),
    ("ExaoneForCausalLM", &[]),
    ("ExaoneMoEForCausalLM", &[]),
    ("ExaoneMoEForCausalLMMTP", &[]),
    ("ExaoneMoeForCausalLM", &[]),
    ("ExaoneMoeMTP", &[]),
    ("FalconForCausalLM", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/fish_speech/fish_speech_slow_ar.py>.
    ("FishSpeechFastAR", &[]),
    ("FishSpeechSlowARForConditionalGeneration", &[]),
    ("FlexOlmoForCausalLM", &[]),
    ("GPT2ForSequenceClassification", &[]),
    ("GPT2LMHeadModel", &[]),
    ("GPTBigCodeForCausalLM", &[]),
    ("GPTJForCausalLM", &[]),
    ("GPTNeoXForCausalLM", &[]),
    ("Gemma2ForCausalLM", &[]),
    ("Gemma2ForSequenceClassification", &[]),
    // Source: <https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/gemma2.py>.
    ("Gemma2Model", &[]),
    ("Gemma3ForCausalLM", &[]),
    ("Gemma3TextModel", &[]),
    ("Gemma3nForCausalLM", &[]),
    ("Gemma4AssistantForCausalLM", &[]),
    ("Gemma4DSparkModel", &[]),
    ("Gemma4ForCausalLM", &[]),
    ("Gemma4ForConditionalGeneration", &[]),
    ("Gemma4MTPModel", &[]),
    ("Gemma4UnifiedAssistantForCausalLM", &[]),
    ("GemmaForCausalLM", &[]),
    ("GepardTalkerForConditionalGeneration", &[]),
    ("GigaChat35ForCausalLM", &[]),
    ("GigaChat35ForCausalLMNextN", &[]),
    ("Glm4ForCausalLM", &[]),
    ("Glm4MoeForCausalLM", &[]),
    ("Glm4MoeForCausalLMNextN", &[]),
    ("Glm4MoeLiteForCausalLM", &[]),
    ("Glm4MoeLiteForCausalLMNextN", &[]),
    ("Glm4MoeLiteMTPModel", &[]),
    ("Glm4MoeMTPModel", &[]),
    ("GlmForCausalLM", &[]),
    ("GlmMoeDsaForCausalLM", &[]),
    ("GlmMoeDsaForCausalLMNextN", &[]),
    ("GlmOcrForConditionalGenerationNextN", &[]),
    ("GlmOcrMTPModel", &[]),
    ("GptOssForCausalLM", &[]),
    ("GraniteForCausalLM", &[]),
    ("GraniteMoeForCausalLM", &[]),
    ("GraniteMoeSWAForCausalLM", &[]),
    ("GraniteMoeSharedForCausalLM", &[]),
    ("GraniteSWAForCausalLM", &[]),
    ("Grok1ForCausalLM", &[]),
    ("Grok1ModelForCausalLM", &[]),
    ("HYV3ForCausalLM", &[]),
    ("HYV3ForCausalLMNextN", &[]),
    ("HYV3MTPModel", &[]),
    ("HYV4ForCausalLM", &[]),
    ("HYV4ForCausalLMNextN", &[]),
    ("HYV4MTPModel", &[]),
    ("HiggsAudioV2ForConditionalGeneration", &[]),
    ("HiggsAudioV2TalkerForConditionalGeneration", &[]),
    ("HiggsAudioV3TalkerForConditionalGeneration", &[]),
    ("HiggsMultimodalQwen3ForConditionalGeneration", &[]),
    ("HrmTextForCausalLM", &[]),
    ("HunYuanDenseV1ForCausalLM", &[]),
    ("HunYuanMoEV1ForCausalLM", &[]),
    ("HyperCLOVAXForCausalLM", &[]),
    ("IQuestCoderForCausalLM", &[]),
    ("IQuestLoopCoderForCausalLM", &[]),
    ("IndexTTS25TalkerForConditionalGeneration", &[]),
    ("IndexTTS2TalkerForConditionalGeneration", &[]),
    ("InternLM2ForCausalLM", &[]),
    ("InternLM2ForRewardModel", &[]),
    ("InternLM3ForCausalLM", &[]),
    ("Jais2ForCausalLM", &[]),
    ("JetNemotronForCausalLM", &[]),
    ("JinaEmbeddingsV5Model", &[]),
    ("K2HorizonForCausalLM", &[]),
    ("KimiK3MTPModel", &[]),
    ("LLaDA2MoeModelLM", &[]),
    ("LLaMAForCausalLM", &[]),
    ("LagunaForCausalLM", &[]),
    ("Lfm2DSparkDraftModel", &[]),
    ("LingDSparkModel", &[]),
    ("Llama4ForCausalLM", &[]),
    ("LlamaBidirectionalForSequenceClassification", &[]),
    ("LlamaBidirectionalModel", &[]),
    ("LlamaEmbeddingModel", &[]),
    (
        "LlamaForCausalLM",
        &[
            Implementation::tiled::<
                llama::nvfp4::ForCausalLM<llama::nvfp4::Adaptive, Hbm>,
                llama::nvfp4::ForCausalLM<llama::nvfp4::Invariant, Hbm>,
            >(llama::nvfp4::Size::SIZE, matchers::llama_nvfp4),
            Implementation::of::<llama::fp8::ForCausalLM>(
                llama::fp8::Size::SIZE,
                matchers::llama_fp8,
            ),
            Implementation::of::<launch::Model<llama::Size<"8B">, form::Affine, Hbm>>(
                <llama::Size<"8B">>::SIZE,
                matchers::root::<llama::Size<"8B">, form::Affine>,
            ),
        ],
    ),
    ("LlamaForCausalLMEagle", &[]),
    ("LlamaForCausalLMEagle3", &[]),
    // Source: <https://github.com/sgl-project/sglang/blob/81cb895b85c1ac3361bfd9a241f362b48b75301f/python/sglang/srt/models/llama_classification.py>.
    ("LlamaForClassification", &[]),
    ("LlamaForSequenceClassification", &[]),
    ("LlamaForSequenceClassificationWithNormal_Weights", &[]),
    ("LlamaModel", &[]),
    ("LongCatFlashMTPModel", &[]),
    ("LongcatFlashForCausalLM", &[]),
    ("LongcatFlashForCausalLMNextN", &[]),
    ("LongcatFlashNgramForCausalLM", &[]),
    ("MammothModa2Qwen2ForCausalLM", &[]),
    ("MammothModa2Qwen3ForCausalLM", &[]),
    ("MedusaModel", &[]),
    ("MellumForCausalLM", &[]),
    ("MiMoAudioLLMModel", &[]),
    ("MiMoForCausalLM", &[]),
    ("MiMoMTP", &[]),
    ("MiMoMTPModel", &[]),
    ("MiMoV2FlashForCausalLM", &[]),
    ("MiMoV2ForCausalLM", &[]),
    ("MiMoV2MTP", &[]),
    ("MiMoV2MTPModel", &[]),
    ("MiMoV2OmniMTPModel", &[]),
    ("MingLLMModel", &[]),
    ("MiniCPM3ForCausalLM", &[]),
    ("MiniCPMForCausalLM", &[]),
    ("MiniCPMO45OmniTTSForConditionalGeneration", &[]),
    ("MiniCPMSALAForCausalLM", &[]),
    ("MiniMaxM2ForCausalLM", &[]),
    ("MiniMaxM3MTP", &[]),
    ("MiniMaxM3SparseForCausalLM", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/minimax_music3/talker.py>.
    ("MiniMaxMusic3TalkerForConditionalGeneration", &[]),
    ("Ministral3ForCausalLM", &[]),
    (
        "MistralForCausalLM",
        &[Implementation::of::<
            launch::Model<llama::Size<"Mistral-7B">, form::Affine, Hbm>,
        >(
            <llama::Size<"Mistral-7B">>::SIZE,
            matchers::root::<llama::Size<"Mistral-7B">, form::Affine>,
        )],
    ),
    ("MistralForCausalLMEagle", &[]),
    ("MistralLarge3ForCausalLM", &[]),
    ("MistralLarge3ForCausalLMEagle", &[]),
    ("MistralModel", &[]),
    ("MixtralForCausalLM", &[]),
    ("MossTTSDelayModel", &[]),
    ("MossTTSLocalModel", &[]),
    ("MossTTSNanoForCausalLM", &[]),
    ("MossTTSRealtime", &[]),
    ("MuseGlimmerAssistantModel", &[]),
    ("MuseGlimmerForCausalLM", &[]),
    ("NanbeigeForCausalLM", &[]),
    ("NanbeigeForSequenceClassification", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/audex/audex_thinker.py>.
    ("NemotronDenseForCausalLM", &[]),
    ("NemotronForCausalLM", &[]),
    ("NemotronHForCausalLM", &[]),
    ("NemotronHForCausalLMMTP", &[]),
    ("NemotronHMTPModel", &[]),
    ("NemotronHPuzzleForCausalLM", &[]),
    ("NemotronVoiceChatTalkerForConditionalGeneration", &[]),
    ("OPTForCausalLM", &[]),
    ("Olmo2ForCausalLM", &[]),
    ("Olmo3ForCausalLM", &[]),
    ("OlmoForCausalLM", &[]),
    ("OlmoeForCausalLM", &[]),
    ("OpenAIPrivacyFilterForTokenClassification", &[]),
    ("OpenPanguMTPModel", &[]),
    ("OrionForCausalLM", &[]),
    ("PEagleDraftModel", &[]),
    ("PanguEmbeddedForCausalLM", &[]),
    ("PanguProMoEV2ForCausalLM", &[]),
    ("PanguUltraMoEForCausalLM", &[]),
    ("Param2MoEForCausalLM", &[]),
    ("PeagleLlamaForCausalLM", &[]),
    ("PeagleQwen3ForCausalLM", &[]),
    ("PersimmonForCausalLM", &[]),
    ("PersonaPlexTalkerForConditionalGeneration", &[]),
    ("Phi3ForCausalLM", &[]),
    ("Phi3SmallForCausalLM", &[]),
    ("PhiForCausalLM", &[]),
    ("PhiMoEForCausalLM", &[]),
    ("Plamo3ForCausalLM", &[]),
    ("QWenLMHeadModel", &[]),
    ("QuantMixtralForCausalLM", &[]),
    ("Qwen2ForCausalLM", &[]),
    ("Qwen2ForCausalLMEagle", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/qwen2_5_omni/qwen2_old.py>.
    ("Qwen2ForCausalLM_old", &[]),
    ("Qwen2ForProcessRewardModel", &[]),
    ("Qwen2ForRewardModel", &[]),
    ("Qwen2ForSequenceClassification", &[]),
    ("Qwen2Model", &[]),
    ("Qwen2MoeForCausalLM", &[]),
    ("Qwen2_5OmniTalkerModel", &[]),
    ("Qwen3DSparkModel", &[]),
    (
        "Qwen3ForCausalLM",
        &[
            Implementation::of::<launch::Model<qwen3::Size<"0.6B">, form::Affine, Hbm>>(
                <qwen3::Size<"0.6B">>::SIZE,
                matchers::root::<qwen3::Size<"0.6B">, form::Affine>,
            ),
            Implementation::of::<launch::Model<qwen3::Size<"1.7B">, form::Affine, Hbm>>(
                <qwen3::Size<"1.7B">>::SIZE,
                matchers::root::<qwen3::Size<"1.7B">, form::Affine>,
            ),
            Implementation::of::<launch::Model<qwen3::Size<"4B">, form::Affine, Hbm>>(
                <qwen3::Size<"4B">>::SIZE,
                matchers::root::<qwen3::Size<"4B">, form::Affine>,
            ),
            Implementation::of::<launch::Model<qwen3::Size<"8B">, form::Affine, Hbm>>(
                <qwen3::Size<"8B">>::SIZE,
                matchers::root::<qwen3::Size<"8B">, form::Affine>,
            ),
            Implementation::of::<qwen3::fp8::ForCausalLM>(
                <qwen3::Size<"8B">>::SIZE,
                matchers::qwen3_fp8,
            ),
            Implementation::of::<launch::Model<qwen3::Size<"0.6B">, form::ChannelScaled, Hbm>>(
                <qwen3::Size<"0.6B">>::SIZE,
                matchers::root::<qwen3::Size<"0.6B">, form::ChannelScaled>,
            ),
            Implementation::of::<launch::Model<qwen3::Size<"1.7B">, form::ChannelScaled, Hbm>>(
                <qwen3::Size<"1.7B">>::SIZE,
                matchers::root::<qwen3::Size<"1.7B">, form::ChannelScaled>,
            ),
            Implementation::of::<launch::Model<qwen3::Size<"4B">, form::ChannelScaled, Hbm>>(
                <qwen3::Size<"4B">>::SIZE,
                matchers::root::<qwen3::Size<"4B">, form::ChannelScaled>,
            ),
        ],
    ),
    ("Qwen3ForRewardModel", &[]),
    (
        "Qwen3ForSequenceClassification",
        &[
            Implementation::of::<launch::Classifier<qwen3::Size<"0.6B">, form::Affine, Hbm>>(
                <qwen3::Size<"0.6B">>::SIZE,
                matchers::root::<qwen3::Size<"0.6B">, form::Affine>,
            ),
            Implementation::of::<launch::Classifier<qwen3::Size<"1.7B">, form::Affine, Hbm>>(
                <qwen3::Size<"1.7B">>::SIZE,
                matchers::root::<qwen3::Size<"1.7B">, form::Affine>,
            ),
            Implementation::of::<launch::Classifier<qwen3::Size<"4B">, form::Affine, Hbm>>(
                <qwen3::Size<"4B">>::SIZE,
                matchers::root::<qwen3::Size<"4B">, form::Affine>,
            ),
            Implementation::of::<launch::Classifier<qwen3::Size<"8B">, form::Affine, Hbm>>(
                <qwen3::Size<"8B">>::SIZE,
                matchers::root::<qwen3::Size<"8B">, form::Affine>,
            ),
        ],
    ),
    (
        "Qwen3Model",
        &[
            Implementation::of::<launch::Base<qwen3::Size<"0.6B">, form::Affine, Hbm>>(
                <qwen3::Size<"0.6B">>::SIZE,
                matchers::base::<qwen3::Size<"0.6B">, form::Affine>,
            ),
            Implementation::of::<launch::Base<qwen3::Size<"1.7B">, form::Affine, Hbm>>(
                <qwen3::Size<"1.7B">>::SIZE,
                matchers::base::<qwen3::Size<"1.7B">, form::Affine>,
            ),
            Implementation::of::<launch::Base<qwen3::Size<"4B">, form::Affine, Hbm>>(
                <qwen3::Size<"4B">>::SIZE,
                matchers::base::<qwen3::Size<"4B">, form::Affine>,
            ),
            Implementation::of::<launch::Base<qwen3::Size<"8B">, form::Affine, Hbm>>(
                <qwen3::Size<"8B">>::SIZE,
                matchers::base::<qwen3::Size<"8B">, form::Affine>,
            ),
        ],
    ),
    ("Qwen3MoeForCausalLM", &[]),
    ("Qwen3MoeForCausalLMMTP", &[]),
    // Head-free Hugging Face Qwen3 MoE decoder.
    ("Qwen3MoeModel", &[]),
    ("Qwen3NextForCausalLM", &[]),
    ("Qwen3NextForCausalLMMTP", &[]),
    ("Qwen3NextMTP", &[]),
    ("Qwen3OmniDSparkModel", &[]),
    ("Qwen3OmniMoeTalkerForConditionalGeneration", &[]),
    ("Qwen3TTSForConditionalGeneration", &[]),
    ("Qwen3TTSTalkerForConditionalGeneration", &[]),
    ("Qwen3_5ForCausalLM", &[]),
    ("Qwen3_5ForCausalLMMTP", &[]),
    ("Qwen3_5MTP", &[]),
    ("Qwen3_5MoeForCausalLM", &[]),
    ("Qwen3_5MoeMTP", &[]),
    ("Qwen4ExpForCausalLM", &[]),
    ("Rnj1ForCausalLM", &[]),
    ("SDARForCausalLM", &[]),
    ("SDARMoeForCausalLM", &[]),
    ("SarvamMLAForCausalLM", &[]),
    ("SarvamMoEForCausalLM", &[]),
    ("SeedOssForCausalLM", &[]),
    ("SglangDSparkDraftModel", &[]),
    ("SmolLM3ForCausalLM", &[]),
    ("SolarForCausalLM", &[]),
    ("Spark2_5ForCausalLM", &[]),
    ("StableLmForCausalLM", &[]),
    ("Starcoder2ForCausalLM", &[]),
    ("Step1ForCausalLM", &[]),
    ("Step3TextForCausalLM", &[]),
    ("Step3p5ForCausalLM", &[]),
    ("Step3p5MTP", &[]),
    ("TeleChat2ForCausalLM", &[]),
    ("TeleChat3ForCausalLM", &[]),
    ("TeleFLMForCausalLM", &[]),
    ("TorchNativeLlamaForCausalLM", &[]),
    ("TorchNativePhi3ForCausalLM", &[]),
    ("VaultGemmaForCausalLM", &[]),
    ("VoxCPM2TalkerForConditionalGeneration", &[]),
    ("VoyageQwen3BidirectionalEmbedModel", &[]),
    ("XllmForCausalLM", &[]),
    ("XverseForCausalLM", &[]),
    ("XverseMoeForCausalLM", &[]),
    ("ZayaForCausalLM", &[]),
    // # Recurrent decoders
    ("FalconMambaForCausalLM", &[]),
    ("Mamba2ForCausalLM", &[]),
    ("MambaForCausalLM", &[]),
    // # Hybrid decoders
    ("BailingMoeV3ForCausalLM", &[]),
    ("BambaForCausalLM", &[]),
    ("ColBERTLfm2Model", &[]),
    ("FalconH1ForCausalLM", &[]),
    ("Glm5NextForCausalLM", &[]),
    ("Glm5NextForConditionalGenerationNextN", &[]),
    ("Glm5NextMTPModel", &[]),
    ("GraniteMoeHybridForCausalLM", &[]),
    ("InklingForCausalLM", &[]),
    ("InklingForConditionalGeneration", &[]),
    ("InklingForConditionalGenerationMTP", &[]),
    ("InklingMTPModel", &[]),
    ("InternS2MobiusMTP", &[]),
    ("JambaForCausalLM", &[]),
    ("JambaForSequenceClassification", &[]),
    ("K3DSparkModel", &[]),
    ("KimiK3LinearForCausalLM", &[]),
    ("KimiLinearForCausalLM", &[]),
    ("Lfm2BidirectionalModel", &[]),
    ("Lfm2ForCausalLM", &[]),
    ("Lfm2MoeForCausalLM", &[]),
    ("OlmoHybridForCausalLM", &[]),
    ("Qwen4ExpForCausalLMMTP", &[]),
    ("Qwen4ExpMTP", &[]),
    ("Zamba2ForCausalLM", &[]),
    // # Encoders
    ("BertForMaskedLM", &[]),
    ("BertForSequenceClassification", &[]),
    ("BertForTokenClassification", &[]),
    ("BertModel", &[]),
    ("BertSpladeSparseEmbeddingModel", &[]),
    ("BgeM3EmbeddingModel", &[]),
    ("CLIPModel", &[]),
    ("CLIPTextModel", &[]),
    ("CLIPTextModelWithProjection", &[]),
    ("CLIPVisionModel", &[]),
    ("CLIPVisionModelWithProjection", &[]),
    ("ColBERTJinaRobertaModel", &[]),
    ("ColBERTModernBertModel", &[]),
    ("Contriever", &[]),
    ("GteModel", &[]),
    ("GteNewForSequenceClassification", &[]),
    ("GteNewModel", &[]),
    ("HF_ColBERT", &[]),
    ("JinaForRanking", &[]),
    ("ModernBertForSequenceClassification", &[]),
    ("ModernBertForTokenClassification", &[]),
    ("ModernBertModel", &[]),
    ("NomicBertModel", &[]),
    ("PixtralVisionModel", &[]),
    ("RobertaForMaskedLM", &[]),
    ("RobertaForSequenceClassification", &[]),
    ("RobertaForTokenClassification", &[]),
    ("RobertaModel", &[]),
    ("SiglipModel", &[]),
    ("SiglipVisionModel", &[]),
    ("XLMRobertaForSequenceClassification", &[]),
    ("XLMRobertaForTokenClassification", &[]),
    ("XLMRobertaModel", &[]),
    // # Encoder-decoders
    ("CohereAsrForConditionalGeneration", &[]),
    ("MT5ForConditionalGeneration", &[]),
    ("NemotronParseForConditionalGeneration", &[]),
    ("T5EncoderModel", &[]),
    ("T5ForConditionalGeneration", &[]),
    ("WhisperForConditionalGeneration", &[]),
    // # Vision-language models
    ("AriaForConditionalGeneration", &[]),
    ("AuKForConditionalGeneration", &[]),
    ("AudioFlamingo3ForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/aura_omni/qwen3_vl.py>.
    ("AuraQwen3VLForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/bagel.py>.
    ("BagelForConditionalGeneration", &[]),
    ("BailingMM2NativeForConditionalGeneration", &[]),
    ("BailingMMNativeForConditionalGeneration", &[]),
    ("BailingMoeV3VLForConditionalGeneration", &[]),
    ("BeeForConditionalGeneration", &[]),
    ("Blip2ForConditionalGeneration", &[]),
    ("Cohere2VisionForConditionalGeneration", &[]),
    ("CohereCompassForConditionalGeneration", &[]),
    ("ColModernVBertForRetrieval", &[]),
    ("ColPaliForRetrieval", &[]),
    ("ColQwen3", &[]),
    ("ColQwen3_5", &[]),
    ("Cosmos3EdgeForConditionalGeneration", &[]),
    ("Cosmos3ForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/covo_audio/covo_audio_llm.py>.
    ("CovoAudioLLMModel", &[]),
    ("DeepseekOCR2ForCausalLM", &[]),
    ("DeepseekOCRForCausalLM", &[]),
    ("DeepseekV41ForCausalLM", &[]),
    ("DeepseekV4ForConditionalGeneration", &[]),
    ("DeepseekVL2ForCausalLM", &[]),
    ("DeepseekVLV2ForCausalLM", &[]),
    ("Dots3NoteForCausalLM", &[]),
    ("DotsOCRForCausalLM", &[]),
    ("DotsVLMForCausalLM", &[]),
    ("Eagle2_5_VLForConditionalGeneration", &[]),
    ("Emu3ForConditionalGeneration", &[]),
    ("Ernie4_5_VLMoeForConditionalGeneration", &[]),
    ("Exaone4_5_ForConditionalGeneration", &[]),
    ("FireRedASR2ForConditionalGeneration", &[]),
    ("FunASRForConditionalGeneration", &[]),
    ("FunAudioChatForConditionalGeneration", &[]),
    ("GLM4VForCausalLM", &[]),
    ("Gemma3ForConditionalGeneration", &[]),
    ("Gemma3nForConditionalGeneration", &[]),
    (
        "Gemma4UnifiedForConditionalGeneration",
        &[Implementation::encoder(
            "12B",
            matchers::gemma4_encoder,
            Some(encoder::serve_vision::<gemma4_unified::Encoder<Hbm>>),
            Some(encoder::serve_audio::<gemma4_unified::Encoder<Hbm>>),
        )],
    ),
    ("Glm4vForConditionalGeneration", &[]),
    ("Glm4vMoeForConditionalGeneration", &[]),
    ("Glm5NextForConditionalGeneration", &[]),
    ("GlmAsrForConditionalGeneration", &[]),
    ("GlmImageForConditionalGeneration", &[]),
    ("GlmOcrForConditionalGeneration", &[]),
    ("Granite4VisionForConditionalGeneration", &[]),
    ("GraniteSpeechForConditionalGeneration", &[]),
    ("GraniteSpeechPlusForConditionalGeneration", &[]),
    ("H2OVLChatModel", &[]),
    ("HCXVisionV2ForCausalLM", &[]),
    ("HfMoondream", &[]),
    ("HunYuanVLForConditionalGeneration", &[]),
    ("HunyuanImage3ForCausalMM", &[]),
    ("Idefics3ForConditionalGeneration", &[]),
    ("InternS1ForConditionalGeneration", &[]),
    ("InternS1ProForConditionalGeneration", &[]),
    ("InternS2MobiusForConditionalGeneration", &[]),
    ("InternS2PreviewForConditionalGeneration", &[]),
    ("InternVLChatModel", &[]),
    ("InternVLForConditionalGeneration", &[]),
    ("IsaacForConditionalGeneration", &[]),
    ("JetVLMForConditionalGeneration", &[]),
    ("JinaVLForRanking", &[]),
    ("KananaVForConditionalGeneration", &[]),
    ("KeyeForConditionalGeneration", &[]),
    ("KeyeVL1_5ForConditionalGeneration", &[]),
    ("KimiK25ForConditionalGeneration", &[]),
    ("KimiK3ForConditionalGeneration", &[]),
    ("KimiVLForConditionalGeneration", &[]),
    ("Lfm2VlForConditionalGeneration", &[]),
    ("LightOnOCRForConditionalGeneration", &[]),
    ("Llama4ForConditionalGeneration", &[]),
    ("LlamaNemotronVLForSequenceClassification", &[]),
    // Source: <https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/nemotron_vl.py>.
    ("LlamaNemotronVLModel", &[]),
    ("Llama_Nemotron_Nano_VL", &[]),
    ("LlavaForConditionalGeneration", &[]),
    ("LlavaLlamaForCausalLM", &[]),
    ("LlavaMistralForCausalLM", &[]),
    ("LlavaNextForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/llava_next_video.py>.
    ("LlavaNextVideoForConditionalGeneration", &[]),
    ("LlavaOnevision2ForConditionalGeneration", &[]),
    ("LlavaOnevisionForConditionalGeneration", &[]),
    ("LlavaQwenForCausalLM", &[]),
    ("LlavaVidForCausalLM", &[]),
    ("LocateAnythingForConditionalGeneration", &[]),
    ("MammothModa2ARForConditionalGeneration", &[]),
    ("MammothModa2Qwen3ARForConditionalGeneration", &[]),
    ("MiDashengLMModel", &[]),
    ("MiMoV2ASRForCausalLM", &[]),
    ("MiMoV2OmniForCausalLM", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/ming_flash_omni/ming_flash_omni_thinker.py>.
    // Modality masks also reach the language body's experts, after input embedding fusion.
    ("MingFlashOmniThinkerForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/ming_image/model.py>.
    ("MingImageForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/minicpmo.py>.
    ("MiniCPMO", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_llm.py>.
    ("MiniCPMO45OmniLLMForConditionalGeneration", &[]),
    ("MiniCPMV", &[]),
    ("MiniCPMV4_6ForConditionalGeneration", &[]),
    ("MiniMaxM3SparseForConditionalGeneration", &[]),
    ("Mistral3ForConditionalGeneration", &[]),
    // Cross attention keeps immutable encoder memory and independently gated, masked residuals.
    // Source: <https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/models/mllama.py#L563>.
    ("MllamaForConditionalGeneration", &[]),
    ("Molmo2ForConditionalGeneration", &[]),
    ("MolmoForCausalLM", &[]),
    ("Moondream3ForCausalLM", &[]),
    ("MoonshotKimiaForCausalLM", &[]),
    ("MossAudioModel", &[]),
    ("MossTranscribeDiarizeForConditionalGeneration", &[]),
    ("MossVLForConditionalGeneration", &[]),
    ("MultiModalityCausalLM", &[]),
    ("MuseGlimmerForConditionalGeneration", &[]),
    ("NVILAForConditionalGeneration", &[]),
    ("NVILALiteForConditionalGeneration", &[]),
    ("NVLM_D", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/audex/audex_omni.py>.
    ("NemotronDenseAudexForConditionalGeneration", &[]),
    ("NemotronHAudexForConditionalGeneration", &[]),
    ("NemotronH_Nano_Omni_Reasoning_V3", &[]),
    ("NemotronH_Nano_VL_V2", &[]),
    ("NemotronH_Omni_Reasoning_V3", &[]),
    ("NemotronH_Super_Omni_Reasoning_V3", &[]),
    ("NemotronVoiceChatThinkerForConditionalGeneration", &[]),
    ("OmniBagelForConditionalGeneration", &[]),
    ("OpenCUAForConditionalGeneration", &[]),
    ("OpenPanguVLForConditionalGeneration", &[]),
    ("OpenVLAForActionPrediction", &[]),
    ("OpsColQwen3Model", &[]),
    ("Ovis", &[]),
    ("Ovis2_5", &[]),
    ("Ovis2_6ForCausalLM", &[]),
    ("Ovis2_6_MoeForCausalLM", &[]),
    ("POINTSV15ChatModel", &[]),
    ("PaddleOCRVLForConditionalGeneration", &[]),
    ("PaliGemmaForConditionalGeneration", &[]),
    ("Phi3VForCausalLM", &[]),
    ("Phi4ForCausalLMV", &[]),
    ("Phi4MMForCausalLM", &[]),
    ("PixtralForConditionalGeneration", &[]),
    ("QianfanOCRForConditionalGeneration", &[]),
    ("Qwen2AudioForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/qwen2_vl.py>.
    ("Qwen2VLForConditionalGeneration", &[]),
    ("Qwen2_5OmniForConditionalGeneration", &[]),
    ("Qwen2_5OmniModel", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni_thinker.py>.
    ("Qwen2_5OmniThinkerModel", &[]),
    ("Qwen2_5_VLForConditionalGeneration", &[]),
    ("Qwen3ASRForConditionalGeneration", &[]),
    ("Qwen3ASRForcedAlignerForTokenClassification", &[]),
    ("Qwen3ASRRealtimeGeneration", &[]),
    ("Qwen3OmniMoeForConditionalGeneration", &[]),
    ("Qwen3OmniMoeThinkerForConditionalGeneration", &[]),
    ("Qwen3VLForConditionalGeneration", &[]),
    ("Qwen3VLMoeForConditionalGeneration", &[]),
    ("Qwen3VLNemotronEmbedModel", &[]),
    ("Qwen3_5ForConditionalGeneration", &[]),
    ("Qwen3_5MoeForConditionalGeneration", &[]),
    ("Qwen4ExpForConditionalGeneration", &[]),
    ("RForConditionalGeneration", &[]),
    ("Sarashina2VisionForCausalLM", &[]),
    ("SkyworkR1VChatModel", &[]),
    ("SmolVLMForConditionalGeneration", &[]),
    ("Step3VLForConditionalGeneration", &[]),
    ("Step3p7ForConditionalGeneration", &[]),
    ("StepAudio2ThinkerForConditionalGeneration", &[]),
    ("StepVLForConditionalGeneration", &[]),
    ("UltravoxModel", &[]),
    ("UnlimitedOCRForCausalLM", &[]),
    ("VibeVoiceAsrForConditionalGeneration", &[]),
    ("VoxtralForConditionalGeneration", &[]),
    ("VoxtralRealtimeGeneration", &[]),
    ("YiVLForCausalLM", &[]),
    // # Diffusion
    ("AnimaPipeline", &[]),
    ("AuKPipeline", &[]),
    ("AudexCode2Wav", &[]),
    ("AudexXCodec1", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/audio8_tts/audio8_tts_codec_decoder.py>.
    ("Audio8TTSCodecDecoder", &[]),
    ("AutoencoderKL", &[]),
    // Unsized posterior composition; latent normalization is chosen by its children.
    ("AutoencoderKLFlux2", &[]),
    // Unsized posterior composition; the alias does not specify temporal kernels.
    ("AutoencoderKLQwenImage", &[]),
    // Unsized posterior composition; the alias does not specify temporal kernels.
    ("AutoencoderKLWan", &[]),
    ("BagelPipeline", &[]),
    ("BooguImagePipeline", &[]),
    ("BooguImageTurboPipeline", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/breeze_tts_2/code2wav.py>.
    ("BreezeCode2Wav", &[]),
    ("CausalWanTransformer3DModel", &[]),
    ("Cosmos3ActionPipeline", &[]),
    ("Cosmos3OmniDiffusersPipeline", &[]),
    ("Cosmos3OmniPipeline", &[]),
    ("Cosmos3SoundPipeline", &[]),
    ("Cosmos3TreePipeline", &[]),
    ("Cosmos3VisualPipeline", &[]),
    ("CosyVoice3Model", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/covo_audio/covo_audio_code2wav.py>.
    ("CovoAudioCode2WavModel", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/covo_audio/covo_audio.py>.
    ("CovoAudioForCausalLM", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/covo_audio/covo_audio.py>.
    ("CovoAudioForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/covo_audio/covo_audio.py>.
    ("CovoAudioModel", &[]),
    ("DiTPipeline", &[]),
    // Video and actions have separate solver histories and output decoding within one chunk trajectory.
    ("DreamZeroPipeline", &[]),
    ("ErnieImagePipeline", &[]),
    ("FishSpeechDACDecoder", &[]),
    ("Flux2KleinPipeline", &[]),
    ("Flux2Pipeline", &[]),
    ("Flux2Transformer2DModel", &[]),
    ("FluxDMD2Pipeline", &[]),
    ("FluxKontextPipeline", &[]),
    ("FluxPipeline", &[]),
    ("FluxTransformer2DModel", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/glm_tts/glm_tts.py>.
    ("GLMTTSForConditionalGeneration", &[]),
    ("GlmImagePipeline", &[]),
    ("Gr00tN1d7", &[]),
    ("Gr00tN1d7Pipeline", &[]),
    ("HeliosPipeline", &[]),
    ("HeliosPyramidPipeline", &[]),
    ("HeliosTransformer3DModel", &[]),
    ("HiDreamImagePipeline", &[]),
    // The encoder packs text and reference-image features; the predictor returns only generation positions.
    ("HiDreamO1ImagePipeline", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/higgs_audio_v2/higgs_audio_v2_code2wav.py>.
    ("HiggsAudioV2Code2WavForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/higgs_audio_v3/higgs_audio_v3_code2wav.py>.
    ("HiggsAudioV3Code2WavForConditionalGeneration", &[]),
    ("Hunyuan3D2DiT", &[]),
    // AR planning selects image geometry before the separately callable image trajectory.
    ("HunyuanImage3Pipeline", &[]),
    ("HunyuanVideo15ImageToVideoPipeline", &[]),
    ("HunyuanVideo15Pipeline", &[]),
    ("HunyuanVideoTransformer3DModel", &[]),
    ("IndexTTS25S2MelDecoder", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/indextts2/indextts2_s2mel_decoder.py>.
    // Semantic embedding/length regulation prepares conditioning; velocity and vocoding follow.
    ("IndexTTS2S2MelDecoder", &[]),
    ("InternVLAA1", &[]),
    ("InternVLAA1Pipeline", &[]),
    ("Krea2Pipeline", &[]),
    ("LTX2DistilledOneStagePipeline", &[]),
    ("LTX2DistilledPipeline", &[]),
    ("LTX2DistilledTwoStagePipeline", &[]),
    ("LTX2I2VDMD2Pipeline", &[]),
    ("LTX2Pipeline", &[]),
    ("LTX2T2VDMD2Pipeline", &[]),
    ("LTX2TwoStagePipeline", &[]),
    ("LTX2VideoTransformer3DModel", &[]),
    // Understanding and generation have distinct readouts of shared model parameters.
    ("LancePipeline", &[]),
    ("LingBotVideoPipeline", &[]),
    // Chunk prediction reads the clean prefix; the commit function writes the completed chunk's KV.
    // The caller owns session resets, chunk boundaries and independently indexed decoder histories.
    ("LingBotWorldCausalDMDPipeline", &[]),
    ("LongCatImageEditPipeline", &[]),
    ("LongCatImagePipeline", &[]),
    ("LongCatImageTransformer2DModel", &[]),
    ("LongCatVideoAvatarPipeline", &[]),
    ("Magi2Pipeline", &[]),
    ("MammothModa2DiTPipeline", &[]),
    ("MammothModa2ForConditionalGeneration", &[]),
    ("Mammothmoda2Model", &[]),
    ("MiMoAudioModel", &[]),
    ("MiMoAudioToken2WavModel", &[]),
    ("MingAudioVAEModel", &[]),
    ("MingFlashOmniForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/ming_flash_omni/ming_flash_omni_talker.py>.
    ("MingFlashOmniTalkerForConditionalGeneration", &[]),
    ("MingImageDiffusionPipeline", &[]),
    ("MingImagePipeline", &[]),
    ("MingTTSForConditionalGeneration", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/minicpmo_4_5/batched_token2wav.py>.
    ("MiniCPMO45Code2Wav", &[]),
    ("MiniCPMO45OmniForConditionalGeneration", &[]),
    (
        "MiniMaxH3Pipeline",
        &[Implementation::diffusion(
            minimax_h3::Pipeline::SIZE,
            minimax_h3::Pipeline::match_checkpoint,
            minimax_h3::Pipeline::CHIPS,
            |source| minimax_h3::Inputs::read(source).map(drop),
        )],
    ),
    ("MiniMaxMusic3AcousticForConditionalGeneration", &[]),
    ("MossTTSCodecDecoder", &[]),
    ("NemotronVoiceChatCode2Wav", &[]),
    ("NextStep11Pipeline", &[]),
    ("OmniGen2Pipeline", &[]),
    ("OmniVoice", &[]),
    ("OmniVoiceDecoder", &[]),
    ("OmniVoiceGenerator", &[]),
    ("OmniVoiceModel", &[]),
    ("OmniVoicePipeline", &[]),
    ("OvisImagePipeline", &[]),
    ("PersonaPlexCode2Wav", &[]),
    ("Pi05ForActionPrediction", &[]),
    ("Pi05Pipeline", &[]),
    ("Pi0ForActionPrediction", &[]),
    ("Pi0Pipeline", &[]),
    ("Qwen2_5OmniDenoiser", &[]),
    ("Qwen2_5OmniPipeline", &[]),
    ("Qwen2_5OmniToken2WavBigVGANModel", &[]),
    ("Qwen2_5OmniToken2WavDiTModel", &[]),
    ("Qwen2_5OmniToken2WavModel", &[]),
    // Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/qwen3_omni/qwen3_omni_code2wav.py>.
    ("Qwen3OmniMoeCode2Wav", &[]),
    ("Qwen3OmniPipeline", &[]),
    ("Qwen3TTSCode2Wav", &[]),
    ("QwenImage21Transformer2DModel", &[]),
    ("QwenImageDMD2Pipeline", &[]),
    ("QwenImageEditPipeline", &[]),
    ("QwenImageEditPlusPipeline", &[]),
    ("QwenImageLayeredPipeline", &[]),
    ("QwenImagePipeline", &[]),
    ("QwenImageTransformer2DModel", &[]),
    ("SD3Transformer2DModel", &[]),
    ("SDXLUNet2DConditionModel", &[]),
    ("SanaImageToVideoPipeline", &[]),
    ("SanaTransformer2DModel", &[]),
    ("SanaVideoPipeline", &[]),
    // The clean first-frame latent is a condition restored by each numerical update.
    ("SanaWmPipeline", &[]),
    // Pixel reconstruction replaces VAE decoding; AR thinking and image denoising share model parameters.
    ("SenseNovaU1Pipeline", &[]),
    ("StableAudioPipeline", &[]),
    ("StableDiffusion3Pipeline", &[]),
    ("StableDiffusionXLPipeline", &[]),
    ("StepAudio2ForCausalLM", &[]),
    ("StepAudio2ForConditionalGeneration", &[]),
    ("StepAudio2Token2WavForConditionalGeneration", &[]),
    ("StepAudio2Token2WavModel", &[]),
    // Diffusers image transformer; configuration selects the supported function.
    ("Transformer2DModel", &[]),
    ("DiTTransformer2DModel", &[]),
    ("VoxtralTTSAudioGeneration", &[]),
    ("VoxtralTTSAudioTokenizer", &[]),
    ("VoxtralTTSForConditionalGeneration", &[]),
    ("WanAudioModel", &[]),
    ("WanDMDPipeline", &[]),
    ("WanI2VDMD2Pipeline", &[]),
    ("WanImageToVideoPipeline", &[]),
    ("WanModel", &[]),
    ("WanPipeline", &[]),
    ("WanS2VPipeline", &[]),
    ("WanT2VDMD2Pipeline", &[]),
    ("WanTransformer3DModel", &[]),
    ("WanVACEPipeline", &[]),
    ("WanVACETransformer3DModel", &[]),
    ("ZImagePipeline", &[]),
    ("ZImageTransformer2DModel", &[]),
];

/// Checks that an implementation serves a checkpoint, from its config and tensor names, and returns
/// the prefix its tensors are read under.
type Matcher = fn(&Checkpoint) -> Result<&'static str, LoadError>;

/// A type that implements an architecture at one size, the checkpoints it serves, and the entry
/// that builds it.
#[derive(Debug)]
pub(crate) struct Implementation {
    size: &'static str,
    match_checkpoint: Matcher,
    entry: Entry,
}

#[derive(Debug)]
enum Entry {
    Decoder {
        chips: usize,
        adapters: usize,
        serve: fn(Tiling, Checkpoint, &'static str, Option<Quantization>) -> Box<dyn ErasedDecoder>,
    },
    Encoder {
        chips: usize,
        vision: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<encoder::Image>>>,
        audio: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<encoder::Clip>>>,
    },
    Diffusion {
        chips: usize,
        check: fn(&Checkpoint) -> Result<(), LoadError>,
    },
}

impl Implementation {
    /// The decoder implementation for canonical HBM type `D`.
    const fn of<D>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        D: Transfer<In<Hbm> = D> + decoder::Model + 'static,
        D::In<Storage>: Load,
        D::In<Delta>: Load,
        D::In<Host>: Send + Sync + 'static,
    {
        Self::tiled::<D, D>(size, match_checkpoint)
    }

    /// The decoder implementation backed by `A` under adaptive tiling and `F` under fixed tiling.
    const fn tiled<A, F>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        A: Transfer<In<Hbm> = A> + decoder::Model + 'static,
        A::In<Storage>: Load,
        A::In<Delta>: Load,
        A::In<Host>: Send + Sync + 'static,
        F: Transfer<In<Hbm> = F> + decoder::Model + 'static,
        F::In<Storage>: Load,
        F::In<Delta>: Load,
        F::In<Host>: Send + Sync + 'static,
    {
        const {
            assert!(A::ADAPTERS == F::ADAPTERS);
            assert!(A::CHIPS == F::CHIPS);
        }
        Self {
            size,
            match_checkpoint,
            entry: Entry::Decoder {
                chips: A::CHIPS,
                adapters: A::ADAPTERS,
                serve: |tiling, checkpoint, scope, quantization| match tiling {
                    Tiling::Adaptive => {
                        decoder::serve::<A>(tiling, checkpoint, scope, quantization)
                    }
                    Tiling::Fixed => decoder::serve::<F>(tiling, checkpoint, scope, quantization),
                },
            },
        }
    }

    /// A media encoder implementation for the modalities `vision` and `audio` provide.
    const fn encoder(
        size: &'static str,
        match_checkpoint: Matcher,
        vision: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<encoder::Image>>>,
        audio: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<encoder::Clip>>>,
    ) -> Self {
        Self {
            size,
            match_checkpoint,
            entry: Entry::Encoder {
                chips: encoder::CHIPS,
                vision,
                audio,
            },
        }
    }

    /// A diffusion pipeline on `chips` chips whose component documents `check` validates.
    const fn diffusion(
        size: &'static str,
        match_checkpoint: Matcher,
        chips: usize,
        check: fn(&Checkpoint) -> Result<(), LoadError>,
    ) -> Self {
        Self {
            size,
            match_checkpoint,
            entry: Entry::Diffusion { chips, check },
        }
    }

    /// The first of `names` that `ARCHITECTURES` lists, as it spells it, with its implementations;
    /// refuses names it lists none of as invalid, and a first listed one without any as unsupported.
    fn listed(names: &[&str]) -> Result<(&'static str, &'static [Self]), LoadError> {
        let row = (names.iter())
            .find_map(|&name| ARCHITECTURES.iter().find(|&&(listed, _)| listed == name));
        match row {
            Some(&(name, [])) => Err(LoadError::Unsupported {
                name: name.into(),
                reason: "no model type is implemented".into(),
            }),
            Some(&(listed, implementations)) => Ok((listed, implementations)),
            None => Err(LoadError::InvalidData {
                name: names.join(", "),
                reason: "unknown architecture".into(),
            }),
        }
    }

    /// Select the decoder implementation among `implementations` that serves `source`.
    pub(crate) fn choose_decoder(
        name: &str,
        implementations: &'static [Self],
        source: &Checkpoint,
    ) -> Result<(&'static Self, &'static str), LoadError> {
        let decoders: Vec<&'static Self> = implementations
            .iter()
            .filter(|entry| matches!(entry.entry, Entry::Decoder { .. }))
            .collect();
        if decoders.is_empty() {
            let (kind, reason) = if implementations
                .iter()
                .any(|entry| matches!(entry.entry, Entry::Diffusion { .. }))
            {
                ("pipeline", "a pipeline loads through its family")
            } else {
                (
                    "encoder",
                    "a media encoder loads alone; use Vision or Audio",
                )
            };
            return Err(LoadError::Unsupported {
                name: kind.into(),
                reason: reason.into(),
            });
        }
        Self::choose_from(name, &decoders, source)
    }

    /// Select the media encoder implementation among `implementations` that serves `source`.
    pub(crate) fn choose_encoder(
        name: &str,
        implementations: &'static [Self],
        source: &Checkpoint,
    ) -> Result<(&'static Self, &'static str), LoadError> {
        let encoders: Vec<&'static Self> = implementations
            .iter()
            .filter(|entry| matches!(entry.entry, Entry::Encoder { .. }))
            .collect();
        if encoders.is_empty() {
            return Err(LoadError::Unsupported {
                name: "encoder".into(),
                reason: "this architecture holds no media encoder that loads alone".into(),
            });
        }
        Self::choose_from(name, &encoders, source)
    }

    /// Select the diffusion pipeline implementation among `implementations` that serves `source`.
    pub(crate) fn choose_diffusion(
        name: &str,
        implementations: &'static [Self],
        source: &Checkpoint,
    ) -> Result<&'static Self, LoadError> {
        let pipelines: Vec<&'static Self> = implementations
            .iter()
            .filter(|entry| matches!(entry.entry, Entry::Diffusion { .. }))
            .collect();
        if pipelines.is_empty() {
            return Err(LoadError::Unsupported {
                name: "pipeline".into(),
                reason: "this architecture is not a diffusion pipeline".into(),
            });
        }
        Self::choose_from(name, &pipelines, source).map(|(chosen, _)| chosen)
    }

    fn choose_from(
        name: &str,
        candidates: &[&'static Self],
        source: &Checkpoint,
    ) -> Result<(&'static Self, &'static str), LoadError> {
        let (mut served, mut refused) = (Vec::new(), Vec::new());
        for &implementation in candidates {
            match (implementation.match_checkpoint)(source) {
                Ok(scope) => served.push((implementation, scope)),
                Err(refusal) => refused.push(refusal),
            }
        }
        let invalid = |reason: String| LoadError::InvalidData {
            name: name.into(),
            reason,
        };
        let joined = |parts: Vec<String>| parts.join("; ");
        match served.as_slice() {
            &[(implementation, scope)] => Ok((implementation, scope)),
            [] if refused.len() == 1 => Err(refused.remove(0)),
            [] => Err(invalid(format!(
                "no implementation serves the checkpoint: {}",
                joined(refused.iter().map(ToString::to_string).collect())
            ))),
            _ => Err(invalid(format!(
                "implementations of sizes {} all serve the checkpoint",
                joined(
                    served
                        .iter()
                        .map(|(chosen, _)| chosen.size.into())
                        .collect()
                )
            ))),
        }
    }

    pub(crate) fn serve_decoder(
        &self,
        tiling: Tiling,
        checkpoint: Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Box<dyn ErasedDecoder> {
        match self.entry {
            Entry::Decoder { serve, .. } => serve(tiling, checkpoint, scope, quantization),
            _ => unreachable!("choose_decoder selects a decoder implementation"),
        }
    }

    pub(crate) fn serve_vision(
        &self,
        checkpoint: Checkpoint,
        scope: &'static str,
    ) -> Option<Box<dyn ErasedEncoder<encoder::Image>>> {
        match self.entry {
            Entry::Encoder { vision, .. } => vision.map(|serve| serve(checkpoint, scope)),
            _ => unreachable!("choose_encoder selects an encoder implementation"),
        }
    }

    pub(crate) fn serve_audio(
        &self,
        checkpoint: Checkpoint,
        scope: &'static str,
    ) -> Option<Box<dyn ErasedEncoder<encoder::Clip>>> {
        match self.entry {
            Entry::Encoder { audio, .. } => audio.map(|serve| serve(checkpoint, scope)),
            _ => unreachable!("choose_encoder selects an encoder implementation"),
        }
    }

    /// Validate a pipeline's component documents before any weight is read.
    pub(crate) fn check(&self, source: &Checkpoint) -> Result<(), LoadError> {
        match self.entry {
            Entry::Diffusion { check, .. } => check(source),
            Entry::Decoder { .. } | Entry::Encoder { .. } => Ok(()),
        }
    }

    /// The chip count of this implementation; it is not a global parallelism choice.
    pub(crate) fn chips(&self) -> usize {
        match self.entry {
            Entry::Decoder { chips, .. }
            | Entry::Encoder { chips, .. }
            | Entry::Diffusion { chips, .. } => chips,
        }
    }

    /// The size, as the hub spells it.
    pub(crate) fn size(&self) -> &'static str {
        self.size
    }

    /// Adapters a call of the decoder runs at most: none when its projections take none.
    pub(crate) fn adapters(&self) -> usize {
        match self.entry {
            Entry::Decoder { adapters, .. } => adapters,
            Entry::Encoder { .. } | Entry::Diffusion { .. } => 0,
        }
    }
}

mod matchers {
    use std::io;

    use crate::checkpoint::config::{
        Family,
        decoder::{self, Required},
        kinds,
    };
    use crate::checkpoint::{Checkpoint, LoadError};
    use furiosa_opt_kernels::models::decoder::{form, llama};
    use furiosa_opt_kernels::tensor::quant::nvfp4::W4A16;

    /// The prefix of a decoder's base model in a checkpoint of a class with a head: Hugging Face's
    /// `base_model_prefix`.
    const PREFIX: &str = "model";

    /// Matches a decoder with a head, stored from the checkpoint's root.
    pub(super) fn root<G: Family, P: Required>(
        source: &Checkpoint,
    ) -> Result<&'static str, LoadError> {
        check::<G>(source.config())?;
        decoder::admits::<P>(source).map(|()| "")
    }

    /// Matches a base model, stored from the checkpoint's root or under `PREFIX`, never both.
    pub(super) fn base<G: Family, P: Required>(
        source: &Checkpoint,
    ) -> Result<&'static str, LoadError> {
        check::<G>(source.config())?;
        decoder::admits::<P>(source)?;
        let names = source.names();
        let holds = |name: &str| names.iter().any(|stored| stored == name);
        match (
            holds("embed_tokens.weight"),
            holds("model.embed_tokens.weight"),
        ) {
            (true, true) => Err(LoadError::InvalidData {
                name: "embed_tokens.weight".into(),
                reason: format!("the checkpoint holds a base model at its root and under {PREFIX}"),
            }),
            (false, true) => Ok(PREFIX),
            _ => Ok(""),
        }
    }

    pub(super) fn qwen3_fp8(source: &Checkpoint) -> Result<&'static str, LoadError> {
        check::<kinds::decoder::qwen3::fp8::Config>(source.config()).map(|()| "")
    }

    pub(super) fn llama_fp8(source: &Checkpoint) -> Result<&'static str, LoadError> {
        root::<llama::fp8::Size, form::TokenScaled>(source)
    }

    pub(super) fn llama_nvfp4(source: &Checkpoint) -> Result<&'static str, LoadError> {
        root::<llama::nvfp4::Size, form::Nvfp4BlockScaled<W4A16>>(source)
    }

    pub(super) fn gemma4_encoder(source: &Checkpoint) -> Result<&'static str, LoadError> {
        if source.quantization().is_some() {
            return Err(LoadError::Unsupported {
                name: "quantization".into(),
                reason: "the media encoder's projections stay BF16".into(),
            });
        }
        kinds::vision_language::gemma4_unified::parse_config(source.config())
            .map(|()| PREFIX)
            .map_err(refusal)
    }

    fn check<G: Family>(config: &serde_json::Value) -> Result<(), LoadError> {
        G::parse(config).map(drop).map_err(refusal)
    }

    fn refusal(error: io::Error) -> LoadError {
        let (name, reason) = ("config.json".into(), error.to_string());
        match error.kind() {
            io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
            _ => LoadError::InvalidData { name, reason },
        }
    }
}

/// Resolve the registry architecture and implementations for `checkpoint`, using `override_arch`
/// when provided or the config's `architectures` followed by `_class_name`.
pub(crate) fn resolve_architecture(
    checkpoint: &Checkpoint,
    override_arch: Option<&'static str>,
) -> Result<(&'static str, &'static [Implementation]), LoadError> {
    if let Some(name) = override_arch {
        return Implementation::listed(&[name]);
    }
    let config = checkpoint.config();
    let names: Vec<&str> = config["architectures"]
        .as_array()
        .into_iter()
        .flatten()
        .chain([&config["_class_name"]])
        .filter_map(Value::as_str)
        .collect();
    if names.is_empty() {
        return Err(LoadError::InvalidData {
            name: "config.json:architectures".into(),
            reason: "the config names no architecture".into(),
        });
    }
    Implementation::listed(&names)
}

/// Validate that `name` is a supported registry architecture and return its canonical spelling.
pub(crate) fn listed_architecture(name: &str) -> Result<&'static str, LoadError> {
    Implementation::listed(&[name]).map(|(listed, _)| listed)
}

/// Parse a positive chip count, refusing zero as invalid data.
pub(crate) fn non_zero_chips(chips: usize) -> Result<NonZeroUsize, LoadError> {
    NonZeroUsize::new(chips).ok_or_else(|| LoadError::InvalidData {
        name: "chips".into(),
        reason: "a model loads onto at least one chip".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::{ARCHITECTURES, Implementation, Tiling, matchers};
    use crate::Storage;
    use crate::checkpoint::{
        Checkpoint, Granularity, LeafOp, Load, LoadError, Loader, PatchOp, Path, Transfer,
    };
    use crate::model::decoder::{self, Decoder, Limits, Model, Output, Plan, Rows};
    use crate::model::encoder::{self, Audio, Vision};
    use furiosa_opt_kernels::models::decoder::{form, qwen3};
    use furiosa_opt_kernels::tensor::memory::Memory;
    use furiosa_opt_std::prelude::{Broadcast, Device, HbmBuffer, m};
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::io;

    /// A decoder that serves the checkpoints whose config's `size` is its size or `every`: a
    /// hidden-row decoder when large, a token decoder when small.
    struct Fixture<const LARGE: bool>;

    const fn fixture_size<const LARGE: bool>() -> &'static str {
        if LARGE { "large" } else { "small" }
    }

    fn match_fixture<const LARGE: bool>(source: &Checkpoint) -> Result<&'static str, LoadError> {
        let expected = fixture_size::<LARGE>();
        match source.config()["size"].as_str() {
            Some(size) if size == expected || size == "every" => Ok(""),
            _ => Err(LoadError::InvalidData {
                name: "config.json:size".into(),
                reason: format!("not {expected}"),
            }),
        }
    }

    impl<const LARGE: bool> Load for Fixture<LARGE> {
        fn load(_: &mut Loader<'_>) -> Result<Self, LoadError> {
            Ok(Self)
        }
    }

    impl<const LARGE: bool> Transfer for Fixture<LARGE> {
        type In<X: Memory> = Self;

        fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
            _: &'a Self,
            _: &mut O,
            _: &mut Path,
        ) -> Result<Self, LoadError> {
            Ok(Self)
        }

        fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
            _: &mut Self,
            _: &'a Self,
            _: &mut O,
            _: &mut Path,
        ) -> Result<(), LoadError> {
            Ok(())
        }
    }

    impl<const LARGE: bool> Model for Fixture<LARGE> {
        const OUTPUT: Output = if LARGE {
            Output::Hidden
        } else {
            Output::Tokens
        };
        const CHIPS: usize = 2;
        type Output = Rows<i32, m![1]>;
        type Layers = ();
        type Adapter = std::convert::Infallible;

        fn limits(_: Tiling) -> Limits {
            unreachable!("a registry test calls no decoder")
        }

        fn layers(_: &[HbmBuffer]) -> io::Result<()> {
            Ok(())
        }

        async fn call(
            &self,
            _: &mut Device,
            (): &mut (),
            _: Plan<'_, Self::Adapter>,
            _: Tiling,
        ) -> io::Result<Self::Output> {
            unreachable!("a registry test calls no decoder")
        }
    }

    /// The implementations of a name: a small decoder and a large one.
    const SIZES: &[Implementation] = &[
        Implementation::of::<Fixture<false>>(fixture_size::<false>(), match_fixture::<false>),
        Implementation::of::<Fixture<true>>(fixture_size::<true>(), match_fixture::<true>),
    ];

    /// Every name is listed once, and parses to its row: one with implementations to them, a
    /// refused one as unsupported, by its name.
    #[test]
    fn lists_every_name_once_by_its_kind() {
        let names: HashSet<_> = ARCHITECTURES.iter().map(|(name, _)| name).collect();
        assert_eq!((names.len(), ARCHITECTURES.len()), (671, 671));
        for &(name, implementations) in ARCHITECTURES {
            match (implementations, Implementation::listed(&[name])) {
                ([], Err(refusal @ LoadError::Unsupported { .. })) => {
                    let reason = format!("{name}: unsupported, no model type is implemented");
                    assert_eq!(refusal.to_string(), reason)
                }
                ([_, ..], Ok((listed, found))) => {
                    assert_eq!((listed, found.len()), (name, implementations.len()))
                }
                (_, parsed) => panic!("{name}: {parsed:?}"),
            }
        }
    }

    /// A name the list does not hold is `InvalidData`, by its name.
    #[test]
    fn refuses_unknown_names_as_invalid() {
        for name in ["UnknownModel", "", "qwen3forcausallm"] {
            let parsed = Implementation::listed(&[name]);
            assert!(
                matches!(&parsed, Err(LoadError::InvalidData { name: refused, reason })
                    if refused == name && reason == "unknown architecture"),
                "{name}: {parsed:?}"
            );
        }
    }

    /// The one implementation that matches the checkpoint's config is chosen and builds its
    /// stateless decoder; a config none serves is refused with each one's refusal, or a lone one's
    /// own, and one that several serve is refused.
    #[test]
    fn chooses_the_one_implementation_that_serves_the_config() {
        let empty = tempfile::tempdir().unwrap();
        let source = |size: &str| {
            let config = Some(serde_json::json!({ "size": size }));
            Checkpoint::new(empty.path(), config).unwrap()
        };
        let large = source("large");
        let (chosen, scope) = Implementation::choose_decoder("Causal", SIZES, &large).unwrap();
        assert_eq!((chosen.size(), scope), ("large", ""));
        assert_eq!(
            chosen
                .serve_decoder(Tiling::Adaptive, large.clone(), scope, None)
                .output(),
            Output::Hidden
        );
        let refusal = |implementations, size| {
            let chosen = Implementation::choose_decoder("Causal", implementations, &source(size));
            match chosen {
                Err(LoadError::InvalidData { name, reason }) => (name, reason),
                other => panic!("{size}: {:?}", other.map(|(entry, _)| entry.size())),
            }
        };
        let unserved = concat!(
            "no implementation serves the checkpoint: ",
            "config.json:size: not small; config.json:size: not large",
        );
        assert_eq!(refusal(SIZES, "huge"), ("Causal".into(), unserved.into()));
        let several = "implementations of sizes small; large all serve the checkpoint";
        assert_eq!(refusal(SIZES, "every"), ("Causal".into(), several.into()));
        let lone = refusal(&SIZES[..1], "huge");
        assert_eq!(lone, ("config.json:size".into(), "not small".into()));
    }

    /// Selecting a decoder, media encoder, or pipeline matches only entries of that kind and
    /// refuses entries of another kind as unsupported.
    #[test]
    fn chooses_by_entry_kind() {
        let empty = tempfile::tempdir().unwrap();
        let config = serde_json::json!({
            "model_type": "gemma4_unified",
            "text_config": {"hidden_size": 3840},
            "vision_config": {
                "mm_embed_dim": 3840, "mm_posemb_size": 1120, "patch_size": 16,
                "pooling_kernel_size": 3, "rms_norm_eps": 1e-6,
            },
            "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
        });
        let media = Checkpoint::new(empty.path(), Some(config)).unwrap();
        let (name, encoders) =
            Implementation::listed(&["Gemma4UnifiedForConditionalGeneration"]).unwrap();
        let (chosen, scope) = Implementation::choose_encoder(name, encoders, &media).unwrap();
        assert_eq!((chosen.size(), scope), ("12B", "model"));
        let small =
            Checkpoint::new(empty.path(), Some(serde_json::json!({ "size": "small" }))).unwrap();
        let (chosen, scope) =
            Implementation::choose_decoder("Causal", &SIZES[..1], &small).unwrap();
        assert_eq!((chosen.size(), scope), ("small", ""));
        for refused in [
            Implementation::choose_decoder(name, encoders, &media),
            Implementation::choose_encoder("Causal", &SIZES[..1], &small),
        ] {
            assert!(
                matches!(&refused, Err(LoadError::Unsupported { name, .. }) if name == "encoder"),
                "{refused:?}"
            );
        }
        let refused = Implementation::choose_diffusion("Causal", &SIZES[..1], &small);
        assert!(
            matches!(&refused, Err(LoadError::Unsupported { name, .. }) if name == "pipeline"),
            "{refused:?}"
        );
    }

    /// A tiled implementation serves its adaptive type under adaptive tiling and its fixed type
    /// under fixed tiling.
    #[test]
    fn serves_by_tiling() {
        let tiled = Implementation::tiled::<Fixture<false>, Fixture<true>>(
            fixture_size::<false>(),
            match_fixture::<false>,
        );
        assert_eq!(
            tiled
                .serve_decoder(Tiling::Adaptive, Checkpoint::default(), "", None)
                .output(),
            Output::Tokens
        );
        assert_eq!(
            tiled
                .serve_decoder(Tiling::Fixed, Checkpoint::default(), "", None)
                .output(),
            Output::Hidden
        );
    }

    /// Every registered decoder of an architecture returns the rows that architecture names.
    #[test]
    fn serves_the_output_of_its_architecture() {
        for (name, expected) in [
            ("Qwen3ForCausalLM", Output::Tokens),
            ("Qwen3Model", Output::Hidden),
            ("Qwen3ForSequenceClassification", Output::Scores),
        ] {
            let (_, implementations) = Implementation::listed(&[name]).unwrap();
            for implementation in implementations {
                let output = implementation
                    .serve_decoder(Tiling::Adaptive, Checkpoint::default(), "", None)
                    .output();
                assert_eq!(output, expected, "{name} {}", implementation.size());
            }
        }
    }

    /// An implementation reports the chips its model declares.
    #[test]
    fn reports_the_chips_of_its_model() {
        assert_eq!(SIZES[0].chips(), 2);
        for (name, expected) in [
            ("Qwen3ForCausalLM", 1),
            ("Gemma4UnifiedForConditionalGeneration", 1),
            ("MiniMaxH3Pipeline", 4),
        ] {
            let (_, implementations) = Implementation::listed(&[name]).unwrap();
            assert!(
                implementations
                    .iter()
                    .all(|entry| entry.chips() == expected),
                "{name}: expected {expected} chips"
            );
        }
    }

    /// A base model is read at the root of a checkpoint of its own layout and under `model` of a
    /// causal one; a checkpoint holding both, or a config its size does not serve, is refused,
    /// the config by the kind of its refusal.
    #[test]
    fn scopes_a_base_model_at_its_layout() {
        let published = || {
            json!({
                "architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
                "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
                "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3072,
                "max_position_embeddings": 40960, "max_window_layers": 28, "model_type": "qwen3",
                "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
                "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000,
                "sliding_window": null, "tie_word_embeddings": true, "torch_dtype": "bfloat16",
                "transformers_version": "4.51.0", "use_cache": true, "use_sliding_window": false,
                "vocab_size": 151936
            })
        };
        let directory = tempfile::tempdir().unwrap();
        let scope = |config: Value, names: &[&str]| {
            let mut source = Checkpoint::new(directory.path(), Some(config)).unwrap();
            for name in names {
                let bytes = vec![0; 2];
                source
                    .insert(name, safetensors::Dtype::BF16, &[1], bytes)
                    .unwrap();
            }
            matchers::base::<qwen3::Size<"0.6B">, form::Affine>(&source)
        };
        let root = "embed_tokens.weight";
        let nested = "model.embed_tokens.weight";
        assert_eq!(scope(published(), &[root]).unwrap(), "");
        assert_eq!(scope(published(), &[nested]).unwrap(), "model");
        let both = "the checkpoint holds a base model at its root and under model";
        let mut windowed = published();
        windowed["use_sliding_window"] = json!(true);
        let mut wide = published();
        wide["hidden_size"] = json!(1000);
        for (refused, expected) in [
            (
                scope(published(), &[root, nested]),
                format!("invalid {root}: {both}"),
            ),
            (
                scope(windowed, &[]),
                "unsupported config.json: use_sliding_window: Qwen3 attends the whole history"
                    .into(),
            ),
            (
                scope(wide, &[]),
                "invalid config.json: hidden_size: 1000, the size 0.6B holds 1024".into(),
            ),
        ] {
            let refusal = match refused {
                Err(LoadError::InvalidData { name, reason }) => format!("invalid {name}: {reason}"),
                Err(LoadError::Unsupported { name, reason }) => {
                    format!("unsupported {name}: {reason}")
                }
                other => panic!("{other:?}"),
            };
            assert_eq!(refusal, expected);
        }
    }

    /// Adaptive and invariant NVFP4 Llama 3.1 8B lines both admit the pinned ModelOpt checkpoint.
    #[test]
    fn admits_the_pinned_modelopt_checkpoint() {
        let config: Value = serde_json::from_str(
            r#"{
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 128256, "hidden_act": "silu", "rms_norm_eps": 1e-5,
            "max_position_embeddings": 131072, "rope_theta": 500000.0,
            "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
            "rope_scaling": {
                "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
            },
            "quantization_config": {
                "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "ignore": ["lm_head"],
                "config_groups": {"group_0": {
                    "targets": ["Linear"],
                    "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
                    "input_activations": null
                }},
                "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}
            }
        }"#,
        )
        .unwrap();
        let source = Checkpoint::new(tempfile::tempdir().unwrap().path(), Some(config)).unwrap();
        assert_eq!(matchers::llama_nvfp4(&source).unwrap(), "");
    }

    /// The encoder reads a checkpoint of its widths under `model`, and refuses one of other widths
    /// and a load that quantizes it.
    #[test]
    fn reads_a_config_of_its_widths() {
        let empty = tempfile::tempdir().unwrap();
        let config = |hidden: usize| {
            let config = json!({
                "model_type": "gemma4_unified",
                "text_config": {"hidden_size": hidden},
                "vision_config": {
                    "mm_embed_dim": 3840, "mm_posemb_size": 1120, "patch_size": 16,
                    "pooling_kernel_size": 3, "rms_norm_eps": 1e-6,
                },
                "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
            });
            Checkpoint::new(empty.path(), Some(config)).unwrap()
        };
        assert_eq!(matchers::gemma4_encoder(&config(3840)).unwrap(), "model");
        let other = matchers::gemma4_encoder(&config(2560));
        assert!(
            matches!(&other, Err(LoadError::Unsupported { name, .. }) if name == "config.json"),
            "{other:?}"
        );
        let quantized =
            matchers::gemma4_encoder(&config(3840).quantized(Granularity::Tensor).unwrap());
        assert!(
            matches!(&quantized, Err(LoadError::Unsupported { name, .. }) if name == "quantization"),
            "{quantized:?}"
        );
    }

    /// A config's architecture is the first of its `architectures`, then its `_class_name`, that
    /// the registry lists, refused or not, past any unknown name; names it lists none of are
    /// invalid.
    #[test]
    fn selects_the_first_listed_architecture() {
        let empty = tempfile::tempdir().unwrap();
        let refusal = |config| {
            let checkpoint = Checkpoint::new(empty.path(), Some(config)).unwrap();
            match Decoder::<Storage>::open(&checkpoint, decoder::Options::new()) {
                Err(LoadError::InvalidData { name, .. }) => ("invalid", name),
                Err(LoadError::Unsupported { name, .. }) => ("unsupported", name),
                other => panic!("{:?}", other.map(|chosen| chosen.config().architecture)),
            }
        };
        let unknown = "UnknownForCausalLM";
        for (config, (kind, name)) in [
            (
                json!({"architectures": [unknown, "Qwen3ForCausalLM"]}),
                ("invalid", "Qwen3ForCausalLM"),
            ),
            (
                json!({"architectures": [unknown, "ApertusForCausalLM", "Qwen3ForCausalLM"]}),
                ("unsupported", "ApertusForCausalLM"),
            ),
            (
                json!({"architectures": [unknown], "_class_name": "FluxPipeline"}),
                ("unsupported", "FluxPipeline"),
            ),
            (
                json!({"architectures": [unknown, "UnknownModel"]}),
                ("invalid", "UnknownForCausalLM, UnknownModel"),
            ),
            (json!({}), ("invalid", "config.json:architectures")),
        ] {
            assert_eq!(refusal(config), (kind, name.to_owned()));
        }
    }

    /// Media encoders, decoders, and pipelines refuse construction through another interface
    /// without opening a device.
    #[test]
    fn refuses_cross_interface_models_without_a_device() {
        let empty = tempfile::tempdir().unwrap();
        let media = Checkpoint::new(
            empty.path(),
            Some(json!({
                "model_type": "gemma4_unified",
                "text_config": {"hidden_size": 3840},
                "vision_config": {
                    "mm_embed_dim": 3840,
                    "mm_posemb_size": 1120,
                    "patch_size": 16,
                    "pooling_kernel_size": 3,
                    "rms_norm_eps": 1e-6,
                },
                "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
                "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            })),
        )
        .unwrap();

        let vision = Vision::<Storage>::open(&media, encoder::Options::new()).unwrap();
        assert_eq!(vision.config().chips, 1);
        assert_eq!(vision.config().input, 6912);
        assert_eq!(vision.config().output, 3840);
        let audio = Audio::<Storage>::open(&media, encoder::Options::new()).unwrap();
        assert_eq!(audio.config().chips, 1);
        assert_eq!(audio.config().input, 640);
        assert_eq!(audio.config().output, 3840);

        assert!(matches!(
            Decoder::<Storage>::open(&media, decoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "encoder" && reason == "a media encoder loads alone; use Vision or Audio"
        ));

        let qwen3 = Checkpoint::new(
            empty.path(),
            Some(json!({"architectures": ["Qwen3ForCausalLM"]})),
        )
        .unwrap();
        assert!(matches!(
            Vision::<Storage>::open(&qwen3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "encoder"
                    && reason == "this architecture holds no media encoder that loads alone"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&qwen3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "encoder"
                    && reason == "this architecture holds no media encoder that loads alone"
        ));

        let h3 = Checkpoint::new(
            empty.path(),
            Some(json!({"_class_name": "MiniMaxH3Pipeline"})),
        )
        .unwrap();
        assert!(matches!(
            Decoder::<Storage>::open(&h3, decoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "pipeline" && reason == "a pipeline loads through its family"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&h3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&h3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
    }
}
