//! The registry: every upstream architecture name once, by family level, with the decoders,
//! media encoders and pipelines that implement it, or none when the name is refused.
//!
//! - `ARCHITECTURES` lists each name, and each alias as a name of its own, with its
//!   implementations: a decoder, media encoder or pipeline type at one size each.
//! - `Implementation::listed` finds the first of some architecture names that the list holds, with
//!   its implementations; `choose_decoder`, `choose_encoder` and `choose_diffusion` select the
//!   entry of that kind that matches a checkpoint, from its config and names alone.
//! - A listed name without implementations is `Unsupported`; an unlisted one is `InvalidData` from a
//!   config and `InvalidInput` from a caller.
//! - The names are those of the registries at the revisions below, which are also the sources of
//!   `furiosa_opt_kernels::models`. Whoever moves a revision there moves it here, adds the names it
//!   introduces with `&[]`, and drops the ones no registry holds any more:
//!   - [vLLM](https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/registry.py)
//!   - [vLLM-Omni models](https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/registry.py)
//!     and [diffusion](https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/registry.py)
//!   - [SGLang](https://github.com/sgl-project/sglang/blob/81cb895b85c1ac3361bfd9a241f362b48b75301f/python/sglang/srt/models/registry.py)
//!     and its [generation components](https://github.com/sgl-project/sglang/blob/81cb895b85c1ac3361bfd9a241f362b48b75301f/python/sglang/multimodal_gen/runtime/models/registry.py)
//!   - [Diffusers](https://github.com/huggingface/diffusers/tree/e0118ade2f60234c41bacf40330a7e2f61108849/src/diffusers/models)
//! - `decoder`, `encoder` and `diffusion` hold the implementations of their kind, the checkpoints
//!   each one serves, and how one is chosen and built.

mod decoder;
mod diffusion;
mod encoder;
pub(crate) mod erased;

pub(crate) use erased::{Decoder as ErasedDecoder, Encoder as ErasedEncoder};

use crate::checkpoint::{Checkpoint, Quantization, View};
use crate::model::encoder::{Clip, Image};
use crate::{Dtype, Error};
use furiosa_opt_kernels::models::decoder::Tiling;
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
    ("Gemma4ForCausalLM", decoder::GEMMA4),
    ("Gemma4ForConditionalGeneration", decoder::GEMMA4),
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
    ("LlamaForCausalLM", decoder::LLAMA),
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
    ("MistralForCausalLM", decoder::MISTRAL),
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
    ("MuseGlimmerForCausalLM", decoder::MUSE_GLIMMER),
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
    ("Qwen3ForCausalLM", decoder::QWEN3),
    ("Qwen3ForRewardModel", &[]),
    ("Qwen3ForSequenceClassification", decoder::QWEN3_CLASSIFIER),
    ("Qwen3Model", decoder::QWEN3_BASE),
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
        encoder::GEMMA4_UNIFIED,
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
    ("Mistral3ForConditionalGeneration", decoder::MISTRAL3),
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
    ("MuseGlimmerForConditionalGeneration", decoder::MUSE_GLIMMER),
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
    ("MiniMaxH3Pipeline", diffusion::MINIMAX_H3),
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

/// The prefix of the base model in a checkpoint of a class with a head: Hugging Face's
/// `base_model_prefix`.
const PREFIX: &str = "model";

/// Checks that an implementation serves a checkpoint, from its config and tensor names, and returns
/// the prefix its tensors are read under.
type Matcher = fn(View<'_>) -> Result<&'static str, Error>;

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
        kv_cache: Dtype,
        adapters: usize,
        /// The decoder a tiling selects, in a load for adapters when the flag is set.
        serve: fn(
            Tiling,
            bool,
            Checkpoint,
            &'static str,
            Option<Quantization>,
        ) -> Box<dyn ErasedDecoder>,
    },
    Encoder {
        chips: usize,
        vision: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<Image>>>,
        audio: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<Clip>>>,
    },
    Diffusion {
        chips: usize,
        check: fn(View<'_>) -> Result<(), Error>,
    },
}

impl Implementation {
    /// The first of `names` that `ARCHITECTURES` lists, as it spells it, with its implementations;
    /// refuses names it lists none of as invalid, and a first listed one without any as unsupported.
    fn listed(names: &[&str]) -> Result<(&'static str, &'static [Self]), Error> {
        let row = (names.iter())
            .find_map(|&name| ARCHITECTURES.iter().find(|&&(listed, _)| listed == name));
        match row {
            Some(&(name, [])) => Err(Error::Unsupported {
                name: name.into(),
                reason: "no model type is implemented".into(),
            }),
            Some(&(listed, implementations)) => Ok((listed, implementations)),
            None => Err(Error::InvalidData {
                name: names.join(", "),
                reason: "unknown architecture".into(),
            }),
        }
    }

    /// The one of `candidates` that serves `source`, with the prefix its tensors are read under.
    fn choose_from(
        name: &str,
        candidates: &[&'static Self],
        source: View<'_>,
    ) -> Result<(&'static Self, &'static str), Error> {
        let (mut served, mut refused) = (Vec::new(), Vec::new());
        for &implementation in candidates {
            match (implementation.match_checkpoint)(source) {
                Ok(scope) => served.push((implementation, scope)),
                Err(refusal) => refused.push(refusal),
            }
        }
        let invalid = |reason: String| Error::InvalidData {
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
}

/// Resolve the registry architecture and implementations for `source`: `override_arch` when given,
/// else those `config.json` names in `architectures` and `_class_name`, then the pipeline that
/// `model_index.json` names.
pub(crate) fn resolve_architecture(
    source: View<'_>,
    override_arch: Option<&'static str>,
) -> Result<(&'static str, &'static [Implementation]), Error> {
    if let Some(name) = override_arch {
        return Implementation::listed(&[name]);
    }
    let config = source.config();
    let index = source.document("model_index.json");
    let names: Vec<&str> = config["architectures"]
        .as_array()
        .into_iter()
        .flatten()
        .chain([&config["_class_name"]])
        .chain(index.map(|index| &index["_class_name"]))
        .filter_map(Value::as_str)
        .collect();
    if names.is_empty() {
        let name = match index {
            Some(_) => "model_index.json:_class_name",
            None => "config.json:architectures",
        };
        return Err(Error::InvalidData {
            name: name.into(),
            reason: "the config names no architecture".into(),
        });
    }
    Implementation::listed(&names)
}

/// Validate that `name` is a supported registry architecture and return its canonical spelling.
pub(crate) fn listed_architecture(name: &str) -> Result<&'static str, Error> {
    match Implementation::listed(&[name]) {
        Ok((listed, _)) => Ok(listed),
        Err(Error::InvalidData { name, reason }) => {
            Err(Error::InvalidInput(format!("{name}: {reason}")))
        }
        Err(error) => Err(error),
    }
}

/// Parse a positive chip count, refusing zero as invalid input.
pub(crate) fn non_zero_chips(chips: usize) -> Result<NonZeroUsize, Error> {
    NonZeroUsize::new(chips)
        .ok_or_else(|| Error::InvalidInput("chips: a model loads onto at least one chip".into()))
}

#[cfg(test)]
mod tests {
    use super::decoder::tests::SIZES;
    use super::{ARCHITECTURES, Implementation};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::host;
    use crate::model::decoder::{self, CausalLM, Decoder};
    use crate::model::encoder::{self, Audio, Vision};
    use serde_json::json;
    use std::collections::HashSet;

    /// Every name is listed once, and parses to its row: one with implementations to them, a
    /// refused one as unsupported, by its name.
    #[test]
    fn lists_every_name_once_by_its_kind() {
        let names: HashSet<_> = ARCHITECTURES.iter().map(|(name, _)| name).collect();
        assert_eq!((names.len(), ARCHITECTURES.len()), (671, 671));
        for &(name, implementations) in ARCHITECTURES {
            match (implementations, Implementation::listed(&[name])) {
                ([], Err(refusal @ Error::Unsupported { .. })) => {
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
                matches!(&parsed, Err(Error::InvalidData { name: refused, reason })
                    if refused == name && reason == "unknown architecture"),
                "{name}: {parsed:?}"
            );
        }
    }

    /// Selecting a decoder, media encoder, or pipeline matches only entries of that kind and
    /// refuses entries of another kind as unsupported.
    #[test]
    fn chooses_by_entry_kind() {
        let config = serde_json::json!({
            "model_type": "gemma4_unified",
            "text_config": {"hidden_size": 3840},
            "vision_config": {
                "mm_embed_dim": 3840, "mm_posemb_size": 1120, "patch_size": 16,
                "pooling_kernel_size": 3, "rms_norm_eps": 1e-6,
            },
            "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
        });
        let media = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        let media = media.view();
        let (name, encoders) =
            Implementation::listed(&["Gemma4UnifiedForConditionalGeneration"]).unwrap();
        let (chosen, scope) = Implementation::choose_encoder(name, encoders, media).unwrap();
        assert_eq!((chosen.size(), scope), ("12B", "model"));
        let small = Checkpoint {
            configs: [("config.json".into(), json!({ "size": "small" }))].into(),
            ..Default::default()
        };
        let small = small.view();
        let (chosen, scope) = Implementation::choose_decoder("Causal", &SIZES[..1], small).unwrap();
        assert_eq!((chosen.size(), scope), ("small", ""));
        for refused in [
            Implementation::choose_decoder(name, encoders, media),
            Implementation::choose_encoder("Causal", &SIZES[..1], small),
        ] {
            assert!(
                matches!(&refused, Err(Error::Unsupported { name, .. }) if name == "encoder"),
                "{refused:?}"
            );
        }
        let refused = Implementation::choose_diffusion("Causal", &SIZES[..1], small);
        assert!(
            matches!(&refused, Err(Error::Unsupported { name, .. }) if name == "pipeline"),
            "{refused:?}"
        );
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

    /// A config's architecture is the first of its `architectures`, then its `_class_name`, that
    /// the registry lists, refused or not, past any unknown name; names it lists none of are
    /// invalid.
    #[test]
    fn selects_the_first_listed_architecture() {
        let refusal = |config| {
            let checkpoint = Checkpoint {
                configs: [("config.json".into(), config)].into(),
                ..Default::default()
            };
            match CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()) {
                Err(Error::InvalidData { name, .. }) => ("invalid", name),
                Err(Error::Unsupported { name, .. }) => ("unsupported", name),
                other => panic!("{:?}", other.map(|chosen| chosen.spec().architecture)),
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
        let media = Checkpoint {
            configs: [(
                "config.json".into(),
                json!({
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
                }),
            )]
            .into(),
            ..Default::default()
        };

        let vision = Vision::<host::Storage>::new(&media, encoder::Options::new()).unwrap();
        assert_eq!(vision.spec().chips, 1);
        assert_eq!(vision.spec().input, 6912);
        assert_eq!(vision.spec().output, 3840);
        let audio = Audio::<host::Storage>::new(&media, encoder::Options::new()).unwrap();
        assert_eq!(audio.spec().chips, 1);
        assert_eq!(audio.spec().input, 640);
        assert_eq!(audio.spec().output, 3840);

        assert!(matches!(
            Decoder::<host::Storage>::new(&media, decoder::Options::new()),
            Err(Error::Unsupported { name, reason })
                if name == "encoder" && reason == "a media encoder loads alone; use Vision or Audio"
        ));

        let qwen3 = Checkpoint {
            configs: [(
                "config.json".into(),
                json!({"architectures": ["Qwen3ForCausalLM"]}),
            )]
            .into(),
            ..Default::default()
        };
        assert!(matches!(
            Vision::<host::Storage>::new(&qwen3, encoder::Options::new()),
            Err(Error::Unsupported { name, reason })
                if name == "encoder"
                    && reason == "this architecture holds no media encoder that loads alone"
        ));
        assert!(matches!(
            Audio::<host::Storage>::new(&qwen3, encoder::Options::new()),
            Err(Error::Unsupported { name, reason })
                if name == "encoder"
                    && reason == "this architecture holds no media encoder that loads alone"
        ));

        let h3 = Checkpoint {
            configs: [(
                "model_index.json".into(),
                json!({"_class_name": "MiniMaxH3Pipeline"}),
            )]
            .into(),
            ..Default::default()
        };
        assert!(matches!(
            Decoder::<host::Storage>::new(&h3, decoder::Options::new()),
            Err(Error::Unsupported { name, reason })
                if name == "pipeline" && reason == "a pipeline loads through its family"
        ));
        assert!(matches!(
            Vision::<host::Storage>::new(&h3, encoder::Options::new()),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<host::Storage>::new(&h3, encoder::Options::new()),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
    }
}
