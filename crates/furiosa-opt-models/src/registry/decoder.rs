//! The decoders, one per size and stored form of its projections, the checkpoints each serves and
//! the kernel that launches it.
//!
//! - A decoder runs as its schedule, [`Scheduled`], which also adds the terms of the adapters a call
//!   runs. This module alone chooses.

use crate::checkpoint::config::PREFIX;
use crate::checkpoint::config::common::projections::Projections;
use crate::checkpoint::config::decoder as config;
use crate::checkpoint::{Load, Transfer};
use crate::models::decoder::{
    Adapter, Ahead, Check, Entry, Kind, Ops, SLOTS, deepseek_v4, paged, windowed,
};
use crate::models::{parameters, typed};
use crate::tensor::{Dtype, host};
use furiosa_opt_kernels::models::decoder::{
    self, Config, Input,
    deepseek_v4::{Chips, Decode, DeepseekV4ForCausalLM, FLASH, Prefill},
    gemma4, llama, mistral, mistral3, muse_glimmer,
    qwen3::{
        self, ChannelScaled, Dense as Bf16, QWEN3_0_6B, QWEN3_1_7B, QWEN3_4B, QWEN3_8B, RowScaled,
    },
};
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_kernels::tensor::quantization::{Activations, Quantization, ScalePoint};
use furiosa_opt_kernels::{Module, Scheduled};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::sync::{Arc, Mutex};

/// The NVFP4 form of Llama's published checkpoint.
const LLAMA_NVFP4: Quantization = Quantization::nvfp4(Activations::Bf16, ScalePoint::Late);

type PagedArgs<'i, 'a, 's, 'b, const C: Config, L, O> = (
    &'i mut decoder::Input<&'a decoder::Operands<C>>,
    decoder::State<'s, C, decoder::Stack<'b, L>, O>,
);

type TokenOut = m![{ Symbol<decoder::Capacity> }];
type HiddenRow<const C: Config> = m![{ Symbol<decoder::Hidden<C>> }];
type HiddenOut<const C: Config> = m![{ Symbol<decoder::Capacity> }, { Symbol<decoder::Hidden<C>> }];
type ScoreRow = m![{ Symbol<decoder::Columns> }];
type ScoreOut = m![{ Symbol<decoder::Capacity> }, { Symbol<decoder::Columns> }];

/// The decoder of DeepSeek-V4-Flash for prompts, whose calls hold more rows than the listed one's.
static DEEPSEEK_V4_PREFILL: Entry = partitioned::<
    DeepseekV4ForCausalLM<{ FLASH }, { Quantization::FP8_BLOCK }, Dram, Prefill>,
    Prefill,
>(None);

pub(crate) static DECODERS: &[Entry] = &[
    dense::<
        llama::LlamaForCausalLM<{ llama::CONFIG }, llama::BlockScaled, { llama::DEPTH }>,
        i32,
        m![1],
        TokenOut,
        { llama::CONFIG },
        { llama::DEPTH },
    >(Kind::Tokens, "LlamaForCausalLM", "8B", |source| {
        config::llama::check(source, Projections::Stored(LLAMA_NVFP4))
    }),
    dense::<
        llama::LlamaForCausalLM<{ llama::CONFIG }, llama::ChannelScaled, { llama::DEPTH }>,
        i32,
        m![1],
        TokenOut,
        { llama::CONFIG },
        { llama::DEPTH },
    >(Kind::Tokens, "LlamaForCausalLM", "8B", |source| {
        config::llama::check(source, Projections::Stored(Quantization::Fp8Channel))
    }),
    adapted::<
        llama::LlamaForCausalLM<
            { llama::CONFIG },
            llama::Dense<{ llama::CONFIG }>,
            { llama::DEPTH },
        >,
        i32,
        m![1],
        TokenOut,
        { llama::CONFIG },
        { llama::DEPTH },
    >(Kind::Tokens, "LlamaForCausalLM", "8B", |source| {
        config::llama::check(source, Projections::Dense)
    }),
    adapted::<
        mistral::paged::MistralForCausalLM<
            { mistral::paged::CONFIG },
            llama::Dense<{ mistral::paged::CONFIG }>,
            32,
        >,
        i32,
        m![1],
        TokenOut,
        { mistral::paged::CONFIG },
        32,
    >(
        Kind::Tokens,
        "MistralForCausalLM",
        "Mistral-7B",
        config::mistral::check,
    ),
    tp2::<mistral::nemo::ForCausalLM>(
        "MistralForCausalLM",
        "Mistral-Nemo-12B",
        config::mistral_nemo::check,
    ),
    adapted::<
        mistral3::Mistral3ForCausalLM,
        i32,
        m![1],
        TokenOut,
        { mistral3::CONFIG },
        { mistral3::DEPTH },
    >(
        Kind::Tokens,
        "Mistral3ForConditionalGeneration",
        "14B",
        config::mistral3::check,
    )
    .scoped("language_model"),
    partitioned::<
        DeepseekV4ForCausalLM<{ FLASH }, { Quantization::FP8_BLOCK }, Dram, Decode>,
        Decode,
    >(Some(&DEEPSEEK_V4_PREFILL)),
    windowed_gemma::<gemma4::Gemma4ForCausalLM>(
        "Gemma4ForConditionalGeneration",
        "31B",
        config::gemma4::check,
    ),
    windowed_gemma::<gemma4::Gemma4ForCausalLM>("Gemma4ForCausalLM", "31B", config::gemma4::check),
    windowed_muse::<muse_glimmer::ForCausalLM>(
        "MuseGlimmerForConditionalGeneration",
        "30B",
        config::muse_glimmer::check,
    ),
    windowed_muse::<muse_glimmer::ForCausalLM>(
        "MuseGlimmerForCausalLM",
        "30B",
        config::muse_glimmer::check,
    ),
    adapted::<
        qwen3::Qwen3ForCausalLM<QWEN3_0_6B, Bf16<QWEN3_0_6B>, 28, true>,
        i32,
        m![1],
        TokenOut,
        QWEN3_0_6B,
        28,
    >(Kind::Tokens, "Qwen3ForCausalLM", "0.6B", |source| {
        config::qwen3::check::<QWEN3_0_6B>(source, Projections::Dense)
    }),
    adapted::<
        qwen3::Qwen3ForCausalLM<QWEN3_1_7B, Bf16<QWEN3_1_7B>, 28, true>,
        i32,
        m![1],
        TokenOut,
        QWEN3_1_7B,
        28,
    >(Kind::Tokens, "Qwen3ForCausalLM", "1.7B", |source| {
        config::qwen3::check::<QWEN3_1_7B>(source, Projections::Dense)
    }),
    adapted::<
        qwen3::Qwen3ForCausalLM<QWEN3_4B, Bf16<QWEN3_4B>, 36, true>,
        i32,
        m![1],
        TokenOut,
        QWEN3_4B,
        36,
    >(Kind::Tokens, "Qwen3ForCausalLM", "4B", |source| {
        config::qwen3::check::<QWEN3_4B>(source, Projections::Dense)
    }),
    adapted::<
        qwen3::Qwen3ForCausalLM<QWEN3_8B, Bf16<QWEN3_8B>, 36, false>,
        i32,
        m![1],
        TokenOut,
        QWEN3_8B,
        36,
    >(Kind::Tokens, "Qwen3ForCausalLM", "8B", |source| {
        config::qwen3::check::<QWEN3_8B>(source, Projections::Dense)
    }),
    dense::<
        qwen3::Qwen3ForCausalLM<QWEN3_8B, RowScaled, 36, false>,
        i32,
        m![1],
        TokenOut,
        QWEN3_8B,
        36,
    >(Kind::Tokens, "Qwen3ForCausalLM", "8B", |source| {
        config::qwen3::check::<QWEN3_8B>(source, Projections::Stored(Quantization::FP8_BLOCK))
    }),
    dense::<
        qwen3::Qwen3ForCausalLM<QWEN3_0_6B, ChannelScaled<QWEN3_0_6B>, 28, true>,
        i32,
        m![1],
        TokenOut,
        QWEN3_0_6B,
        28,
    >(Kind::Tokens, "Qwen3ForCausalLM", "0.6B", |source| {
        config::qwen3::check::<QWEN3_0_6B>(source, Projections::Dense)
    })
    .quantizing(),
    dense::<
        qwen3::Qwen3ForCausalLM<QWEN3_1_7B, ChannelScaled<QWEN3_1_7B>, 28, true>,
        i32,
        m![1],
        TokenOut,
        QWEN3_1_7B,
        28,
    >(Kind::Tokens, "Qwen3ForCausalLM", "1.7B", |source| {
        config::qwen3::check::<QWEN3_1_7B>(source, Projections::Dense)
    })
    .quantizing(),
    dense::<
        qwen3::Qwen3ForCausalLM<QWEN3_4B, ChannelScaled<QWEN3_4B>, 36, true>,
        i32,
        m![1],
        TokenOut,
        QWEN3_4B,
        36,
    >(Kind::Tokens, "Qwen3ForCausalLM", "4B", |source| {
        config::qwen3::check::<QWEN3_4B>(source, Projections::Dense)
    })
    .quantizing(),
    adapted::<
        qwen3::Qwen3Model<QWEN3_0_6B, Bf16<QWEN3_0_6B>, 28>,
        bf16,
        HiddenRow<QWEN3_0_6B>,
        HiddenOut<QWEN3_0_6B>,
        QWEN3_0_6B,
        28,
    >(Kind::Hidden, "Qwen3Model", "0.6B", |source| {
        config::qwen3::base::<QWEN3_0_6B>(source, "")
    }),
    adapted::<
        qwen3::Qwen3Model<QWEN3_0_6B, Bf16<QWEN3_0_6B>, 28>,
        bf16,
        HiddenRow<QWEN3_0_6B>,
        HiddenOut<QWEN3_0_6B>,
        QWEN3_0_6B,
        28,
    >(Kind::Hidden, "Qwen3Model", "0.6B", |source| {
        config::qwen3::base::<QWEN3_0_6B>(source, PREFIX)
    })
    .scoped(PREFIX),
    adapted::<
        qwen3::Qwen3Model<QWEN3_1_7B, Bf16<QWEN3_1_7B>, 28>,
        bf16,
        HiddenRow<QWEN3_1_7B>,
        HiddenOut<QWEN3_1_7B>,
        QWEN3_1_7B,
        28,
    >(Kind::Hidden, "Qwen3Model", "1.7B", |source| {
        config::qwen3::base::<QWEN3_1_7B>(source, "")
    }),
    adapted::<
        qwen3::Qwen3Model<QWEN3_1_7B, Bf16<QWEN3_1_7B>, 28>,
        bf16,
        HiddenRow<QWEN3_1_7B>,
        HiddenOut<QWEN3_1_7B>,
        QWEN3_1_7B,
        28,
    >(Kind::Hidden, "Qwen3Model", "1.7B", |source| {
        config::qwen3::base::<QWEN3_1_7B>(source, PREFIX)
    })
    .scoped(PREFIX),
    adapted::<
        qwen3::Qwen3Model<QWEN3_4B, Bf16<QWEN3_4B>, 36>,
        bf16,
        HiddenRow<QWEN3_4B>,
        HiddenOut<QWEN3_4B>,
        QWEN3_4B,
        36,
    >(Kind::Hidden, "Qwen3Model", "4B", |source| {
        config::qwen3::base::<QWEN3_4B>(source, "")
    }),
    adapted::<
        qwen3::Qwen3Model<QWEN3_4B, Bf16<QWEN3_4B>, 36>,
        bf16,
        HiddenRow<QWEN3_4B>,
        HiddenOut<QWEN3_4B>,
        QWEN3_4B,
        36,
    >(Kind::Hidden, "Qwen3Model", "4B", |source| {
        config::qwen3::base::<QWEN3_4B>(source, PREFIX)
    })
    .scoped(PREFIX),
    adapted::<
        qwen3::Qwen3Model<QWEN3_8B, Bf16<QWEN3_8B>, 36>,
        bf16,
        HiddenRow<QWEN3_8B>,
        HiddenOut<QWEN3_8B>,
        QWEN3_8B,
        36,
    >(Kind::Hidden, "Qwen3Model", "8B", |source| {
        config::qwen3::base::<QWEN3_8B>(source, "")
    }),
    adapted::<
        qwen3::Qwen3Model<QWEN3_8B, Bf16<QWEN3_8B>, 36>,
        bf16,
        HiddenRow<QWEN3_8B>,
        HiddenOut<QWEN3_8B>,
        QWEN3_8B,
        36,
    >(Kind::Hidden, "Qwen3Model", "8B", |source| {
        config::qwen3::base::<QWEN3_8B>(source, PREFIX)
    })
    .scoped(PREFIX),
    dense::<
        qwen3::Qwen3ForSequenceClassification<QWEN3_0_6B, Bf16<QWEN3_0_6B>, 28>,
        f32,
        ScoreRow,
        ScoreOut,
        QWEN3_0_6B,
        28,
    >(
        Kind::Scores,
        "Qwen3ForSequenceClassification",
        "0.6B",
        |source| config::qwen3::check::<QWEN3_0_6B>(source, Projections::Dense),
    ),
    dense::<
        qwen3::Qwen3ForSequenceClassification<QWEN3_1_7B, Bf16<QWEN3_1_7B>, 28>,
        f32,
        ScoreRow,
        ScoreOut,
        QWEN3_1_7B,
        28,
    >(
        Kind::Scores,
        "Qwen3ForSequenceClassification",
        "1.7B",
        |source| config::qwen3::check::<QWEN3_1_7B>(source, Projections::Dense),
    ),
    dense::<
        qwen3::Qwen3ForSequenceClassification<QWEN3_4B, Bf16<QWEN3_4B>, 36>,
        f32,
        ScoreRow,
        ScoreOut,
        QWEN3_4B,
        36,
    >(
        Kind::Scores,
        "Qwen3ForSequenceClassification",
        "4B",
        |source| config::qwen3::check::<QWEN3_4B>(source, Projections::Dense),
    ),
    dense::<
        qwen3::Qwen3ForSequenceClassification<QWEN3_8B, Bf16<QWEN3_8B>, 36>,
        f32,
        ScoreRow,
        ScoreOut,
        QWEN3_8B,
        36,
    >(
        Kind::Scores,
        "Qwen3ForSequenceClassification",
        "8B",
        |source| config::qwen3::check::<QWEN3_8B>(source, Projections::Dense),
    ),
];

const fn dense<D, T, Row, Out, const C: Config, const N: usize>(
    kind: Kind,
    architecture: &'static str,
    size: &'static str,
    check: Check,
) -> Entry
where
    Scheduled<D>: Transfer<In<Dram> = Scheduled<D>> + DeviceSend + Send + Sync + 'static,
    <Scheduled<D> as Transfer>::In<host::Storage>: Load + 'static,
    <Scheduled<D> as Transfer>::In<host::Dram>: Send + Sync + 'static,
    paged::Masks<decoder::Windows<C>>: Send + Sync + 'static,
    T: Scalar,
    Row: M,
    Out: M,
    HbmTensor<T, Chip, Out>: DeviceOutput,
    [(); N]: DeviceSend,
    for<'i, 'a, 's, 'b> Scheduled<D>:
        Module<PagedArgs<'i, 'a, 's, 'b, C, [(); N], HbmTensor<T, Chip, Out>>, Output = ()>,
{
    Entry {
        architecture,
        size,
        chips: <Scheduled<D> as Module<PagedArgs<C, [(); N], HbmTensor<T, Chip, Out>>>>::TOPOLOGY
            .chips as usize,
        scope: "",
        check,
        quantizes: false,
        ops: Ops {
            kind,
            kv_cache: Dtype::Bf16,
            limits: paged::limits::<C, N, 0>,
            adapter: None,
            pack: paged::pack::<C>,
            parameters: const {
                &parameters::Ops::tree::<Scheduled<D>, paged::Masks<decoder::Windows<C>>>()
            },
            ahead: None,
            wider: None,
            forward: |parameters, device, ids, metadata, caches| {
                let (decoder, masks) =
                    typed::<(Scheduled<D>, Arc<paged::Masks<decoder::Windows<C>>>)>(parameters);
                paged::forward::<Scheduled<D>, T, Row, Out, C, N>(
                    decoder, masks, device, ids, metadata, caches,
                )
            },
        },
    }
}

const fn adapted<D, T, Row, Out, const C: Config, const N: usize>(
    kind: Kind,
    architecture: &'static str,
    size: &'static str,
    check: Check,
) -> Entry
where
    Scheduled<D>: Transfer<In<Dram> = Scheduled<D>> + DeviceSend + Send + Sync + 'static,
    <Scheduled<D> as Transfer>::In<host::Storage>: Load + 'static,
    <Scheduled<D> as Transfer>::In<host::Dram>: Send + Sync + 'static,
    paged::Masks<decoder::Windows<C>>: Send + Sync + 'static,
    T: Scalar,
    Row: M,
    Out: M,
    HbmTensor<T, Chip, Out>: DeviceOutput,
    [(); N]: DeviceSend,
    for<'i, 'a, 's, 'b> Scheduled<D>:
        Module<PagedArgs<'i, 'a, 's, 'b, C, [(); N], HbmTensor<T, Chip, Out>>, Output = ()>,
    for<'t> [decoder::Adapted<'t, C, SLOTS>; N]: DeviceSend,
    for<'i, 'a, 's, 'b, 't> Scheduled<D>: Module<
            PagedArgs<
                'i,
                'a,
                's,
                'b,
                C,
                [decoder::Adapted<'t, C, SLOTS>; N],
                HbmTensor<T, Chip, Out>,
            >,
            Output = (),
        >,
    decoder::Adapter<C, N, Dram>:
        Transfer<In<Dram> = decoder::Adapter<C, N, Dram>> + Send + Sync + 'static,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<host::Storage>: Load,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<host::Dram>: Send + Sync + 'static,
{
    let base = dense::<D, T, Row, Out, C, N>(kind, architecture, size, check);
    Entry {
        ops: Ops {
            limits: paged::limits::<C, N, SLOTS>,
            adapter: Some(Adapter::<host::Storage>::stored::<decoder::Adapter<C, N, Dram>>),
            pack: |part, input, returned, batch_invariant| {
                for seq in part {
                    if let Some(adapter) = &seq.adapter {
                        adapter.of::<decoder::Adapter<C, N, Dram>>()?;
                    }
                }
                paged::pack::<C>(part, input, returned, batch_invariant)
            },
            forward: |parameters, device, ids, metadata, caches| {
                let (decoder, masks) =
                    typed::<(Scheduled<D>, Arc<paged::Masks<decoder::Windows<C>>>)>(parameters);
                paged::forward_adapted::<Scheduled<D>, T, Row, Out, C, N>(
                    decoder, masks, device, ids, metadata, caches,
                )
            },
            ..base.ops
        },
        ..base
    }
}

const fn tp2<M>(architecture: &'static str, size: &'static str, check: Check) -> Entry
where
    Scheduled<M>: Transfer<In<Dram> = Scheduled<M>> + DeviceSend + Send + Sync + 'static,
    <Scheduled<M> as Transfer>::In<host::Storage>: Load + 'static,
    <Scheduled<M> as Transfer>::In<host::Dram>: Send + Sync + 'static,
    for<'i, 'c> Scheduled<M>: Module<
            (
                &'i Input<mistral::nemo::Operands, mistral::nemo::MaxRows, mistral::nemo::Chips>,
                &'c mut mistral::nemo::AttnBlocks,
            ),
            Output = mistral::nemo::Tokens,
        >,
{
    Entry {
        architecture,
        size,
        chips: <Scheduled<M> as Module<(
            &Input<mistral::nemo::Operands, mistral::nemo::MaxRows, mistral::nemo::Chips>,
            &mut mistral::nemo::AttnBlocks,
        )>>::TOPOLOGY
            .chips as usize,
        scope: "",
        check,
        quantizes: false,
        ops: Ops {
            kind: Kind::Tokens,
            kv_cache: Dtype::F8E4M3,
            limits: paged::tp2::limits,
            adapter: None,
            pack: paged::tp2::pack,
            parameters: const { &parameters::Ops::tree::<Scheduled<M>, ()>() },
            ahead: None,
            wider: None,
            forward: |parameters, device, ids, metadata, caches| {
                let (kernel, _) = typed::<(Scheduled<M>, Arc<()>)>(parameters);
                paged::tp2::forward(kernel, device, ids, metadata, caches)
            },
        },
    }
}

const fn windowed_muse<M>(architecture: &'static str, size: &'static str, check: Check) -> Entry
where
    Scheduled<M>: Transfer<In<Dram> = Scheduled<M>> + DeviceSend + Send + Sync + 'static,
    <Scheduled<M> as Transfer>::In<host::Storage>: Load + 'static,
    <Scheduled<M> as Transfer>::In<host::Dram>: Send + Sync + 'static,
    for<'i, 'c> Scheduled<M>: Module<
            (
                &'i Input<muse_glimmer::Operands, muse_glimmer::Batch>,
                muse_glimmer::Caches<'c>,
            ),
            Output = muse_glimmer::Tokens,
        >,
{
    Entry {
        architecture,
        size,
        chips: Chip::SIZE,
        scope: "",
        check,
        quantizes: false,
        ops: Ops {
            kind: Kind::Tokens,
            kv_cache: Dtype::Bf16,
            limits: windowed::muse_glimmer::limits,
            adapter: None,
            pack: windowed::muse_glimmer::pack,
            parameters: const { &parameters::Ops::tree::<Scheduled<M>, ()>() },
            ahead: None,
            wider: None,
            forward: |parameters, device, ids, metadata, caches| {
                let (kernel, _) = typed::<(Scheduled<M>, Arc<()>)>(parameters);
                windowed::muse_glimmer::forward(kernel, device, ids, metadata, caches)
            },
        },
    }
}

const fn windowed_gemma<M>(architecture: &'static str, size: &'static str, check: Check) -> Entry
where
    Scheduled<M>: Transfer<In<Dram> = Scheduled<M>> + DeviceSend + Send + Sync + 'static,
    <Scheduled<M> as Transfer>::In<host::Storage>: Load + 'static,
    <Scheduled<M> as Transfer>::In<host::Dram>: Send + Sync + 'static,
    for<'i, 'c> Scheduled<M>: Module<
            (
                &'i Input<gemma4::Operands, gemma4::Batch>,
                gemma4::Caches<'c>,
            ),
            Output = gemma4::Tokens,
        >,
{
    Entry {
        architecture,
        size,
        chips: Chip::SIZE,
        scope: "",
        check,
        quantizes: false,
        ops: Ops {
            kind: Kind::Tokens,
            kv_cache: Dtype::Bf16,
            limits: windowed::gemma4::limits,
            adapter: None,
            pack: windowed::gemma4::pack,
            parameters: const { &parameters::Ops::tree::<Scheduled<M>, ()>() },
            ahead: None,
            wider: None,
            forward: |parameters, device, ids, metadata, caches| {
                let (kernel, _) = typed::<(Scheduled<M>, Arc<()>)>(parameters);
                windowed::gemma4::forward(kernel, device, ids, metadata, caches)
            },
        },
    }
}

/// The same model as `wider`, if it has one, whose calls hold the rows of phase `P`.
const fn partitioned<M, P>(wider: Option<&'static Entry>) -> Entry
where
    P: deepseek_v4::Served,
    deepseek_v4::Runtime<P>: Send,
    Scheduled<M>: Transfer<In<Dram> = Scheduled<M>> + deepseek_v4::Steps<P> + Send + Sync + 'static,
    <Scheduled<M> as Transfer>::In<host::Storage>: Load + 'static,
    <Scheduled<M> as Transfer>::In<host::Dram>: Send + Sync + 'static,
{
    Entry {
        architecture: "DeepseekV4ForCausalLM",
        size: "Flash",
        chips: Chips::SIZE,
        scope: "",
        check: config::deepseek_v4::check,
        quantizes: false,
        ops: Ops {
            kind: Kind::Tokens,
            kv_cache: Dtype::F8E4M3,
            limits: deepseek_v4::limits::<P>,
            adapter: None,
            pack: deepseek_v4::pack::<P>,
            parameters: const {
                &parameters::Ops::tree::<Scheduled<M>, Mutex<deepseek_v4::Runtime<P>>>()
            },
            ahead: Some(Ahead {
                prepare: |parameters, device, ids, metadata, caches| {
                    let (_, runtime) =
                        typed::<(Scheduled<M>, Arc<Mutex<deepseek_v4::Runtime<P>>>)>(parameters);
                    deepseek_v4::prepare(runtime, device, ids, metadata, caches)
                },
                settle: |parameters| {
                    let (_, runtime) =
                        typed::<(Scheduled<M>, Arc<Mutex<deepseek_v4::Runtime<P>>>)>(parameters);
                    Box::pin(deepseek_v4::settle(runtime))
                },
            }),
            wider,
            forward: |parameters, device, ids, metadata, caches| {
                let (kernel, runtime) =
                    typed::<(Scheduled<M>, Arc<Mutex<deepseek_v4::Runtime<P>>>)>(parameters);
                deepseek_v4::forward(kernel, runtime, device, ids, metadata, caches)
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::models::decoder::{CausalLM, Kind, Options};
    use crate::registry::select;
    use crate::{Dtype, Tensor, host};
    use furiosa_opt_std::prelude::AxisName;
    use serde_json::{Value, json};

    /// Every decoder of an architecture returns the rows that architecture names, on one chip but
    /// for Mistral-NeMo and DeepSeek-V4.
    #[test]
    fn serves_the_kind_of_its_architecture() {
        for listed in DECODERS {
            let expected = match listed.architecture {
                "Qwen3Model" => Kind::Hidden,
                "Qwen3ForSequenceClassification" => Kind::Scores,
                _ => Kind::Tokens,
            };
            let chips = match listed.size {
                "Mistral-Nemo-12B" => 2,
                "Flash" => 8,
                _ => 1,
            };
            assert_eq!(
                (listed.ops.kind, listed.chips),
                (expected, chips),
                "{} {}",
                listed.architecture,
                listed.size
            );
        }
    }

    /// A base model is read at the root of a checkpoint of its own layout and under `model` of a
    /// causal one; a checkpoint holding both, or a config its size does not serve, is refused.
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
        let holding = |config: Value, names: &[&str]| {
            let stored =
                Tensor::<host::Storage>::from_bytes(vec![0; 2], vec![1], Dtype::Bf16).unwrap();
            let tensors = names.iter().map(|&name| (name.to_owned(), stored.clone()));
            Checkpoint {
                configs: [("config.json".into(), config)].into(),
                tensors: tensors.collect(),
            }
        };
        let options = Options::new().architecture("Qwen3Model");
        let scope = |names: &[&str]| {
            let source = holding(published(), names);
            select(DECODERS, &source, &options, None).map(|listed| listed.scope)
        };
        let check =
            |config, names: &[&str]| config::qwen3::base::<QWEN3_0_6B>(&holding(config, names), "");
        let root = "embed_tokens.weight";
        let nested = "model.embed_tokens.weight";
        assert_eq!(scope(&[]).unwrap(), "");
        assert_eq!(scope(&[root]).unwrap(), "");
        assert_eq!(scope(&[nested]).unwrap(), "model");
        assert!(scope(&[root, nested]).is_err());
        let both = "the checkpoint holds a base model at its root and under model";
        let mut windowed = published();
        windowed["use_sliding_window"] = json!(true);
        let mut wide = published();
        wide["hidden_size"] = json!(1000);
        for (refused, expected) in [
            (
                check(published(), &[root, nested]),
                format!("invalid {root}: {both}"),
            ),
            (
                check(windowed, &[]),
                "unsupported config.json: use_sliding_window: found true, compiled false".into(),
            ),
            (
                check(wide, &[]),
                "unsupported config.json: hidden_size: found 1000, compiled 1024".into(),
            ),
        ] {
            let refusal = match refused {
                Err(Error::InvalidData { name, reason }) => format!("invalid {name}: {reason}"),
                Err(Error::Unsupported { name, reason }) => {
                    format!("unsupported {name}: {reason}")
                }
                other => panic!("{other:?}"),
            };
            assert_eq!(refusal, expected);
        }
    }

    /// A DeepSeek-V4-Flash checkpoint opens the decoder whose calls hold the rows the options ask for.
    #[test]
    fn selects_the_decoder_that_holds_the_rows() {
        let mut config = config::deepseek_v4::tests::published();
        config["architectures"] = json!(["DeepseekV4ForCausalLM"]);
        let source = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        for (options, rows) in [
            (Options::new(), 4096),
            (Options::new().rows(4096), 4096),
            (Options::new().rows(4097), 8192),
        ] {
            let model = CausalLM::<host::Storage>::new(&source, options).unwrap();
            let spec = model.spec();
            assert_eq!((spec.chips, spec.rows), (8, rows));
            assert_eq!(spec.precision, Dtype::F8E4M3);
        }
        let more = CausalLM::<host::Storage>::new(&source, Options::new().rows(8193));
        assert!(matches!(more, Err(Error::Unsupported { name, .. }) if name == "rows"));
    }

    /// The pinned ModelOpt checkpoint opens NVFP4 Llama 3.1 8B, batch invariant or not.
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
        let source = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        for options in [Options::new(), Options::new().batch_invariant()] {
            let listed = select(DECODERS, &source, &options, None).unwrap();
            assert!(std::ptr::eq(listed, &DECODERS[0]));
        }
    }

    /// The configs of the decoders of two attention groups, without their quantization.
    fn grouped() -> [(&'static str, Value, Value); 2] {
        let layers = |count: usize, period: usize| -> Vec<&str> {
            (1..=count)
                .map(|layer| match layer % period {
                    0 => "full_attention",
                    _ => "sliding_attention",
                })
                .collect()
        };
        let muse = {
            use furiosa_opt_kernels::models::decoder::muse_glimmer::*;
            let bases: Vec<_> = (1..=SLIDING + FULL)
                .map(|layer| {
                    if layer % PERIOD == 0 {
                        0.0
                    } else {
                        f64::from(THETA)
                    }
                })
                .collect();
            json!({
                "hidden_size": Hidden::SIZE, "intermediate_size": Intermediate::SIZE,
                "num_hidden_layers": SLIDING + FULL, "num_attention_heads": Queries::SIZE,
                "num_key_value_heads": KvHeads::SIZE, "head_dim": Head::SIZE,
                "vocab_size": Vocabulary::SIZE, "rms_norm_eps": 1e-5, "hidden_activation": "silu",
                "attention_bias": false, "tie_word_embeddings": false,
                "layer_types": layers(SLIDING + FULL, PERIOD), "sliding_window": WINDOW,
                "max_position_embeddings": 131072, "layer_rope_theta": bases,
                "rope_parameters": {"rope_type": "default", "rope_theta": THETA},
            })
        };
        let gemma = {
            use furiosa_opt_kernels::models::decoder::gemma4::*;
            json!({
                "hidden_size": Hidden::SIZE, "intermediate_size": Intermediate::SIZE,
                "num_hidden_layers": SLIDING + FULL, "num_attention_heads": Queries::SIZE,
                "num_key_value_heads": sliding::Heads::SIZE, "head_dim": sliding::Head::SIZE,
                "vocab_size": Vocabulary::SIZE, "rms_norm_eps": 1e-6,
                "hidden_activation": "gelu_pytorch_tanh", "attention_bias": false,
                "tie_word_embeddings": true, "layer_types": layers(SLIDING + FULL, PERIOD),
                "sliding_window": WINDOW, "max_position_embeddings": 262144,
                "num_global_key_value_heads": full::Heads::SIZE,
                "global_head_dim": full::Head::SIZE, "attention_k_eq_v": true,
                "rope_parameters": {
                    "sliding_attention": {"rope_type": "default", "rope_theta": THETA[0]},
                    "full_attention": {
                        "rope_type": "proportional", "rope_theta": THETA[1],
                        "partial_rotary_factor":
                            full::Rotated::SIZE as f64 / full::Head::SIZE as f64,
                    },
                },
            })
        };
        let fp8 = json!({
            "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head", "re:.*embed_tokens.*", "re:.*vision.*"],
        });
        let values = json!({"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16});
        let mut ignored: Vec<_> = (0..60)
            .map(|layer| format!("model.language_model.layers.{layer}.self_attn*"))
            .collect();
        ignored.extend(["model.vision_tower*", "lm_head", "model.embed_vision*"].map(String::from));
        let nvfp4 = json!({
            "quant_method": "modelopt", "quant_algo": "NVFP4", "ignore": ignored,
            "config_groups": {"group_0": {
                "targets": ["Linear"], "weights": values, "input_activations": values,
            }},
            "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"},
        });
        [
            ("MuseGlimmerForCausalLM", muse, fp8),
            ("Gemma4ForCausalLM", gemma, nvfp4),
        ]
    }

    /// A decoder of two attention groups serves the one form its checkpoint stores: it refuses
    /// another declaration, none, a load that quantizes, and other modules left out, each by name.
    #[test]
    fn admits_grouped_decoders_as_their_checkpoints_store_them() {
        for (architecture, config, declared) in grouped() {
            let select = |config: &Value, asked: Option<Quantization>| {
                let source = Checkpoint {
                    configs: [("config.json".into(), config.clone())].into(),
                    ..Default::default()
                };
                let options = Options::new().architecture(architecture);
                select(DECODERS, &source, &options, asked).map(|listed| listed.size)
            };
            let with = |declared: &Value| {
                let mut config = config.clone();
                config["quantization_config"] = declared.clone();
                config
            };
            select(&with(&declared), None).unwrap();
            let named = |found: Result<_, Error>, field: &str| match found {
                Err(Error::Unsupported { name, .. }) => assert_eq!(name, field, "{architecture}"),
                other => panic!("{architecture} {field}: {other:?}"),
            };
            const DECLARED: &str = "config.json:quantization_config";
            named(select(&config, None), DECLARED);
            named(
                select(&config, Some(Quantization::Fp8Tensor)),
                "quantization",
            );
            let mut unscaled = declared.clone();
            unscaled.as_object_mut().unwrap().remove("kv_cache_scheme");
            if unscaled != declared {
                named(select(&with(&unscaled), None), DECLARED);
            }
            for key in ["ignore", "modules_to_not_convert"] {
                let mut fewer = declared.clone();
                if let Some(names) = fewer.get_mut(key) {
                    names.as_array_mut().unwrap().pop();
                    named(select(&with(&fewer), None), DECLARED);
                }
            }
            let channel = json!({
                "quant_method": "fp8", "activation_scheme": "static",
                "modules_to_not_convert": ["lm_head"],
            });
            named(select(&with(&channel), None), DECLARED);
            let mut wide = with(&declared);
            wide["hidden_size"] = json!(1);
            named(select(&wide, None), "config.json");
        }
    }
}
