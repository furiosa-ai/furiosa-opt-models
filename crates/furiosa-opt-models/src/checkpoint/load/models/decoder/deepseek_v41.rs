//! Checkpoint [`Load`] implementations for the 40-layer DeepSeek-V4.1 text backbone.

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};
use furiosa_opt_kernels::models::decoder::deepseek_v41::{
    DeepseekV41ForCausalLM, Layer, RouterGate,
};
use furiosa_opt_kernels::modules::residual::HyperConnection;

const C2A_SOURCES: [usize; 2] = [2, 8];
const C1A_INDEXERS: [usize; 4] = [24, 28, 32, 36];
const CONSUMERS: [usize; 30] = [
    3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 23, 25, 26, 27, 29, 30, 31, 33,
    34, 35, 37, 38, 39,
];

impl<W: Load, B: Load> Load for RouterGate<W, B> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            // Text-only enablement ignores the vision-span routing bias.
            l.ignore("bias_vl");
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", W::load))?;
            let bias = children.ask(l.field("bias", B::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self { weight, bias })
        })
    }
}

impl<Eng: Load, P: Load, B: Load, S: Load, ANorm: Load, Attn: Load, FNorm: Load, Ffn: Load> Load
    for Layer<Eng, HyperConnection<P, B, S>, ANorm, Attn, HyperConnection<P, B, S>, FNorm, Ffn>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let engram = children.ask(l.field("engram", Eng::load))?;
            let hc_attn = children.ask(load_hc(l, "hc_attn"))?;
            let attn_norm = children.ask(l.field("attn_norm", ANorm::load))?;
            let attn = children.ask(l.field("attn", Attn::load))?;
            let hc_ffn = children.ask(load_hc(l, "hc_ffn"))?;
            let ffn_norm = children.ask(l.field("ffn_norm", FNorm::load))?;
            let ffn = children.ask(l.field("ffn", Ffn::load))?;
            let ((((((engram, hc_attn), attn_norm), attn), hc_ffn), ffn_norm), ffn) = children
                .node(
                    engram
                        .zip(hc_attn)
                        .zip(attn_norm)
                        .zip(attn)
                        .zip(hc_ffn)
                        .zip(ffn_norm)
                        .zip(ffn),
                )?;
            Ok(Self {
                engram,
                hc_attn,
                attn_norm,
                attn,
                hc_ffn,
                ffn_norm,
                ffn,
            })
        })
    }
}

fn load_hc<P: Load, B: Load, S: Load>(
    loader: &mut Loader<'_>,
    prefix: &str,
) -> Result<HyperConnection<P, B, S>, Error> {
    let mut children = Children::default();
    let fn_weight = children.ask(loader.field(&format!("{prefix}_fn"), P::load))?;
    let base = children.ask(loader.field(&format!("{prefix}_base"), B::load))?;
    let scale = children.ask(loader.field(&format!("{prefix}_scale"), S::load))?;
    let ((fn_weight, base), scale) = children.node(fn_weight.zip(base).zip(scale))?;
    Ok(HyperConnection {
        fn_weight,
        base,
        scale,
    })
}

fn load_group<T: Load, const N: usize>(
    loader: &mut Loader<'_>,
    positions: [usize; N],
) -> Result<[T; N], Error> {
    let mut children = Children::default();
    let mut items = Vec::with_capacity(N);
    for pos in positions {
        items.push(children.ask(loader.field(&pos.to_string(), T::load))?);
    }
    let items = children.node(items.into_iter().collect::<Option<Vec<_>>>())?;
    Ok(items.try_into().ok().expect("exact layer group size"))
}

impl<
    Embed: Load,
    L0: Load,
    L1: Load,
    C2aSrc: Load,
    L14: Load,
    L20: Load,
    C1aIdx: Load,
    Consumer: Load,
    FinalNorm: Load,
    HeadProj: Load,
> Load
    for DeepseekV41ForCausalLM<
        Embed,
        L0,
        L1,
        C2aSrc,
        L14,
        L20,
        C1aIdx,
        Consumer,
        FinalNorm,
        HeadProj,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            // Text-only stage 1 skips vision tower, aligner, image delimiters, and MTP draft heads.
            for ignored in [
                "vision",
                "aligner",
                "image_start",
                "image_end",
                "image_newline",
                "mtp",
            ] {
                l.ignore(ignored);
            }
            let mut children = Children::default();
            let embed = children.ask(l.field("embed", Embed::load))?;
            let layers = children.ask(l.field("layers", |l| {
                l.strict(|l| {
                    let mut group = Children::default();
                    let l0 = group.ask(l.field("0", L0::load))?;
                    let l1 = group.ask(l.field("1", L1::load))?;
                    let c2a = group.ask(load_group(l, C2A_SOURCES))?;
                    let l14 = group.ask(l.field("14", L14::load))?;
                    let l20 = group.ask(l.field("20", L20::load))?;
                    let c1a = group.ask(load_group(l, C1A_INDEXERS))?;
                    let cons = group.ask(load_group(l, CONSUMERS))?;
                    group.node(l0.zip(l1).zip(c2a).zip(l14).zip(l20).zip(c1a).zip(cons))
                })
            }))?;
            let norm = children.ask(l.field("norm", FinalNorm::load))?;
            let head = children.ask(l.field("head", HeadProj::load))?;
            let (
                (
                    (
                        embed,
                        (
                            (
                                ((((layer_0, layer_1), c2a_sources), layer_14), layer_20),
                                c1a_indexers,
                            ),
                            consumers,
                        ),
                    ),
                    norm,
                ),
                head,
            ) = children.node(embed.zip(layers).zip(norm).zip(head))?;
            Ok(Self {
                embed,
                layer_0,
                layer_1,
                c2a_sources,
                layer_14,
                layer_20,
                c1a_indexers,
                consumers,
                norm,
                head,
            })
        })
    }
}
