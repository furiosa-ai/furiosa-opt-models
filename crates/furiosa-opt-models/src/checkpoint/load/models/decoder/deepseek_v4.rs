//! DeepSeek-V4's tree for eight chips, from the FP8 and MXFP4 weights that its checkpoint stores.
//!
//! - A leaf turns the tensors it reads into values in the checkpoint's order, and its mapping places
//!   them. Only the experts are packed by hand, as whole records.
//! - The last 64 features of a head, an entry or an index vector are rotary planes: the checkpoint
//!   interleaves the two sides of each, and the kernels keep the sides apart.

use furiosa_opt_kernels::models::decoder::deepseek_v4::{
    Attention, BlockScales, Blocks, Chips, Compressor, Decode, DeepseekV4ForCausalLM, Dense,
    DispatchTables, EntryPair, ExpertBlocks, ExpertCount, FLASH, FineBias, FinePool, GlobalRows,
    GroupBlockScales, GroupBlocks, GroupRows, GroupWidth, Groups, GroupsAndSpare, HalfExperts,
    Head, HeadBlocks, HeadDim, HeadTile, Heads, Hidden, IndexDim, IndexTop, IndexWidth, Inter,
    Joined, KeyPair, Lane, Lanes, Layer, Layers as Stacks, LocalExperts, LocalVocabulary, Mix,
    OGroups, OLora, OutputWidth, PAGE, PageEntries, Panels, Peer4, Phase, Prefill, QLora, Quads,
    QuarterExperts, QueryWidth, Rows, Selected, Selection, SharedExperts, Site, SiteColumns,
    SliceBlocks, SpareRows, Stack, StreamColumns, StreamWidth, Streams, Vocabulary, WaveRows,
    blank_entry,
};
use furiosa_opt_kernels::tensor::memory::{Depth, Memory};
use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use crate::checkpoint::transfer::{Layer as Stored, Source};
use crate::checkpoint::{Children, Load, Loader, Reader, TensorView};
use crate::tensor::{Tensor, host};
use crate::{Dtype, Error};

type Hid = Hidden<{ FLASH }>;
type Str = Streams<{ FLASH }>;
type Wide = StreamWidth<{ FLASH }>;
type Mixes = Mix<{ FLASH }>;
type Hds = Heads<{ FLASH }>;
type Dim = HeadDim<{ FLASH }>;
type Low = QLora<{ FLASH }>;
type OutLow = OLora<{ FLASH }>;
type OutGroups = OGroups<{ FLASH }>;
type Queries = QueryWidth<{ FLASH }>;
type Grouped = GroupWidth<{ FLASH }>;
type Outputs = OutputWidth<{ FLASH }>;
type Inner = Inter<{ FLASH }>;
type Experts = ExpertCount<{ FLASH }>;
type Idx = IndexDim<{ FLASH }>;
type IdxQueries = IndexWidth<{ FLASH }>;
type Vocab = Vocabulary<{ FLASH }>;
type LocalVocab = LocalVocabulary<{ FLASH }>;
type Local<P> = LocalExperts<{ FLASH }, P>;

/// The experts of each token, each beside an unused lane.
type HashTable = m![Vocab, { Symbol<Selected<{ FLASH }>> }, Lane];

const FP8: Quantization = Quantization::FP8_BLOCK;
/// The scale of FP8 activations.
const ACT_SCALE: f32 = 8.0;
const FP8_MAX: f32 = 448.0;
/// The lowest score, which no row reaches.
const LOWEST: f32 = -1e30;

/// A memory whose leaves take reads of their layers.
trait Placed: Memory {
    const LAYERS: usize = 1;

    fn place<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
        layers: Vec<Stored>,
    ) -> Self::Tensor<D, C, E>;
}

impl Placed for host::Storage {
    fn place<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
        layers: Vec<Stored>,
    ) -> Self::Tensor<D, C, E> {
        Source::new(layers, None)
    }
}

impl<const N: usize, X: Placed> Placed for (Depth<N>, X) {
    const LAYERS: usize = N;

    fn place<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
        layers: Vec<Stored>,
    ) -> Self::Tensor<D, C, E> {
        X::place::<D, C, m![{ Symbol<Depth<N>> }, { E }]>(layers)
    }
}

/// How a phase holds its experts.
trait Packed: Phase<{ FLASH }> {
    fn experts<X: Placed>(tree: &mut Tree<'_, '_>) -> Result<Option<Self::Experts<X>>, Error>;
}

impl Packed for Decode {
    fn experts<X: Placed>(tree: &mut Tree<'_, '_>) -> Result<Option<Self::Experts<X>>, Error> {
        let gate_up = tree.records::<Self, X, _>(GU_EXPERT_BYTES, pack_gate_up)?;
        let down = tree.records::<Self, X, _>(DN_EXPERT_BYTES, pack_down)?;
        Ok((gate_up.zip(down)).map(|(gate_up, down)| QuarterExperts { gate_up, down }))
    }
}

impl Packed for Prefill {
    fn experts<X: Placed>(tree: &mut Tree<'_, '_>) -> Result<Option<Self::Experts<X>>, Error> {
        let record = tree.records::<Self, X, _>(TP2_EXPERT_BYTES, pack_half)?;
        Ok(record.map(|record| HalfExperts { record }))
    }
}

/// One layer of the checkpoint, or what it stores beside its layers.
struct Part<'l, 'a> {
    loader: &'l mut Loader<'a>,
    layer: Option<usize>,
}

impl Part<'_, '_> {
    /// The tensor `name`, once its header is one that `admit` takes and of `shape`.
    fn stored(
        &mut self,
        name: &str,
        admit: impl Fn(Dtype) -> bool,
        shape: &[usize],
    ) -> Result<Tensor<host::Storage>, Error> {
        let name = match self.layer {
            Some(layer) => format!("layers.{layer}.{name}"),
            None => name.into(),
        };
        self.loader.field(&name, |l| {
            let (name, (dtype, stored)) = l.header()?;
            match admit(dtype) && stored == shape {
                true => Ok(l.stored(&name)),
                false => Err(Error::InvalidData {
                    name,
                    reason: format!("{dtype} of shape {stored:?}, the leaf holds {shape:?}"),
                }),
            }
        })
    }

    fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Reader<Vec<f32>>, Error> {
        let stored = self.stored(name, Dtype::is_float, shape)?;
        Ok(Reader::new(move || {
            Ok(stored.view().floats().expect("a float dtype was admitted"))
        }))
    }

    /// Bytes of `dtype`, refused if one is among `invalid`, the codes of no finite value.
    fn finite(
        &mut self,
        name: &str,
        dtype: Dtype,
        shape: &[usize],
        invalid: &'static [u8],
    ) -> Result<Reader<Vec<u8>>, Error> {
        let stored = self.stored(name, |found| found == dtype, shape)?;
        let name = name.to_owned();
        Ok(Reader::new(move || {
            let codes = stored.view().data();
            match codes.par_iter().any(|code| invalid.contains(code)) {
                false => Ok(codes.to_vec()),
                true => Err(Error::InvalidData {
                    name: name.clone(),
                    reason: "holds a value that is not finite".into(),
                }),
            }
        }))
    }

    /// The scale of the layer's cached FP8 rows: 16 where the gains leave them room, else 8.
    fn cache_scale(&mut self) -> Result<Reader<f32>, Error> {
        let mut gains = vec![self.floats("attn.kv_norm.weight", &[Dim::SIZE])?];
        if self.layer.is_some_and(|layer| layer >= 2) {
            gains.push(self.floats("attn.compressor.norm.weight", &[Dim::SIZE])?);
        }
        Ok(Reader::new(move || {
            let peak = gains.iter().try_fold(0.0_f32, |peak, gains| {
                let gains = gains.read()?;
                Ok::<_, Error>(gains.iter().fold(peak, |peak, gain| peak.max(gain.abs())))
            })?;
            let fits = peak * (Dim::SIZE as f32).sqrt() <= 28.0;
            Ok(if fits { 16.0 } else { 8.0 })
        }))
    }

    /// The gains `name` of cached rows, times the scale of the cache.
    fn cached_gain(&mut self, name: &str) -> Result<Reader<Vec<bf16>>, Error> {
        let (gains, scale) = (self.floats(name, &[Dim::SIZE])?, self.cache_scale()?);
        Ok(Reader::new(move || {
            let scale = scale.read()?;
            let gains = turned(&gains.read()?, Dim::SIZE, 1);
            Ok(gains
                .iter()
                .map(|gain| bf16::from_f32(gain * scale))
                .collect())
        }))
    }

    /// The six tensors of expert `at`: the weight, then the scale, of its gate, down and up.
    fn expert(&mut self, at: usize) -> Result<[Tensor<host::Storage>; 6], Error> {
        let mut children = Children::default();
        let mut projection = |name: &str, [out, width]: [usize; 2]| {
            let name = format!("ffn.experts.{at}.{name}");
            let codes = |found| found == Dtype::I8;
            let weight = self.stored(&format!("{name}.weight"), codes, &[out, width / 2]);
            let weight = children.ask(weight)?;
            let scales = |found| found == Dtype::F8E8M0;
            let scale = self.stored(&format!("{name}.scale"), scales, &[out, width / 32]);
            Ok::<_, Error>(weight.zip(children.ask(scale)?))
        };
        let gate = projection("w1", [MOE_INTER, HIDDEN])?;
        let down = projection("w2", [HIDDEN, MOE_INTER])?;
        let up = projection("w3", [MOE_INTER, HIDDEN])?;
        let parts = gate.zip(down).zip(up);
        children.node(parts.map(|((gate, down), up)| [gate.0, gate.1, down.0, down.1, up.0, up.1]))
    }
}

/// The leaves of a tree. Layer `at` of a stack is layer `number(at)` of the checkpoint.
struct Tree<'l, 'a> {
    loader: &'l mut Loader<'a>,
    children: Children,
    number: fn(usize) -> Option<usize>,
}

impl Tree<'_, '_> {
    fn images<X: Placed, D: MaterializableScalar, E: M + 'static>(
        &mut self,
        mut parse: impl FnMut(&mut Part<'_, '_>) -> Result<Reader<HostBuffer>, Error>,
    ) -> Result<Option<X::Tensor<D, Chips, E>>, Error> {
        let number = self.number;
        let mut children = Children::default();
        let layers = (0..X::LAYERS)
            .map(|at| {
                let mut read = |loader: &mut Loader<'_>| {
                    let layer = number(at);
                    parse(&mut Part { loader, layer })
                };
                let image = children.ask(match self.loader.is_optional() {
                    true => self.loader.optional(read),
                    false => read(self.loader).map(Some),
                })?;
                Ok(image.map(|image| image.map_or(Stored::Absent, Stored::Stored)))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let layers = children.node(layers.into_iter().collect());
        Ok(self.children.ask(layers)?.map(X::place::<D, Chips, E>))
    }

    /// A leaf whose values `parse` reads in the order `L`, those of each chip of `Held` in turn; the
    /// other chips repeat them.
    fn sharded<
        X: Placed,
        D: MaterializableScalar,
        E: M + 'static,
        L: M + 'static,
        Held: M + 'static,
    >(
        &mut self,
        mut parse: impl FnMut(&mut Part<'_, '_>) -> Result<Reader<Vec<D>>, Error>,
    ) -> Result<Option<X::Tensor<D, Chips, E>>, Error> {
        self.images::<X, D, E>(|part| Ok(parse(part)?.map(place::<D, E, L, Held>)))
    }

    /// [`Self::sharded`] whose chips all hold the same.
    fn leaf<X: Placed, D: MaterializableScalar, E: M + 'static, L: M + 'static>(
        &mut self,
        parse: impl FnMut(&mut Part<'_, '_>) -> Result<Reader<Vec<D>>, Error>,
    ) -> Result<Option<X::Tensor<D, Chips, E>>, Error> {
        self.sharded::<X, D, E, L, m![1]>(parse)
    }

    /// A leaf the checkpoint does not store, in its own order; an update leaves it out.
    fn table<
        X: Placed,
        D: MaterializableScalar + Send + Sync,
        E: M + 'static,
        Held: M + 'static,
    >(
        &mut self,
        values: impl FnOnce() -> Vec<D>,
    ) -> Option<X::Tensor<D, Chips, E>> {
        let image = match self.loader.is_optional() {
            true => Stored::Absent,
            false => {
                let values = values();
                Stored::Stored(Reader::new(move || {
                    Ok(place::<D, E, E, Held>(values.clone()))
                }))
            }
        };
        Some(X::place::<D, Chips, E>(vec![image; X::LAYERS]))
    }

    /// The floats `name` as BF16, those of each `dim` rows of `run` [`turned`].
    fn bf16<X: Placed, E: M + 'static, L: M + 'static>(
        &mut self,
        name: &str,
        shape: &[usize],
        planes: Option<[usize; 2]>,
    ) -> Result<Option<X::Tensor<bf16, Chips, E>>, Error> {
        self.leaf::<X, bf16, E, L>(|part| {
            Ok(part.floats(name, shape)?.map(move |values| {
                let values = match planes {
                    Some([dim, run]) => turned(&values, dim, run),
                    None => values,
                };
                values.into_iter().map(bf16::from_f32).collect()
            }))
        })
    }

    fn fp32<X: Placed, E: M + 'static, L: M + 'static>(
        &mut self,
        name: &str,
        shape: &[usize],
        change: impl Fn(Vec<f32>) -> Vec<f32> + Clone + Send + Sync + 'static,
    ) -> Result<Option<X::Tensor<f32, Chips, E>>, Error> {
        self.leaf::<X, f32, E, L>(|part| Ok(part.floats(name, shape)?.map(change.clone())))
    }

    /// The FP8 projection `name` of `shape`, its codes read as `L` and one scale for each 128 by 128.
    fn scaled<X: Placed, E: M + 'static, L: M + 'static, S: M + 'static>(
        &mut self,
        name: &str,
        [out, width]: [usize; 2],
        planes: Option<[usize; 2]>,
    ) -> Result<Option<Scaled<X::Tensor<f8e4m3, Chips, E>, X::Tensor<f32, Chips, S>, { FP8 }>>, Error>
    {
        let codes = self.leaf::<X, f8e4m3, E, L>(|part| {
            let name = format!("{name}.weight");
            let codes = part.finite(&name, Dtype::F8E4M3, &[out, width], &[0x7f, 0xff])?;
            Ok(codes.map(move |codes| {
                let codes = match planes {
                    Some([dim, run]) => turned(&codes, dim, run),
                    None => codes,
                };
                (codes.into_iter())
                    .map(|code| <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]))
                    .collect()
            }))
        })?;
        let scales = self.leaf::<X, f32, S, S>(|part| {
            let name = format!("{name}.scale");
            let shape = [out / 128, width / 128];
            let scales = part.finite(&name, Dtype::F8E8M0, &shape, &[0xff])?;
            Ok(scales.map(|scales| {
                (scales.into_iter())
                    .flat_map(|exponent| [2.0_f32.powi(i32::from(exponent) - 127); Lanes::SIZE])
                    .collect()
            }))
        })?;
        Ok(codes.zip(scales).map(|(codes, scales)| Scaled {
            codes,
            scales,
            extra: (),
        }))
    }

    fn dense<X: Placed, I: AxisName, O: AxisName>(
        &mut self,
        name: &str,
        planes: Option<[usize; 2]>,
    ) -> Result<Option<Dense<{ FP8 }, X, I, O>>, Error> {
        self.scaled::<X, Blocks<I, O>, m![O, I], BlockScales<I, O>>(
            name,
            [O::SIZE, I::SIZE],
            planes,
        )
    }

    /// The records of `bytes` that `pack` makes of the experts of each chip, whose place among the
    /// chips that split them it takes.
    fn records<P: Phase<{ FLASH }>, X: Placed, E: M + 'static>(
        &mut self,
        bytes: usize,
        pack: fn(&Expert<'_>, usize) -> Vec<u8>,
    ) -> Result<Option<X::Tensor<i8, Chips, E>>, Error> {
        self.images::<X, i8, E>(|part| {
            let mut children = Children::default();
            let experts = (0..Experts::SIZE)
                .map(|at| children.ask(part.expert(at)))
                .collect::<Result<Vec<_>, _>>()?;
            let experts = children.node(experts.into_iter().collect::<Option<Vec<_>>>())?;
            Ok(Reader::new(move || {
                let mut image = vec![0; Chips::SIZE * E::SIZE];
                (image.par_chunks_mut(bytes).enumerate()).for_each(|(at, record)| {
                    let (chip, at) = (at / Local::<P>::SIZE, at % Local::<P>::SIZE);
                    let [gate, gate_scale, down, down_scale, up, up_scale] =
                        &experts[first_expert::<P>(chip) + at];
                    let expert = Expert {
                        gate: Proj {
                            weight: gate.bytes(),
                            scale: gate_scale.bytes(),
                        },
                        up: Proj {
                            weight: up.bytes(),
                            scale: up_scale.bytes(),
                        },
                        down: Proj {
                            weight: down.bytes(),
                            scale: down_scale.bytes(),
                        },
                    };
                    record.copy_from_slice(&pack(&expert, chip % P::SHARE));
                });
                Ok(HostBuffer::from_vec(image))
            }))
        })
    }

    fn site<X: Placed>(&mut self, name: &str) -> Result<Option<Site<{ FLASH }, X>>, Error> {
        let weight = self.bf16::<X, SiteColumns<Hid, Mixes, Str>, m![Mixes, Str, Hid]>(
            &format!("hc_{name}_fn"),
            &[Mixes::SIZE, Wide::SIZE],
            None,
        )?;
        // One scale each for the weights into the branch, out of it, and between the streams.
        let scale =
            self.fp32::<X, m![Mixes], m![Mixes]>(&format!("hc_{name}_scale"), &[3], |scales| {
                (0..Mixes::SIZE)
                    .map(|at| scales[(at / Str::SIZE).min(2)])
                    .collect()
            })?;
        let base = format!("hc_{name}_base");
        let base = self.fp32::<X, m![Mixes], m![Mixes]>(&base, &[Mixes::SIZE], |base| base)?;
        let norm = format!("{name}_norm.weight");
        let norm = self.bf16::<X, m![Hid], m![Hid]>(&norm, &[Hid::SIZE], None)?;
        Ok((|| {
            Some(Site {
                weight: weight?,
                scale: scale?,
                base: base?,
                norm: norm?,
            })
        })())
    }

    fn attention<X: Placed>(&mut self) -> Result<Option<Attention<{ FLASH }, { FP8 }, X>>, Error> {
        let wq_a = self.dense::<X, Hid, Low>("attn.wq_a", None)?;
        let q_norm = self.bf16::<X, m![Low], m![Low]>("attn.q_norm.weight", &[Low::SIZE], None)?;
        let wq_b = self
            .scaled::<X, SliceBlocks<Low, Queries>, m![Queries, Low], BlockScales<Low, Queries>>(
                "attn.wq_b",
                [Queries::SIZE, Low::SIZE],
                Some([Dim::SIZE, Low::SIZE]),
            )?;
        let wkv = self.dense::<X, Hid, Dim>("attn.wkv", Some([Dim::SIZE, Hid::SIZE]))?;
        let kv_norm =
            self.leaf::<X, bf16, m![Dim], m![Dim]>(|part| part.cached_gain("attn.kv_norm.weight"))?;
        let kv_scale_is16 = self.leaf::<X, i32, m![1], m![1]>(|part| {
            Ok(part
                .cache_scale()?
                .map(|scale| vec![i32::from(scale == 16.0)]))
        })?;
        let attn_sink =
            self.fp32::<X, m![Hds], m![Hds]>("attn.attn_sink", &[Hds::SIZE], |sink| sink)?;
        let wo_a = self.scaled::<
            X,
            GroupBlocks<OutGroups, Grouped, OutLow>,
            m![OutGroups, OutLow, Grouped],
            GroupBlockScales<OutGroups, Grouped, OutLow>,
        >(
            "attn.wo_a",
            [OutGroups::SIZE * OutLow::SIZE, Grouped::SIZE],
            Some([Dim::SIZE, 1]),
        )?;
        let wo_b = self.dense::<X, Outputs, Hid>("attn.wo_b", None)?;
        Ok((|| {
            Some(Attention {
                wq_a: wq_a?,
                q_norm: q_norm?,
                wq_b: wq_b?,
                wkv: wkv?,
                kv_norm: kv_norm?,
                kv_scale_is16: kv_scale_is16?,
                attn_sink: attn_sink?,
                wo_a: wo_a?,
                wo_b: wo_b?,
            })
        })())
    }

    fn layer<X: Placed, P: Packed>(
        &mut self,
    ) -> Result<Option<Layer<{ FLASH }, { FP8 }, X, P::Experts<X>>>, Error> {
        let attn_site = self.site("attn")?;
        let attn = self.attention()?;
        let ffn_site = self.site("ffn")?;
        let gate = self.bf16::<X, Panels<Hid, Experts>, m![Experts, Hid]>(
            "ffn.gate.weight",
            &[Experts::SIZE, Hid::SIZE],
            None,
        )?;
        let w1 = self.dense::<X, Hid, Inner>("ffn.shared_experts.w1", None)?;
        let w2 = self.dense::<X, Inner, Hid>("ffn.shared_experts.w2", None)?;
        let w3 = self.dense::<X, Hid, Inner>("ffn.shared_experts.w3", None)?;
        let experts = P::experts::<X>(self)?;
        Ok((|| {
            Some(Layer {
                attn_site: attn_site?,
                attn: attn?,
                ffn_site: ffn_site?,
                gate: gate?,
                shared_experts: SharedExperts {
                    w1: w1?,
                    w2: w2?,
                    w3: w3?,
                },
                experts: experts?,
            })
        })())
    }

    /// The compressor `name`, whose norm `gain` reads and whose biases `bias` completes.
    fn compressor<X: Placed, Out: AxisName, D: AxisName, Bias: M + 'static>(
        &mut self,
        name: &str,
        positions: usize,
        gain: impl Fn(&mut Part<'_, '_>, &str) -> Result<Reader<Vec<bf16>>, Error>,
        bias: fn(Vec<f32>) -> Vec<f32>,
    ) -> Result<Option<Compressor<{ FLASH }, X, Out, D, Bias>>, Error> {
        let mut panels = |name: String| {
            let planes = Some([D::SIZE, Hid::SIZE]);
            self.bf16::<X, Panels<Hid, Out>, m![Out, Hid]>(&name, &[Out::SIZE, Hid::SIZE], planes)
        };
        let wgate = panels(format!("{name}.wgate.weight"))?;
        let wkv = panels(format!("{name}.wkv.weight"))?;
        let norm = format!("{name}.norm.weight");
        let norm = self.leaf::<X, bf16, m![D], m![D]>(|part| gain(part, &norm))?;
        let shape = [positions, Out::SIZE];
        let ape = self.fp32::<X, Bias, Bias>(&format!("{name}.ape"), &shape, move |values| {
            bias(turned(&values, D::SIZE, 1))
        })?;
        Ok((|| {
            Some(Compressor {
                wgate: wgate?,
                wkv: wkv?,
                norm: norm?,
                ape: ape?,
            })
        })())
    }

    fn fine<X: Placed>(&mut self) -> Result<Option<FinePool<{ FLASH }, { FP8 }, X>>, Error> {
        const POSITIONS: usize = 4;
        let entry = self.compressor::<X, EntryPair<{ FLASH }>, Dim, FineBias<Dim>>(
            "attn.compressor",
            POSITIONS,
            |part, name| part.cached_gain(name),
            |bias| bias,
        )?;
        let key = self.compressor::<X, KeyPair<{ FLASH }>, Idx, FineBias<Idx>>(
            "attn.indexer.compressor",
            POSITIONS,
            |part, name| {
                Ok(part.floats(name, &[Idx::SIZE])?.map(|gains| {
                    let scale = 1.0 / key_scale(&gains);
                    (turned(&gains, Idx::SIZE, 1).into_iter())
                        .map(|gain| bf16::from_f32(gain * scale))
                        .collect()
                }))
            },
            |bias| bias,
        )?;
        let planes = Some([Idx::SIZE, Low::SIZE]);
        let wq_b = self.dense::<X, Low, IdxQueries>("attn.indexer.wq_b", planes)?;
        let wp = self.bf16::<X, Panels<Hid, Hds>, m![Hds, Hid]>(
            "attn.indexer.weights_proj.weight",
            &[Hds::SIZE, Hid::SIZE],
            None,
        )?;
        Ok((|| {
            Some(FinePool {
                entry: entry?,
                key: key?,
                wq_b: wq_b?,
                wp: wp?,
            })
        })())
    }

    fn head<X: Placed>(&mut self) -> Result<Option<Head<{ FLASH }, X>>, Error> {
        let hc_fn = self.fp32::<X, StreamColumns<Wide, Str>, m![Str, Wide]>(
            "hc_head_fn",
            &[Str::SIZE, Wide::SIZE],
            |weights| weights,
        )?;
        let hc_scale = self
            .fp32::<X, m![Str], m![Str]>("hc_head_scale", &[1], |scale| scale.repeat(Str::SIZE))?;
        let hc_base =
            self.fp32::<X, m![Str], m![Str]>("hc_head_base", &[Str::SIZE], |base| base)?;
        let norm = self.bf16::<X, m![Hid], m![Hid]>("norm.weight", &[Hid::SIZE], None)?;
        let shape = [FLASH.vocab, Hid::SIZE];
        let weight = self
            .sharded::<X, f8e4m3, HeadBlocks<LocalVocab, Hid>, m![LocalVocab, Hid], Peer4>(
                |part| {
                    Ok(part.floats("head.weight", &shape)?.map(|weights| {
                        let inverse = 1.0 / head_scale(&weights);
                        let mut codes = Vec::with_capacity(Vocab::SIZE * Hid::SIZE);
                        (weights.par_iter())
                            .map(|weight| {
                                f8e4m3::from_f32((weight * inverse).clamp(-FP8_MAX, FP8_MAX))
                            })
                            .collect_into_vec(&mut codes);
                        codes.resize(Vocab::SIZE * Hid::SIZE, f8e4m3::from_f32(0.0));
                        codes
                    }))
                },
            )?;
        let scale = self.leaf::<X, f32, m![1 # 8], m![1 # 8]>(|part| {
            let weights = part.floats("head.weight", &shape)?;
            Ok(weights.map(|weights| vec![head_scale(&weights) / ACT_SCALE; Lanes::SIZE]))
        })?;
        let first = |shard: usize, row: usize| shard * LocalVocab::SIZE + row;
        let mask = self.table::<X, f32, m![HeadTile, Lanes], Peer4>(|| {
            let last = LocalVocab::SIZE - HeadTile::SIZE;
            in_lanes(shards(|shard, row| {
                match first(shard, last + row) < FLASH.vocab {
                    true => 0.0,
                    false => f32::MIN / 32.0,
                }
            }))
        });
        let reversed = self.table::<X, i32, m![HeadTile, Lanes], Peer4>(|| {
            in_lanes(shards(|shard, row| {
                (Vocab::SIZE - 1 - first(shard, row)) as i32
            }))
        });
        Ok((|| {
            Some(Head {
                hc_fn: hc_fn?,
                hc_scale: hc_scale?,
                hc_base: hc_base?,
                norm: norm?,
                weight: weight?,
                scale: scale?,
                mask: mask?,
                reversed: reversed?,
            })
        })())
    }

    fn selection<X: Placed, P: Phase<{ FLASH }>>(&mut self) -> Option<Selection<{ FLASH }, X>> {
        const STEPS: usize = 16;
        /// Entries of a page that one of a chunk's eight pages names.
        const PAGE_TOKENS: usize = 32;
        const TOP: usize = FLASH.index_topk;
        let quarters = WaveRows::SIZE * Quads::SIZE;
        Some(Selection {
            hadamard: self.table::<X, bf16, _, m![1]>(|| {
                let unit = 1.0 / (Idx::SIZE as f32).sqrt();
                let sign = |row: usize, at: usize| match (row & at).count_ones() % 2 {
                    0 => bf16::from_f32(unit),
                    _ => bf16::from_f32(-unit),
                };
                (0..Idx::SIZE)
                    .flat_map(|row| (0..Idx::SIZE).map(move |at| sign(row, plane(Idx::SIZE, at))))
                    .collect()
            })?,
            ranks: self.table::<X, i32, _, m![1]>(|| {
                (0..quarters * PageEntries::SIZE)
                    .map(|at| (at % PAGE_TOKENS) as i32)
                    .collect()
            })?,
            bisection: self.table::<X, i32, _, m![1]>(|| {
                in_lanes((0..quarters * STEPS).map(|at| 1 << (STEPS - 1 - at % STEPS)))
            })?,
            reversed: self.table::<X, i32, _, m![1]>(|| {
                (0..WaveRows::SIZE * TOP)
                    .map(|at| (TOP - 1 - at % TOP) as i32)
                    .collect()
            })?,
            // Neighbors read the two layers of a pool in turn.
            blank: self.table::<X, i32, m![WaveRows, { Symbol<IndexTop<{ FLASH }>> }], m![1]>(
                || {
                    (0..WaveRows::SIZE * TOP)
                        .map(|at| {
                            let layer = at % 2 * P::PAGES * PAGE;
                            (layer + blank_entry::<{ FLASH }, P>(at)) as i32
                        })
                        .collect()
                },
            )?,
        })
    }

    fn dispatch<X: Placed, P: Phase<{ FLASH }>>(
        &mut self,
    ) -> Option<DispatchTables<{ FLASH }, P, X>> {
        let counted = |count: usize| (0..count as i32).collect::<Vec<_>>();
        let (local, picks) = (Local::<P>::SIZE, FLASH.experts_per_tok);
        let spare = GlobalRows::<{ FLASH }, P>::SIZE * picks;
        let spares = SpareRows::SIZE * picks;
        // Spare slots of each of eight neighboring experts.
        let share = spares / Lanes::SIZE;
        Some(DispatchTables {
            row_base: self.table::<X, i32, m![1 # 8], Chips>(|| {
                in_lanes((0..Chips::SIZE).map(|chip| (chip * P::ROWS) as i32))
            })?,
            rows: self.table::<X, i32, Symbol<Rows<{ FLASH }, P>>, m![1]>(|| counted(P::ROWS))?,
            experts: self.table::<X, i32, m![Experts], m![1]>(|| counted(Experts::SIZE))?,
            reversed: self.table::<X, i32, m![Experts], m![1]>(|| {
                counted(Experts::SIZE).into_iter().rev().collect()
            })?,
            expert_shift: self.table::<X, i32, m![{ Symbol<Local<P>> }, Lanes], Chips>(|| {
                in_lanes((0..Chips::SIZE).flat_map(|chip| {
                    (0..local).map(move |at| ((first_expert::<P>(chip) + at) as i32) << 16)
                }))
            })?,
            spare_base: self.table::<X, i32, m![{ Symbol<Local<P>> }, Lanes], m![1]>(|| {
                in_lanes((0..local).map(|at| (spare + at % Lanes::SIZE * share) as i32))
            })?,
            // The later rows start over a third in, which stays within the expert's share.
            spare_rows: self.table::<X, i32, m![SpareRows], m![1]>(|| {
                (0..SpareRows::SIZE as i32)
                    .map(|row| row % 32 + row / 32 * 16)
                    .collect()
            })?,
            blocks: self.table::<X, i32, _, m![1]>(|| {
                counted(ExpertBlocks::<{ FLASH }, P>::SIZE).repeat(local)
            })?,
            blank_slots: self.table::<X, i32, m![
                { Symbol<Groups<{ FLASH }, P>> },
                { Symbol<Joined<{ FLASH }, P>> },
                { Symbol<GroupRows<{ FLASH }, P>> }
            ], m![1]>(|| {
                let step = share.min(P::SCATTER_ROWS);
                (0..P::GROUPS * P::JOINED * P::GROUP_ROWS)
                    .map(|at| {
                        let (place, row) = (at / P::GROUP_ROWS, at % P::GROUP_ROWS);
                        let (group, expert) = (place / P::JOINED, place % P::JOINED);
                        let (tile, row) = (row / P::SCATTER_ROWS, row % P::SCATTER_ROWS);
                        let tile = group * 64 + tile * P::JOINED + expert;
                        ((spare + (tile * step + row) % spares) * Hid::SIZE) as i32
                    })
                    .collect()
            })?,
            blank_words: self.table::<X, i32, _, m![1]>(|| {
                vec![0; GroupsAndSpare::<{ FLASH }, P>::SIZE * P::JOINED * SpareRows::SIZE]
            })?,
        })
    }
}

impl<X: Placed, P: Packed> Load
    for DeepseekV4ForCausalLM<{ FLASH }, { FP8 }, X, P, Stack<{ FLASH }, { FP8 }, X, P>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|loader| {
            // The draft layers, which predict tokens past the next.
            loader.ignore("mtp");
            let mut tree = Tree {
                loader,
                children: Children::default(),
                number: |_| None,
            };
            let embed = tree.leaf::<X, bf16, m![Vocab, Hid], m![Vocab, Hid]>(|part| {
                let table = part.floats("embed.weight", &[FLASH.vocab, Hid::SIZE])?;
                Ok(table.map(|values| {
                    let mut table: Vec<_> = values.into_iter().map(bf16::from_f32).collect();
                    table.resize(Vocab::SIZE * Hid::SIZE, bf16::from_f32(0.0));
                    table
                }))
            })?;
            let head = tree.head()?;
            let selection = tree.selection::<X, P>();
            let dispatch = tree.dispatch::<X, P>();

            tree.number = Some;
            let every = tree.layer::<_, P>()?;
            let hash = tree.leaf::<(Depth<{ FLASH.hash_layers }>, X), i32, HashTable, HashTable>(
                |part| {
                    let shape = [FLASH.vocab, FLASH.experts_per_tok];
                    let table =
                        part.stored("ffn.gate.tid2eid", |found| found == Dtype::I64, &shape)?;
                    Ok(Reader::new(move || {
                        let mut experts: Vec<_> = (table.view().data().as_chunks::<8>().0.iter())
                            .flat_map(|&expert| [i64::from_le_bytes(expert) as i32, 0])
                            .collect();
                        experts.resize(Vocab::SIZE * FLASH.experts_per_tok * 2, 0);
                        Ok(experts)
                    }))
                },
            )?;
            tree.number = |at| Some(FLASH.hash_layers + at);
            let bias = tree
                .fp32::<(Depth<{ FLASH.routed_layers() }>, X), m![Experts], m![Experts]>(
                    "ffn.gate.bias",
                    &[Experts::SIZE],
                    |bias| bias,
                )?;
            tree.number = |at| Some(2 + 2 * at);
            let fine = tree.fine()?;
            tree.number = |at| Some(3 + 2 * at);
            let coarse = tree.compressor(
                "attn.compressor",
                128,
                |part, name| part.cached_gain(name),
                |mut bias| {
                    bias.extend([LOWEST; Dim::SIZE]);
                    bias.extend([0.0; Dim::SIZE]);
                    bias
                },
            )?;
            let model = || {
                Some(Self {
                    embed: embed?,
                    layers: Stacks {
                        every: every?,
                        hash: hash?,
                        bias: bias?,
                        fine: fine?,
                        coarse: coarse?,
                    },
                    head: head?,
                    selection: selection?,
                    dispatch: dispatch?,
                })
            };
            tree.children.node(model())
        })
    }
}

/// The image of `values`, laid out in `L` for each chip of `Held` in turn, of a leaf of `E` cells.
fn place<D: MaterializableScalar, E: M, L: M, Held: M + 'static>(values: Vec<D>) -> HostBuffer {
    let host = HostTensor::<D, m![{ Held }, { L }]>::from_vec(values);
    let image = TensorView::lay_out(host, &Held::to_value().pair(E::to_value()));
    match Chips::SIZE / Held::SIZE {
        1 => image,
        copies => HostBuffer::from_vec(image.repeat(copies)),
    }
}

/// Where the checkpoint keeps feature `at` of `dim`: the last 64 are 32 planes of two sides each.
fn plane(dim: usize, at: usize) -> usize {
    const PLANES: usize = 32;
    let first = dim - 2 * PLANES;
    match at.checked_sub(first) {
        None => at,
        Some(at) => first + at % PLANES * 2 + at / PLANES,
    }
}

/// `values` with the sides of the rotary planes apart: features in groups of `dim`, each a run of
/// `run` values.
fn turned<T: Copy + Send + Sync>(values: &[T], dim: usize, run: usize) -> Vec<T> {
    (values.par_chunks_exact(dim * run))
        .flat_map_iter(|group| {
            (0..dim).flat_map(move |at| group[plane(dim, at) * run..][..run].iter().copied())
        })
        .collect()
}

/// The power of two that brings index vectors of these gains to about 1.9 a coordinate.
fn key_scale(gains: &[f32]) -> f32 {
    let mean = gains.iter().map(|gain| gain * gain).sum::<f32>() / gains.len() as f32;
    match mean > 0.0 {
        true => 2.0_f32.powi((mean.sqrt() / 1.9).log2().round() as i32),
        false => 1.0,
    }
}

/// The FP32 scale of the head's E4M3 codes.
fn head_scale(weights: &[f32]) -> f32 {
    let peak = weights.par_iter().map(|weight| weight.abs());
    (peak.reduce(|| 0.0, f32::max) / FP8_MAX).max(1e-6)
}

/// `f` of each row of a head tile, for each of the four parts of the vocabulary.
fn shards<T>(f: impl Fn(usize, usize) -> T) -> impl Iterator<Item = T> {
    (0..Peer4::SIZE * HeadTile::SIZE).map(move |at| f(at / HeadTile::SIZE, at % HeadTile::SIZE))
}

fn in_lanes<T: Copy>(values: impl IntoIterator<Item = T>) -> Vec<T> {
    (values.into_iter())
        .flat_map(|value| [value; Lanes::SIZE])
        .collect()
}

/// The first expert that `chip` holds.
fn first_expert<P: Phase<{ FLASH }>>(chip: usize) -> usize {
    chip / P::SHARE * Local::<P>::SIZE
}

const HIDDEN: usize = Hid::SIZE;
const MOE_INTER: usize = Inner::SIZE;

const GU_EXPERT_BYTES: usize = 64 * 37 * 1024;
const DN_EXPERT_BYTES: usize = 8 * 8 * 18 * 1024;
const TP2_EXPERT_BYTES: usize = 128 * 55 * 1024;

const SWIGLU_LIMIT: f32 = 10.0;
const DOWN_PRESCALE: f32 = (1u32 << 12) as f32;

/// One MXFP4 projection: packed E2M1 nibbles and UE8M0 block-32 scales.
struct Proj<'a> {
    weight: &'a [u8],
    scale: &'a [u8],
}

/// The three routed projections of one expert in MXFP4 format.
struct Expert<'a> {
    gate: Proj<'a>,
    up: Proj<'a>,
    down: Proj<'a>,
}

/// Converts UE8M0 block-32 scales into bit-exact E4M3 block-16 scales and an `f32` global scale.
///
/// Positive E4M3 represents all 18 powers of two from `2^-9` to `2^8` exactly, so any block scale
/// within `2^17` of the matrix maximum reconstructs at 0.0 ULP.
fn mxfp4_to_nvfp4(scales: &[u8]) -> (Vec<u8>, f32) {
    let e_max = scales
        .iter()
        .copied()
        .filter(|&e| e != 0 && e != 0xff)
        .max()
        .unwrap_or(0);
    if e_max == 0 {
        return (vec![0u8; scales.len() * 2], 0.0);
    }

    let global = 2.0_f32.powi(i32::from(e_max) - 127 - 8);
    let mut out = Vec::with_capacity(scales.len() * 2);
    for &e in scales {
        let code = if e == 0 || e == 0xff {
            0u8
        } else {
            let diff = e_max - e;
            match diff {
                0..=14 => (15 - diff) << 3,
                15 => 0x04,
                16 => 0x02,
                17 => 0x01,
                _ => 0x00,
            }
        };
        out.push(code);
        out.push(code);
    }
    (out, global)
}

/// Exact round-to-nearest-even division by 8 in FP8 E4M3.
fn eighth_rne(code: u8) -> u8 {
    let (sign, exp, man) = (code & 0x80, (code >> 3) & 15, code & 7);
    if exp >= 4 {
        return sign | ((exp - 3) << 3) | man;
    }
    if exp == 0 {
        return sign | u8::from(man > 4);
    }
    let sig = 8 | man;
    let sh = 4 - exp;
    let q = sig >> sh;
    let rem = sig & ((1 << sh) - 1);
    let half = 1 << (sh - 1);
    sign | (q + u8::from(rem > half || (rem == half && (q & 1) == 1)))
}

/// Packs the gate and up projections of an expert for chip `rank` of the four that split it.
fn pack_gate_up(expert: &Expert<'_>, rank: usize) -> Vec<u8> {
    let (s1, f1) = mxfp4_to_nvfp4(expert.gate.scale);
    let (s3, f3) = mxfp4_to_nvfp4(expert.up.scale);
    let (_, f2) = mxfp4_to_nvfp4(expert.down.scale);

    let mut hdr = [0u8; 1024];
    for (lanes, scale) in hdr.chunks_exact_mut(32).zip([f1, f3, f2 * 2.0]) {
        lanes.copy_from_slice(&scale.to_le_bytes().repeat(8));
    }

    let mut gu = vec![0u8; GU_EXPERT_BYTES];
    for (kh, slice) in gu.chunks_exact_mut(37 * 1024).enumerate() {
        for f in 0..512 {
            let block = (512 * rank + f) * 64 + kh;
            let sc = block * 32;
            slice[f * 32..f * 32 + 32].copy_from_slice(&expert.gate.weight[sc..sc + 32]);
            slice[16384 + f * 32..16384 + f * 32 + 32]
                .copy_from_slice(&expert.up.weight[sc..sc + 32]);
            let ss = block * 4;
            for b in 0..4 {
                slice[32768 + f * 4 + b] = eighth_rne(s1[ss + b]);
                slice[34816 + f * 4 + b] = eighth_rne(s3[ss + b]);
            }
        }
        slice[36864..37888].copy_from_slice(&hdr);
    }
    gu
}

/// Packs the down projection of an expert for chip `rank` of the four that split it.
fn pack_down(expert: &Expert<'_>, rank: usize) -> Vec<u8> {
    let (s2, _) = mxfp4_to_nvfp4(expert.down.scale);
    let mut dn = vec![0u8; DN_EXPERT_BYTES];
    for (at, slice) in dn.chunks_exact_mut(18 * 1024).enumerate() {
        let (own, fh) = (at / 8, at % 8);
        let cc = 256 * rank + 32 * fh;
        let cs = 32 * rank + 4 * fh;
        for o in 0..512 {
            let (o2, o1) = (o / 2, o % 2);
            let rc = (own * 512 + o) * (MOE_INTER / 2);
            let rs = (own * 512 + o) * 128;
            for half in 0..2 {
                let to = (o2 * 2 + half) * 2 + o1;
                let from = rc + cc + 16 * half;
                slice[to * 16..to * 16 + 16].copy_from_slice(&expert.down.weight[from..from + 16]);
                for b in 0..2 {
                    slice[16384 + to * 2 + b] = eighth_rne(s2[rs + cs + 2 * half + b]);
                }
            }
        }
    }
    dn
}

/// Packs an expert for chip `half` of the pair that splits it.
fn pack_half(expert: &Expert<'_>, half: usize) -> Vec<u8> {
    const SLICES: usize = 128;
    const FEATURES: usize = 1024;
    const RECORD: usize = 55 * 1024;

    let (s1, gate_s2) = mxfp4_to_nvfp4(expert.gate.scale);
    let (s3, up_s2) = mxfp4_to_nvfp4(expert.up.scale);
    let (s2, down_s2) = mxfp4_to_nvfp4(expert.down.scale);

    let mut tail = [0u8; 1024];
    tail[0..4].copy_from_slice(&gate_s2.to_le_bytes());
    tail[4..8].copy_from_slice(&up_s2.to_le_bytes());
    let rows = [
        [SWIGLU_LIMIT / gate_s2, SWIGLU_LIMIT / up_s2],
        [down_s2 * up_s2 * DOWN_PRESCALE, 0.0],
        [gate_s2, 0.0],
        [-f32::MAX, -SWIGLU_LIMIT / up_s2],
    ];
    for (r, vals) in rows.iter().enumerate() {
        for (l, v) in vals.iter().enumerate() {
            let at = 32 + 32 * r + 4 * l;
            tail[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    let copy_proj =
        |buf: &mut [u8], gate: &[u8], up: &[u8], down: &[u8], width: usize, k: usize| {
            let (gate_rows, rest) = buf.split_at_mut(FEATURES * width);
            let (up_rows, down_rows) = rest.split_at_mut(FEATURES * width);
            let (h, j) = (k / 64, k % 64);
            for run in 0..FEATURES / 2 {
                let feature = 64 * (run / 32) + 32 * h + (run % 32);
                let offset = ((half * FEATURES + feature) * SLICES + 2 * j) * width;
                let to = run * 2 * width..(run + 1) * 2 * width;
                gate_rows[to.clone()].copy_from_slice(&gate[offset..offset + 2 * width]);
                up_rows[to].copy_from_slice(&up[offset..offset + 2 * width]);
            }
            let quarter = 2 * half + (k % 16) / 8;
            for output in 0..512 {
                let from = (((k / 16 * 512 + output) * 4 + quarter) * 16 + 2 * (k % 8)) * width;
                down_rows[output * 2 * width..(output + 1) * 2 * width]
                    .copy_from_slice(&down[from..from + 2 * width]);
            }
        };

    let mut dst = vec![0u8; TP2_EXPERT_BYTES];
    for (k, rec) in dst.chunks_exact_mut(RECORD).enumerate() {
        let (codes, rest) = rec.split_at_mut(3 * FEATURES * 16);
        let (blocks, hdr) = rest.split_at_mut(3 * FEATURES * 2);
        copy_proj(
            codes,
            expert.gate.weight,
            expert.up.weight,
            expert.down.weight,
            16,
            k,
        );
        copy_proj(blocks, &s1, &s3, &s2, 2, k);
        for sc in blocks.iter_mut() {
            *sc = eighth_rne(*sc);
        }
        hdr.copy_from_slice(&tail);
    }
    dst
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use super::*;
    use crate::checkpoint::{Checkpoint, Transfer};
    use furiosa_opt_kernels::tensor::memory::Dram;

    /// The tensors the published checkpoint stores, all views of the same zeros.
    fn stored() -> BTreeMap<String, Tensor<host::Storage>> {
        let zeros: Arc<Vec<u8>> = Arc::new(vec![0; FLASH.vocab * Hid::SIZE * 2]);
        let mut tensors = BTreeMap::new();
        let mut put = |name: String, dtype: Dtype, shape: &[usize]| {
            let bytes = 0..dtype.size() * shape.iter().product::<usize>();
            let tensor = Tensor::from_mapped(dtype, shape.to_vec(), zeros.clone(), bytes);
            tensors.insert(name, tensor);
        };
        put("embed.weight".into(), Dtype::Bf16, &[FLASH.vocab, 4096]);
        put("head.weight".into(), Dtype::Bf16, &[FLASH.vocab, 4096]);
        put("norm.weight".into(), Dtype::Bf16, &[4096]);
        put("hc_head_fn".into(), Dtype::F32, &[4, 16384]);
        put("hc_head_base".into(), Dtype::F32, &[4]);
        put("hc_head_scale".into(), Dtype::F32, &[1]);
        put("mtp.0.norm.weight".into(), Dtype::Bf16, &[4096]);
        for layer in 0..FLASH.layers {
            let mut put = |name: &str, dtype, shape: &[usize]| {
                put(format!("layers.{layer}.{name}"), dtype, shape);
            };
            for site in ["attn", "ffn"] {
                put(&format!("hc_{site}_fn"), Dtype::F32, &[24, 16384]);
                put(&format!("hc_{site}_base"), Dtype::F32, &[24]);
                put(&format!("hc_{site}_scale"), Dtype::F32, &[3]);
                put(&format!("{site}_norm.weight"), Dtype::Bf16, &[4096]);
            }
            put("attn.attn_sink", Dtype::F32, &[64]);
            put("attn.kv_norm.weight", Dtype::Bf16, &[512]);
            put("attn.q_norm.weight", Dtype::Bf16, &[1024]);
            put("ffn.gate.weight", Dtype::Bf16, &[256, 4096]);
            match layer {
                0..3 => put("ffn.gate.tid2eid", Dtype::I64, &[FLASH.vocab, 6]),
                _ => put("ffn.gate.bias", Dtype::F32, &[256]),
            }
            let mut dense = vec![
                ("attn.wq_a", [1024, 4096]),
                ("attn.wq_b", [32768, 1024]),
                ("attn.wkv", [512, 4096]),
                ("attn.wo_a", [8192, 4096]),
                ("attn.wo_b", [4096, 8192]),
                ("ffn.shared_experts.w1", [2048, 4096]),
                ("ffn.shared_experts.w2", [4096, 2048]),
                ("ffn.shared_experts.w3", [2048, 4096]),
            ];
            let mut compressor = |name: &str, width: usize, out: usize, positions: usize| {
                put(&format!("{name}.ape"), Dtype::F32, &[positions, out]);
                put(&format!("{name}.norm.weight"), Dtype::Bf16, &[width]);
                put(&format!("{name}.wgate.weight"), Dtype::Bf16, &[out, 4096]);
                put(&format!("{name}.wkv.weight"), Dtype::Bf16, &[out, 4096]);
            };
            match layer {
                0 | 1 => {}
                _ if layer % 2 == 1 => compressor("attn.compressor", 512, 512, 128),
                _ => {
                    compressor("attn.compressor", 512, 1024, 4);
                    compressor("attn.indexer.compressor", 128, 256, 4);
                    put("attn.indexer.weights_proj.weight", Dtype::Bf16, &[64, 4096]);
                    dense.push(("attn.indexer.wq_b", [8192, 1024]));
                }
            }
            for (name, [out, width]) in dense {
                put(&format!("{name}.weight"), Dtype::F8E4M3, &[out, width]);
                let blocks = [out / 128, width / 128];
                put(&format!("{name}.scale"), Dtype::F8E8M0, &blocks);
            }
            for expert in 0..FLASH.experts {
                for (name, [out, width]) in [
                    ("w1", [2048, 4096]),
                    ("w2", [4096, 2048]),
                    ("w3", [2048, 4096]),
                ] {
                    let name = format!("ffn.experts.{expert}.{name}");
                    put(&format!("{name}.weight"), Dtype::I8, &[out, width / 2]);
                    put(&format!("{name}.scale"), Dtype::F8E8M0, &[out, width / 32]);
                }
            }
        }
        tensors
    }

    fn parse<P: Packed>(tensors: &BTreeMap<String, Tensor<host::Storage>>) -> Result<(), Error>
    where
        <DeepseekV4ForCausalLM<{ FLASH }, { FP8 }, Dram, P> as Transfer>::In<host::Storage>: Load,
        DeepseekV4ForCausalLM<{ FLASH }, { FP8 }, Dram, P>: Transfer,
    {
        type Root<P> = DeepseekV4ForCausalLM<{ FLASH }, { FP8 }, Dram, P>;
        let checkpoint = Checkpoint::from_tensors(tensors.clone());
        (Loader::new(&checkpoint))
            .load_at::<<Root<P> as Transfer>::In<host::Storage>>("")
            .map(drop)
    }

    /// Either phase reads every tensor its checkpoint stores and no other, and names one it lacks.
    #[test]
    fn takes_the_tensors_its_checkpoint_stores() {
        let mut tensors = stored();
        parse::<Decode>(&tensors).unwrap();
        parse::<Prefill>(&tensors).unwrap();
        let lost = "layers.7.ffn.experts.200.w2.scale";
        tensors.remove(lost);
        assert!(matches!(
            parse::<Decode>(&tensors),
            Err(Error::Missing(names)) if names == [lost]
        ));
    }

    /// The checkpoint alternates the sides of the last 32 planes; the kernels read one side, then
    /// the other.
    #[test]
    fn keeps_the_sides_of_rotary_planes_apart() {
        let features: Vec<usize> = (0..256).collect();
        let turned = turned(&features, 128, 1);
        assert_eq!(turned[..64], features[..64]);
        assert_eq!(turned[64..67], [64, 66, 68]);
        assert_eq!(turned[96..99], [65, 67, 69]);
        assert_eq!(turned[128 + 96], 128 + 65);
    }

    fn decode_e4m3(code: u8) -> f32 {
        let sign = if (code & 0x80) != 0 { -1.0 } else { 1.0 };
        let exp = (code >> 3) & 0x0f;
        let man = code & 0x07;
        if exp == 0 {
            sign * 2.0_f32.powi(-6) * (f32::from(man) / 8.0)
        } else {
            sign * 2.0_f32.powi(i32::from(exp) - 7) * (1.0 + f32::from(man) / 8.0)
        }
    }

    /// Proves 0.0 ULP exactness across all 18 octaves (`2^17 = 131,072x`) of UE8M0 -> E4M3 + f32.
    #[test]
    fn mxfp4_scales_roundtrip_bit_exact_across_18_octaves() {
        for e_max in [20u8, 127u8, 140u8, 254u8] {
            let scales: Vec<u8> = (0u8..18).map(|d| e_max - d).collect();
            let (e4m3, global) = mxfp4_to_nvfp4(&scales);
            assert_eq!(e4m3.len(), scales.len() * 2);

            for (i, &e) in scales.iter().enumerate() {
                assert_eq!(e4m3[2 * i], e4m3[2 * i + 1]);
                let expected = 2.0_f32.powi(i32::from(e) - 127);
                let actual = decode_e4m3(e4m3[2 * i]) * global;
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "e_max={e_max}, diff={i}: actual={actual} expected={expected}"
                );
            }
        }
    }

    /// Verifies zero/NaN/underflow MXFP4 scales map to zero without panicking.
    #[test]
    fn mxfp4_scales_handle_zero_and_underflow() {
        let (zeros, g0) = mxfp4_to_nvfp4(&[0, 0, 0xff]);
        assert_eq!(zeros, vec![0; 6]);
        assert_eq!(g0, 0.0);

        let (e4m3, g) = mxfp4_to_nvfp4(&[130, 112, 0]);
        assert_eq!(decode_e4m3(e4m3[0]) * g, 2.0_f32.powi(3));
        assert_eq!(e4m3[2], 0);
        assert_eq!(e4m3[4], 0);
    }

    /// Verifies byte-layout constants and both `EP2 x TP4` (`E8`) and `EP4 x TP2` (`TP2`) packers.
    #[test]
    fn expert_packers_match_exact_hbm_byte_layouts() {
        assert_eq!(GU_EXPERT_BYTES, 2_424_832);
        assert_eq!(DN_EXPERT_BYTES, 1_179_648);
        assert_eq!(GU_EXPERT_BYTES + DN_EXPERT_BYTES, 3_604_480);
        assert_eq!(TP2_EXPERT_BYTES, 7_208_960);
        assert_eq!(TP2_EXPERT_BYTES, 2 * (GU_EXPERT_BYTES + DN_EXPERT_BYTES));

        let gu_w = vec![0x35u8; MOE_INTER * (HIDDEN / 2)];
        let gu_s = vec![127u8; MOE_INTER * (HIDDEN / 32)];
        let dn_w = vec![0x6au8; HIDDEN * (MOE_INTER / 2)];
        let dn_s = vec![126u8; HIDDEN * (MOE_INTER / 32)];
        let expert = Expert {
            gate: Proj {
                weight: &gu_w,
                scale: &gu_s,
            },
            up: Proj {
                weight: &gu_w,
                scale: &gu_s,
            },
            down: Proj {
                weight: &dn_w,
                scale: &dn_s,
            },
        };

        let (gu, dn) = (pack_gate_up(&expert, 3), pack_down(&expert, 3));
        assert_eq!(gu.len(), GU_EXPERT_BYTES);
        assert_eq!(dn.len(), DN_EXPERT_BYTES);
        let f1 = f32::from_le_bytes(gu[36864..36868].try_into().unwrap());
        let f2 = f32::from_le_bytes(gu[36864 + 64..36864 + 68].try_into().unwrap());
        assert_eq!(f1, 2.0_f32.powi(-8));
        assert_eq!(f2, 2.0_f32.powi(-9) * 2.0);
        assert_eq!(gu[32768], eighth_rne(15 << 3));

        let tp2 = pack_half(&expert, 1);
        assert_eq!(tp2.len(), TP2_EXPERT_BYTES);
        let tail_start = 54 * 1024;
        let gate_s2 = f32::from_le_bytes(tp2[tail_start..tail_start + 4].try_into().unwrap());
        assert_eq!(gate_s2, 2.0_f32.powi(-8));
    }
}
