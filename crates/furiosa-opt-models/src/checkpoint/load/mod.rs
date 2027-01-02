//! [`Load`] implementations for kernel trees.
//!
//! - A tree whose children load themselves is [`Build`]. One marked `#[transfer(manual)]` is
//!   implemented here, as [`Loader::tree`] of its derived `build` when only names differ.
//! - A leaf the checkpoint stores in another form is [`Loader::leaf`] of a parser of one layer, which
//!   returns its [`Image`]; leaves that share one parse are [`Loader::pair`] or [`Loader::several`].
//! - `modules` loads the modules any model may use, `quantization` the quantized parameters they
//!   hold, and `models` the trees and leaves of one model.

use super::transfer::{Layer, Source};
use super::{Load, Loader, Reader, TensorView};
use crate::Error;
use crate::tensor::Dtype;
use furiosa_opt_kernels::tensor::memory::Build;
use furiosa_opt_std::prelude::{HostBuffer, HostTensor, M, Mapping, MaterializableScalar};
use std::marker::PhantomData;

mod models;
mod modules;
pub(crate) mod quantization;

impl<T: for<'a> Build<Loader<'a>>> Load for T {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(&[], T::build)
    }
}

/// The checkpoint stores the axes of a layer as `Element` orders them.
impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Load
    for Source<D, Chip, Element>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.leaf(|l| {
            let element = Self::layer();
            let layout = Chip::to_value().pair(element.clone());
            l.image::<D>(element, layout)
        })
    }
}

/// A read of one layer of the leaf `Source<D, Chip, Element>`: the bytes of each chip of `Chip` in
/// turn, as the kernel lays them out.
struct Image<D, Chip, Element> {
    read: Reader<HostBuffer>,
    leaf: PhantomData<fn() -> (D, Chip, Element)>,
}

impl<D, Chip, Element> From<Reader<HostBuffer>> for Image<D, Chip, Element> {
    fn from(read: Reader<HostBuffer>) -> Self {
        Self {
            read,
            leaf: PhantomData,
        }
    }
}

/// Values already in the order of the layer.
impl<D: MaterializableScalar, Chip, Element> From<Reader<Vec<D>>> for Image<D, Chip, Element> {
    fn from(values: Reader<Vec<D>>) -> Self {
        values
            .map(|values| HostBuffer::from(D::to_buf(&values)))
            .into()
    }
}

/// Values in the order of `Given`, which names the axes of the layer.
impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static, Given: M + 'static>
    From<Reader<HostTensor<D, Given>>> for Image<D, Chip, Element>
{
    fn from(host: Reader<HostTensor<D, Given>>) -> Self {
        let layout = Chip::to_value().pair(Source::<D, Chip, Element>::layer());
        host.map(move |host| TensorView::lay_out(host, &layout))
            .into()
    }
}

impl Loader<'_> {
    /// The leaf at the current name, each of whose layers `parse` reads.
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static, V: Into<Image<D, C, S>>>(
        &mut self,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Source<D, C, S>, Error> {
        self.strict(|l| {
            l.compare()?;
            let layers = l.layers(Source::<D, C, S>::depth(), parse)?;
            let tie = l.tie();
            Ok(Source::parsed(layers, tie))
        })
    }

    /// Two leaves that each take a part of one parse, so neither is tied by its name.
    fn pair<D, C, S, V, E, B, T, W>(
        &mut self,
        parse: impl FnMut(&mut Loader<'_>) -> Result<(V, W), Error>,
    ) -> Result<(Source<D, C, S>, Source<E, B, T>), Error>
    where
        D: MaterializableScalar,
        C: M + 'static,
        S: M + 'static,
        V: Into<Image<D, C, S>>,
        E: MaterializableScalar,
        B: M + 'static,
        T: M + 'static,
        W: Into<Image<E, B, T>>,
    {
        let layers = self.joint(Source::<D, C, S>::depth(), parse)?;
        let (first, second): (Vec<_>, Vec<_>) = layers.into_iter().map(Option::unzip).unzip();
        Ok((Source::parsed(first, None), Source::parsed(second, None)))
    }

    /// [`Self::pair`] of `N` leaves of one type.
    fn several<D, C, S, V, const N: usize>(
        &mut self,
        parse: impl FnMut(&mut Loader<'_>) -> Result<[V; N], Error>,
    ) -> Result<[Source<D, C, S>; N], Error>
    where
        D: MaterializableScalar,
        C: M + 'static,
        S: M + 'static,
        V: Into<Image<D, C, S>>,
    {
        let layers = self.joint(Source::<D, C, S>::depth(), parse)?;
        let mut parts = [const { Vec::new() }; N];
        for layer in layers {
            let layer = layer.map_or([const { None }; N], |layer| layer.map(Some));
            for (part, layer) in parts.iter_mut().zip(layer) {
                part.push(layer);
            }
        }
        Ok(parts.map(|part| Source::parsed(part, None)))
    }

    /// What `parse` reads for each of the `depth` layers that several leaves take a part of.
    fn joint<V>(
        &mut self,
        depth: Option<usize>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Vec<Option<V>>, Error> {
        self.strict(|l| {
            l.compare()?;
            l.layers(depth, parse)
        })
    }

    /// A reader of row `index`, `width` values long, of the float tensor `name`, whose header this
    /// loader checked.
    fn row(&self, name: &str, index: usize, width: usize) -> Reader<Vec<f32>> {
        let stored = self.stored(name);
        Reader::new(move || {
            let view = stored.view();
            let bytes = width * view.dtype().size();
            let row = &view.data()[index * bytes..][..bytes];
            let row = TensorView::new(view.dtype(), vec![width], row)?;
            Ok(row.floats().expect("a float dtype was admitted"))
        })
    }

    /// A leaf the checkpoint does not store, which `build` derives; an update leaves it out.
    fn constant<
        D: MaterializableScalar,
        C: M + 'static,
        S: M + 'static,
        V: Into<Image<D, C, S>>,
    >(
        &mut self,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Source<D, C, S>, Error> {
        self.strict(|l| {
            let layer = match l.is_optional() {
                true => Layer::Absent,
                false => Layer::Stored(build(l)?.into().read),
            };
            let depth = Source::<D, C, S>::depth().unwrap_or(1);
            Ok(Source::new(vec![layer; depth], None))
        })
    }

    /// A reader of the tensor at the current name, whose axes `S` names whole, in the order of `E`.
    pub(crate) fn host<D: MaterializableScalar, S: M, E: M + 'static>(
        &mut self,
    ) -> Result<Reader<HostTensor<D, E>>, Error> {
        let name = self.name();
        let image = self.image::<D>(S::to_value(), E::to_value())?;
        Ok(Reader::new(move || TensorView::typed(image.read()?, &name)))
    }

    /// A reader of the values at the current name, a tensor's or the one the config gives, as
    /// `layout` orders the axes of `element`.
    fn image<D: MaterializableScalar>(
        &mut self,
        element: Mapping,
        layout: Mapping,
    ) -> Result<Reader<HostBuffer>, Error> {
        if let Some((name, value)) = self.config_number()? {
            let shape: Vec<usize> = TensorView::stored_axes(&element)
                .iter()
                .map(|axis| axis.size)
                .collect();
            let to = TensorView::admit_layout::<D>(Dtype::F32, &shape, &name, &element, &layout)?;
            return Ok(Reader::new(move || {
                let data = (value as f32).to_le_bytes().repeat(shape.iter().product());
                Ok(TensorView::new(Dtype::F32, shape.clone(), &data)?.pack(to, &element, &layout))
            }));
        }
        let (name, (dtype, shape)) = self.header()?;
        let to = TensorView::admit_layout::<D>(dtype, shape, &name, &element, &layout)?;
        let stored = self.stored(&name);
        Ok(Reader::new(move || {
            Ok(stored.view().pack(to, &element, &layout))
        }))
    }
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Source<D, Chip, Element> {
    /// The leaf of the layers a parse returned, `None` for one an update lacks.
    fn parsed(layers: Vec<Option<impl Into<Image<D, Chip, Element>>>>, tie: Option<u64>) -> Self {
        let layers = layers.into_iter().map(|layer| match layer {
            Some(image) => Layer::Stored(image.into().read),
            None => Layer::Absent,
        });
        Self::new(layers.collect(), tie)
    }
}

impl<D: MaterializableScalar> Reader<Vec<D>> {
    fn host<E: M + 'static>(self) -> Reader<HostTensor<D, E>> {
        self.map(HostTensor::from_vec)
    }

    fn replicated<C: M, E: M + 'static>(self) -> Reader<HostTensor<D, E>> {
        self.map(|values| HostTensor::from_vec(values.repeat(C::SIZE)))
    }
}

/// Each of `values` in the first of `LANES` elements, zeros in the others.
fn padded<const LANES: usize>(values: impl IntoIterator<Item = f32>) -> Vec<f32> {
    let lanes = |value| {
        let mut lanes = [0.0; LANES];
        lanes[0] = value;
        lanes
    };
    values.into_iter().flat_map(lanes).collect()
}

#[cfg(test)]
mod test {
    use super::{Layer, Source};
    use furiosa_opt_std::prelude::*;

    /// What a leaf of one layer reads from its checkpoint, every chip's values in turn.
    pub(super) fn values<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
        leaf: &Source<D, C, E>,
    ) -> Vec<D> {
        let [Layer::Stored(read)] = leaf.layers() else {
            panic!("a full load of one layer reads one image");
        };
        let host: HostTensor<D, m![{ C }, { E }]> = read.read().unwrap().try_into().unwrap();
        host.into_vec()
    }
}

#[cfg(test)]
mod tests {
    use crate::checkpoint::transfer::{Source, stage};
    use crate::checkpoint::{Checkpoint, Load, Loader, Transfer};
    use crate::{Dtype, Error, Tensor, host};
    use furiosa_opt_kernels::models::diffusion::minimax_h3::text_encoder::Sharded;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
        JointWeight, Modulation, split,
    };
    use furiosa_opt_kernels::models::diffusion::minimax_h3::video_vae::{Registers, Run};
    use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio_vae, video_vae};
    use furiosa_opt_kernels::modules::activation::SwiGlu;
    use furiosa_opt_kernels::modules::feedforward::Mlp;
    use furiosa_opt_kernels::modules::language::{Classifier, Embedding, Readout};
    use furiosa_opt_kernels::modules::linear::{Joint, Linear};
    use furiosa_opt_kernels::modules::lora::{Rank, Term};
    use furiosa_opt_kernels::modules::normalization::{Replicated, RmsNorm};
    use furiosa_opt_kernels::tensor::Weight;
    use furiosa_opt_kernels::tensor::memory::{Dram, Visit};
    use furiosa_opt_kernels::tensor::quantization::{
        Activations, BlockScales, Cancelled, InputScales, Quantization, ScalePoint, Scaled,
        WeightShape,
    };
    use furiosa_opt_kernels::tensor::{Chip, Parameter, scalar::F32};
    use furiosa_opt_std::prelude::*;
    use serde_json::{Value, json};
    use std::convert::Infallible;

    axes![
        Vocabulary = 64,
        Hidden = 128,
        Inner = 256,
        Blocks = 512,
        Heads = 2,
        Head = 64,
        Width = 128,
        Half = 64,
        Joined = 256
    ];

    /// What a stored tensor of the test holds.
    #[derive(Clone, Copy)]
    enum Fill {
        /// Floats of both signs.
        Values,
        /// Positive floats.
        Scales,
        /// Bytes of every pattern but the E4M3 values that are not finite.
        Codes,
        /// Bytes of nonnegative finite E4M3 values.
        Magnitudes,
    }
    use Fill::*;

    type Given<'a> = (&'a str, &'a [usize], Dtype, Fill);

    fn tensor(at: usize, shape: &[usize], dtype: Dtype, fill: Fill) -> Tensor<host::Storage> {
        let count = shape.iter().product::<usize>();
        let noise = (0..count).map(|index| (index * 40_503 + at * 7_919) % 65_521);
        let bytes = match fill {
            Codes => (noise.map(|value| (value % 251) as u8))
                .map(|code| if code & 0x7f == 0x7f { 0 } else { code })
                .collect(),
            Magnitudes => noise.map(|value| (value % 0x7f) as u8).collect(),
            Values | Scales => (noise)
                .map(|value| match fill {
                    Values => (value as f32 - 32_760.0) / 4_099.0,
                    _ => (value + 1) as f32 / 65_536.0,
                })
                .flat_map(|value| match dtype {
                    Dtype::F32 => value.to_le_bytes().to_vec(),
                    Dtype::Bf16 => bf16::from_f32(value).to_bits().to_le_bytes().to_vec(),
                    other => panic!("{other} holds no float of this test"),
                })
                .collect(),
        };
        Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), dtype).unwrap()
    }

    /// FNV-1a 64 of every leaf's bytes on every chip, in tree order.
    struct Digest(u64);

    impl<'a> Visit<'a, host::Dram, host::Dram> for Digest {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
            &mut self,
            from: &'a Source<D, C, E>,
        ) -> Result<Source<D, C, E>, Infallible> {
            for layer in from.layers() {
                let folded = layer.with_chips::<C, _>(|bytes| {
                    self.0 = bytes.iter().fold(self.0, |hash, &byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                    });
                });
                folded.unwrap().expect("host memory holds every layer");
            }
            Ok(from.clone())
        }
    }

    fn checkpoint(config: Value, stored: &[Given<'_>]) -> Checkpoint {
        Checkpoint {
            configs: [("config.json".into(), config)].into(),
            tensors: (stored.iter().enumerate())
                .map(|(at, &(name, shape, dtype, fill))| {
                    (name.to_owned(), tensor(at, shape, dtype, fill))
                })
                .collect(),
        }
    }

    /// The digest of the tree `T` staged from `stored`.
    fn digest<T: Transfer>(config: Value, stored: &[Given<'_>]) -> Result<u64, Error>
    where
        T::In<host::Storage>: Load,
    {
        let source = checkpoint(config, stored);
        let staged = stage::<T>(&Loader::new(&source).load_at::<T::In<host::Storage>>("")?)?;
        let mut digest = Digest(0xcbf2_9ce4_8422_2325);
        let Ok(_) = T::map::<host::Dram, host::Dram, _>(&staged, &mut digest);
        Ok(digest.0)
    }

    /// The rank columns of a LoRA term for `N` modules.
    type Columns<const N: usize> = Symbol<Rank<N>>;
    type Leaf<D, E, C = Chip> = HbmTensor<D, C, E>;
    const NVFP4: Quantization = Quantization::nvfp4(Activations::Bf16, ScalePoint::Late);
    const EARLY: Quantization = Quantization::nvfp4(Activations::Bf16, ScalePoint::Early);
    const FP4: Quantization = Quantization::nvfp4(Activations::Fp4, ScalePoint::Late);
    const BF16: Dtype = Dtype::Bf16;
    const FP32: Dtype = Dtype::F32;
    const FP8: Dtype = Dtype::F8E4M3;

    /// Every form a leaf lays out keeps the bytes it stages from one checkpoint.
    #[test]
    fn stages_the_bytes_of_each_form() {
        let table: &[Given<'_>] = &[("weight", &[50, 128], BF16, Values)];
        let wide: &[Given<'_>] = &[("weight", &[50, 128], FP32, Values)];
        let vocabulary = || json!({"vocab_size": 50});
        let fp8: &[Given<'_>] = &[
            ("weight", &[256, 512], FP8, Codes),
            ("weight_scale", &[2, 4], FP32, Scales),
        ];
        let folded: &[Given<'_>] = &[
            ("", &[256, 512], FP8, Codes),
            ("weight_scale", &[2, 4], FP32, Scales),
        ];
        let shared: &[Given<'_>] = &[
            ("", &[128, 128], FP8, Codes),
            ("weight_scale_inv", &[1, 1], BF16, Scales),
        ];
        let channel: &[Given<'_>] = &[
            ("weight", &[256, 128], FP8, Codes),
            ("weight_scale", &[256, 1], BF16, Scales),
        ];
        let nvfp4 = |codes: &'static str, scale: &'static str| -> Vec<Given<'static>> {
            vec![
                (codes, &[256, 64], Dtype::U8, Codes),
                ("weight_scale", &[256, 8], FP8, Magnitudes),
                (scale, &[], FP32, Scales),
                ("input_scale", &[], FP32, Scales),
            ]
        };
        let gate_up: &[Given<'_>] = &[
            ("gate_proj.weight", &[128, 128], BF16, Values),
            ("up_proj.weight", &[128, 128], BF16, Values),
            ("down_proj.weight", &[128, 256], BF16, Values),
        ];
        let scaled_mlp: &[Given<'_>] = &[
            ("gate_proj.weight", &[128, 128], FP8, Codes),
            ("gate_proj.weight_scale", &[128, 1], BF16, Scales),
            ("up_proj.weight", &[128, 128], FP8, Codes),
            ("up_proj.weight_scale", &[128, 1], BF16, Scales),
            ("down_proj.weight", &[128, 256], FP8, Codes),
            ("down_proj.weight_scale", &[128, 1], BF16, Scales),
        ];
        let affine: &[Given<'_>] = &[
            ("weight", &[256, 128], FP32, Values),
            ("bias", &[256], FP32, Values),
        ];
        let normed: &[Given<'_>] = &[
            ("weight_g", &[16, 1, 1], FP32, Scales),
            ("weight_v", &[16, 8, 4], FP32, Values),
            ("bias", &[8], FP32, Values),
        ];
        let plain = || Value::Null;
        type Codes256<E> = Leaf<f8e4m3, E>;
        type Rows<Out> = Leaf<f32, m![{ Symbol<Out> }]>;
        let cases: Vec<(&str, Result<u64, Error>, u64)> = vec![
            (
                "embedding",
                digest::<Embedding<Vocabulary, Hidden, Chip, Leaf<bf16, m![Vocabulary, Hidden]>>>(
                    vocabulary(),
                    table,
                ),
                0xdfbf_0da2_ea82_d724,
            ),
            (
                "embedding of FP32",
                digest::<Embedding<Vocabulary, Hidden, Chip, Leaf<bf16, m![Vocabulary, Hidden]>>>(
                    vocabulary(),
                    wide,
                ),
                0xdfbf_0da2_ea82_d724,
            ),
            (
                "token head",
                digest::<
                    Readout<
                        Linear<
                            HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>,
                            HbmTensor<f32, Chip, m![Vocabulary]>,
                        >,
                        HbmTensor<i32, Chip, m![Vocabulary]>,
                    >,
                >(vocabulary(), table),
                0xdbc0_8f72_9224_ac6c,
            ),
            (
                "head norm",
                digest::<
                    RmsNorm<
                        Head,
                        HbmTensor<f32, m![1], m![1]>,
                        m![1],
                        HbmTensor<f32, m![1], m![Head]>,
                        { 1e-6_f32.to_bits() as usize },
                        (Head,),
                    >,
                >(plain(), &[("weight", &[64], BF16, Values)]),
                0xfa20_342a_97c0_a0ae,
            ),
            (
                "repeated head norm",
                digest::<
                    RmsNorm<
                        Head,
                        F32<0>,
                        Chip,
                        Parameter<Replicated<Head>, Chip>,
                        { 1e-6_f32.to_bits() as usize },
                        (Head,),
                    >,
                >(plain(), &[("weight", &[64], FP32, Values)]),
                0xd03d_0649_6d8f_d325,
            ),
            (
                "joined attention",
                digest::<Linear<JointWeight<Weight<Hidden, Joint<Width>, m![2]>, Head>>>(
                    plain(),
                    &[("qkv_proj.weight", &[384, 128], BF16, Values)],
                ),
                0xa299_45c3_6d05_935d,
            ),
            (
                "gate and up",
                digest::<Mlp<Linear<Weight<Hidden, Joined>>, SwiGlu, Linear<Weight<Inner, Hidden>>>>(
                    plain(),
                    gate_up,
                ),
                0x06cb_1e47_e9ba_9657,
            ),
            (
                "scaled gate and up",
                digest::<
                    Mlp<
                        Linear<
                            Weight<
                                Hidden,
                                Joined,
                                Chip,
                                Scaled<
                                    Leaf<f8e4m3, m![Joined, Hidden]>,
                                    Leaf<f32, m![Joined, 1 # 8]>,
                                    { Quantization::Fp8Channel },
                                >,
                            >,
                        >,
                        SwiGlu,
                        Linear<
                            Weight<
                                Inner,
                                Hidden,
                                Chip,
                                Scaled<
                                    Leaf<f8e4m3, m![Hidden, Inner]>,
                                    Leaf<f32, m![Hidden, 1 # 8]>,
                                    { Quantization::Fp8Channel },
                                >,
                            >,
                        >,
                    >,
                >(plain(), scaled_mlp),
                0x2bfd_5df1_5dfe_2e0e,
            ),
            (
                "channel scales",
                digest::<
                    Scaled<
                        Leaf<f8e4m3, m![Inner, Hidden]>,
                        Leaf<f32, m![Inner, 1 # 8]>,
                        { Quantization::Fp8Channel },
                    >,
                >(plain(), channel),
                0xc78c_faba_976f_2f5b,
            ),
            (
                "block scales",
                digest::<
                    Scaled<
                        Leaf<f8e4m3, m![Inner, Blocks]>,
                        Leaf<f32, BlockScales<Blocks, Inner>>,
                        { Quantization::FP8_BLOCK },
                    >,
                >(plain(), fp8),
                0x341b_fd61_3d3b_780d,
            ),
            (
                "block scales folded by row",
                digest::<
                    Scaled<
                        Codes256<m![Inner, Blocks]>,
                        Rows<Inner>,
                        { Quantization::FP8_BLOCK },
                        WeightShape<m![Blocks], m![Inner]>,
                    >,
                >(plain(), folded),
                0x08fa_81ba_958d_5eb2,
            ),
            (
                "block scales a head cancels",
                digest::<
                    Scaled<
                        Codes256<m![Heads, Head, Hidden]>,
                        Cancelled,
                        { Quantization::FP8_BLOCK },
                        WeightShape<m![Hidden], m![Heads, Head]>,
                    >,
                >(plain(), shared),
                0x0e7c_a8e3_a976_35fd,
            ),
            (
                "channel scales in BF16",
                digest::<
                    Scaled<
                        Codes256<m![Inner, Hidden]>,
                        Leaf<bf16, m![Inner]>,
                        { Quantization::Fp8Channel },
                        WeightShape<m![Hidden], m![Inner]>,
                    >,
                >(plain(), channel),
                0x5826_9f59_aa99_531b,
            ),
            (
                "channel scales of a grid",
                digest::<
                    Scaled<
                        Codes256<m![Inner, Blocks]>,
                        Rows<Inner>,
                        { Quantization::Fp8Channel },
                        WeightShape<m![Blocks], m![Inner]>,
                    >,
                >(plain(), fp8),
                0x08fa_81ba_958d_5eb2,
            ),
            (
                "NVFP4 divided early",
                digest::<
                    Scaled<
                        Leaf<f4e2m1, m![Inner, Hidden]>,
                        HbmTensor<f8e4m3, Chip, m![Inner, Hidden / 16]>,
                        { EARLY },
                        Leaf<f32, m![1]>,
                    >,
                >(plain(), &nvfp4("weight_packed", "weight_global_scale")),
                0x7d83_5c50_4ed9_3cad,
            ),
            (
                "NVFP4 multiplied late",
                digest::<
                    Scaled<
                        Leaf<f4e2m1, m![Inner, Hidden]>,
                        Leaf<f8e4m3, m![Inner, Hidden / 16]>,
                        { NVFP4 },
                        (Leaf<f32, m![1]>, ()),
                    >,
                >(plain(), &nvfp4("weight", "weight_scale_2")),
                0x7d83_5c50_4ed9_3cad,
            ),
            (
                "NVFP4 of quantized inputs",
                digest::<
                    Scaled<
                        Leaf<f4e2m1, m![Inner, Hidden]>,
                        Leaf<f8e4m3, m![Inner, Hidden / 16]>,
                        { FP4 },
                        (Leaf<f32, m![1 # 8]>, InputScales<Leaf<f32, m![1 # 8]>>),
                    >,
                >(plain(), &nvfp4("weight", "weight_scale_2")),
                0x73ac_9903_b98c_0de9,
            ),
            (
                "tiled NVFP4",
                digest::<
                    Scaled<
                        Leaf<f4e2m1, m![Inner, Hidden]>,
                        Leaf<f8e4m3, m![Inner, Hidden / 16]>,
                        { NVFP4 },
                        (Leaf<f32, m![1 # 8]>, WeightShape<Hidden, Inner>),
                    >,
                >(plain(), &nvfp4("weight", "weight_scale_2")),
                0x679c_55f1_1859_6add,
            ),
            (
                "head modulation",
                digest::<Modulation<0, Hidden, Width, m![2], Dram>>(
                    plain(),
                    &[
                        ("weight", &[256, 128], BF16, Values),
                        ("bias", &[256], FP32, Values),
                    ],
                ),
                0xdbdf_f878_87ab_ead5,
            ),
            (
                "precise",
                digest::<split::Precise<Hidden, Inner>>(plain(), affine),
                0xa4ff_a5f2_920a_a70f,
            ),
            (
                "precise embedding",
                digest::<split::Embedding<Hidden, Inner>>(plain(), affine),
                0x212e_3a4d_442f_4294,
            ),
            (
                "dense convolution",
                digest::<
                    audio_vae::Unit<
                        audio_vae::Channels<8>,
                        audio_vae::Taps<3>,
                        1,
                        audio_vae::TwiceSamples,
                        Chip,
                    >,
                >(
                    plain(),
                    &[
                        ("activation.upsample.filter", &[1, 1, 12], FP32, Values),
                        (
                            "activation.downsample.lowpass.filter",
                            &[1, 1, 12],
                            FP32,
                            Values,
                        ),
                        ("activation.act.alpha", &[8], FP32, Values),
                        ("activation.act.beta", &[8], FP32, Values),
                        ("dilated.weight_g", &[8, 1, 1], FP32, Scales),
                        ("dilated.weight_v", &[8, 8, 3], FP32, Values),
                        ("dilated.bias", &[8], FP32, Values),
                        ("next.upsample.filter", &[1, 1, 12], FP32, Values),
                        ("next.downsample.lowpass.filter", &[1, 1, 12], FP32, Values),
                        ("next.act.alpha", &[8], FP32, Values),
                        ("next.act.beta", &[8], FP32, Values),
                        ("undilated.weight_g", &[8, 1, 1], FP32, Scales),
                        ("undilated.weight_v", &[8, 8, 3], FP32, Values),
                        ("undilated.bias", &[8], FP32, Values),
                    ],
                ),
                0xbe42_1555_9844_7095,
            ),
            (
                "transposed convolution",
                digest::<
                    audio_vae::Upsample<
                        audio_vae::Channels<16>,
                        audio_vae::Channels<8>,
                        2,
                        audio_vae::Samples,
                        Chip,
                    >,
                >(plain(), normed),
                0x3b38_41a9_3141_30db,
            ),
            (
                "waveform",
                digest::<audio_vae::Waveform<audio_vae::Channels<8>>>(
                    plain(),
                    &[
                        ("weight_g", &[1, 1, 1], FP32, Scales),
                        ("weight_v", &[1, 8, 7], FP32, Values),
                    ],
                ),
                0x9a9d_e7b7_8f48_56a5,
            ),
            (
                "registers",
                digest::<Registers<Hidden, 0, 8>>(plain(), &[("", &[2, 3, 128], BF16, Values)]),
                0xebb9_eb90_7799_6f74,
            ),
            (
                "batched registers",
                digest::<
                    Registers<
                        Hidden,
                        0,
                        8,
                        Chip,
                        HbmTensor<f32, Chip, m![{ Symbol<Run<8>> }, Hidden]>,
                        4,
                    >,
                >(plain(), &[("", &[1, 4, 128], FP32, Values)]),
                0xc7ed_c72a_2aab_1d2d,
            ),
            (
                "sharded by output",
                digest::<Sharded<Hidden, Half, Hidden, Width, m![2]>>(
                    plain(),
                    &[("", &[128, 128], BF16, Values)],
                ),
                0x8800_942a_9673_60aa,
            ),
            (
                "sharded by input",
                digest::<Sharded<Half, Hidden, Width, Hidden, m![2]>>(
                    plain(),
                    &[("", &[128, 128], FP32, Values)],
                ),
                0xedaa_7809_1409_251a,
            ),
            (
                "classifier",
                digest::<Classifier<Hidden>>(
                    plain(),
                    &[
                        ("weight", &[3, 128], BF16, Values),
                        ("bias", &[3], FP32, Values),
                    ],
                ),
                0xa3c7_6805_7647_9d4b,
            ),
            (
                "LoRA term",
                digest::<
                    Term<
                        Leaf<bf16, m![{ Columns<1> }, Hidden]>,
                        Leaf<bf16, m![Inner, { Columns<1> }]>,
                    >,
                >(
                    plain(),
                    &[
                        ("lora_A.weight", &[4, 128], FP32, Values),
                        ("lora_B.weight", &[256, 4], FP32, Values),
                    ],
                ),
                0x327f_41ad_5009_839f,
            ),
            (
                "LoRA term of two modules",
                digest::<
                    Term<
                        Leaf<bf16, m![{ Columns<2> }, Hidden]>,
                        Leaf<bf16, m![Inner, { Columns<2> }]>,
                    >,
                >(
                    plain(),
                    &[
                        ("gate_proj.lora_A.weight", &[4, 128], FP32, Values),
                        ("gate_proj.lora_B.weight", &[128, 4], FP32, Values),
                        ("up_proj.lora_A.weight", &[8, 128], FP32, Values),
                        ("up_proj.lora_B.weight", &[128, 8], FP32, Values),
                    ],
                ),
                0xb744_e373_0a83_624c,
            ),
            (
                "video gate",
                digest::<video_vae::Add<Chip>>(plain(), &[("", &[2048], FP32, Values)]),
                0x2692_96cc_3345_7066,
            ),
            (
                "video norm",
                digest::<video_vae::FinalNorm<m![2]>>(
                    plain(),
                    &[
                        ("weight", &[2048], FP32, Values),
                        ("bias", &[2048], FP32, Values),
                    ],
                ),
                0xb501_a524_4b14_683d,
            ),
            (
                "video attention",
                digest::<video_vae::Projection<m![2]>>(
                    plain(),
                    &[
                        ("to_qkv.weight", &[6144, 2048], FP32, Values),
                        ("to_qkv.bias", &[6144], FP32, Values),
                    ],
                ),
                0xb0f5_bf06_5220_434d,
            ),
            (
                "video input",
                digest::<video_vae::Input<m![2]>>(
                    plain(),
                    &[
                        ("post_quant_conv.weight", &[24, 24, 1, 1, 1], FP32, Values),
                        ("post_quant_conv.bias", &[24], FP32, Values),
                        ("decoder.x_embedder.weight", &[2048, 24], FP32, Values),
                        ("decoder.x_embedder.bias", &[2048], FP32, Values),
                    ],
                ),
                0xad9c_918b_efcb_93e1,
            ),
        ];
        let mut wrong = Vec::new();
        for (name, found, expected) in cases {
            match found {
                Ok(found) if found == expected => {}
                found => wrong.push(format!("{name}: {found:x?}")),
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
