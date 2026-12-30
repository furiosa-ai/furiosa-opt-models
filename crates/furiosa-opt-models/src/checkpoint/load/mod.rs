//! [`Load`] implementations for kernel trees.
//!
//! - A tree whose children load themselves is [`AutoLoad`]. One marked `#[transfer(manual)]` is
//!   implemented here, as [`Loader::rename`] of its derived `build` when only names differ.
//! - A leaf the checkpoint stores in another form is [`Loader::leaf`] of a parser of one layer.
//!   [`Target`] says how the leaf, or a tree that wraps it, takes what the parser reads.
//! - `modules` loads the modules any model may use, `quantization` the quantized weights they hold,
//!   and `models` the trees and leaves of one model.

use super::{Load, Loader, Reader};
use crate::Error;
use crate::checkpoint::codec::lay_out;
use crate::checkpoint::tree::{Source, depth, layer};
use crate::tensor::{Dtype, TensorView};
use furiosa_opt_kernels::tensor::memory::AutoLoad;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_std::prelude::{HostBuffer, HostTensor, M, Mapping, MaterializableScalar};

mod models;
mod modules;
pub(crate) mod quantization;

impl<T: for<'a> AutoLoad<Loader<'a>>> Load for T {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(T::build)
    }
}

/// Reads a leaf's scalars `D` as a host tensor in layout `E`.
pub(super) type HostReader<D, E> = Reader<HostTensor<D, E>>;

/// Reads a leaf's scalars whose order is already the target tensor's.
pub(super) type RawReader<D> = Reader<Vec<D>>;

impl<D: MaterializableScalar> RawReader<D> {
    fn host<E: M + 'static>(self) -> HostReader<D, E> {
        self.map(HostTensor::from_vec)
    }

    fn replicated<C: M, E: M + 'static>(self) -> HostReader<D, E> {
        self.map(|values| HostTensor::from_vec(values.repeat(C::SIZE)))
    }

    /// The bytes of a layer whose order these values are already in.
    fn bytes(self) -> Reader<HostBuffer> {
        self.map(|values| D::to_buf(&values).into())
    }
}

impl<D: MaterializableScalar, E: M + 'static> HostReader<D, E> {
    /// The bytes of one layer of a leaf of `Element` cells on each chip of `Chip`, in turn.
    fn image<Chip: M, Element: M>(self) -> Reader<HostBuffer> {
        let layout = Chip::to_value().pair(layer::<Element>());
        self.map(move |host| lay_out(host, &layout))
    }
}

/// What the parse of a leaf returned for each of its layers, `None` for one an update lacks.
pub(super) struct Layers<V> {
    parsed: Vec<Option<V>>,
    /// The tie of the leaf, if fields tied to it share its weight.
    tie: Option<u64>,
}

impl<V> Layers<V> {
    /// These layers with `change` applied to what each parse returned.
    fn map<U>(self, change: impl Fn(V) -> U) -> Layers<U> {
        let parsed = self.parsed.into_iter();
        Layers {
            parsed: parsed.map(|layer| layer.map(&change)).collect(),
            tie: self.tie,
        }
    }
}

/// A leaf of any memory, or a tree that wraps leaves, that takes layers parsed as `V`.
pub(super) trait Target<V>: Sized {
    /// The layers each leaf holds, if it is a stack's.
    fn depth() -> Option<usize>;

    fn fill(layers: Layers<V>) -> Self;
}

impl Loader<'_> {
    /// The leaf at the current name, each of whose layers `parse` reads.
    fn leaf<V, T: Target<V>>(
        &mut self,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<T, Error> {
        self.strict(|l| {
            l.compare()?;
            let parsed = l.layers(T::depth(), parse)?;
            let tie = l.tie();
            Ok(T::fill(Layers { parsed, tie }))
        })
    }

    /// A reader of row `index`, `width` values long, of the float tensor `name`, whose header this
    /// loader checked.
    fn row(&self, name: &str, index: usize, width: usize) -> RawReader<f32> {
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
    fn constant<V: Clone, T: Target<V>>(
        &mut self,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<T, Error> {
        self.strict(|l| {
            let value = match l.is_optional() {
                true => None,
                false => Some(build(l)?),
            };
            let parsed = vec![value; T::depth().unwrap_or(1)];
            Ok(T::fill(Layers { parsed, tie: None }))
        })
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Target<Reader<HostBuffer>>
    for Source<D, C, S>
{
    fn depth() -> Option<usize> {
        depth::<S>()
    }

    fn fill(layers: Layers<Reader<HostBuffer>>) -> Self {
        Self::new(layers.parsed).tied(layers.tie)
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Target<RawReader<D>>
    for Source<D, C, S>
{
    fn depth() -> Option<usize> {
        depth::<S>()
    }

    fn fill(layers: Layers<RawReader<D>>) -> Self {
        Self::fill(layers.map(|values| values.bytes()))
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static>
    Target<HostReader<D, E>> for Source<D, C, S>
{
    fn depth() -> Option<usize> {
        depth::<S>()
    }

    fn fill(layers: Layers<HostReader<D, E>>) -> Self {
        Self::fill(layers.map(|host| host.image::<C, S>()))
    }
}

impl<V, T: Target<V>> Target<V> for Option<T> {
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<V>) -> Self {
        let held = layers.parsed.iter().any(Option::is_some);
        held.then(|| T::fill(layers))
    }
}

/// Leaves that each take a part of one parse, so none of them is tied by its name.
impl<V, W, A: Target<V>, B: Target<W>> Target<(V, W)> for (A, B) {
    fn depth() -> Option<usize> {
        A::depth()
    }

    fn fill(layers: Layers<(V, W)>) -> Self {
        let parts = layers.parsed.into_iter().map(Option::unzip);
        let (first, second) = parts.unzip();
        let first = Layers {
            parsed: first,
            tie: None,
        };
        let second = Layers {
            parsed: second,
            tie: None,
        };
        (A::fill(first), B::fill(second))
    }
}

impl<U, V, W, A: Target<U>, B: Target<V>, C: Target<W>> Target<(U, V, W)> for (A, B, C) {
    fn depth() -> Option<usize> {
        A::depth()
    }

    fn fill(layers: Layers<(U, V, W)>) -> Self {
        let nested = layers.map(|(first, second, third)| ((first, second), third));
        let ((first, second), third) = <((A, B), C)>::fill(nested);
        (first, second, third)
    }
}

impl<const BITS: usize, E: M + 'static> Target<HostReader<f32, E>> for F32<BITS> {
    fn depth() -> Option<usize> {
        None
    }

    fn fill(_: Layers<HostReader<f32, E>>) -> Self {
        Self
    }
}

/// The image of a layer whose axes the checkpoint stores as `Element` orders them.
fn image<D: MaterializableScalar, Chip: M, Element: M>(
    loader: &mut Loader<'_>,
) -> Result<Reader<HostBuffer>, Error> {
    let element = layer::<Element>();
    let layout = Chip::to_value().pair(element.clone());
    loader.image::<D>(element, layout)
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Load
    for Source<D, Chip, Element>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.leaf(image::<D, Chip, Element>)
    }
}

/// An update leaf: `Some(Source)` when present in the delta checkpoint, `None` when absent.
impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Load
    for Option<Source<D, Chip, Element>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.leaf(image::<D, Chip, Element>)
    }
}

impl Loader<'_> {
    pub(crate) fn host<D: MaterializableScalar, S: M, E: M + 'static>(
        &mut self,
    ) -> Result<Reader<HostTensor<D, E>>, Error> {
        let name = self.name();
        let image = self.image::<D>(S::to_value(), E::to_value())?;
        Ok(Reader::new(move || TensorView::typed(image.read()?, &name)))
    }

    pub(super) fn image<D: MaterializableScalar>(
        &mut self,
        element: Mapping,
        layout: Mapping,
    ) -> Result<Reader<HostBuffer>, Error> {
        if let Some(key) = self.config_key().map(str::to_owned) {
            let (name, value) = self.config_number(&key)?;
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
    use super::Source;
    use furiosa_opt_std::prelude::*;

    /// What a leaf of one layer reads from its checkpoint, every chip's values in turn.
    pub(super) fn values<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
        leaf: &Source<D, C, E>,
    ) -> Vec<D> {
        let [Some(read)] = leaf.layers() else {
            panic!("a full load of one layer reads one image");
        };
        let host: HostTensor<D, m![{ C }, { E }]> = read.read().unwrap().try_into().unwrap();
        host.into_vec()
    }
}

#[cfg(test)]
mod tests {
    use crate::checkpoint::tree::{HostLeaf, Staged, Stored, stage};
    use crate::checkpoint::{Checkpoint, Load, Transfer, load_at};
    use crate::{Dtype, Error, Tensor, host};
    use furiosa_opt_kernels::kernels::attention::full::{Joint, head::Replicated};
    use furiosa_opt_kernels::kernels::convolution::frames::Edge;
    use furiosa_opt_kernels::kernels::embedding::scatter::RegisterShape;
    use furiosa_opt_kernels::kernels::linear::grouped::Grouped;
    use furiosa_opt_kernels::kernels::linear::sharded::Sharded;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, split, video};
    use furiosa_opt_kernels::modules::activation::SwiGlu;
    use furiosa_opt_kernels::modules::diffusion::HeadModulation;
    use furiosa_opt_kernels::modules::feedforward::Mlp;
    use furiosa_opt_kernels::modules::language::{Classifier, Embedding, Greedy};
    use furiosa_opt_kernels::modules::linear::{Linear, joint::Projection};
    use furiosa_opt_kernels::modules::lora::{GateUp, RANK, Term};
    use furiosa_opt_kernels::modules::normalization::head::HeadNorm;
    use furiosa_opt_kernels::modules::vision::Registers;
    use furiosa_opt_kernels::tensor::memory::Visit;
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
        Rank = 64,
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

    impl<'a> Visit<'a, Staged, Staged> for Digest {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
            &mut self,
            from: &'a HostLeaf<D, C, E>,
        ) -> Result<HostLeaf<D, C, E>, Infallible> {
            for layer in from.layers() {
                layer.with_chips(C::SIZE, |bytes| {
                    self.0 = bytes.iter().fold(self.0, |hash, &byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                    });
                });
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
        T::In<Stored>: Load,
    {
        let source = checkpoint(config, stored);
        let staged = stage::<T>(&load_at::<T::In<Stored>>(source.view(), "")?)?;
        let mut digest = Digest(0xcbf2_9ce4_8422_2325);
        let Ok(_) = T::map::<Staged, Staged, _>(&staged, &mut digest);
        Ok(digest.0)
    }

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
                digest::<Greedy<Hidden, Vocabulary>>(vocabulary(), table),
                0xdbc0_8f72_9224_ac6c,
            ),
            (
                "head norm",
                digest::<HeadNorm<Head>>(plain(), &[("weight", &[64], BF16, Values)]),
                0xfa20_342a_97c0_a0ae,
            ),
            (
                "repeated head norm",
                digest::<HeadNorm<Head, Chip, Parameter<Replicated<Head>, Chip>, F32<0>>>(
                    plain(),
                    &[("weight", &[64], FP32, Values)],
                ),
                0xd03d_0649_6d8f_d325,
            ),
            (
                "joined attention",
                digest::<Projection<Linear<Hidden, Joint<Width>, m![2]>, Head>>(
                    plain(),
                    &[("qkv_proj.weight", &[384, 128], BF16, Values)],
                ),
                0xa299_45c3_6d05_935d,
            ),
            (
                "gate and up",
                digest::<Mlp<Linear<Hidden, Joined>, SwiGlu, Linear<Inner, Hidden>>>(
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
                            Hidden,
                            Joined,
                            Chip,
                            Scaled<
                                Leaf<f8e4m3, m![Joined, Hidden]>,
                                Leaf<f32, m![Joined, 1 # 8]>,
                                { Quantization::Fp8Channel },
                            >,
                        >,
                        SwiGlu,
                        Linear<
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
                digest::<HeadModulation<Hidden, Width, 0, m![2]>>(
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
                digest::<audio::Unit<audio::C8, audio::K3, 1, Chip>>(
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
                digest::<audio::Upsample<audio::C16, audio::C8, 2, Chip>>(plain(), normed),
                0x3b38_41a9_3141_30db,
            ),
            (
                "waveform",
                digest::<audio::waveform::Waveform<audio::C8>>(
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
                        HbmTensor<
                            f32,
                            Chip,
                            m![{ Symbol<furiosa_opt_kernels::kernels::embedding::scatter::Run<8>> }, Hidden],
                        >,
                        { RegisterShape::Batched(4) },
                    >,
                >(plain(), &[("", &[1, 4, 128], FP32, Values)]),
                0xc7ed_c72a_2aab_1d2d,
            ),
            (
                "grouped",
                digest::<Grouped<Blocks, Inner, m![2]>>(
                    plain(),
                    &[("", &[256, 512], BF16, Values)],
                ),
                0xd663_db4d_2b36_5005,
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
                digest::<Term<Leaf<bf16, m![Rank, Hidden]>, Leaf<bf16, m![Inner, Rank]>>>(
                    plain(),
                    &[
                        ("lora_A.weight", &[4, 128], FP32, Values),
                        ("lora_B.weight", &[256, 4], FP32, Values),
                    ],
                ),
                0xfd7b_5589_eea9_689f,
            ),
            (
                "video gate",
                digest::<video::Add<Chip>>(plain(), &[("", &[2048], FP32, Values)]),
                0x2692_96cc_3345_7066,
            ),
            (
                "video norm",
                digest::<video::FinalNorm<m![2]>>(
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
                digest::<video::qkv::Projection<m![2]>>(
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
                digest::<video::input::Input<m![2]>>(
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
        let _ = (RANK, std::mem::size_of::<(GateUp<()>, Edge)>());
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
