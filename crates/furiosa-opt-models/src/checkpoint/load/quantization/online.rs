//! The E4M3 codes and row scales a load computes from a BF16 weight.

use std::sync::Arc;

use furiosa_opt_kernels::tensor::quantization::Quantization;
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::{Children, Loader, Reader};

/// How a load quantizes the projections a checkpoint stores in BF16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Online {
    /// By one scale a weight, which the projections that serving frameworks fuse share.
    Tensor,
    /// By one scale an output row.
    Channel,
}

impl TryFrom<Quantization> for Online {
    type Error = Error;

    fn try_from(quantization: Quantization) -> Result<Self, Error> {
        match quantization {
            Quantization::Fp8Tensor => Ok(Self::Tensor),
            Quantization::Fp8Channel => Ok(Self::Channel),
            Quantization::Fp8Block { .. } | Quantization::Nvfp4 { .. } => Err(Error::Unsupported {
                name: "quantization".into(),
                reason: format!("a load quantizes to FP8 by tensor or channel, not {quantization}"),
            }),
        }
    }
}

/// Projections that read one input and share a tensor scale when quantized online.
const FUSED: [&[&str]; 2] = [&["q_proj", "k_proj", "v_proj"], &["gate_proj", "up_proj"]];

/// The largest finite E4M3 value.
fn largest_code() -> f32 {
    f8e4m3::from_f32(f32::MAX).to_f32()
}

const NOT_FINITE: &str = "holds a value that is not finite, so it has no scale";

/// A weight's finite FP32 values in whole rows of `inputs`.
struct Finite {
    values: Vec<f32>,
    inputs: usize,
}

impl Finite {
    /// Returns `values` grouped into rows of `inputs`, or `None` if any element is non-finite.
    pub(crate) fn new(values: Vec<f32>, inputs: usize) -> Option<Self> {
        assert!(
            inputs > 0 && values.len().is_multiple_of(inputs),
            "whole rows"
        );
        values
            .iter()
            .all(|value| value.is_finite())
            .then_some(Self { values, inputs })
    }

    /// The largest magnitude across all values.
    pub(crate) fn largest(&self) -> f32 {
        Self::magnitude(&self.values)
    }

    /// The E4M3 codes of the rows under `scales`: each value times the reciprocal of its row's scale,
    /// saturated, to nearest even; a row of scale zero has zero codes.
    pub(crate) fn codes(&self, scales: &[f32]) -> Vec<f8e4m3> {
        let largest = largest_code();
        let rows = self.values.chunks_exact(self.inputs).zip(scales);
        rows.flat_map(|(row, &scale)| {
            let reciprocal = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            row.iter()
                .map(move |value| f8e4m3::from_f32((value * reciprocal).min(largest).max(-largest)))
        })
        .collect()
    }

    /// Each row's FP32 scale, as frameworks quantize online: a part's largest magnitude over 448, a
    /// tensor's part also covering `fused`, the largest magnitude of the weights fused with it.
    pub(crate) fn scales(&self, quantization: Online, fused: f32) -> Vec<f32> {
        let rows = self.values.chunks_exact(self.inputs);
        match quantization {
            Online::Tensor => vec![self.largest().max(fused) / largest_code(); rows.len()],
            Online::Channel => rows
                .map(|row| Self::magnitude(row) / largest_code())
                .collect(),
        }
    }

    fn magnitude(values: &[f32]) -> f32 {
        values
            .iter()
            .fold(0.0f32, |max, value| max.max(value.abs()))
    }
}

/// Where the E4M3 codes and FP32 row scales of a channel-scaled projection come from.
pub(super) enum QuantizedSource {
    /// The checkpoint stores both.
    Stored {
        codes: Reader<Vec<f8e4m3>>,
        scales: Reader<Vec<f32>>,
    },
    /// The load computes both from the BF16 weight the checkpoint stores.
    Online(OnlineQuantizer),
}

/// A BF16 weight, how a load quantizes it, and the largest magnitudes of the weights fused with it.
#[derive(Clone)]
pub(super) struct OnlineQuantizer {
    quantization: Online,
    weight: Reader<Finite>,
    fused: Arc<[Reader<f32>]>,
}

impl OnlineQuantizer {
    fn read(&self) -> Result<(Finite, Vec<f32>), Error> {
        // One sibling's values at a time, and none while the weight's own are held.
        let mut largest = 0.0f32;
        for sibling in &*self.fused {
            largest = largest.max(sibling.read()?);
        }
        let weight = self.weight.read()?;
        let scales = weight.scales(self.quantization, largest);
        Ok((weight, scales))
    }
}

impl QuantizedSource {
    /// The `[Out, In]` projection at `loader`'s current position.
    pub(crate) fn load<In: AxisName, Out: AxisName>(
        loader: &mut Loader<'_>,
    ) -> Result<Self, Error> {
        if let Some(quantization) = loader.source().quantization() {
            return loader
                .field("weight", "weight", |l| {
                    let weight = l.unquantized::<In, Out>()?;
                    Ok(Self::Online(OnlineQuantizer {
                        quantization,
                        weight,
                        fused: Vec::new().into(),
                    }))
                })
                .and_then(|online| online.fused(loader));
        }
        let mut children = Children::default();
        let codes = children.ask(loader.field("weight", "weight", |l| {
            l.host::<f8e4m3, m![Out, In], m![Out, In]>()
        }))?;
        let scales = children.ask(loader.field("weight_scale", "weight_scale", |l| {
            l.host::<f32, m![Out], m![Out]>()
        }))?;
        let (codes, scales) = children.node(codes.zip(scales))?;
        Ok(Self::Stored {
            codes: codes.map(|host| host.into_vec()),
            scales: scales.map(|host| host.into_vec()),
        })
    }

    /// This source with the weights fused with the one `loader` is at.
    fn fused(self, loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(match self {
            Self::Online(online) if online.quantization == Online::Tensor => {
                Self::Online(OnlineQuantizer {
                    fused: loader.fused()?.into(),
                    ..online
                })
            }
            source => source,
        })
    }

    /// Readers of the codes and of the row scales, neither of which holds the other's values.
    pub(crate) fn readers(self) -> (Reader<Vec<f8e4m3>>, Reader<Vec<f32>>) {
        match self {
            Self::Stored { codes, scales } => (codes, scales),
            Self::Online(online) => {
                let scaled = online.clone();
                (
                    Reader::new(move || {
                        let (weight, scales) = online.read()?;
                        Ok(weight.codes(&scales))
                    }),
                    Reader::new(move || Ok(scaled.read()?.1)),
                )
            }
        }
    }
}

impl Loader<'_> {
    fn unquantized<In: AxisName, Out: AxisName>(&mut self) -> Result<Reader<Finite>, Error> {
        let (name, (dtype, _)) = self.header()?;
        if !dtype.is_float() {
            return Err(Error::InvalidData {
                name,
                reason: format!("stored as {dtype}, a load quantizes BF16"),
            });
        }
        let values = self.host::<f32, m![Out, In], m![Out, In]>()?;
        Ok(Reader::new(move || {
            Finite::new(values.read()?.into_vec(), In::SIZE).ok_or_else(|| Error::InvalidData {
                name: name.clone(),
                reason: NOT_FINITE.into(),
            })
        }))
    }

    fn fused(&mut self) -> Result<Vec<Reader<f32>>, Error> {
        let name = self.name();
        let own = name.rsplit('.').next().unwrap_or_default();
        let group = FUSED.iter().find(|group| group.contains(&own));
        let siblings = group
            .into_iter()
            .flat_map(|group| group.iter())
            .filter(|&&part| part != own);
        siblings
            .map(|part| {
                let name = format!("{}.weight", self.sibling(part));
                self.reader_of(
                    name,
                    |dtype, _| match dtype.is_float() {
                        true => Ok(()),
                        false => Err(format!("stored as {dtype}, a load quantizes BF16")),
                    },
                    |view| {
                        let values = view.floats().expect("a float dtype was admitted");
                        let inputs = view.shape().last().copied().unwrap_or(1).max(1);
                        let weight = Finite::new(values, inputs);
                        Ok(weight.ok_or(NOT_FINITE)?.largest())
                    },
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::load::quantization::fp8::load_joined;
    use crate::checkpoint::tree::{HostLeaf, Source, download, load, stage};
    use crate::checkpoint::{Checkpoint, Loader, View};
    use crate::tensor::{Dtype, host};
    use furiosa_opt_kernels::tensor::Chip;
    use furiosa_opt_kernels::tensor::memory::{Dram, Memory};
    use furiosa_opt_kernels::tensor::quantization::Scaled;
    use std::collections::BTreeMap;
    use std::process::{Command, Stdio};

    const WEIGHT: [[u16; 8]; 4] = [
        [48978, 16075, 16230, 49074, 48683, 16018, 48932, 48997],
        [15678, 48347, 48494, 15386, 15633, 15695, 15421, 15711],
        [49304, 49017, 16569, 49021, 16152, 16406, 16456, 49163],
        [47452, 47458, 47854, 47541, 47879, 14897, 47789, 47794],
    ];
    const TENSOR: ([[u8; 8]; 4], u32) = (
        [
            [232, 95, 105, 237, 213, 91, 228, 233],
            [70, 192, 201, 52, 67, 72, 54, 72],
            [252, 233, 126, 234, 100, 115, 119, 243],
            [136, 137, 161, 142, 162, 21, 157, 157],
        ],
        0x3c53_6db7,
    );
    const CHANNEL: ([[u8; 8]; 4], [u32; 4]) = (
        [
            [248, 112, 121, 254, 229, 107, 245, 249],
            [123, 245, 254, 105, 121, 124, 107, 125],
            [252, 233, 126, 234, 100, 115, 119, 243],
            [227, 228, 252, 233, 254, 113, 249, 249],
        ],
        [0x3b4b_6db7, 0x3908_0000, 0x3c53_6db7, 0x369a_4925],
    );

    fn weight(rows: &[[u16; 8]]) -> Finite {
        let values = rows
            .as_flattened()
            .iter()
            .map(|&bits| bf16::from_bits(bits).to_f32());
        Finite::new(values.collect(), 8).unwrap()
    }

    fn quantize(quantization: Online, rows: &[[u16; 8]], fused: f32) -> (Vec<f8e4m3>, Vec<f32>) {
        let weight = weight(rows);
        let scales = weight.scales(quantization, fused);
        (weight.codes(&scales), scales)
    }

    fn bits(scales: &[f32]) -> Vec<u32> {
        scales.iter().map(|scale| scale.to_bits()).collect()
    }

    /// The codes and scales of each quantization equal the frameworks' quantizers', and a value at a
    /// midpoint rounds as the reciprocal puts it: `0.3046875` under the scale of `1.625` is 88.
    #[test]
    fn quantizes_as_the_frameworks_quantizers() {
        let (codes, scales) = quantize(Online::Tensor, &WEIGHT, 0.0);
        assert_eq!(f8e4m3::to_buf(&codes), TENSOR.0.as_flattened());
        assert_eq!(bits(&scales), [TENSOR.1; 4]);
        let (codes, scales) = quantize(Online::Channel, &WEIGHT, 0.0);
        assert_eq!(f8e4m3::to_buf(&codes), CHANNEL.0.as_flattened());
        assert_eq!(bits(&scales), CHANNEL.1);
        let pair = Finite::new(vec![1.625, 0.3046875], 2).unwrap();
        let codes = pair.codes(&pair.scales(Online::Tensor, 0.0));
        assert_eq!(
            f8e4m3::to_buf(&codes),
            f8e4m3::to_buf(&[448.0, 88.0].map(f8e4m3::from_f32))
        );
    }

    /// A tensor scale covers the weights fused with it; a part of zeros keeps zero codes.
    #[test]
    fn shares_a_tensor_scale_with_fused_weights() {
        let (codes, scales) = quantize(Online::Tensor, &WEIGHT[..1], 448.0);
        assert_eq!(scales, [1.0]);
        let expected: Vec<f8e4m3> = WEIGHT[0]
            .iter()
            .map(|&bits| f8e4m3::from_f32(bf16::from_bits(bits).to_f32()))
            .collect();
        assert_eq!(f8e4m3::to_buf(&codes), f8e4m3::to_buf(&expected));
        let zeros = Finite::new(vec![0.0; 8], 4).unwrap();
        for quantization in [Online::Tensor, Online::Channel] {
            let scales = zeros.scales(quantization, 0.0);
            let codes = zeros.codes(&scales);
            assert_eq!((f8e4m3::to_buf(&codes), scales), (vec![0; 8], vec![0.0; 2]));
        }
    }

    /// A weight holding a value that is not finite has no scale.
    #[test]
    fn refuses_values_that_are_not_finite() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(Finite::new(vec![1.0, value], 2).is_none(), "{value}");
        }
    }

    axes![
        Hidden = 1024,
        Intermediate = 3072,
        GateUp = 6144,
        Queries = 2048,
        Pairs = 1024
    ];

    /// Qwen3-0.6B's key and value heads.
    const KV_HEADS: usize = 8;

    /// FNV-1a 64 digests of layer 0's codes and FP32 row scales, as each framework's torch quantizer
    /// gives them: query, key and value rows joined head by head, then output, gate, up and down.
    const LAYER: [[(u64, u64); 5]; 2] = [
        [
            (9294998295025189955, 11282888862993146661),
            (8538269687551517631, 9586696893038224165),
            (9750773197714196190, 16690636256519172901),
            (6311568669608634275, 16690636256519172901),
            (17378256406554666565, 9711946953892844325),
        ],
        [
            (7689942180726729397, 312498989827055998),
            (18129886945720467249, 10671502234385792847),
            (15669421129021200064, 6572636871194389929),
            (18030556371742531049, 6349145977851510309),
            (12342923209435713515, 671045855503459192),
        ],
    ];

    /// A channel-scaled projection of `In`-wide rows to `Out` features.
    type Projection<In, Out, X = Dram> = Scaled<
        <X as Memory>::Tensor<f8e4m3, Chip, m![Out, In]>,
        <X as Memory>::Tensor<f32, Chip, m![Out, 1 # 8]>,
        { Quantization::Fp8Channel },
    >;

    /// A weight's codes and the FP32 bytes of its row scales.
    type Held = (Vec<u8>, Vec<u8>);

    /// Qwen3-0.6B's checkpoint, fetched into the hub cache once.
    fn checkpoint() -> Checkpoint {
        let output = Command::new("uvx")
            .args(["--from", "huggingface-hub", "hf", "download"])
            .args(["Qwen/Qwen3-0.6B", "--revision"])
            .args(["c1899de289a04d12100db370d81485cdf75e47ca", "--quiet"])
            .args(["--include", "*.json", "--include", "*.safetensors"])
            .stderr(Stdio::inherit())
            .output()
            .expect("uvx fetches the test checkpoint");
        assert!(output.status.success(), "the Qwen3-0.6B download failed");
        Checkpoint::open(String::from_utf8(output.stdout).unwrap().trim()).unwrap()
    }

    /// FNV-1a 64 of `bytes`.
    fn digest(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    fn bytes<D: MaterializableScalar, S: M + 'static>(tensor: &HostLeaf<D, Chip, S>) -> Vec<u8> {
        let layers = tensor.layers().iter();
        layers
            .flat_map(|image| image.with_chips(Chip::SIZE, |image| image.to_vec()))
            .collect()
    }

    /// What HBM holds once `projection` is loaded, read back.
    fn held<In: AxisName, Out: AxisName>(
        projection: &Projection<In, Out, host::Storage>,
        device: &mut Device,
    ) -> Held {
        let resident = load::<Projection<In, Out>>(projection, device).unwrap();
        let host = download::<Projection<In, Out>>(&resident, device).unwrap();
        let lanes = bytes(&host.scales);
        let scales = lanes.chunks_exact(8 * size_of::<f32>());
        let scales = scales.flat_map(|lanes| &lanes[..size_of::<f32>()]);
        (bytes(&host.codes), scales.copied().collect())
    }

    /// The projection `name` of layer 0, loaded alone from `source` and read back from HBM.
    fn layer<In: AxisName, Out: AxisName>(
        source: View<'_>,
        name: &str,
        device: &mut Device,
    ) -> Held {
        let name = format!("model.layers.0.{name}");
        held(
            &Loader::new(source)
                .load_at::<Projection<In, Out, host::Storage>>(&name)
                .unwrap(),
            device,
        )
    }

    /// A load reads no value of a projection it quantizes or of those fused with it. A transfer does:
    /// it refuses a value that is not finite, and scales by the largest magnitude of all three.
    #[test]
    fn quantizes_a_projection_when_it_moves() -> Result<(), Error> {
        let quantized = |query: f32| {
            let stored = [
                ("q_proj", Queries::SIZE, query),
                ("k_proj", Pairs::SIZE, 1.0),
                ("v_proj", Pairs::SIZE, 1.0),
            ];
            let stored = stored
                .into_iter()
                .map(|(name, rows, value)| {
                    let values = bf16::from_f32(value).to_bits().to_le_bytes();
                    let values = values.repeat(rows * Hidden::SIZE);
                    let shape = vec![rows, Hidden::SIZE];
                    let stored =
                        crate::Tensor::<host::Storage>::from_bytes(values, shape, Dtype::Bf16)?;
                    Ok((format!("{name}.weight"), stored))
                })
                .collect::<Result<BTreeMap<_, _>, Error>>()?;
            let source = View::from_tensors(&stored).quantized(Some(Quantization::Fp8Tensor))?;
            let projection = Loader::new(source)
                .load_at::<Projection<Hidden, Pairs, host::Storage>>("k_proj")
                .expect("a load reads no value");
            stage::<Projection<Hidden, Pairs>>(&projection)
        };
        assert!(matches!(
            quantized(f32::NAN),
            Err(Error::InvalidData { name, .. }) if name == "q_proj.weight"
        ));
        let projection = quantized(2.0)?;
        let code = f8e4m3::to_buf(&[f8e4m3::from_f32(224.0)]);
        assert!(bytes(&projection.codes).iter().all(|&held| held == code[0]));
        let scale = (2.0_f32 / 448.0).to_le_bytes();
        let scales = bytes(&projection.scales);
        assert!(scales.chunks_exact(32).all(|lanes| lanes[..4] == scale));
        Ok(())
    }

    /// The rows of the query, key and value projections' `parts` joined head by head, as vLLM joins
    /// them: each key and value head's query rows, then its key rows and its value rows.
    fn joined(parts: [&[u8]; 3]) -> Vec<u8> {
        (0..KV_HEADS)
            .flat_map(|at| {
                parts.map(|part| {
                    let share = part.len() / KV_HEADS;
                    &part[at * share..][..share]
                })
            })
            .flatten()
            .copied()
            .collect()
    }

    /// Projections quantized at load hold the codes and scales of each framework's torch quantizer
    /// in HBM, and a joined gate and up projection holds the rows of both in turn.
    #[test]
    fn holds_the_codes_and_scales_of_each_quantizer() {
        let checkpoint = checkpoint();
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let device = &mut device;
        for (quantization, expected) in [Quantization::Fp8Tensor, Quantization::Fp8Channel]
            .into_iter()
            .zip(LAYER)
        {
            let source = checkpoint.view().quantized(Some(quantization)).unwrap();
            let query = layer::<Hidden, Queries>(source, "self_attn.q_proj", device);
            let key = layer::<Hidden, Pairs>(source, "self_attn.k_proj", device);
            let value = layer::<Hidden, Pairs>(source, "self_attn.v_proj", device);
            let joint = (
                joined([&query.0, &key.0, &value.0]),
                joined([&query.1, &key.1, &value.1]),
            );
            let output = layer::<Queries, Hidden>(source, "self_attn.o_proj", device);
            let gate = layer::<Hidden, Intermediate>(source, "mlp.gate_proj", device);
            let up = layer::<Hidden, Intermediate>(source, "mlp.up_proj", device);
            let down = layer::<Intermediate, Hidden>(source, "mlp.down_proj", device);
            let digests = [&joint, &output, &gate, &up, &down]
                .map(|(codes, scales)| (digest(codes), digest(scales)));
            assert_eq!(digests, expected, "{quantization}");

            let fused = Loader::new(source).field("", "model.layers.0.mlp", |l| {
                l.strict(|l| {
                    l.ignore("down_proj");
                    let names = ["gate_proj", "up_proj"];
                    load_joined::<
                        Hidden,
                        GateUp,
                        Chip,
                        Source<f8e4m3, Chip, m![GateUp, Hidden]>,
                        Source<f32, Chip, m![GateUp, 1 # 8]>,
                        2,
                    >(l, names)
                })
            });
            let (codes, scales) = held(&fused.unwrap(), device);
            assert!(codes == [gate.0, up.0].concat(), "{quantization}");
            assert!(scales == [gate.1, up.1].concat(), "{quantization}");
        }
    }
}
