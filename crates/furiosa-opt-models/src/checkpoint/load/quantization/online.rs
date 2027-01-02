//! The E4M3 codes and row scales a load computes from a BF16 parameter.

use std::slice::ChunksExact;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::quantization::Quantization;
use furiosa_opt_std::prelude::*;

use super::fp8::stored;
use crate::Error;
use crate::checkpoint::{Checkpoint, Children, Loader, Reader};

/// How a load quantizes the projections a checkpoint stores in BF16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Online {
    /// By one scale a parameter, which the projections that serving frameworks fuse share.
    Tensor,
    /// By one scale an output row.
    Channel,
}

impl Online {
    /// How a load of `checkpoint` that is asked for `quantization` quantizes, if at all. One whose
    /// config declares a quantization is refused then: it loads its own parameters.
    pub(crate) fn of(
        checkpoint: &Checkpoint,
        quantization: Option<Quantization>,
    ) -> Result<Option<Self>, Error> {
        let Some(quantization) = quantization else {
            return Ok(None);
        };
        if checkpoint.declaration()?.is_some() {
            return Err(Error::InvalidData {
                name: "config.json:quantization_config".into(),
                reason: "the checkpoint is quantized already, so it loads its own weights".into(),
            });
        }
        match quantization {
            Quantization::Fp8Tensor => Ok(Some(Self::Tensor)),
            Quantization::Fp8Channel => Ok(Some(Self::Channel)),
            Quantization::Fp8Block { .. }
            | Quantization::Mxfp8 { .. }
            | Quantization::Mxfp4 { .. }
            | Quantization::Nvfp4 { .. } => Err(Error::Unsupported {
                name: "quantization".into(),
                reason: format!("a load quantizes to FP8 by tensor or channel, not {quantization}"),
            }),
        }
    }
}

/// Projections that read one input and share a tensor scale when quantized online.
const FUSED: [&[&str]; 2] = [&["q_proj", "k_proj", "v_proj"], &["gate_proj", "up_proj"]];

/// The largest finite E4M3 value.
const LARGEST: f32 = 448.0;

impl Online {
    /// `values`, refused unless every one is finite.
    fn finite(values: Vec<f32>) -> Result<Vec<f32>, String> {
        match values.iter().all(|value| value.is_finite()) {
            true => Ok(values),
            false => Err("holds a value that is not finite, so it has no scale".into()),
        }
    }

    /// The largest magnitude among `values`.
    fn largest(values: &[f32]) -> f32 {
        let magnitudes = values.iter().map(|value| value.abs());
        magnitudes.fold(0.0, f32::max)
    }

    /// The FP32 scale of each of a parameter's `rows`, as frameworks quantize online: the largest
    /// magnitude over 448 of the row, or of the tensor and the ones fused with it, `fused`.
    fn scales(self, rows: ChunksExact<'_, f32>, fused: f32) -> Vec<f32> {
        match self {
            Self::Tensor => {
                let largest = rows.clone().map(Self::largest).fold(fused, f32::max);
                vec![largest / LARGEST; rows.len()]
            }
            Self::Channel => rows.map(|row| Self::largest(row) / LARGEST).collect(),
        }
    }

    /// The E4M3 codes of `rows` under `scales`: each value times the reciprocal of its row's scale,
    /// saturated, to nearest even; a row of scale zero has zero codes.
    #[expect(
        clippy::manual_clamp,
        reason = "a product that is no number saturates too"
    )]
    fn codes(rows: ChunksExact<'_, f32>, scales: &[f32]) -> Vec<f8e4m3> {
        rows.zip(scales)
            .flat_map(|(row, &scale)| {
                let reciprocal = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                row.iter().map(move |value| {
                    f8e4m3::from_f32((value * reciprocal).min(LARGEST).max(-LARGEST))
                })
            })
            .collect()
    }
}

impl Loader<'_> {
    /// Readers of the E4M3 codes and of the FP32 row scales of the `[Out, In]` projection here, neither
    /// of which holds the other's values: those the checkpoint stores, or those the load computes from
    /// the BF16 parameter it stores.
    pub(super) fn quantized<In: AxisName, Out: AxisName>(
        &mut self,
    ) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<f32>>), Error> {
        let Some(quantization) = self.quantization() else {
            let mut children = Children::default();
            let codes = self.field("weight", stored::codes::<m![In], m![Out]>);
            let codes = children.ask(codes)?;
            let scales = self.field("weight_scale", stored::scales::<m![Out]>);
            let scales = children.ask(scales)?;
            return children.node(codes.zip(scales));
        };
        let weight = self.field("weight", |l| l.unquantized::<In, Out>())?;
        let fused: Arc<[Reader<f32>]> = match quantization {
            Online::Tensor => self.fused()?.into(),
            Online::Channel => Arc::default(),
        };
        let read = move || {
            // One sibling's values at a time, and none while the parameter's own are held.
            let mut largest = 0.0f32;
            for sibling in &*fused {
                largest = largest.max(sibling.read()?);
            }
            let weight = weight.read()?;
            let scales = quantization.scales(weight.chunks_exact(In::SIZE), largest);
            Ok::<_, Error>((weight, scales))
        };
        let scaled = read.clone();
        Ok((
            Reader::new(move || {
                let (weight, scales) = read()?;
                Ok(Online::codes(weight.chunks_exact(In::SIZE), &scales))
            }),
            Reader::new(move || Ok(scaled()?.1)),
        ))
    }

    fn unquantized<In: AxisName, Out: AxisName>(&mut self) -> Result<Reader<Vec<f32>>, Error> {
        let (name, (dtype, _)) = self.header()?;
        if !dtype.is_float() {
            return Err(Error::InvalidData {
                name,
                reason: format!("stored as {dtype}, a load quantizes BF16"),
            });
        }
        let values = self.host::<f32, m![Out, In], m![Out, In]>()?;
        Ok(Reader::new(move || {
            Online::finite(values.read()?.into_vec()).map_err(|reason| Error::InvalidData {
                name: name.clone(),
                reason,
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
                        Ok(Online::largest(&Online::finite(values)?))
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
    use crate::checkpoint::transfer::{Source, download, load, stage};
    use crate::checkpoint::{Checkpoint, Loader};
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

    fn quantize(quantization: Online, rows: &[[u16; 8]], fused: f32) -> (Vec<f8e4m3>, Vec<f32>) {
        let values = rows.as_flattened().iter();
        let weight: Vec<f32> = values.map(|&bits| bf16::from_bits(bits).to_f32()).collect();
        let scales = quantization.scales(weight.chunks_exact(8), fused);
        (Online::codes(weight.chunks_exact(8), &scales), scales)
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
        let pair = [1.625, 0.3046875].chunks_exact(2);
        let scales = Online::Tensor.scales(pair.clone(), 0.0);
        let codes = Online::codes(pair, &scales);
        assert_eq!(
            f8e4m3::to_buf(&codes),
            f8e4m3::to_buf(&[448.0, 88.0].map(f8e4m3::from_f32))
        );
    }

    /// A tensor scale covers the parameters fused with it; a part of zeros keeps zero codes.
    #[test]
    fn shares_a_tensor_scale_with_fused_parameters() {
        let (codes, scales) = quantize(Online::Tensor, &WEIGHT[..1], 448.0);
        assert_eq!(scales, [1.0]);
        let expected: Vec<f8e4m3> = WEIGHT[0]
            .iter()
            .map(|&bits| f8e4m3::from_f32(bf16::from_bits(bits).to_f32()))
            .collect();
        assert_eq!(f8e4m3::to_buf(&codes), f8e4m3::to_buf(&expected));
        let zeros = [0.0; 8].chunks_exact(4);
        for quantization in [Online::Tensor, Online::Channel] {
            let scales = quantization.scales(zeros.clone(), 0.0);
            let codes = Online::codes(zeros.clone(), &scales);
            assert_eq!((f8e4m3::to_buf(&codes), scales), (vec![0; 8], vec![0.0; 2]));
        }
    }

    /// A parameter holding a value that is not finite has no scale.
    #[test]
    fn refuses_values_that_are_not_finite() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(Online::finite(vec![1.0, value]).is_err(), "{value}");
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

    /// A parameter's codes and the FP32 bytes of its row scales.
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

    fn bytes<D: MaterializableScalar, S: M + 'static>(tensor: &Source<D, Chip, S>) -> Vec<u8> {
        (0..tensor.layers().len())
            .flat_map(|at| {
                let image = tensor.layers()[at].with_chips::<m![1], _>(|image| image.to_vec());
                image.unwrap().expect("host memory holds every layer")
            })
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
        source: &Checkpoint,
        quantization: Quantization,
        name: &str,
        device: &mut Device,
    ) -> Held {
        let name = format!("model.layers.0.{name}");
        held(
            &(Loader::new(source).quantizing(Some(quantization)))
                .unwrap()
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
            let source = Checkpoint::from_tensors(stored);
            let projection = (Loader::new(&source).quantizing(Some(Quantization::Fp8Tensor))?)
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
            let query =
                layer::<Hidden, Queries>(&checkpoint, quantization, "self_attn.q_proj", device);
            let key = layer::<Hidden, Pairs>(&checkpoint, quantization, "self_attn.k_proj", device);
            let value =
                layer::<Hidden, Pairs>(&checkpoint, quantization, "self_attn.v_proj", device);
            let joint = (
                joined([&query.0, &key.0, &value.0]),
                joined([&query.1, &key.1, &value.1]),
            );
            let output =
                layer::<Queries, Hidden>(&checkpoint, quantization, "self_attn.o_proj", device);
            let gate =
                layer::<Hidden, Intermediate>(&checkpoint, quantization, "mlp.gate_proj", device);
            let up =
                layer::<Hidden, Intermediate>(&checkpoint, quantization, "mlp.up_proj", device);
            let down =
                layer::<Intermediate, Hidden>(&checkpoint, quantization, "mlp.down_proj", device);
            let digests = [&joint, &output, &gate, &up, &down]
                .map(|(codes, scales)| (digest(codes), digest(scales)));
            assert_eq!(digests, expected, "{quantization}");

            let fused = Loader::new(&checkpoint).quantizing(Some(quantization));
            let fused = fused.unwrap().field("model.layers.0.mlp", |l| {
                l.strict(|l| {
                    l.ignore("down_proj");
                    let names = ["gate_proj", "up_proj"];
                    load_joined::<Hidden, GateUp, Chip, m![GateUp, Hidden], m![GateUp, 1 # 8], 2>(
                        l, names,
                    )
                })
            });
            let (codes, scales) = held(&fused.unwrap(), device);
            assert!(codes == [gate.0, up.0].concat(), "{quantization}");
            assert!(scales == [gate.1, up.1].concat(), "{quantization}");
        }
    }
}
