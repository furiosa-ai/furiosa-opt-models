//! Four-way sharding of K-EXAONE's routed experts. Each chip owns the same intermediate
//! coordinates of all three projections, for all 128 experts.

use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::tensor::form::nvfp4;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use safetensors::Dtype;

pub type Chips = <Parallel<4> as Parallelism>::Chip;
// Both projection layouts own 12,288 weights per slice, or 768 blocks.
axes![Count = 128, Local = 512, Stripe = 256, Groups = 768];

/// The gate and up outputs are local, as are the down inputs.
#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct Experts<Hidden: AxisName, X: Memory = Hbm> {
    pub gate_proj: Projection<Hidden, Local, X>,
    pub up_proj: Projection<Hidden, Local, X>,
    pub down_proj: Projection<Local, Hidden, X>,
    /// Each 32-byte gather holds gate, up and down reciprocals in words
    /// 0, 2 and 4. Aligned pairs allow individual FP32 fetches in DM.
    pub reciprocal: X::Tensor<f32, Chips, m![Count, 8]>,
    /// The two-term decode factors for the same projections, with identical packet offsets.
    pub decode_factors: X::Tensor<f32, Chips, m![Count, 8]>,
}

/// One expert's coefficient restores as E2M1 code × E4M3 block scale / global scale.
#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct Projection<I: AxisName, O: AxisName, X: Memory = Hbm> {
    /// Gate and up use checkpoint order. Down stores the same rows in
    /// four interleaved bands, reversed by the projection gather.
    pub codes: X::Tensor<f4e2m1, Chips, m![Count, O, I]>,
    /// One contiguous packet of block scales per slice. Gate and up contain
    /// eight 1,536-column segments there, down contains 24 rows of 512.
    pub scales: X::Tensor<f8e4m3, Chips, m![Count, Stripe, Groups]>,
}

/// Resolve halfway cases consistently in the VRU and in the host certificate.
pub(crate) const ROUND_UP: f32 = f32::from_bits(1.0_f32.to_bits() + 2);

impl<Hidden: AxisName> Load<&Checkpoint> for Experts<Hidden> {
    fn load(cx: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        cx.checkpoint(source, |cx| {
            let mut children = Children::default();
            let gate = children.ask(Projection::read(source, cx, "gate_proj", Split::Output))?;
            let up = children.ask(Projection::read(source, cx, "up_proj", Split::Output))?;
            let down = children.ask(Projection::read(source, cx, "down_proj", Split::Input))?;
            let (((gate_proj, gate_scale), (up_proj, up_scale)), (down_proj, down_scale)) =
                children.node(gate.zip(up).zip(down))?;
            let mut values = vec![0.0; Count::SIZE * 8];
            for e in 0..Count::SIZE {
                values[e * 8] = gate_scale[e];
                values[e * 8 + 2] = up_scale[e];
                values[e * 8 + 4] = down_scale[e];
            }
            let decode_factors = cx.field("decode_factors", "", |cx| {
                let mut factors = values.clone();
                for (e, packet) in factors.chunks_exact_mut(8).enumerate() {
                    for (projection, pair) in packet[..6].chunks_exact_mut(2).enumerate() {
                        let terms = decode_pair(pair[0]).ok_or_else(|| LoadError::InvalidData {
                            name: cx.path(),
                            reason: format!("expert {e} projection {projection} cannot restore all BF16 coefficients using two terms"),
                        })?;
                        pair.copy_from_slice(&terms);
                    }
                }
                HbmTensor::load(cx, HostTensor::<f32, m![Count, 8]>::from_vec(factors))
            })?;
            let reciprocal = cx.field("reciprocal", "", |cx| {
                HbmTensor::load(cx, HostTensor::<f32, m![Count, 8]>::from_vec(values))
            })?;
            Ok(Self {
                gate_proj,
                up_proj,
                down_proj,
                reciprocal,
                decode_factors,
            })
        })
    }
}

#[derive(Clone, Copy)]
enum Split {
    Input,
    Output,
}

impl<I: AxisName, O: AxisName> Projection<I, O> {
    fn read(
        source: &Checkpoint,
        cx: &mut Context<'_>,
        projection: &str,
        split: Split,
    ) -> Result<(Self, Vec<f32>), LoadError> {
        let host = Packed::read::<I, O>(source, cx, projection, split)?;
        cx.field(projection, "", |cx| {
            let codes = cx.field("codes", "", |cx| {
                upload::<f4e2m1, m![Count, O, I]>(cx, host.codes)
            })?;
            let scales = cx.field("scales", "", |cx| {
                upload::<f8e4m3, m![Count, Stripe, Groups]>(cx, host.scales)
            })?;
            Ok((Self { codes, scales }, host.reciprocal))
        })
    }
}

/// Stage one projection of one layer at a time. Only its scalar factors are replicated.
struct Packed {
    codes: Vec<u8>,
    scales: Vec<u8>,
    reciprocal: Vec<f32>,
}

impl Packed {
    fn read<I: AxisName, O: AxisName>(
        source: &Checkpoint,
        cx: &mut Context<'_>,
        projection: &str,
        split: Split,
    ) -> Result<Self, LoadError> {
        const {
            assert!(I::SIZE.is_multiple_of(16));
        }
        let (rows, columns) = match split {
            Split::Output => (O::SIZE * Chips::SIZE, I::SIZE),
            Split::Input => (O::SIZE, I::SIZE * Chips::SIZE),
        };
        let mut codes = Vec::with_capacity(Count::SIZE);
        let mut scales = Vec::with_capacity(Count::SIZE);
        let mut reciprocal = vec![0.0; Count::SIZE];
        let mut children = Children::default();
        let mut complete = true;
        for expert in 0..Count::SIZE {
            let path = format!("{expert}.{projection}");
            cx.field(projection, &path, |cx| -> Result<(), LoadError> {
                for (dst, leaf, dtype, divisor) in [
                    (&mut codes, "weight_packed", Dtype::U8, 2),
                    (&mut scales, "weight_scale", Dtype::F8_E4M3, 16),
                ] {
                    let read = cx.field(leaf, leaf, |cx| {
                        let (name, view) = cx.tensor(source)?;
                        let shape = [rows, columns / divisor];
                        if view.dtype() != dtype || view.shape() != shape {
                            return Err(LoadError::InvalidData {
                                name,
                                reason: format!(
                                    "expected {dtype:?} {shape:?}, found {:?} {:?}",
                                    view.dtype(),
                                    view.shape()
                                ),
                            });
                        }
                        dst.push(view.data());
                        Ok(())
                    });
                    complete &= children.ask(read)?.is_some();
                }
                match children.ask(nvfp4::scales(source, cx, ["weight_global_scale"]))? {
                    Some([global]) => reciprocal[expert] = global.recip(),
                    None => complete = false,
                }
                Ok(())
            })?;
        }
        children.node(complete.then_some(()))?;
        let pack = |source: &[&[u8]], divisor| {
            let shard = I::SIZE * O::SIZE / divisor;
            let run = match split {
                Split::Output => shard,
                Split::Input => I::SIZE / divisor,
            };
            let order = match (split, divisor, I::SIZE, O::SIZE) {
                (Split::Output, 16, 6144, _) => Order::GateScales,
                (Split::Input, 2, 512, 6144) => Order::DownCodes,
                _ => Order::Rows,
            };
            pack(source, shard, run, order)
        };
        Ok(Self {
            codes: pack(&codes, 2),
            scales: pack(&scales, 16),
            reciprocal,
        })
    }
}

#[derive(Copy, Clone)]
enum Order {
    Rows,
    GateScales,
    DownCodes,
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Small = 16];

    /// A single stored expert has distinct values for every shard, row and scale. Recovering the
    /// original byte at each coordinate checks shard orientation and the packed nibble order.
    #[test]
    fn shards_preserve_expert_coordinates() {
        let mut source = Checkpoint::default();
        for expert in 0..Count::SIZE {
            for (projection, rows, cols) in [("up_proj", 64, 16), ("down_proj", 16, 64)] {
                for (leaf, dtype, width) in [
                    ("weight_packed", Dtype::U8, cols / 2),
                    ("weight_scale", Dtype::F8_E4M3, cols / 16),
                ] {
                    let data = (0..rows * width)
                        .map(|i| (i * 37 + i / 11 + expert * 73) as u8)
                        .collect();
                    source
                        .insert(
                            &format!("{expert}.{projection}.{leaf}"),
                            dtype,
                            &[rows, width],
                            data,
                        )
                        .unwrap();
                }
                source
                    .insert(
                        &format!("{expert}.{projection}.weight_global_scale"),
                        Dtype::F32,
                        &[1],
                        ((expert + 1) as f32).to_le_bytes().to_vec(),
                    )
                    .unwrap();
            }
        }
        let mut cx = Context::new(None);
        cx.checkpoint(&source, |cx| {
            for (projection, split) in [("up_proj", Split::Output), ("down_proj", Split::Input)] {
                let packed = Packed::read::<Small, Small>(&source, cx, projection, split)?;
                for expert in 0..Count::SIZE {
                    assert_eq!(packed.reciprocal[expert], 1.0 / (expert + 1) as f32);
                    for (leaf, data, width) in [
                        ("weight_packed", &packed.codes, 8),
                        ("weight_scale", &packed.scales, 1),
                    ] {
                        let tensor = source
                            .get(&format!("{expert}.{projection}.{leaf}"))
                            .unwrap();
                        for (at, &byte) in tensor.data().iter().enumerate() {
                            let row = at / tensor.shape()[1];
                            let column = at % tensor.shape()[1];
                            let chip = row / Small::SIZE + column / width;
                            let local_row =
                                (chip * Count::SIZE + expert) * Small::SIZE + row % Small::SIZE;
                            assert_eq!(data[local_row * width + column % width], byte);
                        }
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn refuses_incompatible_expert_storage() {
        let mut source = Checkpoint::default();
        source
            .insert(
                "0.down_proj.weight_packed",
                Dtype::U8,
                &[64, 8],
                vec![0; 512],
            )
            .unwrap();
        let error = Packed::read::<Small, Small>(
            &source,
            &mut Context::new(None),
            "down_proj",
            Split::Input,
        )
        .err()
        .unwrap();
        assert!(matches!(error, LoadError::InvalidData { name, reason }
            if name == "0.down_proj.weight_packed" && reason.contains("expected U8 [16, 32]")));
        source.remove("0.down_proj.weight_packed");
        let error = Packed::read::<Small, Small>(
            &source,
            &mut Context::new(None),
            "down_proj",
            Split::Input,
        )
        .err()
        .unwrap();
        assert!(matches!(error, LoadError::Missing(names) if names.len() == 3 * Count::SIZE));
    }

    #[test]
    fn refuses_invalid_expert_tensors() {
        let read = |source: &Checkpoint| {
            Experts::<Small>::load(&mut Context::new(None), source)
                .err()
                .unwrap()
        };
        let missing = read(&Checkpoint::default());
        assert!(matches!(missing, LoadError::Missing(names) if names.len() == 128 * 3 * 3));
        for (leaf, dtype, shape, bytes, reason) in [
            (
                "weight_packed",
                Dtype::I8,
                &[2048, 8][..],
                vec![0; 2048 * 8],
                "expected U8 [2048, 8]",
            ),
            (
                "weight_scale",
                Dtype::F8_E4M3,
                &[128, 16][..],
                vec![0; 2048],
                "expected F8_E4M3 [2048, 1]",
            ),
            (
                "weight_global_scale",
                Dtype::F32,
                &[1][..],
                0f32.to_le_bytes().to_vec(),
                "finite and positive",
            ),
            (
                "weight_global_scale",
                Dtype::F32,
                &[1][..],
                f32::NAN.to_le_bytes().to_vec(),
                "finite and positive",
            ),
        ] {
            let mut source = Checkpoint::default();
            let key = format!("0.gate_proj.{leaf}");
            source.insert(&key, dtype, shape, bytes).unwrap();
            let error = read(&source);
            assert!(
                matches!(&error, LoadError::InvalidData { name, reason: why }
                if *name == key && why.contains(reason)),
                "{error}"
            );
        }
    }
}

/// Find two nonnegative factors whose scaled BF16 terms sum to exactly the
/// same rounded coefficient as the checkpoint. A normal E2M1 magnitude is
/// 1 or 1.5 times a power of two. The E4M3 scale supplies one of eight
/// normalized significands. Scaling by powers of two commutes with rounding
/// in the normal range, so sixteen comparisons cover every nonzero product.
fn decode_pair(r: f32) -> Option<[f32; 2]> {
    // Include subnormal E4M3 blocks, whose smallest value is 2^-9.
    if !(2.0_f32.powi(-80)..=2.0_f32.powi(80)).contains(&r) {
        return None;
    }
    let round = |v| bf16::from_f32(v).to_f32();
    let top = r.to_bits() & !0x7_ffff;
    // A five-bit high part leaves a small residual. Search neighboring
    // highs and adjustments to the residual and certify the result.
    for j in 0..3 {
        let high = f32::from_bits(top - (j << 19));
        for k in 0..4 {
            let low = (r - high) * (1.0 - k as f32 / 1024.0);
            let exact = (8..16).all(|mantissa| {
                let block = mantissa as f32 / 8.0;
                let a = round(block * high);
                let b = round(block * low);
                [1.0, 1.5].into_iter().all(|code| {
                    round((code * a + code * b) * ROUND_UP) == round((code * block) * r)
                })
            });
            if exact {
                return Some([high, low]);
            }
        }
    }
    None
}

/// One contiguous host image per leaf with a leading chip axis. Keep FP4 nibbles and FP8
/// bytes in their packed representation, without expanding them to wider scalars.
fn upload<D: MaterializableScalar, S: M + 'static>(
    cx: &mut Context<'_>,
    bytes: Vec<u8>,
) -> Result<HbmTensor<D, Chips, S>, LoadError> {
    let host = HostTensor::<D, m![{ Chips }, { S }]>::try_from(HostBuffer::from_vec(bytes))
        .map_err(|error| LoadError::InvalidData {
            name: cx.path(),
            reason: error.to_string(),
        })?;
    HbmTensor::load(cx, host)
}

/// Each worker reads independent expert matrices from the mapped checkpoint. Give it
/// those same expert slots on every chip, keeping each transfer image contiguous.
fn pack(source: &[&[u8]], shard: usize, run: usize, order: Order) -> Vec<u8> {
    const EXPERTS: usize = Count::SIZE / 8;
    let mut image = vec![0; Chips::SIZE * Count::SIZE * shard];
    let mut chips = image
        .chunks_exact_mut(Count::SIZE * shard)
        .map(|chip| chip.chunks_exact_mut(EXPERTS * shard))
        .collect::<Vec<_>>();
    std::thread::scope(|scope| {
        for group in source.chunks_exact(EXPERTS) {
            let parts = chips
                .iter_mut()
                .map(|chip| chip.next().expect("one slot per expert on each chip"))
                .collect::<Vec<_>>();
            scope.spawn(move || {
                for (chip, part) in parts.into_iter().enumerate() {
                    for (expert, bytes) in part.chunks_exact_mut(shard).zip(group) {
                        if matches!(order, Order::DownCodes) {
                            pack_down(expert, bytes, chip);
                            continue;
                        }
                        let rows = bytes.chunks_exact(run * Chips::SIZE);
                        for (to, from) in expert.chunks_exact_mut(run).zip(rows) {
                            let source = &from[chip * run..][..run];
                            if matches!(order, Order::GateScales) {
                                pack_scales(to, source);
                            } else {
                                to.copy_from_slice(source);
                            }
                        }
                    }
                }
            });
        }
    });
    image
}

/// The down gather sends a 768-byte strip to each of four neighboring
/// slices in turn, matching the transfer size of the gate and up gathers.
/// Each strip holds three rows of 512 packed FP4 columns per chip.
fn pack_down(to: &mut [u8], from: &[u8], chip: usize) {
    const WIDTH: usize = 512 / 2;
    for (row, source) in from.chunks_exact(WIDTH * Chips::SIZE).enumerate() {
        let band = row / 192 % 4;
        let strip = (row % 192) / 3;
        let index = (row / 768 * 64 + strip) * 4 + band;
        let at = (index * 3 + row % 3) * WIDTH;
        to[at..at + WIDTH].copy_from_slice(&source[chip * WIDTH..][..WIDTH]);
    }
}

/// A gate/up slice owns eight successive rows in one of four input
/// partitions. Pack directly into the upload image as [row tile, input
/// partition, row, block] so a scale gather reads one contiguous range.
fn pack_scales(to: &mut [u8], from: &[u8]) {
    const ROWS: usize = 8;
    const PARTS: usize = 4;
    const BLOCKS: usize = Groups::SIZE / ROWS;
    const WIDTH: usize = BLOCKS * PARTS;
    for (dst, src) in to
        .chunks_exact_mut(ROWS * WIDTH)
        .zip(from.chunks_exact(ROWS * WIDTH))
    {
        for (r, row) in src.chunks_exact(WIDTH).enumerate() {
            for (part, packet) in row.chunks_exact(BLOCKS).enumerate() {
                let at = (part * ROWS + r) * BLOCKS;
                dst[at..at + BLOCKS].copy_from_slice(packet);
            }
        }
    }
}
