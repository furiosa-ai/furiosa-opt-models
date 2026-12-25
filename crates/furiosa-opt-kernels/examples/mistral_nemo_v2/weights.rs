//! Checkpoint loading and packing into the two-chip layouts of [`Layers`].

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use furiosa_opt_kernels::models::decoder::attention::mistral::{
    Head, Hidden, Intermediate,
    nemo::{
        Chips, DEPTH, DownSlabs, HalfHidden, Layers, MlpSlabs, OSlabs, QkvScaleElem, QkvSlabs,
        ScaleScalar, fused_head, pack_slab,
    },
};
use furiosa_opt_kernels::tensor::memory::{Depth, Hbm, StackedTensor};
use furiosa_opt_std::prelude::*;
use memmap2::Mmap;
use safetensors::SafeTensors;

pub type Failure = Box<dyn std::error::Error>;
const HIDDEN: usize = Hidden::SIZE;
const HALF: usize = HIDDEN / 2;
const INTER: usize = Intermediate::SIZE / 2;
/// Local query, key and value columns of a chip's fused projection.
const LOCAL_QKV: [usize; 3] = [2048, 512, 512];
const THREADS: usize = 16;

/// The value of an E4M3 byte; every finite one converts back to the same code.
fn value(byte: u8) -> f32 {
    let (exponent, fraction) = (i32::from(byte >> 3 & 15), f32::from(byte & 7));
    let magnitude = match exponent {
        0 => fraction * 2f32.powi(-9),
        _ => (8.0 + fraction) * 2f32.powi(exponent - 10),
    };
    if byte & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// Memory-mapped shards of a safetensors checkpoint.
pub struct Checkpoint {
    shards: HashMap<String, Mmap>,
    index: HashMap<String, String>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self, Failure> {
        let raw = std::fs::read_to_string(dir.join("model.safetensors.index.json"))?;
        let index: HashMap<String, String> = serde_json::from_value(
            serde_json::from_str::<serde_json::Value>(&raw)?["weight_map"].take(),
        )?;
        let mut shards = HashMap::new();
        for shard in index.values() {
            if !shards.contains_key(shard) {
                // SAFETY: the checkpoint files stay unchanged while this process runs.
                let map = unsafe { Mmap::map(&File::open(dir.join(shard))?)? };
                shards.insert(shard.clone(), map);
            }
        }
        Ok(Self { shards, index })
    }

    fn bytes(&self, name: &str) -> &[u8] {
        let shard = &self.shards[&self.index[name]];
        SafeTensors::deserialize(shard)
            .and_then(|tensors| tensors.tensor(name))
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .data()
    }

    fn codes(&self, name: &str) -> Vec<f8e4m3> {
        let table: Vec<f8e4m3> = (0..=u8::MAX).map(|b| f8e4m3::from_f32(value(b))).collect();
        self.bytes(name)
            .iter()
            .map(|&b| table[usize::from(b)])
            .collect()
    }

    fn scalar(&self, name: &str) -> f32 {
        f32::from_le_bytes(self.bytes(name).try_into().expect("one FP32 scale"))
    }

    fn norm(&self, name: &str) -> Vec<bf16> {
        self.bytes(name)
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    }

    /// `input_scale * weight_scale` of a projection.
    fn combined(&self, name: &str) -> f32 {
        self.scalar(&format!("{name}.input_scale")) * self.scalar(&format!("{name}.weight_scale"))
    }
}

/// Uploads one layer-stacked leaf from `leaf(chip, layer)`, packed on [`THREADS`] threads.
async fn stacked<D, S>(
    device: &mut Device,
    leaf: impl Fn(usize, usize) -> Vec<D> + Sync,
) -> Result<StackedTensor<D, Chips, S, DEPTH>, Error>
where
    D: MaterializableScalar + Copy + Send + Sync + 'static,
    S: M + 'static,
{
    let mut flat = leaf(0, 0).repeat(2 * DEPTH);
    std::thread::scope(|scope| {
        let mut lanes: Vec<Vec<_>> = (0..THREADS).map(|_| Vec::new()).collect();
        for (at, out) in flat.chunks_mut(S::SIZE).enumerate() {
            lanes[at % THREADS].push((at, out));
        }
        let leaf = &leaf;
        for lane in lanes {
            scope.spawn(move || {
                for (at, out) in lane {
                    out.copy_from_slice(&leaf(at / DEPTH, at % DEPTH));
                }
            });
        }
    });
    let rows = HostTensor::<D, m![{ Chips }, { Symbol<Depth<DEPTH>> }, { S }]>::from_vec(flat)
        .to_hbm::<Chips, m![{ Symbol<Depth<DEPTH>> }, { S }]>(&mut device.pdma)
        .await?;
    Ok(StackedTensor::from_backing(rows.into_buffer()))
}

fn scalar(value: f32) -> Vec<f32> {
    let mut out = vec![0.0; ScaleScalar::SIZE];
    out[0] = value;
    out
}

pub async fn upload(device: &mut Device, c: &Checkpoint) -> Result<Layers<Hbm, DEPTH>, Failure> {
    let layer = |l: usize, name: &str| format!("model.layers.{l}.{name}");
    let attn = |l: usize, p: &str| layer(l, &format!("self_attn.{p}_proj"));
    let mlp = |l: usize, p: &str| layer(l, &format!("mlp.{p}_proj"));
    for l in 0..DEPTH {
        let input = |name: String| c.scalar(&format!("{name}.input_scale"));
        assert!(
            input(attn(l, "q")) == input(attn(l, "k"))
                && input(attn(l, "q")) == input(attn(l, "v"))
                && input(mlp(l, "gate")) == input(mlp(l, "up")),
            "layer {l}: projections that share an activation must share its scale"
        );
    }
    let half = |values: Vec<bf16>, chip: usize| values[chip * HALF..(chip + 1) * HALF].to_vec();
    let rows = |name: String, chip: usize, out: usize, width: usize| {
        let all = c.codes(&format!("{name}.weight"));
        assert_eq!(all.len(), 2 * out * width, "{name}");
        all[chip * out * width..(chip + 1) * out * width].to_vec()
    };
    Ok(Layers {
        input_norm: stacked::<_, HalfHidden>(device, |x, l| {
            half(c.norm(&layer(l, "input_layernorm.weight")), x)
        })
        .await?,
        qkv_inv: stacked::<_, ScaleScalar>(device, |_, l| {
            scalar(1.0 / c.scalar(&format!("{}.input_scale", attn(l, "q"))))
        })
        .await?,
        qkv_codes: stacked::<_, QkvSlabs>(device, |x, l| {
            let fused: Vec<_> = ["q", "k", "v"]
                .into_iter()
                .zip(LOCAL_QKV)
                .flat_map(|(p, out)| rows(attn(l, p), x, out, HIDDEN))
                .collect();
            let head = Head::SIZE * HIDDEN;
            let fused: Vec<_> = (0..24)
                .flat_map(|at| fused[fused_head(at) * head..][..head].iter().copied())
                .collect();
            pack_slab(&fused, 1, fused.len() / HIDDEN, HIDDEN, 4, 64)
        })
        .await?,
        qkv_scale: stacked::<_, QkvScaleElem>(device, |_, l| {
            let scales = ["q", "k", "v"].map(|p| c.combined(&attn(l, p)));
            (0..24)
                .map(|at| scales[fused_head(at).saturating_sub(12) / 4])
                .flat_map(|scale| std::iter::repeat_n(scale, Head::SIZE))
                .collect()
        })
        .await?,
        o_inv: stacked::<_, ScaleScalar>(device, |_, l| {
            scalar(1.0 / c.scalar(&format!("{}.input_scale", attn(l, "o"))))
        })
        .await?,
        o_codes: stacked::<_, OSlabs>(device, |x, l| {
            let width = 32 * Head::SIZE;
            pack_slab(&rows(attn(l, "o"), x, HALF, width), 1, HALF, width, 4, 64)
        })
        .await?,
        o_scale: stacked::<_, ScaleScalar>(device, |_, l| scalar(c.combined(&attn(l, "o"))))
            .await?,
        post_norm: stacked::<_, HalfHidden>(device, |x, l| {
            half(c.norm(&layer(l, "post_attention_layernorm.weight")), x)
        })
        .await?,
        mlp_inv: stacked::<_, ScaleScalar>(device, |_, l| {
            scalar(1.0 / c.scalar(&format!("{}.input_scale", mlp(l, "gate"))))
        })
        .await?,
        gate_codes: stacked::<_, MlpSlabs>(device, |x, l| {
            pack_slab(
                &rows(mlp(l, "gate"), x, INTER, HIDDEN),
                1,
                INTER,
                HIDDEN,
                4,
                64,
            )
        })
        .await?,
        gate_scale: stacked::<_, ScaleScalar>(device, |_, l| scalar(c.combined(&mlp(l, "gate"))))
            .await?,
        up_codes: stacked::<_, MlpSlabs>(device, |x, l| {
            pack_slab(
                &rows(mlp(l, "up"), x, INTER, HIDDEN),
                1,
                INTER,
                HIDDEN,
                4,
                64,
            )
        })
        .await?,
        up_scale: stacked::<_, ScaleScalar>(device, |_, l| scalar(c.combined(&mlp(l, "up"))))
            .await?,
        down_inv: stacked::<_, ScaleScalar>(device, |_, l| {
            scalar(1.0 / c.scalar(&format!("{}.input_scale", mlp(l, "down"))))
        })
        .await?,
        down_codes: stacked::<_, DownSlabs>(device, |x, l| {
            let all = c.codes(&format!("{}.weight", mlp(l, "down")));
            let local: Vec<_> = all
                .chunks_exact(2 * INTER)
                .flat_map(|row| row[x * INTER..(x + 1) * INTER].iter().copied())
                .collect();
            pack_slab(&local, 1, HIDDEN, INTER, 4, 64)
        })
        .await?,
        down_scale: stacked::<_, ScaleScalar>(device, |_, l| scalar(c.combined(&mlp(l, "down"))))
            .await?,
    })
}
