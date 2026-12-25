//! A published block-scaled checkpoint's layers and a prompt's embedded rows, as a load gives them:
//! each output row's blocks folded into the row's largest scale.

use std::fs::File;
use std::path::Path;

use furiosa_opt_kernels::models::decoder::attention::qwen3::fp8::Capacity;
use furiosa_opt_std::prelude::*;
use memmap2::Mmap;
use safetensors::SafeTensors;

use crate::model::{CellSpec, GROUPS, HEAD_DIM, HIDDEN, INTER, KV_HEADS, SynthLayer, SynthWeight};

type Failure = Box<dyn std::error::Error>;

/// Rows and inputs under one stored scale.
const BLOCK: usize = 128;

const fn prompt(name: &'static str, live: usize) -> CellSpec {
    CellSpec {
        name,
        live,
        ctx: live,
        history: 0,
        is_decode: false,
        headline: false,
        gist_ms: f64::NAN,
        floor_ms: f64::NAN,
        sample_rows: &[],
    }
}

/// A prompt's leading rows, up to and past each row regime's edge.
pub const CELLS: [CellSpec; 7] = [
    prompt("P1", 1),
    prompt("P8", 8),
    prompt("P32", 32),
    prompt("P33", 33),
    prompt("P64", 64),
    prompt("P128", 128),
    prompt("P1024", 1024),
];

/// The shards of the checkpoint in a directory.
pub struct Checkpoint(Vec<Mmap>);

impl Checkpoint {
    pub fn open(directory: &Path) -> Result<Self, Failure> {
        let mut shards = Vec::new();
        for entry in std::fs::read_dir(directory)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "safetensors") {
                // SAFETY: nothing rewrites a published checkpoint while it is read.
                shards.push(unsafe { Mmap::map(&File::open(path)?)? });
            }
        }
        Ok(Self(shards))
    }

    fn bytes(&self, name: &str) -> Result<&[u8], Failure> {
        for shard in &self.0 {
            if let Ok(view) = SafeTensors::deserialize(shard)?.tensor(name) {
                return Ok(view.data());
            }
        }
        Err(format!("the checkpoint holds no {name}").into())
    }

    fn values(&self, name: &str) -> Result<Vec<bf16>, Failure> {
        Ok(words(self.bytes(name)?))
    }

    fn weight(&self, name: &str, out_dim: usize, in_dim: usize) -> Result<SynthWeight, Failure> {
        let stored = self.bytes(&format!("{name}.weight"))?;
        let blocks = self.values(&format!("{name}.weight_scale_inv"))?;
        let width = in_dim / BLOCK;
        let grid = |row: usize| {
            blocks[row / BLOCK * width..][..width]
                .iter()
                .map(|b| b.to_f32())
        };
        let scales: Vec<f32> = (0..out_dim)
            .map(|row| grid(row).fold(0.0, f32::max))
            .collect();
        let codes = (stored.chunks_exact(in_dim).enumerate())
            .flat_map(|(row, codes)| {
                let ratios: Vec<f32> = grid(row).map(|block| block / scales[row]).collect();
                (codes.iter().enumerate())
                    .map(|(at, &code)| {
                        let value = <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]).to_f32();
                        f8e4m3::from_f32(value * ratios[at / BLOCK])
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        Ok(SynthWeight {
            codes,
            scales,
            out_dim,
            in_dim,
        })
    }

    pub fn layer(&self, layer: usize) -> Result<SynthLayer, Failure> {
        let at = |leaf: &str| format!("model.layers.{layer}.{leaf}");
        let (heads, keys) = (KV_HEADS * GROUPS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        Ok(SynthLayer {
            in_norm: self.values(&at("input_layernorm.weight"))?,
            post_norm: self.values(&at("post_attention_layernorm.weight"))?,
            q_norm: self.values(&at("self_attn.q_norm.weight"))?,
            k_norm: self.values(&at("self_attn.k_norm.weight"))?,
            q: self.weight(&at("self_attn.q_proj"), heads, HIDDEN)?,
            k: self.weight(&at("self_attn.k_proj"), keys, HIDDEN)?,
            v: self.weight(&at("self_attn.v_proj"), keys, HIDDEN)?,
            o: self.weight(&at("self_attn.o_proj"), HIDDEN, heads)?,
            gate: self.weight(&at("mlp.gate_proj"), INTER, HIDDEN)?,
            up: self.weight(&at("mlp.up_proj"), INTER, HIDDEN)?,
            down: self.weight(&at("mlp.down_proj"), HIDDEN, INTER)?,
        })
    }

    /// The embedded rows of the token IDs in the JSON array at `ids`, zero past them.
    pub fn rows(&self, ids: &Path) -> Result<Vec<bf16>, Failure> {
        let ids: Vec<usize> = serde_json::from_slice(&std::fs::read(ids)?)?;
        let table = self.bytes("model.embed_tokens.weight")?;
        let row = 2 * HIDDEN;
        let mut rows: Vec<bf16> = (ids.iter())
            .flat_map(|id| words(&table[id * row..][..row]))
            .collect();
        rows.resize(Capacity::SIZE * HIDDEN, bf16::from_f32(0.0));
        Ok(rows)
    }
}

fn words(bytes: &[u8]) -> Vec<bf16> {
    (bytes.chunks_exact(2))
        .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
        .collect()
}
