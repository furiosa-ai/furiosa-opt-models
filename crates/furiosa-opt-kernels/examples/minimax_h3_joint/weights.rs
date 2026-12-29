//! Checkpoint loading, and a real request in the pipeline's packing.

use std::fs::File;
use std::path::Path;

use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::minimax_h3::joint::{
    Chip, EmbeddedTimeHbm, Enter, HiddenHbm, PackedCap, PackedHbm, Request, TimeFeatures, TimeHbm,
    TimeStep, Width, host::BlockSource,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::{
    Capacity, DEFAULT_GATHER_ROWS, Modality, Packing,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::positions::Positions;
use furiosa_opt_std::prelude::*;
use memmap2::Mmap;
use safetensors::SafeTensors;

pub const DEFAULT_CKPT_DIR: &str = "/root/ys/minimax-h3/hf/MiniMax-H3/FL2VA/transformer";
pub const CHIPS: usize = 4;
pub const WIDTH: usize = 5376;
pub const AUDIO: usize = 414;
pub const VIDEO: usize = 37296;

#[device(chip = 4)]
fn enter(
    device: &mut Device,
    request: &Request,
    input: &PackedHbm,
    time: &EmbeddedTimeHbm,
) -> (HiddenHbm, TimeHbm) {
    Enter.forward(device, (request, input, time))
}

/// One block's checkpoint tensors in BF16.
pub struct Checkpoint([Vec<bf16>; 10]);

impl Checkpoint {
    pub fn load(ckpt_dir: &Path, block: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let index = std::fs::read_to_string(ckpt_dir.join("model.safetensors.index.json"))?;
        let index: serde_json::Value = serde_json::from_str(&index)?;
        let mut tensors = Vec::new();
        for name in [
            "adaln_proj.linear.weight",
            "adaln_proj.linear.bias",
            "norm1.weight",
            "norm2.weight",
            "attn.qkv_proj.weight",
            "attn.q_norm.weight",
            "attn.k_norm.weight",
            "attn.out_proj.weight",
            "mlp.fc1.weight",
            "mlp.fc2.weight",
        ] {
            let name = format!("blocks.{block}.{name}");
            let shard = index["weight_map"][&name]
                .as_str()
                .ok_or_else(|| format!("tensor {name} not in index"))?;
            // SAFETY: safetensors shard files are immutable on disk during this process.
            let shard = unsafe { Mmap::map(&File::open(ckpt_dir.join(shard))?)? };
            let shard = SafeTensors::deserialize(&shard)?;
            tensors.push(
                shard
                    .tensor(&name)?
                    .data()
                    .chunks_exact(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect(),
            );
        }
        Ok(Self(tensors.try_into().map_err(|_| "ten tensors a block")?))
    }

    pub fn source(&self) -> BlockSource<'_> {
        let [
            adaln_weight,
            adaln_bias,
            norm1,
            norm2,
            qkv,
            q_norm,
            k_norm,
            out_proj,
            fc1,
            fc2,
        ] = &self.0;
        BlockSource {
            adaln_weight,
            adaln_bias,
            norm1,
            norm2,
            qkv,
            q_norm,
            k_norm,
            out_proj,
            fc1,
            fc2,
        }
    }
}

/// The values `official.py` wrote to `path`.
fn read<const N: usize, T>(path: &Path, value: fn([u8; N]) -> T) -> std::io::Result<Vec<T>> {
    let bytes = std::fs::read(path)?;
    let (values, []) = bytes.as_chunks::<N>() else {
        return Err(std::io::ErrorKind::InvalidData.into());
    };
    Ok(values.iter().map(|&bytes| value(bytes)).collect())
}

/// The tokens in upstream order: text, audio, then video.
pub fn tokens(packing: &Packing) -> impl Iterator<Item = (usize, usize)> + '_ {
    [Modality::Text, Modality::Audio, Modality::Video]
        .into_iter()
        .flat_map(move |modality| (0..).map_while(move |row| packing.locate(modality, row)))
        .map(|token| (token.part(), token.local_row()))
}

pub struct Inputs {
    pub packing: Packing,
    pub request: Request,
    pub hidden: HiddenHbm,
    pub time: TimeHbm,
}

/// Uploads the inputs `official.py` wrote for `block`. Padding rows inside the live ones hold large
/// values and the rows past them NaN, so a read of either shows in the output.
pub async fn upload_inputs(
    device: &mut Device,
    dir: &Path,
    block: usize,
) -> Result<Inputs, Box<dyn std::error::Error>> {
    let positions = read(&dir.join("positions.f64"), f64::from_le_bytes)?;
    let positions = positions.as_chunks::<3>().0;
    let packing = Capacity::default().pack(positions.len() - AUDIO - VIDEO)?;
    let (_, [rotation, _], _) = Positions::new(packing, positions, 10000.0)?.into_parts();
    let rotation: Vec<bf16> = rotation
        .into_iter()
        .map(|value| bf16::from_bits(value.to_bits()))
        .collect();
    let request = Request::upload(device, &packing, &rotation).await?;

    let time = read(&dir.join("time.f32"), f32::from_le_bytes)?;
    let rows = read(&dir.join(format!("hidden_{block}.bf16")), |bytes| {
        bf16::from_bits(u16::from_le_bytes(bytes))
    })?;
    let cap = DEFAULT_GATHER_ROWS;
    let mut hidden = vec![bf16::from_f32(f32::NAN); CHIPS * cap * WIDTH];
    for chip in hidden.chunks_exact_mut(cap * WIDTH) {
        chip[..packing.work_rows() * WIDTH].fill(bf16::from_f32(3.0));
    }
    for (row, (chip, local)) in rows.chunks_exact(WIDTH).zip(tokens(&packing)) {
        hidden[(chip * cap + local) * WIDTH..][..WIDTH].copy_from_slice(row);
    }
    let hidden: PackedHbm = HostTensor::<bf16, m![{ Chip }, PackedCap, Width]>::from_vec(hidden)
        .to_hbm(&mut device.pdma)
        .await?;
    let time =
        HostTensor::<f32, m![{ Chip }, TimeStep, TimeFeatures]>::from_vec(time.repeat(CHIPS))
            .to_hbm(&mut device.pdma)
            .await?;
    let (hidden, time) = launch(enter, (device, &request, &hidden, &time)).await?;
    Ok(Inputs {
        packing,
        request,
        hidden,
        time,
    })
}
