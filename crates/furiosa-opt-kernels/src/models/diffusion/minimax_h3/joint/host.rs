//! Host images of a block's checkpoint tensors and of a request, in the block's device layouts.

use super::super::packing::Packing;
use super::mapping::{
    AdalnLayout, Chip, ChipAxis, DownLayout, Head, HeadNormLayout, JoinedCap, KeySpan, KeySpans,
    LocalCap, ModRows, NormLayout, Ones, OutLayout, QkvLayout, Row, RowTile, Time, TimeFeatures,
    UpLayout, Width,
};
use super::{BlockWeights, Request};
use furiosa_opt_std::prelude::*;

const CHIPS: usize = ChipAxis::SIZE;
const WIDTH: usize = Width::SIZE;
const HEAD: usize = Head::SIZE;
const TIME: usize = TimeFeatures::SIZE;
const HEADS: usize = 56;
const INTER: usize = 14336;

/// Rotated pairs of a head; its other channels keep their order.
const ANGLES: usize = 48;
const ZERO: bf16 = bf16::from_bits(0);
const ONE: bf16 = bf16::from_bits(0x3f80);

/// A leaf's image, chip by chip.
type Image<E> = HostTensor<bf16, m![{ Chip }, { E }]>;

/// One block's checkpoint tensors in BF16, row-major as they are stored.
#[derive(Clone, Copy)]
pub struct BlockSource<'a> {
    pub adaln_weight: &'a [bf16],
    pub adaln_bias: &'a [bf16],
    pub norm1: &'a [bf16],
    pub norm2: &'a [bf16],
    pub qkv: &'a [bf16],
    pub q_norm: &'a [bf16],
    pub k_norm: &'a [bf16],
    pub out_proj: &'a [bf16],
    pub fc1: &'a [bf16],
    pub fc2: &'a [bf16],
}

impl BlockWeights {
    pub async fn upload(device: &mut Device, w: BlockSource<'_>) -> Result<Self, Error> {
        let pdma = &mut device.pdma;
        Ok(Self {
            adaln: pack_adaln(w.adaln_weight, w.adaln_bias)
                .to_hbm(pdma)
                .await?,
            norm1: pack_norm(w.norm1).to_hbm(pdma).await?,
            qkv_proj: pack_qkv(w.qkv).to_hbm(pdma).await?,
            qk_norm: pack_head_norms(w.q_norm, w.k_norm).to_hbm(pdma).await?,
            out_proj: pack_out(w.out_proj).to_hbm(pdma).await?,
            norm2: pack_norm(w.norm2).to_hbm(pdma).await?,
            gate_proj: [
                pack_gate(w.fc1, 0).to_hbm(pdma).await?,
                pack_gate(w.fc1, 1).to_hbm(pdma).await?,
            ],
            up_proj: [
                pack_up(w.fc1, 0).to_hbm(pdma).await?,
                pack_up(w.fc1, 1).to_hbm(pdma).await?,
            ],
            down_proj: [
                pack_down(w.fc2, 0).to_hbm(pdma).await?,
                pack_down(w.fc2, 1).to_hbm(pdma).await?,
            ],
        })
    }
}

impl Request {
    /// The request's metadata from its `packing` and `rotation`, 64 cosines then 64 sines a
    /// joined row.
    pub async fn upload(
        device: &mut Device,
        packing: &Packing,
        rotation: &[bf16],
    ) -> Result<Self, Error> {
        let (local_rows, text_rows) = (packing.work_rows(), packing.text_rows());
        let joined = CHIPS * local_rows;
        assert!(
            local_rows.is_multiple_of(RowTile::SIZE)
                && (2 * RowTile::SIZE..=LocalCap::SIZE).contains(&local_rows)
                && text_rows.is_multiple_of(Row::SIZE)
                && rotation.len() >= joined * HEAD,
            "the blocks take whole row tiles, whole text groups, and one angle row a joined row"
        );
        let token = |chip, row| {
            if packing.token(chip, row).is_some() {
                ONE
            } else {
                ZERO
            }
        };
        let keep: Vec<bf16> = (0..CHIPS * LocalCap::SIZE)
            .flat_map(|at| [token(at / LocalCap::SIZE, at % LocalCap::SIZE); Ones::SIZE])
            .collect();
        let visible: Vec<bf16> = (0..KeySpans::SIZE * KeySpan::SIZE * Ones::SIZE)
            .map(|at| {
                let block = KeySpan::SIZE / 32;
                let span = at / (KeySpan::SIZE * Ones::SIZE);
                let (slice, key) = (at / (block * Ones::SIZE) % 32, at % block);
                let row = span * KeySpan::SIZE + slice * block + key;
                if row < joined {
                    token(row / local_rows, row % local_rows)
                } else {
                    ZERO
                }
            })
            .collect();
        let table = |half: usize, fill: bf16| -> Vec<bf16> {
            let mut table = Vec::with_capacity(JoinedCap::SIZE * HEAD / 2);
            for row in rotation.chunks_exact(HEAD).take(joined) {
                table.extend_from_slice(&row[half * HEAD / 2..][..HEAD / 2]);
            }
            table.resize(JoinedCap::SIZE * HEAD / 2, fill);
            table
        };
        let mut bias = vec![ZERO; ModRows::SIZE * Time::SIZE];
        for lane in bias.iter_mut().skip(TIME).step_by(Time::SIZE) {
            *lane = ONE;
        }
        Ok(Self {
            cos: replicate(device, &table(0, ONE)).await?,
            sin: replicate(device, &table(1, ZERO)).await?,
            visible: replicate(device, &visible).await?,
            keep: upload(device, keep).await?,
            time: replicate(device, &bias).await?,
            text_groups: replicate(device, &[(text_rows / Row::SIZE) as i32]).await?,
            local_rows: replicate(device, &[local_rows as i32]).await?,
            joined_rows: replicate(device, &[joined as i32]).await?,
        })
    }
}

/// Checkpoint channel at `lane` of a head whose rotated pairs sit across its two halves.
const fn head_channel(lane: usize) -> usize {
    let (half, lane) = (lane / 64, lane % 64);
    if lane < ANGLES {
        half * ANGLES + lane
    } else {
        2 * ANGLES + half * 16 + lane - ANGLES
    }
}

async fn upload<D: MaterializableScalar, E: M>(
    device: &mut Device,
    data: Vec<D>,
) -> Result<HbmTensor<D, Chip, E>, Error> {
    HostTensor::<D, Pair<Chip, E>>::from_vec(data)
        .to_hbm(&mut device.pdma)
        .await
}

/// The same image on every chip.
async fn replicate<D: MaterializableScalar, E: M>(
    device: &mut Device,
    image: &[D],
) -> Result<HbmTensor<D, Chip, E>, Error> {
    upload(device, image.repeat(CHIPS)).await
}

/// Visits every index of a row-major `shape` in order.
fn image<const N: usize>(
    shape: [usize; N],
    value: impl Fn([usize; N]) -> bf16 + Sync,
) -> Vec<bf16> {
    let total: usize = shape.iter().product();
    let mut out = vec![ZERO; total];
    let chunk = total.div_ceil(32);
    std::thread::scope(|s| {
        for (part, out) in out.chunks_mut(chunk).enumerate() {
            let value = &value;
            s.spawn(move || {
                for (offset, out) in out.iter_mut().enumerate() {
                    let mut flat = part * chunk + offset;
                    let mut index = [0; N];
                    for axis in (0..N).rev() {
                        index[axis] = flat % shape[axis];
                        flat /= shape[axis];
                    }
                    *out = value(index);
                }
            });
        }
    });
    out
}

/// The same `image` for every chip.
fn copies<E: M>(image: &[bf16]) -> Image<E> {
    HostTensor::from_vec(image.repeat(CHIPS))
}

/// The modulation's `weight` and `bias`, whose bias is a column of its own past the time features.
pub fn pack_adaln(weight: &[bf16], bias: &[bf16]) -> Image<AdalnLayout> {
    HostTensor::from_vec(image(
        [CHIPS, 9, 2, 8, 32, 168, Time::SIZE / 32],
        |[chip, tile, cl, sl, k, row, e]| {
            let output = chip * 24192 + tile * 2688 + cl * 1344 + sl * 168 + row;
            match k * (Time::SIZE / 32) + e {
                feature @ 0..TIME => weight[output * TIME + feature],
                TIME => bias[output],
                _ => ZERO,
            }
        },
    ))
}

pub fn pack_norm(gain: &[bf16]) -> Image<NormLayout> {
    copies(gain)
}

/// The joined projection. Padded head `8 * c + s` is local head `2 * s + c`. A slice's 168 lanes
/// are a whole head and 40 lanes of the value heads that split; parts 7, 15, 23 and 31 hold a
/// whole value head.
pub fn pack_qkv(weight: &[bf16]) -> Image<QkvLayout> {
    HostTensor::from_vec(image([CHIPS, 8, 32, 672, 168], |[chip, sl, k, lane, e]| {
        let (part, lane) = (sl * 4 + lane / 168, lane % 168);
        let (half, slot) = (part / 16, part % 16);
        let (kind, head, channel) = match lane {
            HEAD.. => {
                let split = slot * 40 + lane - HEAD;
                (2, 8 * half + split / HEAD, split % HEAD)
            }
            _ if slot % 8 == 7 => (2, 8 * half + 5 + slot / 8, lane),
            _ => (half, slot, head_channel(lane)),
        };
        let head = chip * 14 + 2 * (head % 8) + head / 8;
        weight[((head * 3 + kind) * HEAD + channel) * WIDTH + k * 168 + e]
    }))
}

/// The gains of the queries' and of the keys' norm.
pub fn pack_head_norms(query: &[bf16], key: &[bf16]) -> Image<HeadNormLayout> {
    let gains: Vec<bf16> = [query, key]
        .into_iter()
        .flat_map(|norm| (0..HEAD).map(|lane| norm[head_channel(lane)]))
        .collect();
    copies(&gains)
}

pub fn pack_out(weight: &[bf16]) -> Image<OutLayout> {
    copies(&image([8, 32, 672, 224], |[sl, k, row, e]| {
        weight[(sl * 672 + row) * HEADS * HEAD + k * 224 + e]
    }))
}

/// Half `half` of the gate features of the joined `weight`, which its up features follow.
pub fn pack_gate(weight: &[bf16], half: usize) -> Image<UpLayout> {
    pack_wide(weight, half * INTER / 2)
}

/// Half `half` of the up features of the joined `weight`.
pub fn pack_up(weight: &[bf16], half: usize) -> Image<UpLayout> {
    pack_wide(weight, INTER + half * INTER / 2)
}

/// The outputs of `weight` from `first` on that one pass projects.
fn pack_wide(weight: &[bf16], first: usize) -> Image<UpLayout> {
    copies(&image([2, 8, 32, 448, 168], |[pair, sl, k, row, e]| {
        let output = first + pair * 3584 + sl * 448 + row;
        weight[output * WIDTH + k * 168 + e]
    }))
}

/// The inputs of the down projection's `weight` in half `half`.
pub fn pack_down(weight: &[bf16], half: usize) -> Image<DownLayout> {
    copies(&image([8, 32, 672, 224], |[sl, k, row, e]| {
        weight[(sl * 672 + row) * INTER + half * INTER / 2 + k * 224 + e]
    }))
}
