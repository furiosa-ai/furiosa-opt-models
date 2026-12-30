//! Host images of a joint block's checkpoint tensors, in the block's device layouts.

use furiosa_opt_kernels::models::diffusion::minimax_h3::block::mapping::{
    AdalnLayout, Chip, ChipAxis, DownLayout, Head, HeadNormLayout, NormLayout, OutLayout,
    QkvLayout, Time, TimeFeatures, UpLayout, Width,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{Attended, Expanded, Heads};
use furiosa_opt_std::prelude::*;

const CHIPS: usize = ChipAxis::SIZE;
const WIDTH: usize = Width::SIZE;
const HEAD: usize = Head::SIZE;
const TIME: usize = TimeFeatures::SIZE;
const HEADS: usize = <Heads<Attended>>::SIZE;
const INTER: usize = Expanded::SIZE;

/// Rotated pairs of a head; its other channels keep their order.
const ANGLES: usize = 48;
const ZERO: bf16 = bf16::from_bits(0);

/// A leaf's image, chip by chip.
type Image<E> = HostTensor<bf16, m![{ Chip }, { E }]>;

/// Checkpoint channel at `lane` of a head whose rotated pairs sit across its two halves.
const fn head_channel(lane: usize) -> usize {
    let (half, lane) = (lane / 64, lane % 64);
    if lane < ANGLES {
        half * ANGLES + lane
    } else {
        2 * ANGLES + half * 16 + lane - ANGLES
    }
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
pub(super) fn pack_adaln(weight: &[bf16], bias: &[bf16]) -> Image<AdalnLayout> {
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

pub(super) fn pack_norm(gain: &[bf16]) -> Image<NormLayout> {
    copies(gain)
}

/// The joined projection. Padded head `8 * c + s` is local head `2 * s + c`. A slice's 168 lanes
/// are a whole head and 40 lanes of the value heads that split; parts 7, 15, 23 and 31 hold a
/// whole value head.
pub(super) fn pack_qkv(weight: &[bf16]) -> Image<QkvLayout> {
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
pub(super) fn pack_head_norms(query: &[bf16], key: &[bf16]) -> Image<HeadNormLayout> {
    let gains: Vec<bf16> = [query, key]
        .into_iter()
        .flat_map(|norm| (0..HEAD).map(|lane| norm[head_channel(lane)]))
        .collect();
    copies(&gains)
}

pub(super) fn pack_out(weight: &[bf16]) -> Image<OutLayout> {
    copies(&image([8, 32, 672, 224], |[sl, k, row, e]| {
        weight[(sl * 672 + row) * HEADS * HEAD + k * 224 + e]
    }))
}

/// Half `half` of the gate features of the joined `weight`, which its up features follow.
pub(super) fn pack_gate(weight: &[bf16], half: usize) -> Image<UpLayout> {
    pack_wide(weight, half * INTER / 2)
}

/// Half `half` of the up features of the joined `weight`.
pub(super) fn pack_up(weight: &[bf16], half: usize) -> Image<UpLayout> {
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
pub(super) fn pack_down(weight: &[bf16], half: usize) -> Image<DownLayout> {
    copies(&image([8, 32, 672, 224], |[sl, k, row, e]| {
        weight[(sl * 672 + row) * INTER + half * INTER / 2 + k * 224 + e]
    }))
}
