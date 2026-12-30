//! What one request fixes for every joint block: its angles, its masks and its row counts.

use super::packing::Packing;
use crate::Error;
use furiosa_opt_kernels::models::diffusion::minimax_h3::block::{
    Request,
    mapping::{
        Chip, ChipAxis, Head, JoinedCap, KeySpan, KeySpans, LocalCap, ModRows, Ones, Row, RowTile,
        Time, TimeFeatures,
    },
};
use furiosa_opt_std::prelude::*;

const CHIPS: usize = ChipAxis::SIZE;
const HEAD: usize = Head::SIZE;
const TIME: usize = TimeFeatures::SIZE;
const ZERO: bf16 = bf16::from_bits(0);
const ONE: bf16 = bf16::from_bits(0x3f80);

/// The request's metadata from its `packing` and `rotation`, 64 cosines then 64 sines a
/// joined row.
pub(super) async fn upload(
    device: &mut Device,
    packing: &Packing,
    rotation: &[bf16],
) -> Result<Request, Error> {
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
    Ok(Request {
        cos: replicate(device, &table(0, ONE)).await?,
        sin: replicate(device, &table(1, ZERO)).await?,
        visible: replicate(device, &visible).await?,
        keep: place(device, keep).await?,
        time: replicate(device, &bias).await?,
        text_groups: replicate(device, &[(text_rows / Row::SIZE) as i32]).await?,
        local_rows: replicate(device, &[local_rows as i32]).await?,
        joined_rows: replicate(device, &[joined as i32]).await?,
    })
}

async fn place<D: MaterializableScalar, E: M>(
    device: &mut Device,
    data: Vec<D>,
) -> Result<HbmTensor<D, Chip, E>, Error> {
    Ok(HostTensor::<D, Pair<Chip, E>>::from_vec(data)
        .to_hbm(&mut device.pdma)
        .await?)
}

/// The same image on every chip.
async fn replicate<D: MaterializableScalar, E: M>(
    device: &mut Device,
    image: &[D],
) -> Result<HbmTensor<D, Chip, E>, Error> {
    place(device, image.repeat(CHIPS)).await
}
