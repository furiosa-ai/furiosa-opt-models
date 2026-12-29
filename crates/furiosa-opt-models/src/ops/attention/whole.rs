//! Bidirectional attention of one 384-wide head over 16,384 keys, every key of a softmax at once.
//!
//! - A cluster's 256 slices hold all the keys, 64 each, and attend 512 query rows at a time; a
//!   chip's two clusters split its 8,192 rows.
//! - The rows stream past the keys through the switch, then the weights each slice computed stream
//!   past its values. The keys and the values take the tensor register file in turn.
//! - The values carry 16 channels of ones after their 384, so one product holds a row's weighted
//!   values and its mass; the products sum over the slices onto the slice that holds the row.
//! - Scores, maxima and products are FP32; the weights round to BF16.

use furiosa_opt_std::prelude::*;

axes![Rows = 8192, Keys = 16384, Head = 384, Channel = 400];

/// A chip's query rows, or their attended values.
pub type Queries<X> = HbmTensor<bf16, X, m![Rows, Head]>;
/// Every key, or its value.
pub type Tokens<X> = HbmTensor<bf16, X, m![Keys, Head]>;

/// Rows attended at once by a cluster.
const TILE: usize = 512;
/// Tiles of a cluster's rows.
const TILES: usize = Rows::SIZE / 2 / TILE;

type Cluster = m![Rows / 4096];
type KeySlices = m![Keys / 64];
type RowSlices = m![Rows % 512 / 2];
/// A tile's rows, two a slice.
type Tile<X> = DmTensor<bf16, X, Cluster, RowSlices, m![Rows % 2, Head]>;
type Held<X> = DmTensor<bf16, X, Cluster, KeySlices, m![Keys % 64, Head]>;
/// Values channel-major, then the channels of ones.
type ChannelMajor<X> = DmTensor<bf16, X, Cluster, KeySlices, m![Channel, Keys % 64]>;
/// Every row of a tile against a slice's keys.
type Scores<D, X> = DmTensor<D, X, Cluster, KeySlices, m![Rows % 512, Keys % 64]>;
type Product<X> = DmTensor<f32, X, Cluster, RowSlices, m![Rows % 2, Channel]>;

const ONE: bf16 = bf16::from_f32(1.0);

/// `softmax(scale q kᵀ) v` of every row, `SCALE` the FP32 bits of the scale.
pub fn attend<X: M, const SCALE: usize>(
    device: &mut Device,
    query: &Queries<X>,
    key: &Tokens<X>,
    value: &Tokens<X>,
) -> Queries<X> {
    let key: Held<X> = key.to_dm(&mut device.tdma);
    let value: Held<X> = value.to_dm(&mut device.tdma);
    let value = channel_major(device, &value);
    let mut output: Queries<X> = HbmTensor::new();
    for tile in 0..TILES {
        // SAFETY: the rows are regrouped in place as cluster, tile and row of the tile.
        let rows = unsafe {
            query
                .view()
                .reshape::<X, m![Rows / 4096, Rows % 4096 / 512, Rows % 512, Head]>()
        };
        let rows: Tile<X> = rows
            .tile::<m![Rows % 4096 / 512], 1, m![
                Rows / 4096,
                Rows % 4096 / 512 = 1 # 8,
                Rows % 512,
                Head
            ]>(tile)
            .to_dm(&mut device.tdma);
        let scores = score(device, &rows, &key);
        let weights = weigh(device, &scores, const { f32::from_bits(SCALE as u32) });
        let product = multiply(device, &weights, &value);
        let attended = average(device, &product);
        // SAFETY: as above.
        let target = unsafe {
            output
                .view_mut()
                .reshape::<X, m![Rows / 4096, Rows % 4096 / 512, Rows % 512, Head]>()
        };
        attended.view().to_hbm_view(
            &mut device.tdma,
            target.tile::<m![Rows % 4096 / 512], 1, m![
                Rows / 4096,
                Rows % 4096 / 512 = 1 #{!} 8,
                Rows % 512,
                Head
            ]>(tile),
        );
    }
    output
}

fn channel_major<X: M>(device: &mut Device, value: &Held<X>) -> ChannelMajor<X> {
    let mut major: ChannelMajor<X> = DmTensor::new();
    major.view_mut().memset(ONE, &mut device.sub);
    let channels = major
        .view_mut()
        .tile::<m![Channel], { Head::SIZE }, m![Channel = { Head::SIZE } #{!} Channel, Keys % 64]>(
            0,
        );
    // SAFETY: the value channels are consecutive; only the axis is renamed.
    let channels =
        unsafe { channels.reshape::<X, Cluster, KeySlices, m![Head #{!} Channel, Keys % 64]>() };
    device
        .main
        .begin(value.view())
        .fetch::<m![Head / 16, Keys % 64], m![Head % 16]>()
        .collect::<m![Head / 16, Keys % 64], m![Head % 16]>()
        .transpose::<m![Head / 16, Keys % 64 / 4, Head % 16], m![Keys % 4 # 16]>()
        .commit_trim::<m![Keys % 4]>()
        .commit_view(channels);
    major
}

/// `q kᵀ` in FP32: each row streams from the slice that holds it past every slice's keys.
fn score<X: M>(device: &mut Device, rows: &Tile<X>, key: &Held<X>) -> Scores<f32, X> {
    type Stream = m![Keys % 64 / 16, Rows % 512 / 2, Head / 16];
    type Sums = m![Keys % 64 / 16, Rows % 512 / 2, Keys % 16 / 8];
    let register: TrfTensor<
        bf16,
        X,
        Cluster,
        KeySlices,
        m![Keys % 8],
        m![Keys % 64 / 16, Head / 16, Keys % 16 / 8, Head % 16],
    > = device
        .main
        .begin(key.view())
        .fetch::<m![Keys % 8, Keys % 64 / 16, Head / 16, Keys % 16 / 8], m![Head % 16]>()
        .collect::<m![Keys % 8, Keys % 64 / 16, Head / 16, Keys % 16 / 8], m![Head % 16]>()
        .to_trf();
    device
        .main
        .begin(rows.view())
        .fetch::<m![Keys % 64 / 16, Head / 16], m![Rows % 2, Head % 16]>()
        .switch::<KeySlices, Stream>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: Head::SIZE / 16,
        })
        .collect::<m![{ Stream }, Rows % 2], m![Head % 16]>()
        .contract_outer::<m![{ Stream }, Keys % 16 / 8], m![Rows % 2, Head % 16], _, _, _>(
            &register,
        )
        .contract_packet::<m![Rows % 2]>()
        .contract_time::<Sums>()
        .contract_lane::<m![{ Sums }, Rows % 2], m![Keys % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Keys % 8]>()
        .commit()
}

/// `e^(scale (score - peak))`, `peak` the row's largest score over every key.
fn weigh<X: M>(device: &mut Device, scores: &Scores<f32, X>, scale: f32) -> Scores<bf16, X> {
    let local: DmTensor<f32, X, Cluster, KeySlices, m![Rows % 512]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Rows % 512, Keys % 64 / 8], m![Keys % 8]>()
        .collect::<m![Rows % 512, Keys % 64 / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows % 512, Keys % 64 / 4], m![Keys % 4]>()
        .vector_intra_slice_reduce::<Keys, m![Rows % 512], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![Rows % 512 / 2], m![Rows % 2 # 8]>()
        .commit_trim::<m![Rows % 2]>()
        .commit();
    let peak: DmTensor<f32, X, Cluster, m![256], m![Rows % 512]> = device
        .main
        .begin(local.view())
        .fetch::<m![Rows % 512 / 8], m![Rows % 8]>()
        .collect::<m![Rows % 512 / 8], m![Rows % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<m![256], m![Rows % 512 / 8]>(InterSliceReduceOpF32::Max)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows % 512 / 4], m![Rows % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<m![Rows % 512 / 8], m![Rows % 8]>()
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    // SAFETY: every slice received the same maximum.
    let peak: DmTensor<f32, X, Cluster, KeySlices, m![Rows % 512]> = unsafe { peak.reshape() };
    let peak: VrfTensor<f32, X, Cluster, KeySlices, m![Rows % 512]> = device
        .sub
        .begin(peak.view())
        .fetch::<m![Rows % 512 / 8], m![Rows % 8]>()
        .collect::<m![Rows % 512 / 8], m![Rows % 8]>()
        .to_vrf();
    device
        .main
        .begin(scores.view())
        .fetch::<m![Rows % 512, Keys % 64 / 8], m![Keys % 8]>()
        .collect::<m![Rows % 512, Keys % 64 / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows % 512, Keys % 64 / 4], m![Keys % 4]>()
        .vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, (&peak, -scale))
        .vector_fp_unary(FpUnaryOp::NegExp)
        .vector_widen_concat::<m![Rows % 512, Keys % 64 / 8], m![Keys % 8]>()
        .vector_final()
        .cast::<bf16, m![Keys % 8 # 16]>()
        .commit_trim::<m![Keys % 8]>()
        .commit()
}

/// Every row's weighted values and mass over all the keys, on the row's own slice.
fn multiply<X: M>(
    device: &mut Device,
    weights: &Scores<bf16, X>,
    value: &ChannelMajor<X>,
) -> Product<X> {
    type Fetch = m![Channel / 16, Rows % 512 / 2, Keys % 64 / 16];
    type Sums = m![Channel / 16, Rows % 512 / 2, Channel % 16 / 8];
    let register: TrfTensor<
        bf16,
        X,
        Cluster,
        KeySlices,
        m![Channel % 8],
        m![Channel / 16, Keys % 64 / 16, Channel % 16 / 8, Keys % 16],
    > = device
        .main
        .begin(value.view())
        .fetch::<m![Channel % 8, Channel / 16, Keys % 64 / 16, Channel % 16 / 8], m![Keys % 16]>()
        .collect::<m![Channel % 8, Channel / 16, Keys % 64 / 16, Channel % 16 / 8], m![Keys % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<Fetch, m![Rows % 2, Keys % 16]>()
        .collect::<m![{ Fetch }, Rows % 2], m![Keys % 16]>()
        .contract_outer::<m![{ Fetch }, Channel % 16 / 8], m![Rows % 2, Keys % 16], _, _, _>(
            &register,
        )
        .contract_packet::<m![Rows % 2]>()
        .contract_time::<Sums>()
        .contract_lane::<m![{ Sums }, Rows % 2], m![Channel % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<RowSlices, m![Channel / 16, Channel % 16 / 8, Rows % 2]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![Channel % 8]>()
        .commit()
}

/// The weighted values over the mass, rounded to BF16.
fn average<X: M>(device: &mut Device, product: &Product<X>) -> Tile<X> {
    let ones = product
        .view()
        .tile::<m![Channel], 8, m![Rows % 2, Channel = 8 # Channel]>(Head::SIZE);
    // SAFETY: every channel of ones holds the row's mass.
    let mass = unsafe { ones.reshape::<X, Cluster, RowSlices, m![Rows % 2, [1 # 8] # Channel]>() };
    let mass: VrfTensor<f32, X, Cluster, RowSlices, m![Rows % 2, 1 # 8]> = device
        .sub
        .begin(mass)
        .fetch::<m![Rows % 2], m![1 # 8]>()
        .collect::<m![Rows % 2], m![1 # 8]>()
        .to_vrf();
    let values = product
        .view()
        .tile::<m![Channel], { Head::SIZE }, m![Rows % 2, Channel = { Head::SIZE } # Channel]>(0);
    // SAFETY: the value channels are consecutive; only the axis is renamed.
    let values = unsafe { values.reshape::<X, Cluster, RowSlices, m![Rows % 2, Head # Channel]>() };
    device
        .main
        .begin(values)
        .fetch::<m![Rows % 2, Head / 8], m![Head % 8]>()
        .collect::<m![Rows % 2, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows % 2, Head / 4], m![Head % 4]>()
        .vector_fp_div(&mass)
        .vector_widen_concat::<m![Rows % 2, Head / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::normalization::tests::random;
    use crate::tensor::parallel::Shard;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    type Chips = m![{ Symbol<Shard<2>> }];

    /// `1 / sqrt(384)`.
    const SCALE: usize = 0.051_031_036_f32.to_bits() as usize;

    #[device(chip = 2)]
    fn attention(
        device: &mut Device,
        query: &Queries<Chips>,
        key: &Tokens<Chips>,
        value: &Tokens<Chips>,
    ) -> Queries<Chips> {
        attend::<_, SCALE>(device, query, key, value)
    }

    /// Rows across both chips' tiles against an FP64 softmax, scores spread as the decoder's are.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_every_key() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let d = Head::SIZE;
        let q: Vec<bf16> = random(2 * Rows::SIZE * d, 3)
            .iter()
            .map(|x| bf16::from_f32(x.to_f32() * 16.0))
            .collect();
        let (k, v) = (random(Keys::SIZE * d, 5), random(Keys::SIZE * d, 7));
        let query: Queries<Chips> =
            HostTensor::<bf16, m![{ Chips }, Rows, Head]>::from_vec(q.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let key: Tokens<Chips> = HostTensor::<bf16, m![Keys, Head]>::from_vec(k.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let value: Tokens<Chips> = HostTensor::<bf16, m![Keys, Head]>::from_vec(v.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let got = launch(attention, (&mut device, &query, &key, &value))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, Rows, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let wide = |t: &[bf16], row: usize| -> Vec<f64> {
            t[row * d..][..d]
                .iter()
                .map(|x| f64::from(x.to_f32()))
                .collect()
        };
        let (mut error, mut norm) = (0.0f64, 0.0f64);
        for row in (0..2 * Rows::SIZE).step_by(331) {
            let q = wide(&q, row);
            let scores: Vec<f64> = (0..Keys::SIZE)
                .map(|at| {
                    let dot: f64 = q.iter().zip(wide(&k, at)).map(|(q, k)| q * k).sum();
                    dot * f64::from(f32::from_bits(SCALE as u32))
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut want, mut mass) = (vec![0.0; d], 0.0);
            for (at, score) in scores.iter().enumerate() {
                let weight = (score - top).exp();
                mass += weight;
                for (want, v) in want.iter_mut().zip(wide(&v, at)) {
                    *want += weight * v;
                }
            }
            for (want, got) in want.iter().zip(wide(&got, row)) {
                assert!(got.is_finite(), "row {row}: {got}");
                error += (got - want / mass).powi(2);
                norm += (want / mass).powi(2);
            }
        }
        let relative = (error / norm).sqrt();
        assert!(relative < 5e-3, "relative L2 {relative}");
    }
}
