//! One stream's queries and keys, from their projection to their place in the joint attention.
//!
//! Each strip of rows is read once and written once: normalized, rotated and stored where the
//! attention reads it, queries by row and keys by head. The norm and the rotation each round to BF16.

use super::{CoefficientRows, OutputHalf, RotateTile, Rotation, Row, TileCoefficients};
use crate::Op;
use crate::ops::attention::flash::{HeadPairs, Tokens};
use crate::ops::attention::full::KeyRows;
use crate::ops::attention::full::heads::tiles::{self, Layout, Normalize, Pass, Rows, Tile};
use crate::ops::normalization::{Root, Squares};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

type Lines<W, H> = super::Lines<W, H>;
type InTile<W, H, Chips> = Tile<bf16, W, H, Chips, Rows<W, H>>;
type InDm<D, W, H, Chips, E> = DmTensor<D, Chips, tiles::Half<W, H>, tiles::Slices<W, H>, E>;
type InVrf<W, H, Chips, E> = VrfTensor<f32, Chips, tiles::Half<W, H>, tiles::Slices<W, H>, E>;
/// The features of the heads a slice holds.
type Kept<W, H> = m![{ tiles::H<W, H> } % ({ tiles::K<W, H> }), H];
type Coefficients<W, H, Chips> =
    InDm<bf16, W, H, Chips, m![{ Lines<W, H> }, OutputHalf, { Symbol<Row<H>> }]>;

/// What a stream's queries and keys are normalized with.
pub(crate) struct Gains<'a, H: AxisName, Chips: M> {
    pub query: &'a HbmTensor<f32, Chips, m![H]>,
    pub key: &'a HbmTensor<f32, Chips, m![H]>,
    pub epsilon: &'a HbmTensor<f32, Chips, m![1]>,
}

/// The row every key adds, before its rotation: rounded once with the norm.
pub(crate) struct Before<'a, W: AxisName, Chips: M>(pub &'a HbmTensor<f32, Chips, m![W]>);

/// The row every key adds, after its rotation.
pub(crate) struct After<'a, W: AxisName, Chips: M>(pub &'a HbmTensor<f32, Chips, m![W]>);

/// One strip's queries, keys and rotation, in data memory.
struct Strip<W: AxisName, H: AxisName, Chips: M> {
    query: InTile<W, H, Chips>,
    key: InTile<W, H, Chips>,
    low: Coefficients<W, H, Chips>,
    high: Coefficients<W, H, Chips>,
}

impl<W: AxisName, H: AxisName, Chips: M> Strip<W, H, Chips> {
    fn new() -> Self {
        Self {
            query: DmTensor::new(),
            key: DmTensor::new(),
            low: DmTensor::new(),
            high: DmTensor::new(),
        }
    }
}

/// The rows of `R` as strips `FIRST..` of the joint rows `J`. Copies of them follow until
/// `STRIPS` strips are written, so that every joint row is finite.
pub(crate) struct Prepare<
    'a,
    W: AxisName,
    H: AxisName,
    Chips: M,
    J: AxisName,
    const FIRST: usize,
    const STRIPS: usize,
> {
    pub gains: Gains<'a, H, Chips>,
    pub width: PhantomData<W>,
    pub rotation: &'a Rotation<H, Chips, J>,
}

impl<W: AxisName, H: AxisName, Chips: M, J: AxisName, const FIRST: usize, const STRIPS: usize>
    Prepare<'_, W, H, Chips, J, FIRST, STRIPS>
{
    pub(crate) fn forward<R: AxisName, Spans: AxisName, Shared: Keys<W, H, Chips>>(
        &self,
        device: &mut Device,
        (query, key): (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
        ),
        shared: Shared,
        (queries, keys): (
            &mut HbmTensor<bf16, Chips, m![J, W]>,
            &mut Tokens<Spans, HeadPairs<W>, Chips>,
        ),
    ) {
        let strips = tiles::Strips::<R, W, H>::SIZE;
        let normalize = Normalize::<W, H, Chips>::new(device, self.gains.query, self.gains.epsilon);
        let centered = Centered {
            norm: Normalize::new(device, self.gains.key, self.gains.epsilon),
            offset: kept(device, shared.offset()),
        };

        let land = |device: &mut Device, at: usize, strip: &mut Strip<W, H, Chips>| {
            Layout::<R, W, H, Chips>::to_dm(query, device, at, &mut strip.query);
            Layout::<R, W, H, Chips>::to_dm(key, device, at, &mut strip.key);
            coefficients(device, &self.rotation.low, FIRST + at, &mut strip.low);
            coefficients(device, &self.rotation.high, FIRST + at, &mut strip.high);
        };
        let compute =
            |device: &mut Device,
             strip: &Strip<W, H, Chips>,
             (query, key): &mut (InTile<W, H, Chips>, InTile<W, H, Chips>)| {
                let rotation = (staged(device, &strip.low), staged(device, &strip.high));
                let mut normalized: InTile<W, H, Chips> = DmTensor::new();
                normalize.apply(device, &strip.query, 0, &mut normalized);
                RotateTile::<H>(PhantomData).forward(device, (&normalized, &rotation, query));
                Shared::key(device, &centered, &strip.key, &rotation, key);
            };
        let mut store = |device: &mut Device,
                         (query, key): &(InTile<W, H, Chips>, InTile<W, H, Chips>),
                         at: usize| {
            Layout::<J, W, H, Chips>::store(&mut *queries, device, query, FIRST + at);
            by_head::<W, H, Chips, Spans>(device, key, FIRST + at, &mut *keys);
        };

        let (mut first, mut second) = (Strip::new(), Strip::new());
        let mut kept = (DmTensor::new(), DmTensor::new());
        let mut held = (DmTensor::new(), DmTensor::new());
        land(device, 0, &mut first);
        if const { tiles::Strips::<R, W, H>::SIZE > 1 } {
            land(device, 1, &mut second);
        }
        for pair in 0..const { tiles::Strips::<R, W, H>::SIZE / 2 } {
            let at = 2 * pair;
            compute(device, &first, &mut kept);
            land(device, (at + 2).min(strips - 1), &mut first);
            store(device, &kept, at);
            compute(device, &second, &mut held);
            land(device, (at + 3).min(strips - 1), &mut second);
            store(device, &held, at + 1);
        }
        if const { tiles::Strips::<R, W, H>::SIZE % 2 == 1 } {
            compute(device, &first, &mut kept);
            store(device, &kept, strips - 1);
        }
        const {
            assert!(
                STRIPS <= tiles::Strips::<R, W, H>::SIZE || tiles::Strips::<R, W, H>::SIZE % 2 == 1,
                "the last strip computed is the one copied"
            )
        };
        if const { STRIPS > tiles::Strips::<R, W, H>::SIZE } {
            for at in 0..const { STRIPS.saturating_sub(tiles::Strips::<R, W, H>::SIZE) } {
                store(device, &kept, strips + at);
            }
        }
    }
}

/// How a stream's keys are normalized, rotated and given the row they add.
pub(crate) trait Keys<W: AxisName, H: AxisName, Chips: M> {
    /// The row every key adds.
    fn offset(&self) -> &HbmTensor<f32, Chips, m![W]>;

    fn key(
        device: &mut Device,
        staged: &Centered<W, H, Chips>,
        tile: &InTile<W, H, Chips>,
        rotation: &(TileCoefficients<W, H, Chips>, TileCoefficients<W, H, Chips>),
        output: &mut InTile<W, H, Chips>,
    );
}

impl<W: AxisName, H: AxisName, Chips: M> Keys<W, H, Chips> for Before<'_, W, Chips> {
    fn offset(&self) -> &HbmTensor<f32, Chips, m![W]> {
        self.0
    }

    fn key(
        device: &mut Device,
        staged: &Centered<W, H, Chips>,
        tile: &InTile<W, H, Chips>,
        rotation: &(TileCoefficients<W, H, Chips>, TileCoefficients<W, H, Chips>),
        output: &mut InTile<W, H, Chips>,
    ) {
        let mut normalized: InTile<W, H, Chips> = DmTensor::new();
        staged.apply(device, tile, &mut normalized);
        RotateTile::<H>(PhantomData).forward(device, (&normalized, rotation, output));
    }
}

impl<W: AxisName, H: AxisName, Chips: M> Keys<W, H, Chips> for After<'_, W, Chips> {
    fn offset(&self) -> &HbmTensor<f32, Chips, m![W]> {
        self.0
    }

    fn key(
        device: &mut Device,
        staged: &Centered<W, H, Chips>,
        tile: &InTile<W, H, Chips>,
        rotation: &(TileCoefficients<W, H, Chips>, TileCoefficients<W, H, Chips>),
        output: &mut InTile<W, H, Chips>,
    ) {
        let mut normalized: InTile<W, H, Chips> = DmTensor::new();
        staged.norm.apply(device, tile, 0, &mut normalized);
        let mut rotated: InTile<W, H, Chips> = DmTensor::new();
        RotateTile::<H>(PhantomData).forward(device, (&normalized, rotation, &mut rotated));
        device
            .main
            .begin(rotated.view())
            .fetch::<m![{ Rows<W, H> }, H / 8], m![H % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows<W, H> }, H / 8], m![H % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &staged.offset)
            .vector_final()
            .cast::<bf16, m![H % 8 # 16]>()
            .commit_trim::<m![H % 8]>()
            .commit_view(output.view_mut());
    }
}

/// A key norm's operands and the row the keys add.
pub(crate) struct Centered<W: AxisName, H: AxisName, Chips: M> {
    norm: Normalize<W, H, Chips>,
    offset: InVrf<W, H, Chips, Kept<W, H>>,
}

impl<W: AxisName, H: AxisName, Chips: M> Centered<W, H, Chips> {
    /// Each head row over its root mean square, times the gain, plus the offset, rounded once.
    fn apply(
        &self,
        device: &mut Device,
        rows: &InTile<W, H, Chips>,
        output: &mut InTile<W, H, Chips>,
    ) {
        let mean: InDm<f32, W, H, Chips, m![{ Rows<W, H> }, 1 # 8]> =
            Squares::<
                crate::ops::attention::full::heads::Norm<Rows<W, H>, H>,
                H,
                m![{ Rows<W, H> }],
                m![1],
                0,
            >::of(&mut device.main, rows.view())
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let inverse: InVrf<W, H, Chips, m![{ Rows<W, H> }, 1 # 8]> =
            Root::<m![{ Rows<W, H> }], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| {
                square.vector_fp_binary(FpBinaryOp::AddF, &self.norm.epsilon)
            })
            .to_vrf();
        device
            .main
            .begin(rows.view())
            .fetch::<m![{ Rows<W, H> }, H / 8], m![H % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows<W, H> }, H / 8], m![H % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows<W, H> }, H / 8, H % 8 / 4 % 2], m![H % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &self.norm.weight)
            .vector_widen_concat::<m![{ Rows<W, H> }, H / 8], m![H % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &self.offset)
            .vector_final()
            .cast::<bf16, m![H % 8 # 16]>()
            .commit_trim::<m![H % 8]>()
            .commit_view(output.view_mut());
    }
}

/// A row, each slice the heads it holds.
fn kept<W: AxisName, H: AxisName, Chips: M>(
    device: &mut Device,
    row: &HbmTensor<f32, Chips, m![W]>,
) -> InVrf<W, H, Chips, Kept<W, H>> {
    // SAFETY: a row is its heads in order.
    let row = unsafe { row.view().reshape::<Chips, m![{ tiles::H<W, H> }, H]>() };
    let row: InDm<f32, W, H, Chips, Kept<W, H>> = row.to_dm(&mut device.tdma);
    device
        .sub
        .begin(row.view())
        .fetch::<m![{ tiles::H<W, H> } % ({ tiles::K<W, H> }), H / 8], m![H % 8]>()
        .collect::<m![{ tiles::H<W, H> } % ({ tiles::K<W, H> }), H / 8], m![H % 8]>()
        .to_vrf()
}

/// Strip `at` of one table of the rotation.
fn coefficients<W: AxisName, H: AxisName, Chips: M, J: AxisName>(
    device: &mut Device,
    table: &CoefficientRows<J, H, Chips>,
    at: usize,
    landed: &mut Coefficients<W, H, Chips>,
) {
    // SAFETY: the strips split rows in order and each coefficient row is its two halves.
    unsafe {
        table.view().reshape::<Chips, m![
            { tiles::S<J, W, H> },
            { tiles::T<W, H> },
            OutputHalf,
            { Symbol<Row<H>> }
        ]>()
    }
    .tile::<m![{ tiles::S<J, W, H> }], 1, m![
        { tiles::S<J, W, H> } = 1 # ({ tiles::S<J, W, H> }),
        { tiles::T<W, H> },
        OutputHalf,
        { Symbol<Row<H>> }
    ]>(at)
    .to_dm_view(&mut device.tdma, landed.view_mut());
}

fn staged<W: AxisName, H: AxisName, Chips: M>(
    device: &mut Device,
    table: &Coefficients<W, H, Chips>,
) -> TileCoefficients<W, H, Chips> {
    device.sub.begin(table.view())
        .fetch::<m![{ Lines<W, H> }, OutputHalf, { Symbol<Row<H>> } / 16], m![{ Symbol<Row<H>> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lines<W, H> }, OutputHalf, { Symbol<Row<H>> } / 8], m![{ Symbol<Row<H>> } % 8]>()
        .to_vrf()
}

/// `tile` as strip `at` of every head's keys.
fn by_head<W: AxisName, H: AxisName, Chips: M, Spans: AxisName>(
    device: &mut Device,
    tile: &InTile<W, H, Chips>,
    at: usize,
    tokens: &mut Tokens<Spans, HeadPairs<W>, Chips>,
) {
    type S<Spans, W, H> = tiles::S<KeyRows<Spans>, W, H>;
    // SAFETY: a pair is its two heads in order, and a head's keys of every span are its keys in
    // order, which the strips split in order.
    let tokens = unsafe {
        tokens.view_mut().reshape::<Chips, m![
            { tiles::H<W, H> },
            { S<Spans, W, H> },
            { tiles::T<W, H> },
            H
        ]>()
    }
    .tile::<m![{ S<Spans, W, H> }], 1, m![
        { tiles::H<W, H> },
        { S<Spans, W, H> } = 1 #{!} ({ S<Spans, W, H> }),
        { tiles::T<W, H> },
        H
    ]>(at);
    tile.view().to_hbm_view(&mut device.tdma, tokens);
}

#[cfg(test)]
mod tests {
    use super::{After, Before, Gains, Prepare, Rotation};
    use crate::ops::attention::flash::{Duo, Head, HeadPairs, Span, Tokens};
    use crate::ops::normalization::tests::random;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;
    use std::marker::PhantomData;

    axes![
        Width = 1536,
        Image = 1536,
        Text = 256,
        Joint = 2048,
        Spans = 1
    ];

    const STRIP: usize = 256;
    const HEADS: usize = Width::SIZE / Head::SIZE;
    /// The feature a head's constant row is large in.
    const LARGE: usize = 5;

    type Rows<R> = HbmTensor<bf16, m![1], m![R, Width]>;
    type Gain = HbmTensor<f32, m![1], m![Head]>;

    #[derive(DeviceSend)]
    struct Operands {
        query: Gain,
        key: Gain,
        epsilon: HbmTensor<f32, m![1], m![1]>,
        offset: HbmTensor<f32, m![1], m![Width]>,
        rotation: Rotation<Head, m![1], Joint>,
    }

    impl Operands {
        fn gains(&self) -> Gains<'_, Head, m![1]> {
            Gains {
                query: &self.query,
                key: &self.key,
                epsilon: &self.epsilon,
            }
        }
    }

    #[device(chip = 1)]
    fn prepared(
        device: &mut Device,
        operands: &Operands,
        image: &Rows<Image>,
        text: &Rows<Text>,
    ) -> (Rows<Joint>, Tokens<Spans, HeadPairs<Width>, m![1]>) {
        let mut queries: Rows<Joint> = HbmTensor::new();
        let mut keys: Tokens<Spans, HeadPairs<Width>, m![1]> = HbmTensor::new();
        Prepare::<Width, Head, m![1], Joint, 0, { Image::SIZE / STRIP }> {
            gains: operands.gains(),
            width: PhantomData,
            rotation: &operands.rotation,
        }
        .forward(
            &mut *device,
            (image, image),
            Before(&operands.offset),
            (&mut queries, &mut keys),
        );
        Prepare::<
            Width,
            Head,
            m![1],
            Joint,
            { Image::SIZE / STRIP },
            { (Joint::SIZE - Image::SIZE) / STRIP },
        > {
            gains: operands.gains(),
            width: PhantomData,
            rotation: &operands.rotation,
        }
        .forward(
            &mut *device,
            (text, text),
            After(&operands.offset),
            (&mut queries, &mut keys),
        );
        (queries, keys)
    }

    fn gain(key: bool) -> Vec<f32> {
        (0..Head::SIZE)
            .map(|at| match (key, at) {
                (true, LARGE) => 48.5,
                (true, _) => 1.0 + at as f32 / 64.0,
                (false, _) => 2.0 - at as f32 / 128.0,
            })
            .collect()
    }

    fn sign(head: usize) -> f32 {
        if head.is_multiple_of(3) { 1.0 } else { -1.0 }
    }

    /// Rows whose heads all hold one large feature, which nearly fixes its normalized value.
    fn rows(count: usize, seed: u64) -> Vec<bf16> {
        let mut rows = random(count * Width::SIZE, seed);
        for (at, head) in rows.chunks_exact_mut(Head::SIZE).enumerate() {
            head[LARGE] = bf16::from_f32(sign(at % HEADS) * 64.0);
        }
        rows
    }

    /// Near the opposite of what the large feature normalizes to, and another row elsewhere.
    fn offset() -> Vec<f32> {
        (0..Width::SIZE)
            .map(|at| match (at / Head::SIZE, at % Head::SIZE) {
                (head, LARGE) => -sign(head) * (Head::SIZE as f32).sqrt() * 48.5,
                (head, 9) => head as f32,
                _ => 0.0,
            })
            .collect()
    }

    /// `[cos | sin]` and `[-sin | cos]` of every joint row's angles.
    fn tables() -> [Vec<bf16>; 2] {
        let half = Head::SIZE / 2;
        let mut tables = [Vec::new(), Vec::new()];
        for row in 0..Joint::SIZE {
            for feature in 0..Head::SIZE {
                let angle = (row as f64) * 1e4_f64.powf(-((feature % half) as f64) / half as f64);
                let (sin, cos) = angle.sin_cos();
                let [low, high] = if feature < half {
                    [cos, -sin]
                } else {
                    [sin, cos]
                };
                tables[0].push(bf16::from_f32(low as f32));
                tables[1].push(bf16::from_f32(high as f32));
            }
        }
        tables
    }

    /// Every query and key is where the attention reads it and what the FP64 definition gives. An
    /// image key adds its offset before the one rounding of its norm: the small rest is right to
    /// its own size, not to the size of what cancelled. A text key adds it after its rotation.
    #[tokio::test(flavor = "current_thread")]
    async fn prepares_two_streams_as_one_attention_reads_them() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let [low, high] = tables();
        let (image, text) = (
            rows(Image::SIZE, 0x2545_f491_4f6c_dd1d),
            rows(Text::SIZE, 0x9e37_79b9_7f4a_7c15),
        );
        let dma = &mut device.pdma;
        let operands = Operands {
            query: HostTensor::<f32, m![Head]>::from_vec(gain(false))
                .to_hbm(dma)
                .await
                .unwrap(),
            key: HostTensor::<f32, m![Head]>::from_vec(gain(true))
                .to_hbm(dma)
                .await
                .unwrap(),
            epsilon: HostTensor::<f32, m![1]>::from_vec(vec![1e-6])
                .to_hbm(dma)
                .await
                .unwrap(),
            offset: HostTensor::<f32, m![Width]>::from_vec(offset())
                .to_hbm(dma)
                .await
                .unwrap(),
            rotation: Rotation {
                low: HostTensor::<bf16, m![Joint, Head]>::from_vec(low.clone())
                    .to_hbm(dma)
                    .await
                    .unwrap(),
                high: HostTensor::<bf16, m![Joint, Head]>::from_vec(high.clone())
                    .to_hbm(dma)
                    .await
                    .unwrap(),
            },
        };
        let image_rows: Rows<Image> = HostTensor::<bf16, m![Image, Width]>::from_vec(image.clone())
            .to_hbm(dma)
            .await
            .unwrap();
        let text_rows: Rows<Text> = HostTensor::<bf16, m![Text, Width]>::from_vec(text.clone())
            .to_hbm(dma)
            .await
            .unwrap();
        let (queries, keys) = launch(prepared, (&mut device, &operands, &image_rows, &text_rows))
            .await
            .unwrap();
        let queries = queries
            .to_host::<m![Joint, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let keys = keys
            .to_host::<m![{ Symbol<HeadPairs<Width>> }, Duo, Spans, Span, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        let (gains, offset, half) = ([gain(false), gain(true)], offset(), Head::SIZE / 2);
        for row in 0..Joint::SIZE {
            // Copies of the text's rows, as rotated, follow it to the end of the joint rows.
            let (source, from, position) = if row < Image::SIZE {
                (&image, row, row)
            } else {
                let from = (row - Image::SIZE) % Text::SIZE;
                (&text, from, Image::SIZE + from)
            };
            for head in 0..HEADS {
                let values: Vec<f64> = source[(from * HEADS + head) * Head::SIZE..][..Head::SIZE]
                    .iter()
                    .map(|value| f64::from(value.to_f32()))
                    .collect();
                let square = values.iter().map(|value| value * value).sum::<f64>();
                let inverse = 1.0 / (square / Head::SIZE as f64 + 1e-6).sqrt();
                for (kind, gain) in gains.iter().enumerate() {
                    let added = |feature: usize| f64::from(offset[head * Head::SIZE + feature]);
                    let (before, after) = (
                        kind == 1 && row < Image::SIZE,
                        kind == 1 && row >= Image::SIZE,
                    );
                    let normalized: Vec<f64> = (0..Head::SIZE)
                        .map(|feature| {
                            let value = values[feature] * inverse * f64::from(gain[feature]);
                            value + if before { added(feature) } else { 0.0 }
                        })
                        .collect();
                    for feature in 0..Head::SIZE {
                        let at = position * Head::SIZE + feature;
                        let first = normalized[feature % half] * f64::from(low[at].to_f32());
                        let second =
                            normalized[feature % half + half] * f64::from(high[at].to_f32());
                        let moved = if after { added(feature) } else { 0.0 };
                        let expected = first + second + moved;
                        let got = if kind == 0 {
                            queries[(row * HEADS + head) * Head::SIZE + feature]
                        } else {
                            keys[(head * Span::SIZE + row) * Head::SIZE + feature]
                        };
                        let got = f64::from(got.to_f32());
                        let size = first.abs() + second.abs() + moved.abs();
                        assert!(
                            (got - expected).abs() <= size / 100.0 + 4e-3,
                            "kind {kind} row {row} head {head} feature {feature}: {got} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
