//! The image encoder's schedule: a launch's rows in tiles of 128 that stay in data memory from one
//! projection to the next.
//!
//! - Both projections stay resident through a launch, so `Main` only multiplies: a tile by the patch
//!   projection, then the tile before it by the text one.
//! - The norms and the sums between them run on `Sub`, beside the products.
//! - Every row lies in both clusters, each of which multiplies it for half of the outputs: a tile
//!   crosses clusters once, on its way from the patch projection to the norms.

use super::{
    Coordinates, EPSILON, Embed, Embedders, Encoder, LargeRows, Offsets, Patch, Patches, Positions,
    SmallRows, Table, Text,
};
use crate::functional::activation::elementwise::add::add;
use crate::functional::normalization::layer_norm::standardize;
use crate::functional::normalization::norm_parts;
use crate::modules::multimodal::{self, Coordinate};
use crate::modules::normalization::LayerNorm;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::{Packets, Routed, Turned};
use crate::primitives::reduce::SliceReduce;
use crate::primitives::{Contract, Keyed, Map, Transport, contract, contramap, flat_map, map};
use crate::tensor::Chip;
use crate::tensor::memory::{Dram, Rows};
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;

axes![Tile = 128];

/// Both clusters hold a copy.
type Both = m![2];

// # A tile's patches: 128 values of 32 rows in each slice
type PatchS = m![Tile / 32, Patch / 128 # 64];
type PatchRows = DmTensor<bf16, Chip, Both, PatchS, m![Tile % 32, Patch % 128]>;

// # A tile between the projections: 128 features of 16 rows in each slice
type EmbedS = m![Tile / 16, Embed / 128 # 32];
type EmbedRows = DmTensor<bf16, Chip, Both, EmbedS, m![Tile % 16, Embed % 128]>;

// # The patch projection: 480 outputs of 128 inputs in each slice
type DenseC = m![Embed / 1920];
type DenseS = m![Embed % 1920 / 480, Patch / 128 # 64];
type DenseOut = m![Embed % 480];
type DenseWeight = DmTensor<bf16, Chip, DenseC, DenseS, m![{ DenseOut }, Patch % 128]>;
type DenseBias = VrfTensor<f32, Chip, DenseC, DenseS, DenseOut>;
type DenseGroups = m![Tile % 32 / 8, Tile / 32];
type DenseRegister = TrfTensor<
    bf16,
    Chip,
    DenseC,
    DenseS,
    m![Tile % 8],
    m![Tile % 32 / 8, Patch % 128 / 64, Tile / 32, Patch % 64],
>;
type DenseTile =
    DmTensor<bf16, Chip, DenseC, m![Embed % 1920 / 480, Tile / 8 # 64], m![Tile % 8, { DenseOut }]>;

// # The text projection: 240 outputs of 128 inputs in each slice
type TextC = m![Text / 1920];
type TextS = m![Text % 1920 / 240, Embed / 128 # 32];
type TextOut = m![Text % 240];
type TextWeight = DmTensor<bf16, Chip, TextC, TextS, m![{ TextOut }, Embed % 128]>;
type TextGroups = m![Tile % 16 / 8, Tile / 16];
type TextRegister = TrfTensor<
    bf16,
    Chip,
    TextC,
    TextS,
    m![Tile % 8],
    m![Tile % 16 / 8, Embed % 128 / 64, Tile / 16, Embed % 64],
>;
type TextTile =
    DmTensor<bf16, Chip, TextC, m![Text % 1920 / 240, Tile / 8 # 32], m![Tile % 8, Text % 240]>;

/// A layer norm's weight, bias and epsilon in the slices `S` that hold parts of `Part` features.
struct Standard<S: M, W: AxisName, Part: Count> {
    weight: DmTensor<bf16, Chip, Both, S, m![W % ({ Part })]>,
    bias: DmTensor<bf16, Chip, Both, S, m![W % ({ Part })]>,
    epsilon: DmTensor<f32, Chip, Both, S, m![1 # 8]>,
}

/// A layer norm as a launch borrows it.
type Norm<'a, W> = LayerNorm<&'a HbmTensor<bf16, Chip, m![W]>, &'a HbmTensor<f32, Chip, m![1]>>;

impl<S: SliceReduce<W, Part> + 'static, W: AxisName, Part: Count + 'static> Standard<S, W, Part> {
    #[inline]
    fn land(device: &mut Device, norm: &Norm<'_, W>) -> Self {
        Self {
            weight: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                norm.weight,
            ),
            bias: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device, norm.bias,
            ),
            epsilon: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                norm.epsilon.view().pad::<m![1 # 8]>(),
            ),
        }
    }

    /// `rows` normed on `Sub`, whose registers hold the parameters for the pass alone.
    #[inline]
    fn norm<Rows: M + 'static>(
        &self,
        device: &mut Device,
        rows: &DmTensor<bf16, Chip, Both, S, m![{ Rows }, W % ({ Part })]>,
    ) -> DmTensor<bf16, Chip, Both, S, m![{ Rows }, W % ({ Part })]> {
        let mut register = |values: &DmTensor<bf16, Chip, Both, S, m![W % ({ Part })]>| {
            contramap::<
                VrfTensor<f32, Chip, Both, S, m![W % ({ Part })]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, values.view())
        };
        let (weight, bias) = (register(&self.weight), register(&self.bias));
        let epsilon = contramap::<
            VrfTensor<f32, Chip, Both, S, m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, self.epsilon.view());
        let mut normed = DmTensor::new();
        standardize::<{ Tu::Sub }, _, W, _, _, _, Rows, Part>(
            device,
            rows.view(),
            (&weight, &bias, &epsilon),
            normed.view_mut(),
        );
        normed
    }
}

impl multimodal::RowEncoder for Scheduled<Encoder<Dram>> {
    type Text = Text;
}

impl multimodal::Vision for Scheduled<Encoder<Dram>> {
    type SmallRows = SmallRows;
    type LargeRows = LargeRows;
    type Patch = Patch;
    type Positions = Positions;
    type VisionState = ((), ());

    fn offset(position: usize, coordinate: Coordinate) -> i32 {
        <Encoder<Dram> as multimodal::Vision>::offset(position, coordinate)
    }
}

/// The patches of images and video frames.
impl<'x, 's, R: AxisName>
    Module<(
        (
            &'x Patches<R>,
            &'x Offsets<R>,
            &'x Offsets<R>,
            &'x mut Rows<bf16, R, Text, Chip>,
        ),
        &'s mut ((), ()),
    )> for Scheduled<Encoder<&Dram>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        ((patches, x, y, output), _): (
            (
                &'x Patches<R>,
                &'x Offsets<R>,
                &'x Offsets<R>,
                &'x mut Rows<bf16, R, Text, Chip>,
            ),
            &'s mut ((), ()),
        ),
    ) {
        let last = const {
            assert!(
                R::SIZE.is_multiple_of(Tile::SIZE) && R::SIZE >= 3 * Tile::SIZE,
                "a launch holds whole tiles, three at least"
            );
            R::SIZE / Tile::SIZE - 1
        };
        let Embedders {
            vision_embedder: vision,
            embed_vision: image,
            ..
        } = &self.0;
        let land = |device: &mut Device, at: usize| -> PatchRows {
            contramap::<PatchRows, { Transport::Tdma }, (), _>(device, (patches, at))
        };

        // # What a launch keeps
        let first = land(device, 0);
        let input = Standard::<PatchS, Patch, m![128]>::land(device, &vision.patch_ln1);
        let hidden = Standard::<EmbedS, Embed, m![128]>::land(device, &vision.patch_ln2);
        let placed = Standard::<EmbedS, Embed, m![128]>::land(device, &vision.pos_norm);
        let ones = contramap::<
            DmTensor<bf16, Chip, Both, EmbedS, m![Embed % 128]>,
            { Transport::Tdma },
            (),
            _,
        >(device, image.embedding_pre_projection_norm.0.weight.tensor);
        let bias =
            contramap::<DmTensor<f32, Chip, DenseC, DenseS, DenseOut>, { Transport::Tdma }, (), _>(
                device,
                vision.patch_dense.bias,
            );
        let dense =
            contramap::<DenseWeight, { Transport::Tdma }, (), _>(device, vision.patch_dense.weight);
        let mut patch = land(device, 1);
        let text = contramap::<TextWeight, { Transport::Tdma }, (), _>(
            device,
            image.embedding_projection.affine.weight,
        );
        let bias = map(
            device,
            Map::<DenseBias, Packets<m![{ DenseOut } / 8], m![{ DenseOut } % 8]>>::on(|x| {
                x.narrow()
                    .mul(const { 1.0 / (Patch::SIZE / 128) as f32 })
                    .widen()
            }),
            bias.view(),
        );

        let fill = |device: &mut Device, rows: &PatchRows| -> DenseRegister {
            let rows = input.norm::<m![Tile % 32]>(device, rows);
            // SAFETY: both clusters hold every row, whichever outputs they go on to multiply it for.
            let rows = unsafe {
                rows.view()
                    .reshape::<Chip, DenseC, PatchS, m![Tile % 32, Patch % 128]>()
            };
            contramap::<
                DenseRegister,
                { Transport::Switch(Tu::Sub) },
                Routed<
                    m![Tile % 8, Tile % 32 / 8, Patch % 128 / 64, Tile / 32],
                    Packets<
                        m![
                            Tile % 8,
                            Tile % 32 / 8,
                            Patch % 128 / 64,
                            Tile / 32,
                            Patch % 64 / 16
                        ],
                        m![Patch % 16],
                        m![Patch % 16],
                        m![Tile % 8, Tile % 32 / 8, Patch % 128 / 64],
                        m![Patch % 64],
                    >,
                >,
                _,
            >(
                device,
                (
                    rows,
                    SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 64,
                    },
                ),
            )
        };
        let between = |device: &mut Device, rows: &EmbedRows, [x, y]: [&EmbedRows; 2]| {
            let rows = hidden.norm::<m![Tile % 16]>(device, rows);
            let place = add::<{ Tu::Sub }, _, _, _, _, _>(device, x.view(), y.view());
            let rows = add::<{ Tu::Sub }, _, _, _, _, _>(device, rows.view(), place.view());
            let rows = placed.norm::<m![Tile % 16]>(device, &rows);
            let rows =
                norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &rows, &ones);
            // SAFETY: as for the patches.
            let rows = unsafe {
                rows.view()
                    .reshape::<Chip, TextC, EmbedS, m![Tile % 16, Embed % 128]>()
            };
            contramap::<
                TextRegister,
                { Transport::Switch(Tu::Sub) },
                Routed<
                    m![Tile % 8, Tile % 16 / 8, Embed % 128 / 64, Tile / 16],
                    Packets<
                        m![
                            Tile % 8,
                            Tile % 16 / 8,
                            Embed % 128 / 64,
                            Tile / 16,
                            Embed % 64 / 16
                        ],
                        m![Embed % 16],
                        m![Embed % 16],
                        m![Tile % 8, Tile % 16 / 8, Embed % 128 / 64],
                        m![Embed % 64],
                    >,
                >,
                _,
            >(
                device,
                (
                    rows,
                    SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 32,
                    },
                ),
            )
        };
        let mut store = |device: &mut Device, rows: &TextTile, at: usize| {
            let place = output
                .view_mut()
                .tile::<m![R / Tile], 1, m![R / Tile = 1 #{!} (R / Tile), R % Tile, Text]>(at);
            // SAFETY: a tile's rows by their place in it.
            let place = unsafe { place.reshape::<Chip, m![1 #{!} (R / Tile), Tile, Text]>() };
            contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), place));
        };

        let register = fill(device, &first);
        let mut places = [
            positions(device, vision.pos_embedding.table, x, 0),
            positions(device, vision.pos_embedding.table, y, 0),
        ];
        let embedded = embed(device, &register, &dense, &bias);
        let mut rows = contramap::<EmbedRows, { Transport::Tdma }, (), _>(device, &embedded);
        let mut register = fill(device, &patch);
        patch = land(device, 2);
        for at in 0..last {
            // The next tile multiplies while this one passes the norms.
            let embedded = embed(device, &register, &dense, &bias);
            let [px, py] = places;
            let normed = between(device, &rows, [&px, &py]);
            places = [
                positions(device, vision.pos_embedding.table, x, at + 1),
                positions(device, vision.pos_embedding.table, y, at + 1),
            ];
            rows = contramap::<EmbedRows, { Transport::Tdma }, (), _>(device, &embedded);
            let written = project(device, &normed, &text);
            register = fill(device, &patch);
            patch = land(device, (at + 3).min(last));
            store(device, &written, at);
        }
        let [px, py] = places;
        let normed = between(device, &rows, [&px, &py]);
        let written = project(device, &normed, &text);
        store(device, &written, last);
    }
}

/// `rows` by the patch projection, plus its bias: every slice of an output adds an equal part of it.
#[inline]
fn embed(
    device: &mut Device,
    rows: &DenseRegister,
    weight: &DenseWeight,
    bias: &DenseBias,
) -> DenseTile {
    contract(
        device,
        Contract::<
            DenseTile,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<
                    m![{ DenseOut }, Patch % 128 / 16],
                    m![Patch % 16],
                    m![Patch % 16],
                    m![{ DenseOut }, Patch % 128 / 16],
                    m![Patch % 16],
                >,
                Packets<m![{ DenseOut }, Patch % 128 / 32, { DenseGroups }], m![Patch % 32]>,
                Packets<m![{ DenseOut }, { DenseGroups }], m![1]>,
                Packets<
                    m![{ DenseOut }, { DenseGroups }],
                    m![Tile % 8],
                    Turned<m![{ DenseOut } / 4, Tile % 8], m![{ DenseOut } % 4]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain()
                .plus(bias)
                .reduce_slices::<{ ReduceOp::Sum }, _, DenseOut>()
        }),
        (weight.view(), rows, ()),
    )
}

/// `rows` by the text projection.
#[inline]
fn project(device: &mut Device, rows: &TextRegister, weight: &TextWeight) -> TextTile {
    contract(
        device,
        Contract::<
            TextTile,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<
                    m![{ TextOut }, Embed % 128 / 16],
                    m![Embed % 16],
                    m![Embed % 16],
                    m![{ TextOut }, Embed % 128 / 16],
                    m![Embed % 16],
                >,
                Packets<m![{ TextOut }, Embed % 128 / 32, { TextGroups }], m![Embed % 32]>,
                Packets<m![{ TextOut }, { TextGroups }], m![1]>,
                Packets<
                    m![{ TextOut }, { TextGroups }],
                    m![Tile % 8],
                    Turned<m![{ TextOut } / 4, Tile % 8], m![{ TextOut } % 4]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.reduce_slices::<{ ReduceOp::Sum }, _, TextOut>().plain()
        }),
        (weight.view(), rows, ()),
    )
}

/// The rows of the position table at one coordinate of tile `at`'s patches.
#[inline]
fn positions<R: AxisName>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chip, Table>,
    offsets: &Offsets<R>,
    at: usize,
) -> EmbedRows {
    let mut index = HbmTensor::<i32, Chip, m![R % Tile]>::new();
    let offsets = offsets
        .view()
        .tile::<m![R / Tile], 1, m![R / Tile = 1 # (R / Tile), R % Tile]>(at);
    contramap::<_, { Transport::Tdma }, (), _>(device, (offsets, index.view_mut()));
    // SAFETY: a tile's rows by their place in it.
    let index: HbmTensor<i32, Chip, m![Tile]> = unsafe { index.reshape() };
    flat_map::<EmbedRows, Keyed<m![Positions, Coordinates], m![Embed]>, _>(device, (table, &index))
}
