//! Token features gathered from an embedding table: the table row of each token id.

use crate::functional::attention::table;
use crate::functional::attention::table::Offset;
use crate::functional::linear::Groups;
use crate::functional::normalization;
use crate::functional::normalization::{Blocked, Chunk, FeatureSlices, Part, Spread};
use crate::primitives;
use crate::primitives::{Keyed, Transport, contramap, flat_map};
use crate::tensor::layout::{Clusters, Lanes, Packets, RowGroups as Layout};
use crate::tensor::live::Live;
use crate::tensor::{Chip, live};
use furiosa_opt_std::prelude::*;

pub mod gather;
pub mod scatter;

/// Features one gather moves of a row: 16 divides it and it divides 4096 = 256 * 16, so a tile
/// fills 32 slices and `Hidden / FEATURES` gathers cover any such width.
const FEATURES: usize = 512;

/// Rows of a gather of whole rows, one DMA element a row.
const SPAN: usize = 512;

/// Rows of a gather of feature tiles.
const BLOCK: usize = 128;

/// Rows of the last gather of feature tiles.
const REST: usize = 8;

/// Which rows of which table, by how they are named and laid out: [`embedding`].
pub trait Embedding<Out> {
    fn execute(self, device: &mut Device) -> Out;
}

/// What goes where in storage its caller owns: [`scatter`](fn@scatter).
pub trait Scatter {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

/// The ids of `Rows` tokens, a packet of eight per row group as the DMA moves them; the lanes past
/// `Rows` are ignored.
pub type Ids<Rows, Chips = Chip> = HbmTensor<i32, Chips, Packets<Rows>>;

// Keep row axes visible: associated mappings hide Rows from inference between composed modules.
pub type Vectors<Hidden, Rows, Chips = Chip> = DmTensor<
    bf16,
    Chips,
    m![Rows / ({ Symbol<Lanes<Rows>> }) % ({ Symbol<Clusters<Rows>> }) # 2],
    m![Rows % ({ Symbol<Lanes<Rows>> }) # 8, Hidden % { FEATURES } / 16],
    m![
        Hidden / { FEATURES },
        Rows / ({ Symbol<Lanes<Rows>> }) / ({ Symbol<Clusters<Rows>> }),
        Hidden % 16
    ],
>;

/// A launch's tokens, its live rows and the rows their features are written in.
pub(crate) struct Launch<'a, Hidden: AxisName, Capacity: AxisName, Chips: M + 'static = Chip> {
    pub(crate) ids: &'a Ids<Capacity, Chips>,
    pub(crate) count: Live<(), Capacity>,
    pub(crate) output: &'a mut HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
}

/// Select one embedding row by its byte offset.
impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M> Embedding<HbmTensor<bf16, Chips, m![Hidden]>>
    for (
        &Offset<Chips>,
        &HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<bf16, Chips, m![Hidden]> {
        let (offset, weight) = self;
        let weight: &HbmTensor<bf16, Chips, m![Vocabulary, Hidden]> = weight;
        let row = flat_map::<
            DmTensor<bf16, Chips, m![1 # 2], m![1 # 256], m![Hidden]>,
            Keyed<m![Vocabulary], m![Hidden]>,
            _,
        >(device, (weight, offset));
        contramap::<HbmTensor<bf16, Chips, m![Hidden]>, { Transport::Tdma }, (), _>(device, &row)
    }
}

/// The rows of `weight` at each token ID, in the slices a decoder's first layer reads.
impl<Vocabulary: AxisName, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Embedding<Vectors<Hidden, Rows, Chips>>
    for (
        &HbmTensor<i32, Chips, Packets<Rows>>,
        &HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Vectors<Hidden, Rows, Chips> {
        let (ids, weight) = self;
        let offsets =
            table::Pitch::<bf16, m![Hidden]>::each::<m![Rows], Rows, _>(&mut *device, ids);
        Table(weight).gather(device, &offsets)
    }
}

/// The live rows' features: whole spans of whole rows, then blocks of feature tiles, then a last
/// short gather, at the lengths of the specialized embedding gathers.
impl<Vocabulary: AxisName, Hidden: AxisName, Capacity: AxisName, Chips: M + 'static> Embedding<()>
    for (
        Launch<'_, Hidden, Capacity, Chips>,
        &HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (Launch { ids, count, output }, weight) = self;
        type Span = live::Rows<SPAN>;
        type Block = live::Rows<BLOCK>;
        type Rest = live::Rows<REST>;

        // Rows per slice of a span's half: at least two, over a power-of-two slice count.
        const P: usize = {
            let mut slices = 1;
            while slices < 256
                && (SPAN / 2).is_multiple_of(2 * slices)
                && SPAN / 2 / (2 * slices) >= 2
            {
                slices *= 2;
            }
            SPAN / 2 / slices
        };
        let offsets = table::Pitch::<bf16, m![Hidden]>::each::<Packets<Capacity>, Capacity, _>(
            &mut *device,
            ids,
        );
        let weight: &HbmTensor<bf16, Chips, m![Vocabulary, Hidden]> = weight;
        let live = count.rows();
        for span in 0..live / SPAN {
            let offset = offsets.view().tile::<m![Capacity / Span], 1,
                m![1, Capacity / Span = 1 # (Capacity / Span), Capacity % Span]
            >(span);
            // SAFETY: the selected window owns exactly a span of consecutive row indices.
            let offset = unsafe { offset.alias::<Chips, m![Capacity % Span]>() };
            // SAFETY: one index per row, in row order.
            let offset = unsafe { offset.reshape::<Chips, m![Span]>() };
            // Whole rows move as one DMA element each, where feature tiles chain an index pass
            // and a gather per tile ahead of the first layer.
            let whole = flat_map::<
                DmTensor<
                    bf16,
                    Chips,
                    m![Span / (Span / 2)],
                    m![Span % (Span / 2) / { P } # 256],
                    m![Span % { P }, Hidden],
                >,
                Keyed<m![Vocabulary], m![Hidden]>,
                _,
            >(device, (weight, &offset));
            // Feature chunks lead each slice, so the relayout moves every chunk's rows as one run.
            let embedded = contramap::<
                DmTensor<
                    bf16,
                    Chips,
                    m![Span / (Span / 2)],
                    m![Span % (Span / 2) / { P } # 256],
                    m![{ Part<Hidden> }, Span % { P }, { normalization::Offset<Hidden> }],
                >,
                { Transport::Direct(Tu::Main) },
                primitives::order::Packets<
                    m![{ Part<Hidden> }, Span % { P }, { normalization::Offset<Hidden> } / 16],
                    m![Hidden % 16],
                >,
                _,
            >(&mut *device, whole.view());
            // Each cluster's half of the rows, a chunk of features a slice.
            let mut rows = DmTensor::<
                bf16,
                Chips,
                m![Span / (Span / 2)],
                FeatureSlices<Hidden>,
                m![Span % (Span / 2), { normalization::Offset<Hidden> }],
            >::new();
            contramap::<_, { Transport::Tdma }, (), _>(device, (embedded.view(), rows.view_mut()));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    output
                        .view_mut()
                        .tile::<m![{ Symbol<Capacity> }], { SPAN }, m![
                            { Part<Hidden> },
                            { Symbol<Capacity> } = { SPAN } #{!} ({ Symbol<Capacity> }),
                            { normalization::Offset<Hidden> }
                        ]>(span * SPAN),
                ),
            );
        }
        // The block gathers after the whole spans; the difference saturates at zero blocks.
        let first = live / SPAN * (SPAN / BLOCK);
        for block in 0..live / BLOCK + (live % BLOCK + BLOCK - REST - 1) / BLOCK - first {
            let block = first + block;
            let offset = offsets.view().tile::<m![Capacity / Block], 1,
                m![1, Capacity / Block = 1 # (Capacity / Block), Capacity % Block]
            >(block);
            // SAFETY: the selected window owns exactly a block of consecutive row indices.
            let offset = unsafe { offset.alias::<Chips, m![Capacity % Block]>() };
            // SAFETY: packet groups reinterpret the same indices without changing their order.
            let offset = unsafe { offset.reshape::<Chips, Packets<Block>>() };
            let embedded = Table(weight).gather::<Block, _>(&mut *device, &offset);
            let mut rows: DmTensor<
                bf16,
                Chips,
                m![Capacity % Block / (Block / 2)],
                m![{ Part<Hidden> } # 256],
                m![Capacity % (Block / 2), { normalization::Offset<Hidden> }],
            > = DmTensor::new();
            contramap::<_, { Transport::Tdma }, (), _>(device, (embedded.view(), rows.view_mut()));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    output.view_mut().tile::<m![Capacity / Block], 1, m![
                        { Part<Hidden> }, Capacity / Block = 1 #{!} (Capacity / Block),
                        Capacity % Block, { normalization::Offset<Hidden> },
                    ]>(block),
                ),
            );
        }
        for _ in 0..(live % BLOCK + BLOCK - REST - 1) % BLOCK / (BLOCK - REST) {
            let block = BLOCK / REST * (live / BLOCK);
            let offset = offsets
                .view()
                .tile::<
                    m![Capacity / Rest],
                    1,
                    m![1, Capacity / Rest = 1 # (Capacity / Rest), Capacity % Rest],
                >(
                    block,
                );
            // SAFETY: the selected window owns exactly a rest of consecutive row indices.
            let offset = unsafe { offset.alias::<Chips, m![Capacity % Rest]>() };
            // SAFETY: one packet group reinterprets the same indices in order.
            let offset = unsafe { offset.reshape::<Chips, Packets<Rest>>() };
            let embedded = Table(weight).gather::<Rest, _>(&mut *device, &offset);
            let mut rows: DmTensor<
                bf16,
                Chips,
                m![1 # 2],
                m![{ Part<Hidden> } # 256],
                m![Capacity % Rest, { normalization::Offset<Hidden> }],
            > = DmTensor::new();
            contramap::<_, { Transport::Tdma }, (), _>(device, (embedded.view(), rows.view_mut()));
            contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                rows.view(),
                output.view_mut().tile::<m![Capacity / Rest], 1, m![
                    { Part<Hidden> }, Capacity / Rest = 1 #{!} (Capacity / Rest), Capacity % Rest,
                    { normalization::Offset<Hidden> },
                ]>(block),
            ),
        );
        }
    }
}

impl<Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Live<Vectors<Hidden, Rows, Chips>, Rows>
{
    /// Places the live embedding rows in a decoder's feature mapping: every row in one copy when every
    /// packet is live, else each serial step of the gathered rows that holds a live row; a later step's
    /// rows are left unwritten.
    #[inline(always)]
    pub(crate) fn reorder(self, device: &mut Device) -> Live<Spread<Hidden, Rows, Chips>, Rows> {
        let live = self.with(());
        let value = self.into_value();
        if live.count::<Lanes<Rows>>() == <Groups<Rows> as M>::SIZE {
            return live.with(contramap::<
                DmTensor<_, _, _, _, _>,
                { Transport::Tdma },
                (),
                _,
            >(device, &value));
        }
        // Gathered rows split each step of `Lanes * Clusters` rows over clusters and slices, so a
        // step is the smallest copy.
        let step = Lanes::<Rows>::SIZE * Clusters::<Rows>::SIZE;
        let mut output: Spread<Hidden, Rows, Chips> = DmTensor::new();
        #[expect(
            clippy::manual_div_ceil,
            reason = "a loop over a sum is allocated for exactly the envelope's trips"
        )]
        for serial in 0..(live.rows() + step - 1) / step {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    value.view().tile::<Layout<Rows>::Serial, 1, m![
                        Hidden / 512,
                        { Layout<Rows>::Serial } = 1 # ({ Layout<Rows>::Serial }),
                        Hidden % 16
                    ]>(serial),
                    output.view_mut().tile::<Layout<Rows>::Serial, 1, m![
                        { Layout<Rows>::Serial } = 1 #{!} ({ Layout<Rows>::Serial }),
                        { Layout<Rows>::Spatial },
                        { Layout<Rows>::Lanes },
                        Hidden % ({ Symbol<Chunk<Hidden>> })
                    ]>(serial),
                ),
            );
        }
        live.with(output)
    }
}

/// A table's rows, their features in tiles.
struct Table<'a, Vocabulary: AxisName, Hidden: AxisName, Chips: M>(
    &'a HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>,
);

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M + 'static>
    Table<'_, Vocabulary, Hidden, Chips>
{
    /// The rows at byte `offsets`, a gather a feature tile: each gather reads its tile's view of
    /// the table at the rows' own offsets.
    #[inline(always)]
    fn gather<Rows: AxisName, O: M>(
        self,
        device: &mut Device,
        offsets: &HbmTensor<i32, Chips, O>,
    ) -> Vectors<Hidden, Rows, Chips> {
        let mut output = DmTensor::new();
        for tile in 0..(Hidden::SIZE / FEATURES) {
            let gathered = flat_map::<
                DmTensor<
                    bf16,
                    Chips,
                    m![{ Layout<Rows>::Spatial } # 2],
                    m![{ Layout<Rows>::Lanes } # 8, Hidden % { FEATURES } / 16],
                    m![{ Layout<Rows>::Serial }, Hidden % 16],
                >,
                Keyed<
                    m![Vocabulary],
                    m![ Hidden / { FEATURES } = 1 # (Hidden / { FEATURES }), Hidden % { FEATURES } ],
                >,
                _,
            >(
                device,
                (
                    self.0.view().tile::<m![Hidden / { FEATURES }], 1, m![
                        Vocabulary, Hidden / { FEATURES } = 1 # (Hidden / { FEATURES }),
                        Hidden % { FEATURES }
                    ]>(tile),
                    offsets,
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    gathered.view(),
                    output.view_mut().tile::<m![Hidden / { FEATURES }], 1, m![
                        1 #{!} (Hidden / { FEATURES }), { Layout<Rows>::Serial }, Hidden % 16
                    ]>(tile),
                ),
            );
        }
        output
    }
}

/// The rows of a table that indices name.
#[inline(always)]
pub fn embedding<Out, A: Embedding<Out>>(device: &mut Device, args: A) -> Out {
    args.execute(device)
}

/// Rows written where the caller keeps them: whole, a tile, or each in the slot an index names.
#[inline(always)]
pub fn scatter<A: Scatter>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}

#[cfg(test)]
mod tests {
    use super::Ids;
    use crate::Module;
    use crate::functional::normalization::{Blocked, RowMajor};
    use crate::modules::language::Embedding;
    use crate::primitives::{Transport, contramap};
    use crate::tensor::Parameter;
    use crate::tensor::layout::{Eight, Packets, Single, Sixteen};
    use crate::tensor::live::Live;
    use crate::tensor::live::tests::count;
    use crate::tensor::scalar::Index;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;
    use std::io;
    use std::marker::PhantomData;

    axes![Table = 64, Served = 1024, Wide = 5120];

    type Chip = m![1];

    type Two = m![2];

    axes![Model = 4096];

    /// A launch's rows: the span gathers' rows, as every launch names them.
    type Capacity = crate::tensor::live::Rows<1024>;

    #[device(chip = 1)]
    fn forward<Vocabulary: AxisName, Hidden: AxisName, Rows: AxisName>(
        device: &mut Device,
        embedding: &Embedding<Vocabulary, Hidden>,
        ids: &Ids<Rows>,
        output: &mut HbmTensor<bf16, m![1], RowMajor<Hidden, Rows>>,
    ) {
        let rows = Module::forward(embedding, &mut *device, ids);
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), output.view_mut()));
    }

    async fn embedding<Vocabulary: AxisName, Hidden: AxisName>(
        device: &mut Device,
        weight: HostTensor<bf16, m![Vocabulary, Hidden]>,
    ) -> io::Result<Embedding<Vocabulary, Hidden>> {
        Ok(Embedding {
            features: PhantomData,
            weight: Parameter::new(
                weight
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?,
            ),
        })
    }

    fn table<Hidden: AxisName>() -> Vec<bf16> {
        (0..Table::SIZE * Hidden::SIZE)
            .map(|index| bf16::from_f32(((index * 37) % 101) as f32 / 25.0 - 2.0))
            .collect()
    }

    /// The token ids, eight to the packet, the lanes past them repeating
    /// the first.
    fn ids(rows: &[usize]) -> Vec<i32> {
        (0..8)
            .map(|lane| rows[lane.min(rows.len() - 1)] as i32)
            .collect()
    }

    /// Eight tokens' rows are written each in its own hidden row, bit for bit.
    #[tokio::test]
    async fn gathers_a_row_per_token() {
        let mut device = crate::tests::open(forward.topology());
        let values = table::<Served>();
        let rows = [23, 5, 61, 0, 40, 7, 63, 12];
        let embedding =
            embedding::<Table, Served>(&mut device, HostTensor::from_vec(values.clone()))
                .await
                .unwrap();
        let offsets = HostTensor::<i32, Packets<Eight>>::from_vec(ids(&rows))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut output: HbmTensor<bf16, Chip, RowMajor<Served, Eight>> =
            HostTensor::<bf16, RowMajor<Served, Eight>>::zero()
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        launch(forward, (&mut device, &embedding, &offsets, &mut output))
            .await
            .unwrap();

        let gathered = output
            .to_host::<RowMajor<Served, Eight>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, row) in rows.into_iter().enumerate() {
            assert_eq!(
                gathered[at * Served::SIZE..][..Served::SIZE]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                values[row * Served::SIZE..][..Served::SIZE]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "token {at} (row {row})"
            );
        }
    }

    #[device(chip = 2)]
    fn forward_two<Vocabulary: AxisName, Hidden: AxisName, Rows: AxisName>(
        device: &mut Device,
        embedding: &Embedding<Vocabulary, Hidden, Two>,
        ids: &Ids<Rows, Two>,
        output: &mut HbmTensor<bf16, Two, RowMajor<Hidden, Rows>>,
    ) {
        let rows = Module::forward(embedding, &mut *device, ids);
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), output.view_mut()));
    }

    /// On two chips each holding the table and the ids, each chip gathers the rows one chip does.
    #[tokio::test]
    async fn gathers_on_every_chip_of_a_placement() {
        let mut device = crate::tests::open(forward_two.topology());
        let values = table::<Served>();
        let rows = [23, 5, 61, 0, 40, 7, 63, 12];
        let embedding = Embedding::<Table, Served, Two> {
            features: PhantomData,
            weight: Parameter::new(
                HostTensor::<bf16, m![{ Two }, Table, Served]>::from_vec(values.repeat(2))
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ),
        };
        let offsets =
            HostTensor::<i32, m![{ Two }, { Packets<Eight> }]>::from_vec(ids(&rows).repeat(2))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let mut output: HbmTensor<bf16, Two, RowMajor<Served, Eight>> =
            HostTensor::<bf16, m![{ Two }, { RowMajor<Served, Eight> }]>::zero()
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        launch(
            forward_two,
            (&mut device, &embedding, &offsets, &mut output),
        )
        .await
        .unwrap();

        let gathered = output
            .to_host::<m![{ Two }, { RowMajor<Served, Eight> }]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (chip, gathered) in gathered
            .chunks_exact(Eight::SIZE * Served::SIZE)
            .enumerate()
        {
            for (at, row) in rows.into_iter().enumerate() {
                assert_eq!(
                    bits(&gathered[at * Served::SIZE..][..Served::SIZE]),
                    bits(&values[row * Served::SIZE..][..Served::SIZE]),
                    "chip {chip} token {at} (row {row})"
                );
            }
        }
    }

    #[device(chip = 2)]
    fn launch_two<Vocabulary: AxisName, Hidden: AxisName>(
        device: &mut Device,
        embedding: &Embedding<Vocabulary, Hidden, Two>,
        ids: &Ids<Capacity, Two>,
        rows: &Index<Two>,
        output: &mut HbmTensor<bf16, Two, Blocked<Hidden, Capacity>>,
    ) {
        let count = Live::<(), Capacity>::read(rows);
        Module::forward(
            embedding,
            &mut *device,
            super::Launch { ids, count, output },
        );
    }

    /// On two chips each holding the table and a launch's ids, the live rows hold their table rows
    /// on each chip bit for bit: 645 rows of a model's width, a gather of a whole span, one of a
    /// block and a short rest.
    #[tokio::test]
    async fn launches_on_every_chip_of_a_placement() {
        let mut device = crate::tests::open(launch_two.topology());
        let values = table::<Model>();
        let tokens: Vec<i32> = (0..Capacity::SIZE)
            .map(|row| ((row * 37 + 11) % Table::SIZE) as i32)
            .collect();
        let live_rows = 512 + 128 + 5;
        let embedding = Embedding::<Table, Model, Two> {
            features: PhantomData,
            weight: Parameter::new(
                HostTensor::<bf16, m![{ Two }, Table, Model]>::from_vec(values.repeat(2))
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ),
        };
        let ids = HostTensor::<i32, m![{ Two }, { Packets<Capacity> }]>::from_vec(tokens.repeat(2))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let rows = HostTensor::<i32, m![{ Two }, 1]>::from_vec([live_rows as i32; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut output: HbmTensor<bf16, Two, Blocked<Model, Capacity>> =
            HostTensor::<bf16, m![{ Two }, { Blocked<Model, Capacity> }]>::zero()
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        launch(
            launch_two,
            (&mut device, &embedding, &ids, &rows, &mut output),
        )
        .await
        .unwrap();

        let output = output
            .to_host::<m![{ Two }, { RowMajor<Model, Capacity> }]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (chip, copy) in output
            .chunks_exact(Capacity::SIZE * Model::SIZE)
            .enumerate()
        {
            for (at, &token) in tokens.iter().take(live_rows).enumerate() {
                let row = token as usize;
                assert_eq!(
                    bits(&copy[at * Model::SIZE..][..Model::SIZE]),
                    bits(&values[row * Model::SIZE..][..Model::SIZE]),
                    "chip {chip} token {at} (row {row})"
                );
            }
        }
    }

    /// A 5120-wide row spans 320 slices, exceeding one gather instruction's slice count.
    #[tokio::test]
    async fn gathers_a_width_the_monolithic_geometry_cannot_lay_out() {
        let mut device = crate::tests::open(forward.topology());
        let values = table::<Wide>();
        let row = 41;
        let embedding = embedding::<Table, Wide>(&mut device, HostTensor::from_vec(values.clone()))
            .await
            .unwrap();
        let offsets = HostTensor::<i32, Packets<Single>>::from_vec(ids(&[row]))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut output: HbmTensor<bf16, Chip, RowMajor<Wide, Single>> =
            HostTensor::<bf16, RowMajor<Wide, Single>>::zero()
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        launch(forward, (&mut device, &embedding, &offsets, &mut output))
            .await
            .unwrap();

        let gathered = output
            .to_host::<RowMajor<Wide, Single>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (column, observed) in gathered.iter().enumerate() {
            let expected = values[row * Wide::SIZE + column];
            assert_eq!(
                observed.to_bits(),
                expected.to_bits(),
                "column {column}: expected {}, observed {}",
                expected.to_f32(),
                observed.to_f32(),
            );
        }
    }

    #[device(chip = 1)]
    fn live<Vocabulary: AxisName, Hidden: AxisName>(
        device: &mut Device,
        embedding: &Embedding<Vocabulary, Hidden>,
        rows: &Index,
        ids: &Ids<Sixteen>,
    ) -> HbmTensor<bf16, Chip, RowMajor<Hidden, Sixteen>> {
        let gathered = Module::forward(
            &embedding,
            &mut *device,
            (ids, Live::<(), Sixteen>::read(rows)),
        );
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, gathered.value())
    }

    /// The live tokens of a partial launch, one whole row group and part of the next, each copy
    /// their table row bit for bit in the decoder's feature mapping.
    #[tokio::test]
    async fn writes_the_rows_of_live_tokens() {
        let mut device = crate::tests::open(live.topology());
        let values = table::<Served>();
        let tokens: Vec<usize> = (0..Sixteen::SIZE)
            .map(|row| (row * 37 + 11) % Table::SIZE)
            .collect();
        let embedding =
            embedding::<Table, Served>(&mut device, HostTensor::from_vec(values.clone()))
                .await
                .unwrap();
        let ids =
            HostTensor::<i32, Packets<Sixteen>>::from_vec(tokens.iter().map(|&row| row as i32))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let live_rows = 11;
        let rows = count(live_rows).to_hbm(&mut device.pdma).await.unwrap();
        let output = launch(live, (&mut device, &embedding, &rows, &ids))
            .await
            .unwrap()
            .to_host::<RowMajor<Served, Sixteen>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, row) in tokens.into_iter().take(live_rows).enumerate() {
            assert_eq!(
                output[at * Served::SIZE..][..Served::SIZE]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                values[row * Served::SIZE..][..Served::SIZE]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "token {at} (row {row})"
            );
        }
    }
}
