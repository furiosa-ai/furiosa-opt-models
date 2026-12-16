//! A greedy head over a body's normalized rows: it reads the tokens of the rows a launch selects.

use super::{InDm, InDmProjection, Tree, lowest_padded_score};
use crate::Module;
use crate::ops::index::scatter::Store;
use crate::ops::normalization::span::{Selection, Span};
use crate::ops::normalization::{Blocked, RmsNorm, Spread};
use crate::ops::reduction;
use crate::tensor::live::{Fill, Live, OnTile, Spill};
use crate::tensor::scalar::Value;
use crate::tensor::{axis::Rows, parallel::Chip};
use furiosa_opt_std::prelude::*;
use std::{borrow::Borrow, io, marker::PhantomData};

/// The rows a launch returns tokens of: their count and each one's blocked hidden-row offset.
#[derive(DeviceSend)]
pub struct Selected<Capacity: AxisName> {
    pub live: Value,
    pub rows: HbmTensor<i32, Chip, m![Capacity]>,
}

/// Typed eight-row score blocks backed by one compact host allocation.
type ScoreBlockRows = Rows<8>;
type ScoreBlocks<V> = Slice<HbmTensor<bf16, Chip, m![ScoreBlockRows, V]>>;

/// A compact BF16 score buffer validated for the selected projection tiles before launch.
pub struct LogitsOutput<Capacity: AxisName, Vocabulary: AxisName> {
    blocks: ScoreBlocks<Vocabulary>,
    origin: usize,
    rows: usize,
    capacity_rows: usize,
    _shape: PhantomData<fn() -> (Capacity, Vocabulary)>,
}

impl<Capacity: AxisName, Vocabulary: AxisName> DeviceSend for LogitsOutput<Capacity, Vocabulary> {
    fn prepare(
        &self,
        device: &<CurrentBackend as furiosa_opt_std::backend::Runtime>::Device,
    ) -> Result<(), furiosa_opt_std::Error> {
        DeviceSend::prepare(&self.blocks, device)
    }

    fn arguments<'a>(
        &'a self,
        access: Access,
        bind: &mut Bind<'a, '_>,
    ) -> Result<(), furiosa_opt_std::Error> {
        DeviceSend::arguments(&self.blocks, access, bind)
    }
}

impl<Capacity: AxisName, Vocabulary: AxisName> LogitsOutput<Capacity, Vocabulary> {
    /// Bind the padded score blocks and return their host allocation owner separately. Only
    /// the typed blocks belong in a device launch's positional memory arguments.
    pub fn new(buffer: HbmBuffer, rows: usize) -> io::Result<(Self, HbmBuffer)> {
        if rows == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty selections use the token launch's no-readout path",
            ));
        }
        let capacity_rows = Self::capacity_rows(rows)?;
        let row_bytes = Vocabulary::SIZE
            .checked_mul(std::mem::size_of::<bf16>())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "logits size overflows"))?;
        let required = capacity_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "logits size overflows"))?;
        if buffer.size() < required || !buffer.size().is_multiple_of(row_bytes) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "logits output has {} bytes, expected at least {required}",
                    buffer.size()
                ),
            ));
        }
        // Bind typed eight-row blocks through Slice's address-table ABI. The raw allocation
        // stays on the host; device score writes never reconstruct a typed view from its table.
        let block_bytes = 8 * row_bytes;
        let blocks = (0..capacity_rows / 8)
            .map(|index| {
                let bytes = index * block_bytes..(index + 1) * block_bytes;
                HbmTensor::try_from(buffer.alias(bytes)?)
            })
            .collect::<Result<Vec<_>, furiosa_opt_std::Error>>()
            .map_err(io::Error::other)?
            .into();
        let origin = buffer.addr();
        Ok((
            Self {
                blocks,
                origin,
                rows,
                capacity_rows,
                _shape: PhantomData,
            },
            buffer,
        ))
    }

    /// The padded score-row capacity required by the selected-row projection schedule.
    pub fn capacity_rows(rows: usize) -> io::Result<usize> {
        if rows > Capacity::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "selected rows exceed capacity",
            ));
        }
        let selected = Live::<(), Capacity>::over(rows);
        let mut capacity = 0usize;
        for index in 0..selected.count::<Span>() {
            let tile = selected.tile::<Span>(index);
            capacity = capacity
                .checked_add(LogitsTilePlan::new::<Capacity>(tile.rows()).capacity())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "logits size overflows")
                })?;
        }
        Ok(capacity)
    }

    /// Return live scores from the allocation owner returned by `new`, after the launch ends.
    pub fn finish_after_launch(self, buffer: HbmBuffer) -> io::Result<(HbmBuffer, usize)> {
        let row_bytes = Vocabulary::SIZE
            .checked_mul(std::mem::size_of::<bf16>())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "logits size overflows"))?;
        let bytes = self
            .rows
            .checked_mul(row_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "logits size overflows"))?;
        let reserved = self
            .capacity_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "logits size overflows"))?;
        if buffer.addr() != self.origin || buffer.size() < reserved {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "logits allocation owner does not match the prepared score blocks",
            ));
        }
        if bytes > reserved {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "live logits exceed padded capacity",
            ));
        }
        Ok((buffer.alias(..bytes).map_err(io::Error::other)?, self.rows))
    }
}

/// Reads selected rows into either their greedy tokens or a validated vocabulary score buffer.
pub(crate) trait ReadoutInto<Width: AxisName, Vocabulary: AxisName, Capacity: AxisName, Output, P> {
    fn read_into(
        &self,
        device: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        output: &mut Output,
        prepare: P,
    );
}

impl<Capacity: AxisName> Selected<Capacity> {
    /// The rows of span `tile` of the selected ones among a launch's normalized rows `hidden`, in
    /// order, as rows in HBM; rows past the selected ones are unspecified.
    pub(super) fn span<Width: AxisName>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        tile: Live<(), Capacity>,
    ) -> HbmTensor<bf16, Chip, m![Span, Width]> {
        let selection = Selection {
            hidden,
            rows: &self.rows,
        };
        let rows = selection.fill(&mut *context, tile);
        crate::Op::forward(&Store, &mut *context, &rows)
    }

    /// The hidden values of the selected rows among a launch's normalized rows `hidden`, in
    /// order, into the first rows of `rows`; called once the rows' last effect is issued.
    pub(crate) fn hidden<Width: AxisName>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        rows: &mut HbmTensor<bf16, Chip, m![Capacity, Width]>,
    ) {
        let chosen = Live::<(), Capacity>::read(&self.live);
        for index in 0..chosen.count::<Span>() {
            let tile = chosen.tile::<Span>(index);
            let span = self.span(&mut *context, hidden, tile);
            span.view().to_hbm_view(
                &mut context.tdma,
                rows.view_mut().tile::<m![Capacity], { Span::SIZE }, m![
                    Capacity = { Span::SIZE } #{!} Capacity, Width
                ]>(tile.start()),
            );
        }
    }
}

impl<Width: AxisName, V: AxisName, W, B, I> Tree<Width, V, W, B, I>
where
    W: Borrow<HbmTensor<bf16, Chip, m![V, Width]>>,
    B: Borrow<HbmTensor<f32, Chip, m![V]>>,
    I: Borrow<HbmTensor<i32, Chip, m![V]>>,
{
    /// The tokens of the rows `selected` names among a launch's normalized rows `hidden`, a span
    /// a trip, into `tokens`; called once the rows' last effect is issued.
    pub(crate) fn read<Capacity: AxisName>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        tokens: &mut HbmTensor<i32, Chip, m![Capacity]>,
    ) {
        self.read_with(context, hidden, selected, tokens, ());
    }

    /// Gather only the requested rows, normalizing each 8/64/128-row head tile. Limiting
    /// the norm to a tile also keeps its row inverses within the vector register file.
    pub(crate) fn read_normalized<Capacity: AxisName, const EPSILON: usize>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        tokens: &mut HbmTensor<i32, Chip, m![Capacity]>,
        norm: &RmsNorm<Width, EPSILON, Chip>,
    ) {
        self.read_with(context, hidden, selected, tokens, norm);
    }

    fn read_with<Capacity: AxisName, P: Prepare<Width>>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        tokens: &mut HbmTensor<i32, Chip, m![Capacity]>,
        prepare: P,
    ) {
        // Read after the rows: waiting for the read drains the DMA queue, retiring at once every
        // transfer the rows left pending, whose completion ids and memory the head reuses.
        let chosen = Live::<(), Capacity>::read(&selected.live);
        let selection = Selection {
            hidden,
            rows: &selected.rows,
        };
        for index in 0..chosen.count::<Span>() {
            let tile = chosen.tile::<Span>(index);
            let head = self.to_dm(&mut *context);
            tile.tiles::<_, Rows<128>, Rows<64>, Rows<8>>(
                &mut *context,
                &mut Tiles {
                    selection: &selection,
                    prepare: &prepare,
                    head: &head,
                    tokens: &mut *tokens,
                    tile,
                },
            );
        }
    }

    /// Project the selected rows whose live count is already available to the host scheduler.
    fn read_scores_with_live<Capacity: AxisName, P: Prepare<Width> + Copy>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        output: &mut LogitsOutput<Capacity, V>,
        prepare: P,
        chosen: Live<(), Capacity>,
    ) {
        let selection = Selection {
            hidden,
            rows: &selected.rows,
        };
        let head = self.to_dm_projection(context);
        for span in 0..chosen.count::<Span>() {
            let tile = chosen.tile::<Span>(span);
            tile.tiles::<_, Rows<32>, Rows<16>, Rows<8>>(
                &mut *context,
                &mut ScoreRows {
                    selection: &selection,
                    prepare: &prepare,
                    head: &head,
                    output: &mut output.blocks,
                    tile,
                },
            );
        }
    }
}

const LARGE: usize = 32;
const MEDIUM: usize = 16;
const SMALL: usize = 8;

#[derive(Clone, Copy)]
struct LogitsTilePlan {
    large: usize,
    medium: usize,
    small: usize,
}

impl LogitsTilePlan {
    fn new<Envelope: AxisName>(rows: usize) -> Self {
        let selected = Live::<(), Envelope>::over(rows);
        let (large, medium, small) =
            selected.tile_counts::<Rows<LARGE>, Rows<MEDIUM>, Rows<SMALL>>();
        Self {
            large,
            medium,
            small,
        }
    }

    fn capacity(self) -> usize {
        self.large * LARGE + self.medium * MEDIUM + self.small * SMALL
    }
}

/// The rows a vocabulary projection gathers and writes into the live score tile.
struct ScoreRows<'a, Width: AxisName, V: AxisName, Capacity: AxisName, P> {
    selection: &'a Selection<'a, Width, Capacity>,
    prepare: &'a P,
    head: &'a InDmProjection<'a, Width, V>,
    output: &'a mut ScoreBlocks<V>,
    tile: Live<(), Capacity>,
}

impl<R: AxisName, Width: AxisName, V: AxisName, Capacity: AxisName, P: Prepare<Width>>
    OnTile<Device, R> for ScoreRows<'_, Width, V, Capacity, P>
{
    fn run(&mut self, device: &mut Device, index: usize) {
        let rows: Spread<Width, R> = self.selection.gather(&mut *device, self.tile, index);
        let rows = self.prepare.apply(device, rows);
        let row = self.tile.start() + index * R::SIZE;
        let mut tile_scores = HbmTensor::<bf16, Chip, m![R, V]>::new();
        crate::Op::forward(self.head, device, (&rows, &mut tile_scores));
        store_score_tile(device, &tile_scores, self.output, row);
    }
}

impl<Width, V, Capacity, W, B, I, P> ReadoutInto<Width, V, Capacity, LogitsOutput<Capacity, V>, P>
    for Tree<Width, V, W, B, I>
where
    Width: AxisName,
    V: AxisName,
    Capacity: AxisName,
    W: Borrow<HbmTensor<bf16, Chip, m![V, Width]>>,
    B: Borrow<HbmTensor<f32, Chip, m![V]>>,
    I: Borrow<HbmTensor<i32, Chip, m![V]>>,
    P: Prepare<Width> + Copy,
{
    fn read_into(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        output: &mut LogitsOutput<Capacity, V>,
        prepare: P,
    ) {
        let chosen = Live::<(), Capacity>::read(&selected.live);
        self.read_scores_with_live(context, hidden, selected, output, prepare, chosen);
    }
}

impl<Width, V, Capacity, W, B, I, P>
    ReadoutInto<Width, V, Capacity, HbmTensor<i32, Chip, m![Capacity]>, P>
    for Tree<Width, V, W, B, I>
where
    Width: AxisName,
    V: AxisName,
    Capacity: AxisName,
    W: Borrow<HbmTensor<bf16, Chip, m![V, Width]>>,
    B: Borrow<HbmTensor<f32, Chip, m![V]>>,
    I: Borrow<HbmTensor<i32, Chip, m![V]>>,
    P: Prepare<Width>,
{
    fn read_into(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        output: &mut HbmTensor<i32, Chip, m![Capacity]>,
        prepare: P,
    ) {
        self.read_with(context, hidden, selected, output, prepare);
    }
}

/// A tile's optional final normalization, specialized at compile time.
trait Prepare<Width: AxisName> {
    fn apply<R: AxisName>(&self, device: &mut Device, rows: Spread<Width, R>) -> Spread<Width, R>;
}
impl<Width: AxisName> Prepare<Width> for () {
    fn apply<R: AxisName>(&self, _: &mut Device, rows: Spread<Width, R>) -> Spread<Width, R> {
        rows
    }
}
impl<Width: AxisName, const EPSILON: usize> Prepare<Width> for &RmsNorm<Width, EPSILON, Chip> {
    fn apply<R: AxisName>(&self, device: &mut Device, rows: Spread<Width, R>) -> Spread<Width, R> {
        crate::Op::forward(*self, device, &rows)
    }
}

/// One span's tiles of the selected rows: each gathered and read by the head, and its tokens
/// stored where its rows sit among the launch's.
struct Tiles<'a, Width: AxisName, V: AxisName, Capacity: AxisName, P> {
    selection: &'a Selection<'a, Width, Capacity>,
    prepare: &'a P,
    head: &'a InDm<'a, Width, V>,
    tokens: &'a mut HbmTensor<i32, Chip, m![Capacity]>,
    tile: Live<(), Capacity>,
}

impl<R: AxisName, Width: AxisName, V: AxisName, Capacity: AxisName, P: Prepare<Width>>
    OnTile<Device, R> for Tiles<'_, Width, V, Capacity, P>
{
    fn run(&mut self, device: &mut Device, index: usize) {
        let rows: Spread<Width, R> = self.selection.gather(&mut *device, self.tile, index);
        let rows = self.prepare.apply(device, rows);
        let selected = self.head.forward(&mut *device, (), &mut (), &rows);
        self.tokens.spill(device, &selected, (self.tile, index));
    }
}

/// Tile `index` of a span's tokens, stored where its rows sit among the launch's selected rows.
impl<'a, Capacity: AxisName, R: AxisName>
    Spill<Device, &'a reduction::Selected<R>, (Live<(), Capacity>, usize)>
    for HbmTensor<i32, Chip, m![Capacity]>
{
    fn spill(
        &mut self,
        context: &mut Device,
        tokens: &'a reduction::Selected<R>,
        (tile, index): (Live<(), Capacity>, usize),
    ) {
        Store.forward(
            context,
            (),
            &mut (),
            (tokens, (self, tile.start() / R::SIZE + index)),
        );
    }
}

/// Publish a completed projection through typed blocks, preserving the compact allocation and
/// row-major selection order. Every projection tile and its origin are multiples of eight rows.
fn store_score_tile<R: AxisName, V: AxisName>(
    device: &mut Device,
    scores: &HbmTensor<bf16, Chip, m![R, V]>,
    output: &mut ScoreBlocks<V>,
    row: usize,
) {
    const { assert!(R::SIZE.is_multiple_of(8)) };
    #[unroll]
    for block in 0..R::SIZE / 8 {
        let source = scores.view().tile::<m![R], 8, m![R = 8 # R, V]>(block * 8);
        // Preserve the source's base map: the transfer copies this eight-row window without
        // changing the original tensor's InSlice extent.
        source.to_hbm_view(&mut device.tdma, output[row / 8 + block].view_mut());
    }
}

#[cfg(test)]
mod tests {
    use super::super::Greedy;
    use super::*;
    use crate::load::{Checkpoint, Context, Load};
    use crate::ops::linear::Affine;
    use crate::ops::normalization::tests::blocked;
    use crate::ops::reduction::Argmax;
    use crate::tensor::form::Weight;
    use crate::tests::DEVICE;

    axes![Hidden1024 = 1024, Hidden = 4096, Padded = 152064];

    type Capacity = Rows<1024>;
    type Place = HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>;
    type Tokens = HbmTensor<i32, Chip, m![Capacity]>;
    type Scores = LogitsOutput<Capacity, Padded>;
    type ScoreTestCapacity = Rows<512>;
    type ScoreTestOutput = LogitsOutput<ScoreTestCapacity, Padded>;
    type ScoreTestBufferRows = Rows<48>;
    type ScoreTestRows32 = Rows<32>;
    type ScoreTestRows16 = Rows<16>;
    type ScoreTestRows8 = Rows<8>;
    type ScoreTestLiveRows = Rows<41>;
    type ProjectionRows = Rows<8>;
    type LiveScoreRows = Rows<1>;
    /// A greedy head over borrowed forms of its projection and its ranks.
    type Head<'w> = Greedy<
        Hidden,
        Padded,
        Affine<&'w HbmTensor<bf16, Chip, m![Padded, Hidden]>, &'w HbmTensor<f32, Chip, m![Padded]>>,
        Argmax<Padded, Chip, &'w HbmTensor<i32, Chip, m![Padded]>>,
    >;
    type WidthHead<'w, Width> = Greedy<
        Width,
        Padded,
        Affine<&'w HbmTensor<bf16, Chip, m![Padded, Width]>, &'w HbmTensor<f32, Chip, m![Padded]>>,
        Argmax<Padded, Chip, &'w HbmTensor<i32, Chip, m![Padded]>>,
    >;

    /// The checkpoint's tokens; the compiled vocabulary pads them.
    const LIVE: usize = 151_936 - 256;
    /// Tokens of the rows' cases: the first and second features' own, two tied on the third.
    const FIRST: usize = 5;
    const SECOND: usize = 9;
    const TIED: usize = 77;
    const LATER: usize = 100;

    #[test]
    fn logits_capacity_matches_projection_tiles() {
        for (live, capacity) in [
            (0, 0),
            (8, 8),
            (9, 16),
            (16, 16),
            (17, 32),
            (32, 32),
            (33, 40),
            (Capacity::SIZE, Capacity::SIZE),
        ] {
            assert_eq!(
                Scores::capacity_rows(live).unwrap(),
                capacity,
                "live={live}"
            );
        }
        assert_eq!(
            Scores::capacity_rows(Capacity::SIZE + 1)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }

    /// Score tiles written through the output wrapper land at row zero and byte offset 32.
    #[tokio::test(flavor = "current_thread")]
    async fn logits_output_copies_score_tiles_into_dynamic_rows() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let initial = HostTensor::<bf16, m![ScoreTestBufferRows, Padded]>::from_vec(vec![
            bf16::from_f32(-1000.0);
            ScoreTestBufferRows::SIZE * Padded::SIZE
        ])
        .to_hbm::<Chip, m![ScoreTestBufferRows, Padded]>(&mut device.pdma)
        .await
        .unwrap()
        .into_buffer();
        let (mut output, buffer) = ScoreTestOutput::new(initial, 41).unwrap();
        assert_eq!(ScoreTestOutput::capacity_rows(41).unwrap(), 48);
        assert_eq!(output.blocks.len(), 6, "only padded score rows are bound");

        let first = HostTensor::<bf16, m![ScoreTestRows32, Padded]>::from_vec(vec![
            bf16::from_f32(1.0);
            32 * Padded::SIZE
        ])
        .to_hbm::<Chip, m![ScoreTestRows32, Padded]>(&mut device.pdma)
        .await
        .unwrap();
        let second = HostTensor::<bf16, m![ScoreTestRows16, Padded]>::from_vec(vec![
            bf16::from_f32(2.0);
            16 * Padded::SIZE
        ])
        .to_hbm::<Chip, m![ScoreTestRows16, Padded]>(&mut device.pdma)
        .await
        .unwrap();

        launch(write_first_score_tile, (&mut device, &first, &mut output))
            .await
            .unwrap();
        launch(
            write_score_tile_after_32,
            (&mut device, &second, &mut output),
        )
        .await
        .unwrap();

        let (buffer, live_rows) = output.finish_after_launch(buffer).unwrap();
        assert_eq!(live_rows, 41);
        let scores = HbmTensor::<bf16, Chip, m![ScoreTestLiveRows, Padded]>::try_from(buffer)
            .unwrap()
            .to_host::<m![ScoreTestLiveRows, Padded]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in 0..41 {
            let expected = bf16::from_f32(if row < 32 { 1.0 } else { 2.0 });
            let range = row * Padded::SIZE..(row + 1) * Padded::SIZE;
            assert!(
                scores[range].iter().all(|&score| score == expected),
                "row {row}"
            );
        }
    }

    /// The tokens the head reads of the selected rows among a launch's rows.
    #[device(chip = 1)]
    fn read_out(
        device: &mut Device,
        head: &Head<'_>,
        selected: &Selected<Capacity>,
        input: &Place,
    ) -> Tokens {
        let mut tokens = Tokens::new();
        head.read_into(device, input, selected, &mut tokens, ());
        tokens
    }

    /// A single production score tile is one NPU task. The enclosing dynamic tile schedule
    /// cannot be wrapped in one device image, and gathering must never run on the host.
    #[device(chip = 1)]
    fn read_selected_score_tile<Width: AxisName, R: AxisName>(
        device: &mut Device,
        head: &WidthHead<'_, Width>,
        selected: &Selected<Capacity>,
        input: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        output: &mut Scores,
        _: PhantomData<R>,
    ) {
        let selection = Selection {
            hidden: input,
            rows: &selected.rows,
        };
        let head = head.to_dm_projection(device);
        let mut tile = ScoreRows {
            selection: &selection,
            prepare: &(),
            head: &head,
            output: &mut output.blocks,
            tile: Live::<(), Capacity>::read(&selected.live),
        };
        <ScoreRows<'_, Width, Padded, Capacity, ()> as OnTile<Device, R>>::run(
            &mut tile, device, 0,
        );
    }

    #[device(chip = 1)]
    fn project_selected_scores<Width: AxisName>(
        device: &mut Device,
        head: &WidthHead<'_, Width>,
        selected: &Selected<Capacity>,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
    ) -> HbmTensor<bf16, Chip, m![ProjectionRows, Padded]> {
        let input = Selection {
            hidden,
            rows: &selected.rows,
        }
        .gather::<ProjectionRows>(device, Live::<(), Capacity>::read(&selected.live), 0);
        let projection = head.to_dm_projection(device);
        let mut scores = HbmTensor::new();
        crate::Op::forward(&projection, device, (&input, &mut scores));
        scores
    }

    /// Copies the first score tile through the output wrapper.
    #[device(chip = 1)]
    fn write_first_score_tile(
        device: &mut Device,
        source: &HbmTensor<bf16, Chip, m![ScoreTestRows32, Padded]>,
        output: &mut ScoreTestOutput,
    ) {
        store_score_tile(device, source, &mut output.blocks, 0);
    }

    /// Copies the next score tile at the 32-row boundary through the same output wrapper.
    #[device(chip = 1)]
    fn write_score_tile_after_32(
        device: &mut Device,
        source: &HbmTensor<bf16, Chip, m![ScoreTestRows16, Padded]>,
        output: &mut ScoreTestOutput,
    ) {
        store_score_tile(device, source, &mut output.blocks, 32);
    }

    /// Row `row`'s feature values: a feature of its own, the first two, the third, or the second.
    fn features(row: usize) -> &'static [usize] {
        const CASES: [&[usize]; 4] = [&[], &[0, 1], &[2], &[1]];
        CASES[row % 4]
    }

    /// Row `row`'s token: its own, the FP32 winner of the rounded tie, or a tied feature's first.
    fn token(row: usize) -> usize {
        match row % 4 {
            0 => 1000 + row,
            1 => SECOND,
            2 => TIED,
            _ => SECOND,
        }
    }

    /// Each selected row's first maximum among the checkpoint's tokens, in selection order, read
    /// from a launch's rows.
    #[tokio::test(flavor = "current_thread")]
    async fn reads_each_selected_rows_first_maximum() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let rows = 520;
        let mut input = vec![bf16::from_f32(0.0); Capacity::SIZE * Hidden::SIZE];
        for row in 0..rows {
            let own = [8 + row];
            let set = if row % 4 == 0 {
                &own[..]
            } else {
                features(row)
            };
            for &feature in set {
                input[row * Hidden::SIZE + feature] = bf16::from_f32(1.0);
            }
        }
        let mut weight = vec![bf16::from_f32(0.0); Padded::SIZE * Hidden::SIZE];
        let mut set = |token: usize, feature: usize, value: f32| {
            weight[token * Hidden::SIZE + feature] = bf16::from_f32(value);
        };
        set(FIRST, 0, 1.0);
        set(SECOND, 1, 1.0);
        set(TIED, 2, 1.0);
        set(LATER, 2, 1.0);
        // The first padded token and the last outscore every checkpoint token.
        for feature in 0..3 {
            set(LIVE, feature, 4.0);
            set(Padded::SIZE - 1, feature, 4.0);
        }
        for row in (0..rows).step_by(4) {
            set(1000 + row, 8 + row, 1.0);
        }
        let place = |values: Vec<bf16>| {
            HostTensor::<bf16, Blocked<Hidden, Capacity>>::from_vec(blocked(
                &values,
                Hidden::SIZE,
                16,
            ))
        };
        let input_rows = place(input.clone())
            .to_hbm::<Chip, Blocked<Hidden, Capacity>>(&mut device.pdma)
            .await
            .unwrap();
        let count =
            |value: usize| HostTensor::<i32, m![1]>::from_vec([i32::try_from(value).unwrap()]);
        let weight = HostTensor::<bf16, m![Padded, Hidden]>::from_vec(weight)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mask = (0..Padded::SIZE).map(|token| match token {
            token if token >= LIVE => f32::MIN,
            FIRST => 0.001,
            SECOND => 0.002,
            _ => 0.0,
        });
        let mask = HostTensor::<f32, m![Padded]>::from_vec(mask)
            .to_hbm::<Chip, m![Padded]>(&mut device.pdma)
            .await
            .unwrap();
        let ranks = Argmax::<Padded>::load(&mut Context::new(&mut device), &Checkpoint::default());
        let ranks = ranks.unwrap();
        // Out of order across both spans, the last span partial; none, and a tile of eight.
        let chosen: Vec<usize> = (0..140).map(|index| (index * 37 + 11) % rows).collect();
        for selection in [
            &chosen[..],
            &[][..],
            &[517, 2, 513, 1, 0][..],
            &chosen[..9],
            &chosen[..17],
        ] {
            let mut offsets = vec![0; Capacity::SIZE];
            for (slot, &row) in selection.iter().enumerate() {
                offsets[slot] = i32::try_from(row * 32).unwrap();
            }
            let selected = Selected {
                live: count(selection.len())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                rows: HostTensor::<i32, m![Capacity]>::from_vec(offsets)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            };
            let argmax = Load::load(&mut Context::new(None), &ranks).unwrap();
            let head: Head<'_> = Greedy::new(Affine::new(&weight, &mask), argmax);
            let tokens = launch(read_out, (&mut device, &head, &selected, &input_rows))
                .await
                .unwrap();
            let tokens = tokens
                .to_host::<m![Capacity]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (slot, &row) in selection.iter().enumerate() {
                assert_eq!(tokens[slot] as usize, token(row), "slot {slot} row {row}");
            }

            if matches!(selection.len(), 5 | 9 | 17) {
                let capacity_rows = Scores::capacity_rows(selection.len()).unwrap();
                assert_eq!(
                    capacity_rows,
                    match selection.len() {
                        5 => ScoreTestRows8::SIZE,
                        9 => ScoreTestRows16::SIZE,
                        17 => ScoreTestRows32::SIZE,
                        _ => unreachable!(),
                    }
                );
                let sentinel = bf16::from_f32(-1000.0);
                let buffer = HostTensor::<bf16, m![ScoreTestRows32, Padded]>::from_vec(vec![
                    sentinel;
                    ScoreTestRows32::SIZE * Padded::SIZE
                ])
                .to_hbm::<Chip, m![ScoreTestRows32, Padded]>(&mut device.pdma)
                .await
                .unwrap()
                .into_buffer();
                let (mut output, buffer) = Scores::new(buffer, selection.len()).unwrap();
                macro_rules! read_tile {
                    ($rows:ty) => {
                        launch(
                            read_selected_score_tile,
                            (
                                &mut device,
                                &head,
                                &selected,
                                &input_rows,
                                &mut output,
                                PhantomData::<$rows>,
                            ),
                        )
                        .await
                        .unwrap()
                    };
                }
                match selection.len() {
                    5 => read_tile!(ScoreTestRows8),
                    9 => read_tile!(ScoreTestRows16),
                    17 => read_tile!(ScoreTestRows32),
                    _ => unreachable!(),
                }
                assert_eq!(output.blocks.len(), capacity_rows / 8);
                let mut reserved = vec![0; buffer.size()];
                buffer
                    .to_host(&mut device.pdma)
                    .output(&mut reserved[..])
                    .await
                    .unwrap();
                assert!(
                    reserved[capacity_rows * Padded::SIZE * 2..]
                        .chunks_exact(2)
                        .all(
                            |bytes| bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]]))
                                == sentinel
                        ),
                    "score tiles preserve storage outside their padded capacity"
                );
                let (buffer, live_rows) = output.finish_after_launch(buffer).unwrap();
                assert_eq!(live_rows, selection.len());
                let mut first_read = vec![0; buffer.size()];
                buffer
                    .to_host(&mut device.pdma)
                    .output(&mut first_read[..])
                    .await
                    .unwrap();
                let mut repeated_read = vec![0; buffer.size()];
                buffer
                    .to_host(&mut device.pdma)
                    .output(&mut repeated_read[..])
                    .await
                    .unwrap();
                assert_eq!(
                    first_read, repeated_read,
                    "repeated padded-vocabulary readback"
                );

                let dense: Vec<bf16> = first_read
                    .chunks_exact(2)
                    .map(|bytes| bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])))
                    .collect();
                for (slot, &row) in selection.iter().enumerate() {
                    let scores = &dense[slot * Padded::SIZE..(slot + 1) * Padded::SIZE];
                    for token in 0..LIVE {
                        let dot = match row % 4 {
                            0 if token == 1000 + row => 1.0,
                            1 if token == FIRST || token == SECOND => 1.0,
                            2 if token == TIED || token == LATER => 1.0,
                            3 if token == SECOND => 1.0,
                            _ => 0.0,
                        };
                        let bias = match token {
                            FIRST => 0.001,
                            SECOND => 0.002,
                            _ => 0.0,
                        };
                        assert_eq!(
                            scores[token],
                            bf16::from_f32(dot + bias),
                            "slot {slot}, source row {row}, token {token}",
                        );
                    }

                    let dense_token = scores[..LIVE]
                        .iter()
                        .enumerate()
                        .fold((0, f32::NEG_INFINITY), |best, (token, score)| {
                            if score.to_f32() > best.1 {
                                (token, score.to_f32())
                            } else {
                                best
                            }
                        })
                        .0;
                    let expected_dense = if row % 4 == 1 { FIRST } else { token(row) };
                    assert_eq!(dense_token, expected_dense, "dense row {row}");
                    assert_eq!(tokens[slot] as usize, token(row), "FP32 greedy row {row}");
                }
            }
        }
    }

    /// The model-width score readout gathers a nonzero source row, projects it into an owned tile,
    /// then publishes the tile through the dynamic live-row buffer. Check each boundary against a
    /// sparse FP32-dot/BF16 oracle at both Qwen hidden widths and the production padded vocabulary.
    #[tokio::test(flavor = "current_thread")]
    async fn dynamic_logits_match_owned_projection_at_qwen_widths() {
        let _lease = DEVICE.lock().await;
        dynamic_logits_match_owned_projection::<Hidden1024>().await;
        dynamic_logits_match_owned_projection::<Hidden>().await;
    }

    async fn dynamic_logits_match_owned_projection<Width: AxisName>() {
        const SOURCE_ROW: usize = 17;
        const WINNER: usize = 576;
        const OTHER: usize = 140_032;

        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let mut weights = vec![bf16::from_f32(0.0); Padded::SIZE * Width::SIZE];
        weights[WINNER * Width::SIZE] = bf16::from_f32(5.0);
        weights[OTHER * Width::SIZE + 1] = bf16::from_f32(0.5);
        let weight = HostTensor::<bf16, m![Padded, Width]>::from_vec(weights)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let bias = HostTensor::<f32, m![Padded]>::from_vec(
            (0..Padded::SIZE)
                .map(|token| {
                    if token < LIVE {
                        0.0
                    } else {
                        lowest_padded_score()
                    }
                })
                .collect::<Vec<_>>(),
        )
        .to_hbm::<Chip, m![Padded]>(&mut device.pdma)
        .await
        .unwrap();
        let ranks =
            Argmax::<Padded>::load(&mut Context::new(&mut device), &Checkpoint::default()).unwrap();
        let ranks = Load::load(&mut Context::new(None), &ranks).unwrap();
        let head: WidthHead<'_, Width> = Greedy::new(Affine::new(&weight, &bias), ranks);

        let mut hidden = vec![bf16::from_f32(0.0); Capacity::SIZE * Width::SIZE];
        hidden[SOURCE_ROW * Width::SIZE] = bf16::from_f32(1.0);
        hidden[SOURCE_ROW * Width::SIZE + 1] = bf16::from_f32(2.0);
        let hidden = HostTensor::<bf16, Blocked<Width, Capacity>>::from_vec(blocked(
            &hidden,
            Width::SIZE,
            16,
        ))
        .to_hbm::<Chip, Blocked<Width, Capacity>>(&mut device.pdma)
        .await
        .unwrap();
        let mut offsets = vec![0; Capacity::SIZE];
        offsets[0] = i32::try_from(SOURCE_ROW * 32).unwrap();
        let selected = Selected {
            live: HostTensor::<i32, m![1]>::from_vec([1])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            rows: HostTensor::<i32, m![Capacity]>::from_vec(offsets)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        };

        let owned = launch(
            project_selected_scores,
            (&mut device, &head, &selected, &hidden),
        )
        .await
        .unwrap()
        .to_host::<m![ProjectionRows, Padded]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

        let buffer = HostTensor::<bf16, m![ProjectionRows, Padded]>::from_vec(vec![
            bf16::from_f32(-1000.0);
            ProjectionRows::SIZE * Padded::SIZE
        ])
        .to_hbm::<Chip, m![ProjectionRows, Padded]>(&mut device.pdma)
        .await
        .unwrap()
        .into_buffer();
        let (mut output, buffer) = Scores::new(buffer, 1).unwrap();
        for _ in 0..2 {
            launch(
                read_selected_score_tile,
                (
                    &mut device,
                    &head,
                    &selected,
                    &hidden,
                    &mut output,
                    PhantomData::<ProjectionRows>,
                ),
            )
            .await
            .unwrap();
        }
        let (buffer, live_rows) = output.finish_after_launch(buffer).unwrap();
        assert_eq!(live_rows, 1);
        let scores = HbmTensor::<bf16, Chip, m![LiveScoreRows, Padded]>::try_from(buffer)
            .unwrap()
            .to_host::<m![LiveScoreRows, Padded]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        for token in 0..Padded::SIZE {
            let expected = match token {
                WINNER => bf16::from_f32(5.0),
                OTHER => bf16::from_f32(1.0),
                token if token < LIVE => bf16::from_f32(0.0),
                _ => bf16::from_f32(lowest_padded_score()),
            };
            assert_eq!(
                owned[token],
                expected,
                "owned width {}, token {token}",
                Width::SIZE
            );
            assert_eq!(
                scores[token],
                owned[token],
                "dynamic width {}, token {token}",
                Width::SIZE
            );
        }
        let dense = scores[..LIVE]
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.to_f32().total_cmp(&right.1.to_f32()))
            .map(|(token, _)| token);
        assert_eq!(dense, Some(WINNER), "dense argmax at width {}", Width::SIZE);
    }
    #[device(chip = 1)]
    fn selected_normalized(
        device: &mut Device,
        head: &Head<'_>,
        norm: &RmsNorm<Hidden>,
        selected: &Selected<Capacity>,
        input: &Place,
    ) -> Tokens {
        let mut tokens = Tokens::new();
        head.read_into(device, input, selected, &mut tokens, norm);
        tokens
    }

    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_large_selected_tile_and_tail() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        // Nonuniform gain changes the winner once, and again if applied twice.
        let gains = [2.0_f32, 1.0];
        let pair = |row: usize| [1.0_f32, [1.5, 3.0, 0.5, 4.0][row % 4]];
        let mut input = vec![bf16::from_f32(0.0); Capacity::SIZE * Hidden::SIZE];
        for row in 0..Capacity::SIZE {
            for (feature, value) in pair(row).into_iter().enumerate() {
                input[row * Hidden::SIZE + feature] = bf16::from_f32(value);
            }
        }
        let input = HostTensor::<bf16, Blocked<Hidden, Capacity>>::from_vec(blocked(
            &input,
            Hidden::SIZE,
            16,
        ))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut weights = vec![bf16::from_f32(0.0); Padded::SIZE * Hidden::SIZE];
        weights[FIRST * Hidden::SIZE] = bf16::from_f32(1.0);
        weights[SECOND * Hidden::SIZE + 1] = bf16::from_f32(1.0);
        let weights = HostTensor::<bf16, m![Padded, Hidden]>::from_vec(weights)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        // A constant competing logit makes the RMS divisor observable to argmax.
        let mut bias = vec![f32::MIN; Padded::SIZE];
        bias[FIRST] = 0.0;
        bias[SECOND] = 0.0;
        bias[TIED] = 55.0;
        let bias = HostTensor::<f32, m![Padded]>::from_vec(bias)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let ranks =
            Argmax::<Padded>::load(&mut Context::new(&mut device), &Checkpoint::default()).unwrap();
        let argmax = Load::load(&mut Context::new(None), &ranks).unwrap();
        let head: Head<'_> = Greedy::new(Affine::new(&weights, &bias), argmax);
        let mut gain = vec![bf16::from_f32(1.0); Hidden::SIZE];
        gain[0] = bf16::from_f32(gains[0]);
        let norm = RmsNorm::new(Weight::new(
            HostTensor::<bf16, m![Hidden]>::from_vec(gain)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        ));
        let oracle = |row: usize, times: usize| {
            let mut values = pair(row);
            for _ in 0..times {
                let inv = (values.iter().map(|v| v * v).sum::<f32>() / Hidden::SIZE as f32 + 1e-6)
                    .sqrt()
                    .recip();
                for i in 0..2 {
                    values[i] = bf16::from_f32(values[i] * inv * gains[i]).to_f32();
                }
            }
            [(FIRST, values[0]), (SECOND, values[1]), (TIED, 55.0)]
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0 as i32
        };
        assert!((0..4).any(|row| oracle(row, 1) != oracle(row, 0)));
        assert!((0..4).any(|row| oracle(row, 1) != oracle(row, 2)));
        // Shuffled rows span both hidden-storage halves, including their exact boundary.
        let chosen: Vec<_> = [511, 512]
            .into_iter()
            .chain((0..127).map(|i| (i * 37 + 11) % 1024))
            .collect();
        for count in [129] {
            let mut offsets = vec![0_i32; Capacity::SIZE];
            for (at, &row) in chosen[..count].iter().enumerate() {
                offsets[at] = row as i32 * 32;
            }
            let selected = Selected {
                live: HostTensor::<i32, m![1]>::from_vec([count as i32])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                rows: HostTensor::<i32, m![Capacity]>::from_vec(offsets)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            };
            let normalized_tokens = launch(
                selected_normalized,
                (&mut device, &head, &norm, &selected, &input),
            )
            .await
            .unwrap()
            .to_host::<m![Capacity]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            for (at, &row) in chosen[..count].iter().enumerate() {
                assert_eq!(
                    normalized_tokens[at],
                    oracle(row, 1),
                    "normalized count={count} slot={at} row={row}"
                );
            }
        }
    }
}
