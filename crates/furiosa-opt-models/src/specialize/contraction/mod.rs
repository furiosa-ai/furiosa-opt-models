//! Hardware legality and derivation rules for linear contraction tilings.
//!
//! - Listed mappings live in `generated` and are checked at compile time against hardware rules.
//! - Any shape absent from the generated table falls back to [`widest`] or [`derived`].

mod generated;

use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping, Transfer,
};

/// How a projection's input rows reach the slices that hold its contraction parts, and how the
/// parts' partial sums meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Routing {
    /// Every slice holds every row.
    Replicated,
    /// Rows stream to the slices transposed, a packet a slice.
    Transposed,
    /// Rows pass around the slices in a ring.
    Ring,
    /// Each part's slice holds that part of the rows.
    Chunk,
}

impl Routing {
    pub(crate) const fn transfer(self) -> Transfer {
        match self {
            Self::Replicated => Transfer::Tdma,
            Self::Transposed | Self::Ring | Self::Chunk => Transfer::Switch,
        }
    }
}

/// A slice's data memory is sixteen pages of 32 KiB.
const PAGE: usize = 32 * 1024;

/// Data memory a resident BF16 slab and its E4M3 copy (three bytes a coefficient) may take: a
/// policy, the widest measured tiling's eleven pages, leaving five to staged rows and results.
const RESIDENT: usize = 11 * PAGE;

/// Row lanes one contraction pass stages beside the slab, at most a vector packet's eight.
const LANES: usize = 8;

/// Inputs a derived part holds a multiple of where widths allow, so its E2M1 block scales, an E4M3
/// byte per 16 inputs, fill whole eight-byte data memory writes for every weight form.
const SCALED: usize = 16 * 8;

/// Rows of an HBM envelope one staging is written beside a resident weight slab: with the widest
/// slab of [`tiling`] its staged copy still fits a slice's data memory.
pub(crate) const BAND: usize = 64;

/// Data memory a slice gives a row tile's weight slab, in bytes.
pub(crate) const SLAB: usize = 301_056;

/// Bytes of a BF16 weight or row element, which a projection over rows stages.
const BF16: usize = 2;

/// Data memory a derived row tile's weight slab takes at most: a quarter of a slice's, so the
/// slab and its staged rows hold less than half of it and a second live layer fits beside them.
const DERIVED_SLAB: usize = 4 * PAGE;

/// BF16 elements one register fill holds a slice: one bank, so the next fill takes the other.
const REGISTER: usize = 16_384;

/// A shape `input` by `output` and its listed contraction tiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Contraction {
    input: usize,
    output: usize,
    parts: usize,
    blocks: usize,
    passes: usize,
    routing: Routing,
}

impl Contraction {
    const fn new(
        (input, output): (usize, usize),
        (parts, blocks, passes): (usize, usize, usize),
        routing: Routing,
    ) -> Self {
        Self {
            input,
            output,
            parts,
            blocks,
            passes,
            routing,
        }
    }
}

/// A projection over rows in HBM and its register-resident row tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowTile {
    input: usize,
    output: usize,
    half: usize,
    parts: usize,
    kept: usize,
    passes: usize,
}

impl RowTile {
    const fn new(
        (input, output): (usize, usize),
        half: usize,
        (parts, kept, passes): (usize, usize, usize),
    ) -> Self {
        Self {
            input,
            output,
            half,
            parts,
            kept,
            passes,
        }
    }
}

// Reject any illegal or duplicate entry in the editable generated table at compile time.
const _: () = {
    let mut at = 0;
    while at < generated::CONTRACTIONS.len() {
        let entry = generated::CONTRACTIONS[at];
        assert!(
            entry.parts > 0
                && entry.blocks > 0
                && entry.passes > 0
                && entry.input.is_multiple_of(entry.parts)
                && entry.output.is_multiple_of(2 * entry.passes * entry.blocks),
            "generated contraction entry must divide input and output cleanly",
        );
        assert!(
            legal(
                entry.input,
                entry.output,
                (
                    entry.input / entry.parts,
                    entry.output / (2 * entry.passes * entry.blocks),
                    entry.passes,
                ),
            ),
            "generated contraction entry must satisfy hardware legality",
        );
        assert!(
            mapping(entry.input, entry.output).is_legal(),
            "generated contraction entry must lower to a legal Mapping",
        );
        let mut prev = 0;
        while prev < at {
            let other = generated::CONTRACTIONS[prev];
            assert!(
                other.input != entry.input || other.output != entry.output,
                "generated contraction entries must have unique (input, output) keys",
            );
            prev += 1;
        }
        at += 1;
    }

    let mut at = 0;
    while at < generated::ROW_TILES.len() {
        let entry = generated::ROW_TILES[at];
        let _ = RowConfig::from_parts(entry);
        assert!(
            row_mapping(entry.input, entry.output, 2 * entry.half).is_legal(),
            "generated row tile entry must lower to a legal Mapping",
        );
        let mut prev = 0;
        while prev < at {
            let other = generated::ROW_TILES[prev];
            assert!(
                other.input != entry.input
                    || other.output != entry.output
                    || other.half != entry.half,
                "generated row tile entries must have unique (input, output, half) keys",
            );
            prev += 1;
        }
        at += 1;
    }
};

/// The `(chunk, block, passes, routing)` of `(input, output)`: a listed shape's entry, else the
/// widest legal replicated tiling of fewest passes, preferring parts of whole E2M1 scale blocks.
pub(crate) const fn tiling(input: usize, output: usize) -> (usize, usize, usize, Routing) {
    let mut at = 0;
    while at < generated::CONTRACTIONS.len() {
        let entry = generated::CONTRACTIONS[at];
        if entry.input == input && entry.output == output {
            return (
                input / entry.parts,
                output / (2 * entry.passes * entry.blocks),
                entry.passes,
                entry.routing,
            );
        }
        at += 1;
    }
    let mut unit = SCALED;
    loop {
        let mut passes = 1;
        while passes <= output / 8 {
            if let Some(choice) = widest(input, output, passes, unit) {
                return choice;
            }
            passes += 1;
        }
        assert!(
            unit != 1,
            "no contraction tiling fits these projection widths"
        );
        unit = 1;
    }
}

pub(crate) const fn mapping(input: usize, output: usize) -> Mapping {
    let (chunk, block, passes, _) = tiling(input, output);
    let blocks = output / (2 * passes * block);
    let top = odd(blocks);
    let slices = (blocks / top) * (input / chunk) * top.next_power_of_two();
    let depth = if cheap(chunk, block) { 2 } else { 1 };
    Mapping {
        memory: MemoryLevel::Dm,
        chip: 1,
        cluster: 2,
        pe: 4,
        slice_factor: slices.div_ceil(4) as u8,
        sequence: SequenceMapping {
            tile_rows: BAND as u16,
            depth,
        },
        sram_pages: (3 * block * chunk).div_ceil(PAGE) as u8,
    }
}

pub(crate) const fn row_mapping(input: usize, output: usize, rows: usize) -> Mapping {
    let half = half(rows);
    let config = RowConfig::new(input, output, rows);
    let chunk = input / config.parts;
    let outputs = config.outputs_for_half(half);
    Mapping {
        memory: MemoryLevel::Dm,
        chip: 1,
        cluster: 2,
        pe: 4,
        slice_factor: (super::SLICES / 4) as u8,
        sequence: SequenceMapping {
            tile_rows: (2 * half) as u16,
            depth: 2,
        },
        sram_pages: (outputs * chunk * BF16).div_ceil(PAGE) as u8,
    }
}

pub(crate) const fn method(quantization: Quantization) -> Method {
    Method {
        engine: Engine::Main,
        quantization,
    }
}

/// The legal replicated tiling of `passes` slabs, parts a multiple of `unit` inputs, with the most
/// active slices, then cheap row staging, then fewest parts; none if no tiling is legal.
const fn widest(
    input: usize,
    output: usize,
    passes: usize,
    unit: usize,
) -> Option<(usize, usize, usize, Routing)> {
    if !output.is_multiple_of(2 * passes) {
        return None;
    }
    let half = output / (2 * passes);
    let mut best = None;
    let mut rank = (0, false);
    let mut parts = 1;
    while parts <= super::SLICES {
        let mut blocks = 1;
        while parts * blocks <= super::SLICES {
            // A slab index shares its digit with the top, so several passes leave it one.
            let mut top = 1;
            while top <= if passes == 1 { super::SLICES - 1 } else { 1 } {
                if input.is_multiple_of(parts) && half.is_multiple_of(blocks * top) {
                    let (chunk, block) = (input / parts, half / (blocks * top));
                    let active = parts * blocks * top;
                    let cheap = cheap(chunk, block);
                    if (active > rank.0 || (active == rank.0 && cheap && !rank.1))
                        && chunk.is_multiple_of(unit)
                        && legal(input, output, (chunk, block, passes))
                    {
                        rank = (active, cheap);
                        best = Some((chunk, block, passes, Routing::Replicated));
                    }
                }
                top += 2;
            }
            blocks *= 2;
        }
        parts *= 2;
    }
    best
}

/// Whether a part's eight-lane fill ping-pongs in half the tensor registers and a band of staged
/// rows fits the data memory beside the slab.
const fn cheap(chunk: usize, block: usize) -> bool {
    2 * LANES * chunk * 2 <= super::TRF && 2 * BAND * chunk + 3 * block * chunk <= 16 * PAGE
}

/// Whether `(chunk, block, passes)` partitions `input` by `output` into the slice layout and fits a
/// slice's tensor registers and data memory.
pub(crate) const fn legal(
    input: usize,
    output: usize,
    (chunk, block, passes): (usize, usize, usize),
) -> bool {
    if chunk == 0
        || block == 0
        || !chunk.is_multiple_of(32)
        || !input.is_multiple_of(chunk)
        || !block.is_multiple_of(4)
        || !output.is_multiple_of(2 * passes * block)
    {
        return false;
    }
    let top = odd(output / (2 * passes * block));
    let slices = output / (2 * passes * block * top) * (input / chunk) * top.next_power_of_two();
    (top == 1 || passes == 1)
        && super::SLICES.is_multiple_of(slices)
        && LANES * chunk * 2 <= super::TRF
        && 3 * block * chunk <= RESIDENT
}

/// The odd factor of `value`: the blocks of a pass and cluster the top output digit carves.
pub(crate) const fn odd(value: usize) -> usize {
    value >> value.trailing_zeros()
}

/// Rows of `rows`, each `inputs` BF16 inputs, one contraction pass carries: all while at most 32
/// fit the tensor registers beside the weight, else the most whole lane groups of `lanes`, at most
/// 32 rows, that divide them and fit, since each pass fetches the whole weight slab once.
pub(crate) const fn batch(rows: usize, inputs: usize, lanes: usize) -> usize {
    if rows <= 32 && rows * inputs * 2 <= super::TRF {
        return rows;
    }
    let mut batch = 32 / lanes * lanes;
    while batch > lanes && !(rows.is_multiple_of(batch) && batch * inputs * 2 <= super::TRF) {
        batch -= lanes;
    }
    batch
}

/// Output rows of a block of `block` rows one restoration scales: a power of two dividing the
/// block, at most 64, so their FP32 scales take at most 2 KiB of the VRF.
pub(crate) const fn restored(block: usize) -> usize {
    let mut rows = 64;
    while !block.is_multiple_of(rows) {
        rows /= 2;
    }
    rows
}

/// Input parts a block-scaled row splits into across slices: the fewest, at least two, whose
/// eight rows' BF16 parts fill at most a slice's tensor registers.
pub(crate) const fn parts(input: usize) -> usize {
    let mut parts = 2;
    while 8 * 2 * (input / parts) > super::TRF {
        parts *= 2;
    }
    parts
}

/// Output rows a slice restores in one pass of a block-scaled projection: the most, up to twelve,
/// dividing its `owned` rows whose block scales over a `part`-input part fill at most the VRF.
pub(crate) const fn height(owned: usize, part: usize) -> usize {
    let mut rows = 12;
    while !owned.is_multiple_of(rows) || rows * part / 16 * 4 > super::VRF {
        rows -= 1;
    }
    rows
}

/// Output rows of every block one summed NVFP4 pass covers: the transpose to the output packet
/// takes at most four, and a commit packet at least eight bytes.
pub(crate) const SUMMED: usize = 4;

/// Input parts a summed NVFP4 row splits into across slices: the fewest, a power of two, whose
/// FP32 block scales over a pass's [`SUMMED`] rows take at most half a slice's VRF, the budget the
/// kernel was validated at; each part holds whole [`SCALED`] runs of inputs.
pub(crate) const fn summed_parts(input: usize) -> usize {
    let mut parts = 1;
    while SUMMED * (input / parts) / 16 * 4 > super::VRF / 2 {
        parts *= 2;
    }
    assert!(
        input.is_multiple_of(parts * SCALED),
        "a summed part holds whole runs of block scales"
    );
    parts
}

/// Blocks of output rows each cluster of a summed NVFP4 projection keeps, every block's parts in
/// slices of their own: the most, a power of two, that hold whole passes of rows, while a slice's
/// block scales fit [`RESIDENT`].
pub(crate) const fn summed_blocks(input: usize, output: usize) -> usize {
    let parts = summed_parts(input);
    let mut blocks = super::SLICES / parts;
    while blocks > 0 && !output.is_multiple_of(2 * blocks * SUMMED) {
        blocks /= 2;
    }
    assert!(blocks > 0, "no summed tiling fits this projection");
    assert!(
        output / 2 / blocks * (input / parts) / 16 <= RESIDENT,
        "a slice's summed block scales fit its data memory"
    );
    blocks
}

/// Rows a cluster holds of a row tile's block: 128 when the rows come in blocks of 256, else 64.
pub(crate) const fn half(rows: usize) -> usize {
    if rows.is_multiple_of(256) {
        128
    } else {
        assert!(rows.is_multiple_of(128), "rows come in blocks of 128");
        64
    }
}

/// The row tile `(parts, kept, passes)` of `(input, output)` at `half` rows a cluster: a listed
/// shape's entry, else [`derived`]'s.
pub(crate) const fn row_tile(input: usize, output: usize, half: usize) -> (usize, usize, usize) {
    let mut at = 0;
    while at < generated::ROW_TILES.len() {
        let entry = generated::ROW_TILES[at];
        if entry.input == input && entry.output == output && entry.half == half {
            return (entry.parts, entry.kept, entry.passes);
        }
        at += 1;
    }
    derived(input, output, half)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowConfig {
    /// K groups: the slices whose partials one inter-slice reduction sums.
    pub(crate) parts: usize,
    /// Outputs one slice holds after the reduction, for each of its rows.
    pub(crate) kept: usize,
    pub(crate) passes: usize,
}

/// The row tile of `(input, output)` at a cluster's rows of `rows`, checked against the register,
/// slab and slice geometry so a tile that cannot hold fails to compile.
impl RowConfig {
    pub(crate) const fn new(input: usize, output: usize, rows: usize) -> Self {
        let half = half(rows);
        let (parts, kept, passes) = row_tile(input, output, half);
        Self::from_parts(RowTile::new((input, output), half, (parts, kept, passes)))
    }

    const fn from_parts(tile: RowTile) -> Self {
        assert!(tile.half > 0 && tile.half.is_multiple_of(8));
        assert!(
            tile.parts > 0
                && tile.passes > 0
                && tile.parts.is_multiple_of(tile.half / 8)
                && super::SLICES.is_multiple_of(tile.parts)
        );
        let tiling = Self {
            parts: tile.parts,
            kept: tile.kept,
            passes: tile.passes,
        };
        let chunk = tile.input / tile.parts;
        let outputs = tiling.outputs_for_half(tile.half);
        assert!(tile.input.is_multiple_of(tile.parts) && chunk.is_multiple_of(4));
        assert!(tile.half * chunk <= REGISTER);
        assert!(tile.kept.is_multiple_of(8) && outputs * chunk * BF16 <= SLAB);
        assert!(super::SLICES / tile.parts * outputs * tile.passes == tile.output);
        tiling
    }

    /// Outputs a slice computes in a pass: the reduction spreads them over its K groups, kept a
    /// slice.
    pub(crate) const fn outputs(self, rows: usize) -> usize {
        self.outputs_for_half(half(rows))
    }

    const fn outputs_for_half(self, half: usize) -> usize {
        self.parts / (half / 8) * self.kept
    }
}

/// The row tile of the fewest weight passes, then the fewest K groups, whose slab fits
/// [`DERIVED_SLAB`]: a K group's rows of a block fill one of the two TRF banks, and each slice's
/// outputs are whole groups of eight kept outputs over the K groups the reduction spreads them on.
const fn derived(input: usize, output: usize, half: usize) -> (usize, usize, usize) {
    let mut passes = 1;
    while passes <= output {
        let mut parts = half / 8;
        while parts <= super::SLICES {
            let chunk = input / parts;
            let groups = parts / (half / 8);
            if input.is_multiple_of(parts)
                && chunk.is_multiple_of(4)
                && half * chunk * BF16 <= super::TRF / 2
                && output.is_multiple_of(super::SLICES / parts * passes)
            {
                let outputs = output / (super::SLICES / parts * passes);
                if outputs.is_multiple_of(8 * groups) && outputs * chunk * BF16 <= DERIVED_SLAB {
                    return (parts, outputs / groups, passes);
                }
            }
            parts *= 2;
        }
        passes += 1;
    }
    panic!("no row tile fits this projection")
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// Every generated contraction entry is legal, unique, and returned verbatim by `tiling`.
    #[test]
    fn generated_contractions_are_legal_unique_and_selected() {
        let mut seen = HashSet::new();
        for entry in generated::CONTRACTIONS {
            assert!(
                seen.insert((entry.input, entry.output)),
                "duplicate contraction shape ({}, {})",
                entry.input,
                entry.output,
            );
            let expected = (
                entry.input / entry.parts,
                entry.output / (2 * entry.passes * entry.blocks),
                entry.passes,
                entry.routing,
            );
            assert!(legal(
                entry.input,
                entry.output,
                (expected.0, expected.1, expected.2),
            ));
            assert_eq!(tiling(entry.input, entry.output), expected);
        }
        assert_eq!(generated::CONTRACTIONS.len(), 43);
    }

    /// Every generated row-tile entry satisfies `RowConfig`, is unique, and is selected by
    /// `row_tile`.
    #[test]
    fn generated_row_tiles_are_legal_unique_and_selected() {
        let mut seen = HashSet::new();
        for entry in generated::ROW_TILES {
            assert!(
                seen.insert((entry.input, entry.output, entry.half)),
                "duplicate row-tile shape ({}, {}, {})",
                entry.input,
                entry.output,
                entry.half,
            );
            let config = RowConfig::from_parts(*entry);
            assert_eq!(
                (config.parts, config.kept, config.passes),
                (entry.parts, entry.kept, entry.passes),
            );
            assert_eq!(
                row_tile(entry.input, entry.output, entry.half),
                (entry.parts, entry.kept, entry.passes),
            );
        }
        assert_eq!(generated::ROW_TILES.len(), 22);
    }

    /// Unlisted contraction shapes fall back to the widest legal replicated tiling.
    #[test]
    fn unlisted_shape_falls_back_to_widest_contraction() {
        for (input, output) in [(512, 512), (1024, 2048), (768, 3072)] {
            assert!(
                generated::CONTRACTIONS
                    .iter()
                    .all(|entry| (entry.input, entry.output) != (input, output)),
            );
            let (chunk, block, passes, routing) = tiling(input, output);
            assert_eq!(routing, Routing::Replicated);
            assert!(legal(input, output, (chunk, block, passes)));
            let expected = widest(input, output, passes, SCALED)
                .or_else(|| widest(input, output, passes, 1))
                .expect("unlisted shape has a widest legal tiling");
            assert_eq!((chunk, block, passes, routing), expected);
        }
    }

    /// Unlisted row-tile shapes fall back to `derived` and satisfy `RowConfig`.
    #[test]
    fn unlisted_shape_falls_back_to_derived_row_tile() {
        for (input, output, half) in [(1024, 1024, 128), (4096, 4096, 64), (2048, 4096, 128)] {
            assert!(generated::ROW_TILES.iter().all(|entry| (
                entry.input,
                entry.output,
                entry.half
            ) != (input, output, half)),);
            let (parts, kept, passes) = row_tile(input, output, half);
            assert_eq!((parts, kept, passes), derived(input, output, half));
            let config =
                RowConfig::from_parts(RowTile::new((input, output), half, (parts, kept, passes)));
            assert_eq!(
                (config.parts, config.kept, config.passes),
                (parts, kept, passes)
            );
        }
    }

    /// Routing maps each contraction staging mode to its hardware transfer path.
    #[test]
    fn routing_maps_to_hardware_transfer() {
        assert_eq!(Routing::Replicated.transfer(), Transfer::Tdma);
        assert_eq!(Routing::Transposed.transfer(), Transfer::Switch);
        assert_eq!(Routing::Ring.transfer(), Transfer::Switch);
        assert_eq!(Routing::Chunk.transfer(), Transfer::Switch);
    }

    /// Every generated contraction and row tile lowers to a legal `Mapping` and main-engine `Method`.
    #[test]
    fn generated_tables_lower_to_legal_mappings_and_methods() {
        for entry in generated::CONTRACTIONS {
            let map = mapping(entry.input, entry.output);
            assert!(map.is_legal());
            assert_eq!(map.memory, MemoryLevel::Dm);
            assert_eq!((map.chip, map.cluster, map.pe), (1, 2, 4));
            assert_eq!(map.sequence.tile_rows, BAND as u16);
        }

        for entry in generated::ROW_TILES {
            let map = row_mapping(entry.input, entry.output, 2 * entry.half);
            assert!(map.is_legal());
            assert_eq!(map.memory, MemoryLevel::Dm);
            assert_eq!(
                (map.chip, map.cluster, map.pe, map.slice_factor),
                (1, 2, 4, 64)
            );
            assert_eq!(map.sequence.tile_rows, (2 * entry.half) as u16);
            assert_eq!(map.sequence.depth, 2);
        }

        for quantization in Quantization::ALL {
            assert_eq!(
                method(quantization),
                Method {
                    engine: Engine::Main,
                    quantization,
                }
            );
        }
    }
}
