//! The tilings a linear's contraction runs with: the listed tiling of a shape that has one, and
//! for any other the widest legal one; the contraction derives its geometry from them.

/// How a projection's input rows reach the slices that hold its contraction parts, and how the
/// parts' partial sums meet.
#[derive(Clone, Copy, Debug, PartialEq)]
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

use Routing::*;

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

/// Rows of an HBM envelope one staging is written beside a resident weight slab: beside a slab
/// [`tiling`] restores, its staged copy fits a slice's data memory if any pass count [`holds`] it.
pub(crate) const BAND: usize = 64;

/// Inputs a ring of the slices carries: a row's sixteen-input packets, one a slice.
const RING: usize = 16 * super::SLICES;

/// Data memory a derived tiling's working set takes at most: fifteen pages, since the allocator
/// leaves part of a page between them unused (measured: 469 KiB of them fit, 484 KiB do not).
const WORKING: usize = 15 * PAGE;

/// Bytes of an output row's FP32 scale, one in an eight-lane packet.
const SCALE: usize = 8 * 4;

/// Data memory a slice gives a row tile's weight slab, in bytes.
const SLAB: usize = 301_056;

/// Bytes of a BF16 weight or row element, which a projection over rows stages.
const BF16: usize = 2;

/// Data memory a derived row tile's weight slab takes at most: a quarter of a slice's, so the
/// slab and its staged rows hold less than half of it and a second live layer fits beside them.
const DERIVED_SLAB: usize = 4 * PAGE;

/// A shape `input` by `output`, the tiling listed for it, and how long a BF16 projection of `rows`
/// rows took on RNGD with that tiling and with the derived one.
#[expect(
    dead_code,
    reason = "no rule reads the timing yet; it is a cost model's evidence"
)]
struct Measured {
    input: usize,
    output: usize,
    /// Input parts, each of `input / parts` inputs.
    parts: usize,
    /// Output blocks of a pass and cluster, each of `output / (2 · passes · blocks)` outputs.
    blocks: usize,
    /// Weight slabs loaded one after another.
    passes: usize,
    routing: Routing,
    rows: usize,
    /// Microseconds with the listed tiling; none where it fails to compile at these rows.
    listed: Option<u32>,
    /// Microseconds with the derived tiling; none where the listed one was not timed.
    derived: Option<u32>,
}

/// The listed tilings, each kept where it beats the derived one by over 1% or was not timed.
///
/// TODO: replace them by a cost-model rule (row replication bytes, slab loads, routing)
/// calibrated on their times, and delete the entries it matches within 1%.
const MEASURED: [Measured; 43] = [
    // Replicated
    Measured {
        input: 512,
        output: 10752,
        parts: 1,
        blocks: 64,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(101),
        derived: Some(105),
    },
    Measured {
        input: 1024,
        output: 6144,
        parts: 4,
        blocks: 32,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(79),
        derived: Some(161),
    },
    Measured {
        input: 1152,
        output: 1152,
        parts: 4,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(64),
        derived: Some(140),
    },
    Measured {
        input: 1152,
        output: 3456,
        parts: 4,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(96),
        derived: Some(154),
    },
    Measured {
        input: 1152,
        output: 4608,
        parts: 4,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(78),
        derived: Some(164),
    },
    Measured {
        input: 2048,
        output: 12288,
        parts: 8,
        blocks: 32,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(158),
        derived: Some(285),
    },
    Measured {
        input: 2560,
        output: 19456,
        parts: 8,
        blocks: 32,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(279),
        derived: Some(319),
    },
    Measured {
        input: 2688,
        output: 10752,
        parts: 4,
        blocks: 64,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(277),
        derived: Some(351),
    },
    Measured {
        input: 2688,
        output: 24192,
        parts: 4,
        blocks: 16,
        passes: 7,
        routing: Replicated,
        rows: 8,
        listed: Some(437),
        derived: Some(615),
    },
    Measured {
        input: 3072,
        output: 1024,
        parts: 4,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(49),
        derived: Some(160),
    },
    Measured {
        input: 4096,
        output: 24576,
        parts: 32,
        blocks: 8,
        passes: 4,
        routing: Replicated,
        rows: 8,
        listed: Some(410),
        derived: Some(438),
    },
    Measured {
        input: 4096,
        output: 32768,
        parts: 32,
        blocks: 4,
        passes: 8,
        routing: Replicated,
        rows: 8,
        listed: Some(585),
        derived: Some(627),
    },
    Measured {
        input: 4608,
        output: 1152,
        parts: 8,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(100),
        derived: Some(157),
    },
    Measured {
        input: 5120,
        output: 1024,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(77),
        derived: Some(146),
    },
    Measured {
        input: 5120,
        output: 4096,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(173),
        derived: Some(207),
    },
    Measured {
        input: 5120,
        output: 10240,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(279),
        derived: Some(299),
    },
    Measured {
        input: 5120,
        output: 51200,
        parts: 8,
        blocks: 32,
        passes: 10,
        routing: Replicated,
        rows: 8,
        listed: None,
        derived: None,
    },
    Measured {
        input: 5376,
        output: 64,
        parts: 8,
        blocks: 8,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(38),
        derived: Some(42),
    },
    Measured {
        input: 5376,
        output: 192,
        parts: 8,
        blocks: 8,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(45),
        derived: Some(106),
    },
    Measured {
        input: 5376,
        output: 2048,
        parts: 8,
        blocks: 32,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(158),
        derived: Some(277),
    },
    Measured {
        input: 5376,
        output: 4096,
        parts: 8,
        blocks: 32,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(228),
        derived: Some(309),
    },
    Measured {
        input: 5376,
        output: 8192,
        parts: 8,
        blocks: 32,
        passes: 2,
        routing: Replicated,
        rows: 8,
        listed: Some(318),
        derived: Some(365),
    },
    Measured {
        input: 6144,
        output: 2048,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(98),
        derived: Some(188),
    },
    Measured {
        input: 8192,
        output: 5120,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(207),
        derived: Some(319),
    },
    Measured {
        input: 8192,
        output: 5376,
        parts: 64,
        blocks: 4,
        passes: 3,
        routing: Replicated,
        rows: 8,
        listed: Some(199),
        derived: Some(274),
    },
    Measured {
        input: 9728,
        output: 2560,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(229),
        derived: Some(330),
    },
    Measured {
        input: 10240,
        output: 2560,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(167),
        derived: Some(217),
    },
    Measured {
        input: 10752,
        output: 5376,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(385),
        derived: Some(397),
    },
    Measured {
        input: 12288,
        output: 4096,
        parts: 32,
        blocks: 8,
        passes: 1,
        routing: Replicated,
        rows: 8,
        listed: Some(279),
        derived: Some(357),
    },
    Measured {
        input: 16384,
        output: 4096,
        parts: 32,
        blocks: 8,
        passes: 2,
        routing: Replicated,
        rows: 8,
        listed: Some(393),
        derived: Some(654),
    },
    Measured {
        input: 16384,
        output: 5120,
        parts: 32,
        blocks: 8,
        passes: 2,
        routing: Replicated,
        rows: 8,
        listed: Some(376),
        derived: Some(497),
    },
    Measured {
        input: 16384,
        output: 5376,
        parts: 64,
        blocks: 4,
        passes: 3,
        routing: Replicated,
        rows: 8,
        listed: Some(349),
        derived: Some(414),
    },
    Measured {
        input: 25600,
        output: 5120,
        parts: 8,
        blocks: 16,
        passes: 5,
        routing: Replicated,
        rows: 8,
        listed: Some(598),
        derived: Some(772),
    },
    // Ring
    Measured {
        input: 1024,
        output: 4096,
        parts: 2,
        blocks: 64,
        passes: 1,
        routing: Ring,
        rows: 8,
        listed: Some(72),
        derived: Some(145),
    },
    Measured {
        input: 2048,
        output: 4096,
        parts: 8,
        blocks: 32,
        passes: 1,
        routing: Ring,
        rows: 8,
        listed: Some(88),
        derived: Some(241),
    },
    Measured {
        input: 2560,
        output: 6144,
        parts: 4,
        blocks: 48,
        passes: 1,
        routing: Ring,
        rows: 8,
        listed: Some(104),
        derived: Some(201),
    },
    // Chunk
    Measured {
        input: 2048,
        output: 1024,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Chunk,
        rows: 8,
        listed: Some(32),
        derived: Some(116),
    },
    Measured {
        input: 2048,
        output: 2048,
        parts: 16,
        blocks: 16,
        passes: 1,
        routing: Chunk,
        rows: 8,
        listed: Some(52),
        derived: Some(204),
    },
    Measured {
        input: 4096,
        output: 1024,
        parts: 32,
        blocks: 4,
        passes: 1,
        routing: Chunk,
        rows: 1,
        listed: Some(31),
        derived: Some(1290),
    },
    Measured {
        input: 4096,
        output: 2560,
        parts: 32,
        blocks: 8,
        passes: 1,
        routing: Chunk,
        rows: 8,
        listed: Some(84),
        derived: Some(167),
    },
    Measured {
        input: 4096,
        output: 4096,
        parts: 32,
        blocks: 4,
        passes: 1,
        routing: Chunk,
        rows: 8,
        listed: Some(136),
        derived: Some(265),
    },
    Measured {
        input: 4096,
        output: 5120,
        parts: 32,
        blocks: 8,
        passes: 1,
        routing: Chunk,
        rows: 8,
        listed: Some(117),
        derived: Some(271),
    },
    // Transposed
    Measured {
        input: 4096,
        output: 6144,
        parts: 4,
        blocks: 48,
        passes: 1,
        routing: Transposed,
        rows: 8,
        listed: Some(150),
        derived: Some(278),
    },
];

/// A projection over rows in HBM and its row tile. That kernel holds a block of rows in the
/// register file, so its tile is K groups and kept outputs rather than a [`Measured`] tiling.
struct RowTile {
    input: usize,
    output: usize,
    /// Rows a cluster holds of a block, as [`half`] gives them.
    half: usize,
    /// K groups: the slices whose partials one inter-slice reduction sums.
    parts: usize,
    /// Outputs one slice holds after the reduction, for each of its rows.
    kept: usize,
    /// Weight passes.
    passes: usize,
}

/// The listed row tiles of served shapes; a shape they lack takes [`derived`]'s.
///
/// TODO: replace them by a cost-model rule calibrated on measurements; none records these values.
const ROW_TILES: [RowTile; 22] = [
    RowTile {
        input: 128,
        output: 2048,
        half: 128,
        parts: 16,
        kept: 128,
        passes: 1,
    },
    RowTile {
        input: 1792,
        output: 5376,
        half: 128,
        parts: 64,
        kept: 336,
        passes: 1,
    },
    RowTile {
        input: 2048,
        output: 2048,
        half: 128,
        parts: 16,
        kept: 128,
        passes: 1,
    },
    RowTile {
        input: 2048,
        output: 3072,
        half: 128,
        parts: 16,
        kept: 192,
        passes: 1,
    },
    RowTile {
        input: 2048,
        output: 6144,
        half: 128,
        parts: 16,
        kept: 384,
        passes: 1,
    },
    RowTile {
        input: 2048,
        output: 16384,
        half: 128,
        parts: 16,
        kept: 1024,
        passes: 1,
    },
    RowTile {
        input: 3584,
        output: 5376,
        half: 128,
        parts: 64,
        kept: 336,
        passes: 1,
    },
    RowTile {
        input: 5120,
        output: 5376,
        half: 128,
        parts: 64,
        kept: 336,
        passes: 1,
    },
    RowTile {
        input: 5376,
        output: 1792,
        half: 128,
        parts: 64,
        kept: 112,
        passes: 1,
    },
    RowTile {
        input: 5376,
        output: 5376,
        half: 128,
        parts: 64,
        kept: 336,
        passes: 1,
    },
    RowTile {
        input: 5376,
        output: 7168,
        half: 128,
        parts: 64,
        kept: 448,
        passes: 1,
    },
    RowTile {
        input: 5376,
        output: 21504,
        half: 128,
        parts: 64,
        kept: 448,
        passes: 3,
    },
    RowTile {
        input: 5376,
        output: 28672,
        half: 128,
        parts: 64,
        kept: 448,
        passes: 4,
    },
    RowTile {
        input: 7168,
        output: 5376,
        half: 128,
        parts: 128,
        kept: 336,
        passes: 1,
    },
    RowTile {
        input: 8192,
        output: 2048,
        half: 128,
        parts: 64,
        kept: 128,
        passes: 1,
    },
    RowTile {
        input: 14336,
        output: 5376,
        half: 128,
        parts: 128,
        kept: 168,
        passes: 2,
    },
    RowTile {
        input: 5120,
        output: 5376,
        half: 64,
        parts: 64,
        kept: 168,
        passes: 1,
    },
    RowTile {
        input: 5376,
        output: 7168,
        half: 64,
        parts: 64,
        kept: 224,
        passes: 1,
    },
    RowTile {
        input: 5376,
        output: 21504,
        half: 64,
        parts: 64,
        kept: 224,
        passes: 3,
    },
    RowTile {
        input: 5376,
        output: 28672,
        half: 64,
        parts: 64,
        kept: 224,
        passes: 4,
    },
    RowTile {
        input: 7168,
        output: 5376,
        half: 64,
        parts: 128,
        kept: 168,
        passes: 1,
    },
    RowTile {
        input: 14336,
        output: 5376,
        half: 64,
        parts: 128,
        kept: 56,
        passes: 3,
    },
];

/// The `(chunk, block, passes, routing)` of `(input, output)` of `bits`-bit coefficients: a listed
/// shape's entry, else the [`parted`] tiling; a slab restored from E4M3 codes takes parts a band of
/// rows fits the tensor registers beside where any is legal, so each half of the band fills one
/// register bank while the other contracts.
pub(crate) const fn tiling(
    input: usize,
    output: usize,
    bits: usize,
) -> (usize, usize, usize, Routing) {
    let mut at = 0;
    while at < MEASURED.len() {
        let entry = &MEASURED[at];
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
    if bits == 8
        && let Some(tiling) = parted(input, output, bits, super::TRF / (BAND * BF16))
    {
        return tiling;
    }
    match parted(input, output, bits, input) {
        Some(tiling) => tiling,
        None => panic!("no contraction tiling fits these projection widths"),
    }
}

/// The widest legal replicated tiling of fewest passes whose parts hold at most `most` inputs,
/// preferring parts of whole E2M1 scale blocks, over the fewest passes that hold a slab restored
/// from codes, if any; a slab restored from codes takes its rows over the ring where the ring
/// carries all their inputs. Parts of 8-bit codes keep whole scale blocks, so whole 64-code E4M3
/// steps, over a part digit padded to the next power of two where no power-of-two part count holds
/// them and at most one slice in sixteen idles.
const fn parted(
    input: usize,
    output: usize,
    bits: usize,
    most: usize,
) -> Option<(usize, usize, usize, Routing)> {
    let mut unit = SCALED;
    loop {
        let mut passes = 1;
        while passes <= output / 8 {
            if let Some(tiling) = widest(input, output, passes, (unit, most), false) {
                return Some(fitted(input, output, tiling, bits));
            }
            passes += 1;
        }
        if bits == 8 && unit == SCALED {
            let mut passes = 1;
            while passes <= output / 8 {
                if let Some((chunk, block, passes, routing)) =
                    widest(input, output, passes, (unit, most), true)
                {
                    let (slices, active) = occupancy(input, output, (chunk, block, passes));
                    if full(active, slices) {
                        let (block, passes) = scaled(input, output, (chunk, block, passes));
                        return Some(fitted(input, output, (chunk, block, passes, routing), bits));
                    }
                }
                passes += 1;
            }
        }
        if unit == 1 {
            return None;
        }
        unit = 1;
    }
}

/// The derived `(chunk, block, passes, routing)` fitted to its weight: a BF16 slab is staged as
/// stored, beside the replicated rows the listed tilings were timed against; one restored from
/// codes must hold, beside rows on the ring.
const fn fitted(
    input: usize,
    output: usize,
    (chunk, block, passes, routing): (usize, usize, usize, Routing),
    bits: usize,
) -> (usize, usize, usize, Routing) {
    if bits >= 8 * BF16 {
        let block = carved(input, output, (chunk, block, passes), bits);
        return (chunk, block, passes, routing);
    }
    let (block, passes) = held(input, output, (chunk, block, passes));
    let routing = if input <= RING { Ring } else { routing };
    let block = carved(input, output, (chunk, block, passes), bits);
    (chunk, block, passes, routing)
}

/// The `(block, passes)` of a padded tiling of 8-bit codes: as derived, unless a block's FP32
/// output scales take over half the vector registers, which an E4M3 contraction's epilogue holds
/// at once; then of the fewest more passes of the same parts whose block's do not.
const fn scaled(
    input: usize,
    output: usize,
    (chunk, block, passes): (usize, usize, usize),
) -> (usize, usize) {
    if block * SCALE <= super::VRF / 2 {
        return (block, passes);
    }
    let blocks = super::SLICES / slots(input / chunk);
    let mut more = passes + 1;
    while more <= output / 8 {
        if output.is_multiple_of(2 * more) && (output / (2 * more)).is_multiple_of(blocks) {
            let block = output / (2 * more) / blocks;
            if block * SCALE <= super::VRF / 2
                && legal(input, output, (chunk, block, more))
                && holds(chunk, block, more)
            {
                return (block, more);
            }
        }
        more += 1;
    }
    (block, passes)
}

/// The legal replicated tiling of `passes` slabs, parts a multiple of `unit` and at most `most`
/// inputs, with the most active slices, then cheap row staging, then fewest parts; none if no
/// tiling is legal. Part counts are powers of two, or, `padded`, the others, each over
/// [`slots`] slices.
const fn widest(
    input: usize,
    output: usize,
    passes: usize,
    (unit, most): (usize, usize),
    padded: bool,
) -> Option<(usize, usize, usize, Routing)> {
    if !output.is_multiple_of(2 * passes) {
        return None;
    }
    let half = output / (2 * passes);
    let mut best = None;
    let mut rank = (0, false);
    let mut parts = 1;
    while parts <= super::SLICES {
        if parts.is_power_of_two() != padded {
            let mut blocks = 1;
            while slots(parts) * blocks <= super::SLICES {
                // A slab index shares its digit with the top, so several passes leave it one.
                let mut top = 1;
                while top <= if passes == 1 { super::SLICES - 1 } else { 1 } {
                    if input.is_multiple_of(parts) && half.is_multiple_of(blocks * top) {
                        let (chunk, block) = (input / parts, half / (blocks * top));
                        let active = parts * blocks * top;
                        let cheap = cheap(chunk, block);
                        if (active > rank.0 || (active == rank.0 && cheap && !rank.1))
                            && chunk.is_multiple_of(unit)
                            && chunk <= most
                            && legal(input, output, (chunk, block, passes))
                        {
                            rank = (active, cheap);
                            best = Some((chunk, block, passes, Replicated));
                        }
                    }
                    top += 2;
                }
                blocks *= 2;
            }
        }
        parts += 1;
    }
    best
}

/// Slices a contraction's `parts` parts take: the next power of two, the rest idle.
pub(crate) const fn slots(parts: usize) -> usize {
    parts.next_power_of_two()
}

/// Whether a part's eight-lane fill ping-pongs in half the tensor registers and a band of staged
/// rows fits the data memory beside the slab.
const fn cheap(chunk: usize, block: usize) -> bool {
    2 * LANES * chunk * 2 <= super::TRF && 2 * BAND * chunk + 3 * block * chunk <= 16 * PAGE
}

/// The `(block, passes)` of the derived `(chunk, block, passes)`, unless a slice [`holds`] it only
/// over more passes of the same parts: then of the fewest such, so every output keeps its sum.
const fn held(
    input: usize,
    output: usize,
    (chunk, block, passes): (usize, usize, usize),
) -> (usize, usize) {
    if holds(chunk, block, passes) {
        return (block, passes);
    }
    let mut more = passes + 1;
    while more <= output / 8 {
        if output.is_multiple_of(2 * more) {
            let half = output / (2 * more);
            let mut blocks = super::SLICES / slots(input / chunk);
            while blocks > 0
                && !(half.is_multiple_of(blocks)
                    && legal(input, output, (chunk, half / blocks, more)))
            {
                blocks /= 2;
            }
            if blocks > 0 && holds(chunk, half / blocks, more) {
                return (half / blocks, more);
            }
        }
        more += 1;
    }
    // No pass count holds a band beside a restoration, so the budget cannot choose one; fewer
    // staged rows may still fit the derived tiling.
    (block, passes)
}

/// The block of the derived `(chunk, block, passes)`, the outputs' odd factor carved as the top
/// digit where that leaves whole feature chunks over the same slices, at most one in sixteen idle,
/// and a slab of `bits`-bit codes still restores beside its rows: its sums reach the slices whole.
const fn carved(
    input: usize,
    output: usize,
    (chunk, block, passes): (usize, usize, usize),
    bits: usize,
) -> usize {
    let feature = super::normalization::chunk(output);
    if whole(block, feature) {
        return block;
    }
    let (slices, _) = occupancy(input, output, (chunk, block, passes));
    let half = output / (2 * passes);
    let mut best = (0, block);
    let mut blocks = 1;
    while blocks <= super::SLICES {
        let mut top = 1;
        while top <= if passes == 1 { super::SLICES - 1 } else { 1 } {
            if half.is_multiple_of(blocks * top) {
                let carved = half / (blocks * top);
                let (filled, active) = occupancy(input, output, (chunk, carved, passes));
                if whole(carved, feature)
                    && legal(input, output, (chunk, carved, passes))
                    && filled == slices
                    && full(active, slices)
                    && active > best.0
                    && (bits >= 8 * BF16 || holds(chunk, carved, passes))
                {
                    best = (active, carved);
                }
            }
            top += 2;
        }
        blocks *= 2;
    }
    best.1
}

/// Output rows each owner of a summed projection holds when a cluster's half of `output` outputs
/// splits over the owners of `parts` input parts: the even share, or where that is no whole number
/// of `grain` outputs nor a divisor of one, the next that is, if at most one owner in sixteen idles.
pub(crate) const fn owned(output: usize, parts: usize, grain: usize) -> usize {
    let half = output / 2;
    let seats = super::SLICES / parts;
    let even = half / seats;
    let mut rows = even;
    while !whole(rows, grain) || !half.is_multiple_of(rows) {
        rows += 4;
        if !full(half / rows, seats) {
            return even;
        }
    }
    rows
}

/// Whether `block` outputs are a whole number of feature chunks of `feature` outputs or divide one.
const fn whole(block: usize, feature: usize) -> bool {
    block.is_multiple_of(feature) || feature.is_multiple_of(block)
}

/// Whether `active` of `slices` slices leave at most one in sixteen idle, the price a carving into
/// whole feature chunks may pay.
const fn full(active: usize, slices: usize) -> bool {
    16 * active >= 15 * slices
}

/// The slices `(chunk, block, passes)` takes, its top digit and its parts padded, and the active
/// ones.
const fn occupancy(
    input: usize,
    output: usize,
    (chunk, block, passes): (usize, usize, usize),
) -> (usize, usize) {
    let top = odd(output / (2 * passes * block));
    let blocks = output / (2 * passes * block * top);
    let parts = input / chunk;
    (
        blocks * slots(parts) * top.next_power_of_two(),
        blocks * parts * top,
    )
}

/// Whether a slice holds `(chunk, block, passes)` while it restores a slab beside a band of staged
/// rows: its codes as E4M3 (the widest), one restoration's BF16 rows, the slab, scales and sums.
const fn holds(chunk: usize, block: usize, passes: usize) -> bool {
    let staged = BAND * chunk * BF16;
    let slab = block * chunk;
    let restoring = restored(block) * chunk * BF16 + slab * BF16 + block * SCALE;
    staged + slab + restoring + BAND * block * passes * BF16 <= WORKING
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
    let slices =
        output / (2 * passes * block * top) * slots(input / chunk) * top.next_power_of_two();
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

/// Output rows of a block of `block` rows one restoration scales: the most dividing the block, at
/// most 64, so their FP32 scales take at most 2 KiB of the VRF.
pub(crate) const fn restored(block: usize) -> usize {
    let mut rows = 64;
    while !block.is_multiple_of(rows) {
        rows -= 1;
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
/// shape's entry, else [`derived`]'s; a tile that does not [`hold`] fails to compile.
pub(crate) const fn row_tile(input: usize, output: usize, half: usize) -> (usize, usize, usize) {
    let tile = 'listed: {
        let mut at = 0;
        while at < ROW_TILES.len() {
            let entry = &ROW_TILES[at];
            if entry.input == input && entry.output == output && entry.half == half {
                break 'listed (entry.parts, entry.kept, entry.passes);
            }
            at += 1;
        }
        derived(input, output, half)
    };
    assert!(
        hold(input, output, half, tile),
        "the row tile does not fit the projection"
    );
    tile
}

/// Whether the row tile `(parts, kept, passes)` splits `input` by `output` over the slices at
/// `half` rows a cluster, a K group's rows of a block in a TRF bank, a slice's outputs in its slab.
const fn hold(
    input: usize,
    output: usize,
    half: usize,
    (parts, kept, passes): (usize, usize, usize),
) -> bool {
    let chunk = input / parts;
    let outputs = parts / (half / 8) * kept;
    input.is_multiple_of(parts)
        && chunk.is_multiple_of(4)
        && half * chunk * BF16 <= super::TRF / 2
        && kept.is_multiple_of(8)
        && outputs * chunk * BF16 <= SLAB
        && super::SLICES / parts * outputs * passes == output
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
