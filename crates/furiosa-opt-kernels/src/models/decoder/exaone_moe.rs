//! K-EXAONE 236B's dense feed-forward layer: NVFP4 weights, BF16 activations, four chips.
//!
//! - Each chip holds a quarter of the intermediate features of all three projections, and the
//!   chips' BF16 down rows sum pairwise in FP32.
//! - A weight restores to BF16 under its tensor scale before it is multiplied, as the
//!   checkpoint's dequantized BF16 weight.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::cast::Convert;
use crate::ops::functional::linear::dot::rows::{FillRows, ProjectRows, RowRegister};
use crate::ops::functional::linear::restore::Restore;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::contramap::{Cross4, Peer, Swap4};
use crate::ops::primitives::method::{Direct, Main, Sub, Target, Tdma};
use crate::tensor::parallel::{Parallel, Parallelism};

axes![Hidden = 6144, Local = 4608, Tokens = 256, Tile = 64];

const TILES: usize = Tokens::SIZE / Tile::SIZE;

pub type Chips = <Parallel<4> as Parallelism>::Chip;
type Hbm<D, E> = HbmTensor<D, Chips, E>;
type Dm<D, C, S, E> = DmTensor<D, Chips, C, S, E>;

pub type RowsHbm = Hbm<bf16, m![Tokens, Hidden]>;
type InterHbm = Hbm<bf16, m![Tokens, Local]>;

/// A cluster projects half the outputs, eight groups of them by 32 groups of inputs. HBM holds
/// a weight in that order, so each slice reads one run.
type ClUp = m![Local / 2304];
type UpSlice = m![Local % 2304 / 288, Hidden / 192];
type UpElem = m![Local % 288, Hidden % 192];
type UpBlocks = m![Local % 288, Hidden % 192 / 16];
type ClDown = m![Hidden / 3072];
type DownSlice = m![Hidden % 3072 / 384, Local / 144];
type DownElem = m![Hidden % 384, Local % 144];
type DownBlocks = m![Hidden % 384, Local % 144 / 16];

/// One projection's codes, block scales and tensor scale.
#[derive(DeviceSend)]
pub struct Coefficients<Codes: M, Blocks: M> {
    pub codes: Hbm<f4e2m1, Codes>,
    pub scales: Hbm<f8e4m3, Blocks>,
    pub factor: Hbm<f32, m![1 # 8]>,
}

type Up =
    Coefficients<m![{ ClUp }, { UpSlice }, { UpElem }], m![{ ClUp }, { UpSlice }, { UpBlocks }]>;
type Down = Coefficients<
    m![{ ClDown }, { DownSlice }, { DownElem }],
    m![{ ClDown }, { DownSlice }, { DownBlocks }],
>;

/// A chip's quarter of the layer's projections.
#[derive(DeviceSend)]
pub struct FeedForward {
    pub gate: Up,
    pub up: Up,
    pub down: Down,
}

type UpWeight = Dm<bf16, ClUp, UpSlice, UpElem>;
type UpFactor = VrfTensor<f32, Chips, ClUp, UpSlice, m![1 # 8]>;
type UpAct = Dm<bf16, ClUp, UpSlice, m![Tile / 8, Tile % 8, Hidden % 192]>;
type UpRegister = RowRegister<Chips, ClUp, UpSlice, m![Tile % 8], m![Tile / 8], Hidden, m![192]>;
type InterDm =
    Dm<bf16, ClUp, m![Local % 2304 / 288, Local % 288 / 72, Tile / 8], m![Tile % 8, Local % 72]>;

type DownWeight = Dm<bf16, ClDown, DownSlice, DownElem>;
type DownFactor = VrfTensor<f32, Chips, ClDown, DownSlice, m![1 # 8]>;
type DownAct = Dm<bf16, ClDown, DownSlice, m![Tile / 8, Tile % 8, Local % 144]>;
type DownRegister =
    RowRegister<Chips, ClDown, DownSlice, m![Tile % 8], m![Tile / 8], Local, m![144]>;
type SumSlice = m![Hidden % 3072 / 384, Hidden % 384 / 96, Tile / 8];
type SumElem = m![Tile % 8, Hidden % 96];
type SumDm = Dm<bf16, ClDown, SumSlice, SumElem>;
type WideDm = Dm<f32, ClDown, SumSlice, SumElem>;

fn restore_up(device: &mut Device, weight: &Up) -> UpWeight {
    let codes =
        Contramap::<Dm<f4e2m1, ClUp, UpSlice, UpElem>, Tdma>::new().forward(device, &weight.codes);
    let scales = Contramap::<Dm<f8e4m3, ClUp, UpSlice, UpBlocks>, Tdma>::new()
        .forward(device, &weight.scales);
    let factor =
        Contramap::<Dm<f32, ClUp, UpSlice, m![1 # 8]>, Tdma>::new().forward(device, &weight.factor);
    let factor = Contramap::<UpFactor, Direct<Sub>>::new().forward(device, &factor);
    Restore::<UpWeight>::new().forward(device, ((codes.view(), scales.view()), &factor))
}

fn restore_down(device: &mut Device, weight: &Down) -> DownWeight {
    let codes = Contramap::<Dm<f4e2m1, ClDown, DownSlice, DownElem>, Tdma>::new()
        .forward(device, &weight.codes);
    let scales = Contramap::<Dm<f8e4m3, ClDown, DownSlice, DownBlocks>, Tdma>::new()
        .forward(device, &weight.scales);
    let factor = Contramap::<Dm<f32, ClDown, DownSlice, m![1 # 8]>, Tdma>::new()
        .forward(device, &weight.factor);
    let factor = Contramap::<DownFactor, Direct<Sub>>::new().forward(device, &factor);
    Restore::<DownWeight>::new().forward(device, ((codes.view(), scales.view()), &factor))
}

/// The four chips' rows summed as `(0 + 1) + (2 + 3)` in FP32, rounded, then added to `base`.
fn reduce(device: &mut Device, shard: &SumDm, base: &SumDm) -> SumDm {
    let other = Peer::<Swap4, SumDm>::new().forward(device, shard);
    let pair = Target::<Add, WideDm, Direct<Main>>::default().forward(device, (shard, &other));
    let peer = Peer::<Cross4, WideDm>::new().forward(device, &pair);
    let sum =
        Target::<Add, WideDm, Direct<Main>>::default().forward(device, (pair.view(), peer.view()));
    let sum = Convert::<bf16>::default().forward(device, &sum);
    Target::<Add, SumDm, Direct<Main>>::default().forward(device, (base, &sum))
}

/// `residual + down(silu(gate(rows)) * up(rows))`, the same rows on every chip.
#[device(chip = 4)]
pub fn feed_forward(
    device: &mut Device,
    weights: &FeedForward,
    residual: &RowsHbm,
    rows: &RowsHbm,
) -> RowsHbm {
    let gate_weight = restore_up(device, &weights.gate);
    let up_weight = restore_up(device, &weights.up);
    let down_weight = restore_down(device, &weights.down);
    let mut inter = InterHbm::new();
    let mut output = RowsHbm::new();
    for tile in 0..TILES {
        let act = Contramap::<UpAct, Tdma>::new().forward(device, (rows, tile));
        let register = FillRows::<UpRegister>::new().forward(device, act.view());
        let (mut gate, mut up) = (InterDm::new(), InterDm::new());
        ProjectRows::<72>::new().forward(device, (&register, &gate_weight, gate.view_mut()));
        ProjectRows::<72>::new().forward(device, (&register, &up_weight, up.view_mut()));
        let gated =
            Target::<SwiGlu, InterDm, Direct<Main>>::default().forward(device, (&gate, &up));
        inter = Contramap::<InterHbm, Tdma>::new().forward(device, (inter, tile, &gated));
        let act = Contramap::<DownAct, Tdma>::new().forward(device, (&inter, tile));
        let register = FillRows::<DownRegister>::new().forward(device, act.view());
        let mut shard = SumDm::new();
        ProjectRows::<96>::new().forward(device, (&register, &down_weight, shard.view_mut()));
        let base = Contramap::<SumDm, Tdma>::new().forward(device, (residual, tile));
        let sum = reduce(device, &shard, &base);
        output = Contramap::<RowsHbm, Tdma>::new().forward(device, (output, tile, &sum));
    }
    output
}
