//! Gated feed-forward: `down(silu(gate(x)) * up(x))`, half of the intermediate features at a time.

use super::adaln::scale_add;
use super::mapping::*;
use super::{BlockWeights, project_half};
use crate::Module;

use crate::ops::primitives::fold::dot::rows::ProjectRows;
use crate::ops::primitives::method::{Direct, Main, Sub, Tdma};
use crate::ops::primitives::{Contramap, ZipWith};

use crate::tensor::mapping::name_copies;

use furiosa_opt_std::prelude::*;

/// Gated feed-forward, half of the intermediate features at a time.
pub(super) fn feed_forward(
    device: &mut Device,
    weights: &BlockWeights,
    normed: &Hidden,
    mut residual: Hidden,
    mods: &Modulation,
    row_tiles: usize,
) -> Hidden {
    #[unroll]
    for half in 0..2 {
        let bands = row_tiles * const { GroupTile::SIZE / Band::SIZE };
        let weights_up = (&weights.gate_proj[half], &weights.up_proj[half]);
        let inter = gate_up(device, normed, weights_up, bands);
        let down_w =
            Contramap::<DownPanelCopies, Tdma>::new().forward(device, &weights.down_proj[half]);
        let down_w: DownPanel = name_copies(down_w);
        residual = add_down(device, &inter, &down_w, mods, residual, row_tiles);
    }
    residual
}

fn load_up(device: &mut Device, normed: &Hidden, band: usize) -> UpRows {
    let act = Contramap::<UpRowsCopies, Tdma>::new().forward(device, (normed, band));
    name_copies(act)
}

fn fill_up(device: &mut Device, act: &UpRows, half: usize) -> UpRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        Band,
        Row / 8 = 1 # 2,
        Row % 8,
        Width % 168
    ]>(half);
    Contramap::<UpRegister, Direct<Sub>>::new().forward(device, rows)
}

fn project_up(
    device: &mut Device,
    register: &UpRegister,
    weight: &UpPanel,
    into: &mut InterRows,
    half: usize,
) {
    let into = into
        .view_mut()
        .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, InterHalf % 112]>(half);
    ProjectRows::<112>::new().forward(device, (register, weight, into));
}

/// `silu(gate) * up`, half of the rows at a time: registers hold no more of `up`.
fn swiglu(device: &mut Device, gate: &InterRows, up: &InterRows) -> InterRows {
    type Half = m![Row / 8 = 1 # 2, Row % 8, InterHalf % 112];
    let mut gated = InterRows::new();
    #[unroll]
    for half in 0..2 {
        let up = up.view().tile::<m![Row / 8], 1, Half>(half);
        let up = Contramap::<InterRegister, Direct<Sub>>::new().forward(device, up);
        let into = gated
            .view_mut()
            .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, InterHalf % 112]>(half);
        ZipWith::<InterHalfRows>::on(Main, |gate, up| gate.silu().mul1(up)).forward(
            device,
            (gate.view().tile::<m![Row / 8], 1, Half>(half), &up, into),
        );
    }
    gated
}

/// The gated intermediate features of every row band. A register fills under the
/// projections of the one before it, and the next tile starts before `Sub` gates this one.
fn gate_up(
    device: &mut Device,
    normed: &Hidden,
    (gate_w, up_w): (&UpWeight, &UpWeight),
    bands: usize,
) -> Intermediate {
    let mut inter = Intermediate::new();
    // The first gates need the first rows and one weight, so the other weight loads under them.
    let mut act = load_up(device, normed, 0);
    let mut first = fill_up(device, &act, 0);
    let gate_w = &Contramap::<UpPanel, Tdma>::new().forward(device, gate_w);
    let up_w = &Contramap::<UpPanel, Tdma>::new().forward(device, up_w);
    for pair in 0..bands / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let (mut gate, mut up) = (InterRows::new(), InterRows::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        let odd_act = load_up(device, normed, odd);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        let third = fill_up(device, &odd_act, 0);
        project_up(device, &second, up_w, &mut up, 1);

        let (mut odd_gate, mut odd_up) = (InterRows::new(), InterRows::new());
        project_up(device, &third, gate_w, &mut odd_gate, 0);
        act = load_up(device, normed, odd + 1);
        let gated = swiglu(device, &gate, &up);
        inter = Contramap::<Intermediate, Tdma>::new().forward(device, (inter, even, &gated));
        project_up(device, &third, up_w, &mut odd_up, 0);
        let fourth = fill_up(device, &odd_act, 1);
        project_up(device, &fourth, gate_w, &mut odd_gate, 1);
        first = fill_up(device, &act, 0);
        project_up(device, &fourth, up_w, &mut odd_up, 1);
        let gated = swiglu(device, &odd_gate, &odd_up);
        inter = Contramap::<Intermediate, Tdma>::new().forward(device, (inter, odd, &gated));
    }
    for _ in 0..bands % 2 {
        let (mut gate, mut up) = (InterRows::new(), InterRows::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        project_up(device, &second, up_w, &mut up, 1);
        let gated = swiglu(device, &gate, &up);
        inter = Contramap::<Intermediate, Tdma>::new().forward(device, (inter, bands - 1, &gated));
    }
    inter
}

fn load_down(device: &mut Device, inter: &Intermediate, tile: usize) -> DownRows {
    let act = Contramap::<DownRowsCopies, Tdma>::new().forward(device, (inter, tile));
    name_copies(act)
}

fn fill_down(device: &mut Device, act: &DownRows, half: usize) -> DownRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        GroupTile % 8,
        InterHalf % 224 / 112,
        Row / 8 = 1 # 2,
        Row % 8,
        InterHalf % 112
    ]>(half);
    Contramap::<DownRegister, Direct<Sub>>::new().forward(device, rows)
}

/// Adds the gated down projection of every row tile to the residual, staged as [`gate_up`] is.
fn add_down(
    device: &mut Device,
    inter: &Intermediate,
    weight: &DownPanel,
    mods: &Modulation,
    mut residual: Hidden,
    row_tiles: usize,
) -> Hidden {
    let load = |device: &mut Device, residual: &Hidden, tile: usize| -> (Parts, PartsParam) {
        let at = (tile.min(mods.1), 5);
        let gate = Contramap::<PartsParam, Tdma>::new().forward(device, (&mods.0, at));
        let base = Contramap::<Parts, Tdma>::new().forward(device, (residual, tile));
        (base, gate)
    };
    let close =
        |device: &mut Device, down: &Parts, (base, gate): &(Parts, PartsParam), residual, tile| {
            let gate = Contramap::<PartsParamRegister, Direct<Sub>>::new().forward(device, gate);
            let sum = scale_add(device, down, &gate, base);
            Contramap::<Hidden, Tdma>::new().forward(device, (residual, tile, &sum))
        };
    let mut act = load_down(device, inter, 0);
    let mut first = fill_down(device, &act, 0);
    for pair in 0..row_tiles / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let mut down = Parts::new();
        project_half(device, &first, weight, &mut down, 0);
        let odd_act = load_down(device, inter, odd);
        let second = fill_down(device, &act, 1);
        project_half(device, &second, weight, &mut down, 1);
        let base = load(device, &residual, even);
        let third = fill_down(device, &odd_act, 0);

        let mut odd_down = Parts::new();
        project_half(device, &third, weight, &mut odd_down, 0);
        act = load_down(device, inter, odd + 1);
        let fourth = fill_down(device, &odd_act, 1);
        residual = close(device, &down, &base, residual, even);
        project_half(device, &fourth, weight, &mut odd_down, 1);
        let base = load(device, &residual, odd);
        first = fill_down(device, &act, 0);
        residual = close(device, &odd_down, &base, residual, odd);
    }
    for _ in 0..row_tiles % 2 {
        let tile = row_tiles - 1;
        let mut down = Parts::new();
        project_half(device, &first, weight, &mut down, 0);
        let second = fill_down(device, &act, 1);
        project_half(device, &second, weight, &mut down, 1);
        let base = load(device, &residual, tile);
        residual = close(device, &down, &base, residual, tile);
    }
    residual
}
