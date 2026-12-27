//! The attended rows back on the chip that owns them, projected into the residual that the
//! feed-forward reads.

use super::super::adaln::{fill_params, rows_gain, rows_norm, rows_param, scale_add};
use super::super::mapping::*;
use super::super::{BlockWeights, project_half};
use crate::Module;

use crate::ops::primitives::contramap::AllToAll;

use crate::ops::primitives::method::{Direct, Main, Pdma, Sub, Tdma};
use crate::ops::primitives::{Contramap, ZipWith};

use crate::tensor::mapping::name_copies;

use furiosa_opt_std::prelude::*;

/// A row tile's gate, shift and scale.
type AttendedParams = (RowsParam, RowsParam, RowsParam);

/// Returns every chip's attended rows to their owner, projects them, and closes the residual
/// and the second normalization.
pub(in super::super) fn project_attended(
    device: &mut Device,
    weights: &BlockWeights,
    attended: &JoinedHeads,
    input: &Hidden,
    mods: &Modulation,
    row_tiles: usize,
) -> (Hidden, Hidden) {
    let gain = rows_gain(device, &weights.norm2);
    let weight = Contramap::<OutPanelCopies, Tdma>::new().forward(device, &weights.out_proj);
    let weight: OutPanel = name_copies(weight);

    let mut closed = (Hidden::new(), Hidden::new());
    let last = row_tiles - 1;
    let own = |device: &mut Device, tile: usize| {
        let mut owned = OwnedTile::new();
        for peer in 0..Source::SIZE {
            let from = peer * row_tiles + tile.min(last);
            owned = own_rows(device, owned, peer, attended, from);
        }
        owned
    };
    let exchange = |device: &mut Device, owned: &OwnedTile| -> GatheredTile {
        let tile = Contramap::<ExchangedTile, AllToAll<Pdma>>::new().forward(device, owned);
        // SAFETY: `Source` and `ChipAxis` name the same four chips, and groups are contiguous.
        unsafe { tile.reshape() }
    };
    let owned = own(device, 0);
    let first = exchange(device, &owned);
    let owned = own(device, 1);
    let mut odd_window = exchange(device, &owned);
    let mut even_owned = own(device, 2);
    let mut act = load_attended(device, &first);
    let mut register = fill_attended(device, &act, 0);
    for pair in 0..row_tiles / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let mut out = Parts::new();
        project_half(device, &register, &weight, &mut out, 0);
        let even_window = exchange(device, &even_owned);
        let odd_owned = own(device, odd + 2);
        let odd_act = load_attended(device, &odd_window);
        let second = fill_attended(device, &act, 1);
        project_half(device, &second, &weight, &mut out, 1);
        let third = fill_attended(device, &odd_act, 0);

        let mut odd_out = Parts::new();
        project_half(device, &third, &weight, &mut odd_out, 0);
        // The transfers complete in order, so the closing tile's come before the next rows'.
        let staged = stage_attended(device, &out, even, (input, mods));
        odd_window = exchange(device, &odd_owned);
        even_owned = own(device, even + 4);
        act = load_attended(device, &even_window);
        let fourth = fill_attended(device, &odd_act, 1);
        closed = close_attended(device, staged, even, &gain, closed);
        project_half(device, &fourth, &weight, &mut odd_out, 1);
        register = fill_attended(device, &act, 0);
        let staged = stage_attended(device, &odd_out, odd, (input, mods));
        closed = close_attended(device, staged, odd, &gain, closed);
    }
    for _ in 0..row_tiles % 2 {
        let mut out = Parts::new();
        project_half(device, &register, &weight, &mut out, 0);
        let second = fill_attended(device, &act, 1);
        project_half(device, &second, &weight, &mut out, 1);
        let staged = stage_attended(device, &out, row_tiles - 1, (input, mods));
        closed = close_attended(device, staged, row_tiles - 1, &gain, closed);
    }
    closed
}

/// Copies compact row tile `from` to the rows `peer` owns.
fn own_rows(
    device: &mut Device,
    mut owned: OwnedTile,
    peer: usize,
    attended: &JoinedHeads,
    from: usize,
) -> OwnedTile {
    let rows = attended
        .view()
        .tile::<m![JoinedGroups / 16], 1, m![
            JoinedGroups / 16 = 1 # 160,
            JoinedGroups % 16,
            HeadSlot,
            { HeadCluster },
            Head / 32,
            Row,
            Head % 32
        ]>(from)
        .tile::<m![HeadSlot], 7, m![
            JoinedGroups / 16 = 1 # 160,
            JoinedGroups % 16,
            HeadSlot = 7 # 8,
            { HeadCluster },
            Head / 32,
            Row,
            Head % 32
        ]>(0);
    // SAFETY: `LocalAttended` is the seven heads by two clusters, and row groups keep their order.
    let into = unsafe {
        owned.view_mut().reshape::<Chip, m![
            Source,
            JoinedGroups % 16,
            HeadSlot = 7,
            { HeadCluster },
            Head / 32,
            Row,
            Head % 32
        ]>()
    }
    .tile::<m![Source], 1, m![
        Source = 1 #{!} 4,
        JoinedGroups % 16,
        HeadSlot = 7,
        { HeadCluster },
        Head / 32,
        Row,
        Head % 32
    ]>(peer);
    rows.to_hbm_view(&mut device.tdma, into);
    owned
}

fn load_attended(device: &mut Device, attended: &GatheredTile) -> OutRows {
    let act = Contramap::<OutRowsCopies, Tdma>::new().forward(device, attended);
    name_copies(act)
}

fn fill_attended(device: &mut Device, act: &OutRows, half: usize) -> OutRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        GroupTile % 8,
        LocalAttended % 224 / 32,
        Row / 8 = 1 # 2,
        Row % 8,
        LocalAttended % 32
    ]>(half);
    Contramap::<OutRegister, Direct<Sub>>::new().forward(device, rows)
}

/// Row tile `tile` of the projection and of the block's input, in the slices of a row's
/// statistics, with the modulation that closes it.
fn stage_attended(
    device: &mut Device,
    out: &Parts,
    tile: usize,
    (input, mods): (&Hidden, &Modulation),
) -> (Rows, Rows, AttendedParams) {
    let params = (
        rows_param(device, mods, 2, tile),
        rows_param(device, mods, 3, tile),
        rows_param(device, mods, 4, tile),
    );
    let base = Contramap::<Rows, Tdma>::new().forward(device, (input, tile));
    let out = Contramap::<Rows, Tdma>::new().forward(device, out);
    (out, base, params)
}

/// Closes row tile `tile` of the residual with its projection, and norms it for the feed-forward.
fn close_attended(
    device: &mut Device,
    (out, base, (gate, shift, scale)): (Rows, Rows, AttendedParams),
    tile: usize,
    gain: &RowsParam,
    (mut residual, mut normed): (Hidden, Hidden),
) -> (Hidden, Hidden) {
    let gate = Contramap::<ParamRegister, Direct<Sub>>::new().forward(device, &gate);
    let sum = scale_add(device, &out, &gate, &base);
    residual = Contramap::<Hidden, Tdma>::new().forward(device, (residual, tile, &sum));
    let norm = rows_norm(device, &sum, gain);
    let (gain, bias) = fill_params(device, (&scale, &shift));
    let norm = ZipWith::<Rows>::on(Main, |row, (gain, bias)| row.mul(gain).add(bias))
        .forward(device, (norm.view(), (&gain, &bias)));
    normed = Contramap::<Hidden, Tdma>::new().forward(device, (normed, tile, &norm));
    (residual, normed)
}
