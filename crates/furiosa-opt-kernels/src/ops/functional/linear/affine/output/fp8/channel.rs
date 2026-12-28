//! Token-dynamic E4M3 output projection. Input halves stay in their clusters; only their FP32
//! token-scale maxima and the projection's partial sums cross clusters.

use super::*;
use crate::Module;
use crate::ops::functional::linear::vector;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::fold::dot::products::{Between, Products, Through};
use crate::ops::primitives::method::{Direct, Sub};
use crate::ops::primitives::{Fold, Monoid, Packets};
use crate::tensor::quant::fp8::Channel;

pub type Stored<Hidden, QWidth> = super::Stored<Hidden, QWidth, Channel, bf16>;
pub type StoredIn<Hidden, QWidth, X = Hbm> = super::StoredIn<Hidden, QWidth, Channel, bf16, X>;

axes![Wave = 16];

/// Select complete eight-row owners statically: the switch fixes their position inside time,
/// where a runtime prefix is unsupported. Physical owner coordinates and weights stay unchanged.
pub(super) fn contract<H: AxisName, Q: AxisName, R: AxisName, const G: usize>(
    device: &mut Device,
    weight: &Resident<H, Q>,
    input: &Source<H, Q, R>,
    output: &mut tiles::Partial<H, Q, R>,
) {
    let input = input
        .view()
        .slice_tile::<m![R / (R / 4)], G, m![H / 1024, R / (R / 4) = {G} # 4, Q % 2048 / 128]>(0)
        .tile::<m![R % (R / 4) / 8], 1, m![R % (R / 4) / 8 = 1 # (R / 32), R % 8, Q % 128]>(0);
    let output = output
        .view_mut()
        .tile::<m![R % (R / 4) / 8], 1, m![
            R % (R / 4) / 8 = 1 #{!} (R / 32), R / (R / 4), R % 8, H % 16
        ]>(0)
        .tile::<m![R / (R / 4)], G, m![
            R % (R / 4) / 8 = 1 #{!} (R / 32), R / (R / 4) = {G} #{!} 4, R % 8, H % 16
        ]>(0);
    Fold::<
        { Monoid::Sum },
        DmTensor<bf16, Chip, Cluster<Q>, m![H / 16], m![1]>,
        Products<
            Packets<m![R % 8, Q % 128 / 64], m![Q % 64]>,
            Packets<m![R % 8, Q % 128 / 64, R / (R / 4) = { G }, Q % 64 / 32], m![Q % 32]>,
            Packets<m![R % 8, Q % 128 / 64, R / (R / 4) = { G }, H % 256 / 8], m![Q % 64]>,
            Packets<m![R % 8, R / (R / 4) = { G }, H % 256 / 8], m![1]>,
            Packets<m![R % 8, R / (R / 4) = { G }, H % 256 / 8], m![H % 8]>,
        >,
    >::products(
        Through::<m![R % 8, Q % 128 / 64, R / (R / 4) = { G }]>::new(
            SwitchConfig::CustomBroadcast { ring_size: 64 },
        ),
        LaneMode::Interleaved,
        Between::<m![R % 8, R / (R / 4) = { G }, H % 16 / 8]>::new(),
    )
    .forward(device, (input, weight, output));
}

pub(crate) fn quantize<Hidden: AxisName, QWidth: AxisName, Capacity: AxisName>(
    device: &mut Device,
    input: &InDm<Hidden, QWidth, Capacity>,
    rows: usize,
) -> (
    Source<Hidden, QWidth, Capacity>,
    ReplicatedScales<Hidden, QWidth, Capacity, f32>,
) {
    let mut local = ReplicatedScales::<Hidden, QWidth, Capacity, f32>::new();
    quantize::Quarter::<Hidden, QWidth, Capacity>::scales_f32(
        device,
        input.view(),
        (
            local.view_mut(),
            crate::ops::primitives::Prefix::<m![Capacity % (Capacity / 4) / 4]>::new(
                rows.div_ceil(32) * 2,
            ),
        ),
    );
    // The other cluster owns the other 2048 input features of these same tokens.
    let scales = vector::cluster_max(device, &local, rows.div_ceil(32) * 8);
    // SAFETY: each token scale has been replicated to all feature slices of its row owner.
    let broadcast = unsafe {
        scales.view().reshape::<Chip, Cluster<QWidth>,
        RowWise<Hidden, QWidth, Capacity>, m![Capacity % (Capacity / 4)]>()
    };
    let factor: VrfTensor<
        f32,
        Chip,
        Cluster<QWidth>,
        RowWise<Hidden, QWidth, Capacity>,
        m![Capacity % (Capacity / 4)],
    > = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, broadcast);
    let mut codes = Source::<Hidden, QWidth, Capacity>::new();
    quantize::Quarter::<Hidden, QWidth, Capacity>::rows(
        device,
        input.view(),
        &factor,
        (
            codes.view_mut(),
            crate::ops::primitives::Prefix::<m![Capacity % (Capacity / 4)]>::new(
                rows.div_ceil(32) * 8,
            ),
        ),
    );
    (codes, scales)
}
