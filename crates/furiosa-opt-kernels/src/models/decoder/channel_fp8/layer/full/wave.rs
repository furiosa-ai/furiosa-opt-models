//! What both register-bound stages of a full launch share: a wave's rows on their way to the
//! register, where a slice keeps 16 of them with all their features.

use furiosa_opt_std::prelude::*;

use super::super::super::{Capacity, Hidden};
use super::super::{map::*, whole::tile::*};
use crate::Module;
use crate::ops::{
    functional::linear::scale::Quantize,
    primitives::method::{Direct, Sub, Target},
};
use crate::tensor::{parallel::Chip, quant::scaled::Fp8Channel};

axes![Wave = 2, Quarter = 4];

const _: () = assert!(
    Capacity::SIZE == Wave::SIZE * Quarter::SIZE * R::SIZE,
    "a full launch is two waves of four tiles"
);

// # A wave's rows as their norm takes them
type Own = m![Quarter, R % 8];
type NormS = m![R / 8, Hidden / 256];
type NormOf<D> = DmTensor<D, Chip, ClRep, NormS, m![{ Own }, Hidden % 256]>;
pub(super) type NormRows = NormOf<bf16>;
type NormCodes = Quantize<
    Fp8Channel,
    NormOf<f8e4m3>,
    DmTensor<f32, Chip, ClRep, m![R / 8, 16], Own>,
    Direct<Sub>,
>;

// # And as its contraction does, 16 in each slice of every group
pub(super) type Row16 = m![R % 16];
pub(super) type RowSlices = m![Quarter, R / 16];
pub(super) type RowS = m![8, { RowSlices }];
pub(super) type RowsDm = DmTensor<f8e4m3, Chip, ClRep, RowS, m![{ Row16 }, Hidden]>;
pub(super) type ScalesDm = DmTensor<f32, Chip, ClRep, RowS, Row16>;
pub(super) type RowsTrf = TrfTensor<
    f8e4m3,
    Chip,
    ClRep,
    RowS,
    m![R % 8],
    m![
        R % 16 / 8,
        Hidden % 128 / 32,
        Hidden / 128,
        Hidden % 128 % 32
    ],
>;
pub(super) type ByRow = VrfTensor<f32, Chip, ClRep, RowS, Row16>;

/// Both waves' codes and scales in HBM.
pub(super) struct WaveCodes {
    codes: HbmTensor<f8e4m3, Chip, m![Wave, Quarter, R, Hidden]>,
    scales: HbmTensor<f32, Chip, m![Wave, Quarter, R, 1]>,
}

impl WaveCodes {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            codes: HbmTensor::new(),
            scales: HbmTensor::new(),
        }
    }
}

/// A wave's rows normed on `Sub`.
pub(super) struct Normed<const EPSILON: usize>;

impl<const EPSILON: usize> Module<(&NormRows, &NormGain)> for Normed<EPSILON> {
    type Output = NormRows;

    #[inline]
    fn forward(&self, device: &mut Device, rows: (&NormRows, &NormGain)) -> NormRows {
        Target::<_, NormRows, Direct<Sub>>::new(HiddenNorm::<EPSILON>::new(()))
            .forward(device, rows)
    }
}

/// Wave `usize` of the normed rows, as codes and scales in HBM.
pub(super) struct Coded;

impl Module<(WaveCodes, usize, &NormRows)> for Coded {
    type Output = WaveCodes;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (mut into, wave, x): (WaveCodes, usize, &NormRows),
    ) -> WaveCodes {
        let x = NormCodes::new().forward(device, x);
        x.codes.view().to_hbm_view(
            &mut device.tdma,
            (into.codes.view_mut())
                .tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, Quarter, R, Hidden]>(wave),
        );
        let stored = Spread::<DmTensor<f32, Chip, ClRep, m![R / 8, 1 # 16], Own>>::new()
            .forward(device, &x.scales);
        stored.view().to_hbm_view(
            &mut device.tdma,
            (into.scales.view_mut())
                .tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, Quarter, R, 1]>(wave),
        );
        into
    }
}

/// A wave's rows and their scales where the register's slices read them.
pub(super) struct Staged {
    rows: RowsDm,
    scales: ScalesDm,
}

impl Staged {
    pub(super) fn unwritten() -> Self {
        Self {
            rows: RowsDm::new(),
            scales: ScalesDm::new(),
        }
    }
}

/// Wave `usize` in place of the staged one, which its register holds by then.
pub(super) struct Stage;

impl Module<(Staged, &WaveCodes, usize)> for Stage {
    type Output = Staged;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (mut into, from, wave): (Staged, &WaveCodes, usize),
    ) -> Staged {
        (from.codes.view())
            .tile::<m![Wave], 1, m![Wave = 1 # Wave, Quarter, R, Hidden]>(wave)
            .to_dm_view(&mut device.tdma, into.rows.view_mut());
        (from.scales.view())
            .tile::<m![Wave], 1, m![Wave = 1 # Wave, Quarter, R, 1]>(wave)
            .to_dm_view(&mut device.tdma, into.scales.view_mut());
        into
    }
}

/// A staged wave in the registers.
pub(super) struct Register;

impl Module<&Staged> for Register {
    type Output = (RowsTrf, ByRow);

    #[inline]
    fn forward(&self, device: &mut Device, staged: &Staged) -> Self::Output {
        let rows = Load::<RowsTrf>::new().forward(device, &staged.rows);
        (rows, Fill::<ByRow>::new().forward(device, &staged.scales))
    }
}
