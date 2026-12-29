//! Transfer only the live residual rows of the FP8 layer loop.
use super::{Capacity, Chip, Config, Rows, Width};
use crate::Module;
use crate::ops::normalization::span::{Fill, Owned, Span, Spill};
use crate::ops::normalization::{Offset, Part};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

pub(super) fn load<const C: Config>(
    device: &mut Device,
    buffer: &Rows<C>,
    tile: Live<(), Capacity>,
) -> Owned<Width<C>, Span> {
    if tile.rows() == Span::SIZE {
        return Fill.forward(device, (buffer, tile));
    }
    let mut rows = Owned::new();
    Load::<C>(buffer, &mut rows, tile.start()).prefix(device, tile.rows());
    rows
}

pub(super) fn store<const C: Config>(
    device: &mut Device,
    rows: &Owned<Width<C>, Span>,
    buffer: &mut Rows<C>,
    tile: Live<(), Capacity>,
) {
    if tile.rows() == Span::SIZE {
        Spill.forward(device, (buffer, rows, tile));
    } else {
        Store::<C>(rows, buffer, tile.start()).prefix(device, tile.rows());
    }
}

/// Each cluster owns a contiguous half-span. Decompose a partial half into aligned
/// power-of-two windows, so a one-token decode moves one hidden row.
trait Transfer {
    fn window<const OWNER: usize, const N: usize>(&mut self, device: &mut Device, at: usize);

    fn half<const OWNER: usize>(&mut self, device: &mut Device, count: usize) {
        if count == 256 {
            self.window::<OWNER, 256>(device, 0);
        } else {
            self.part::<OWNER, 128>(device, count);
            self.part::<OWNER, 64>(device, count);
            self.part::<OWNER, 32>(device, count);
            self.part::<OWNER, 16>(device, count);
            self.part::<OWNER, 8>(device, count);
            self.part::<OWNER, 4>(device, count);
            self.part::<OWNER, 2>(device, count);
            self.part::<OWNER, 1>(device, count);
        }
    }

    fn part<const OWNER: usize, const N: usize>(&mut self, device: &mut Device, count: usize) {
        if count / N % 2 == 1 {
            self.window::<OWNER, N>(device, count / (2 * N) * (2 * N));
        }
    }

    fn prefix(&mut self, device: &mut Device, count: usize) {
        self.half::<0>(device, count.min(256));
        if count > 256 {
            self.half::<1>(device, count - 256);
        }
    }
}

struct Load<'a, const C: Config>(&'a Rows<C>, &'a mut Owned<Width<C>, Span>, usize);
struct Store<'a, const C: Config>(&'a Owned<Width<C>, Span>, &'a mut Rows<C>, usize);

impl<const C: Config> Transfer for Load<'_, C> {
    fn window<const OWNER: usize, const N: usize>(&mut self, device: &mut Device, at: usize) {
        let start = self.2 + OWNER * Half::SIZE + at;
        let src = self.0.view().tile::<m![{Cap}], N,
            m![{Part<Width<C>>}, {Cap} = {N} # ({Cap} / 1), {Offset<Width<C>>}]>(start);
        // SAFETY: split the selected rows' padding into the cluster and local-row digits.
        let src = unsafe {
            src.reshape::<Chip, m![{Part<Width<C>>},
            {Cluster} = 1 # ({Cap} / 256), {Half} = {N} # 256, {Offset<Width<C>>}]>()
        };
        src.to_dm_view(
            &mut device.tdma,
            self.1
                .view_mut()
                .cluster_tile::<Cluster, 1, m![{Cluster} = 1 #{!} 2]>(OWNER)
                .tile::<Half, N, m![{Half} = {N} #{!} 256,{Offset<Width<C>>}]>(at),
        );
    }
}

impl<const C: Config> Transfer for Store<'_, C> {
    fn window<const OWNER: usize, const N: usize>(&mut self, device: &mut Device, at: usize) {
        let start = self.2 + OWNER * Half::SIZE + at;
        let dst = self.1.view_mut().tile::<m![{Cap}], N,
            m![{Part<Width<C>>}, {Cap} = {N} #{!} ({Cap} / 1), {Offset<Width<C>>}]>(start);
        // SAFETY: same strided window of N rows, at the same feature and row offsets.
        let dst = unsafe {
            dst.reshape::<Chip, m![{Part<Width<C>>},
            {Cluster} = 1 #{!} ({Cap} / 256), {Half} = {N} #{!} 256, {Offset<Width<C>>}]>(
            )
        };
        self.0
            .view()
            .cluster_tile::<Cluster, 1, m![{Cluster} = 1 # 2]>(OWNER)
            .tile::<Half, N, m![{Half} = {N} # 256,{Offset<Width<C>>}]>(at)
            .to_hbm_view(&mut device.tdma, dst);
    }
}

type Cap = Symbol<Capacity>;
type Half = m![Span % (Span / 2)];
type Cluster = m![Span / (Span / 2)];
