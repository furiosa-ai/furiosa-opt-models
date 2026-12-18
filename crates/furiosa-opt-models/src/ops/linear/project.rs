//! Live HBM rows projected by their retained weight form. Native block FP8 keeps its codes,
//! block scales and 128-input activation groups instead of folding them into row-scaled FP8.

use super::kernel::Stored;
use super::{Affine, Matrix};
use crate::Op;
use crate::tensor::form::BlockScaled;
use crate::tensor::form::fp8::{Block, Scales};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use core::borrow::Borrow;
use furiosa_opt_std::prelude::*;

/// An existing row envelope with a contiguous-row copy operation. Copies stay on the device;
/// selecting one row does not allocate or read the envelope's capacity on the host.
pub(crate) trait Rows: Stored {
    type Width: AxisName;

    fn read_row(
        &self,
        device: &mut Device,
        row: usize,
        output: &mut HbmTensor<bf16, Chip, m![{ Symbol<Self::Width> }]>,
    );

    fn write_row(
        &mut self,
        device: &mut Device,
        row: usize,
        input: &HbmTensor<bf16, Chip, m![{ Symbol<Self::Width> }]>,
    );
}

impl<R: AxisName, W: AxisName> Rows for HbmTensor<bf16, Chip, m![R, W]> {
    type Width = W;

    fn read_row(&self, device: &mut Device, row: usize, output: &mut HbmTensor<bf16, Chip, m![W]>) {
        self.view()
            .tile::<m![R], 1, m![R = 1 # R, W]>(row)
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    fn write_row(&mut self, device: &mut Device, row: usize, input: &HbmTensor<bf16, Chip, m![W]>) {
        input.view().to_hbm_view(
            &mut device.tdma,
            self.view_mut().tile::<m![R], 1, m![R = 1 #{!} R, W]>(row),
        );
    }
}

impl<R: AxisName, W: AxisName> Rows for HbmTensor<bf16, Chip, m![R / 8, W / 16, R % 8, W % 16]> {
    type Width = W;

    fn read_row(&self, device: &mut Device, row: usize, output: &mut HbmTensor<bf16, Chip, m![W]>) {
        self.view()
            .tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), W / 16, R % 8, W % 16]>(row / 8)
            .tile::<m![R % 8], 1, m![R / 8 = 1 # (R / 8), W / 16, R % 8 = 1 # 8, W % 16]>(row % 8)
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    fn write_row(&mut self, device: &mut Device, row: usize, input: &HbmTensor<bf16, Chip, m![W]>) {
        input.view().to_hbm_view(
            &mut device.tdma,
            self.view_mut()
                .tile::<m![R / 8], 1, m![R / 8 = 1 #{!} (R / 8), W / 16, R % 8, W % 16]>(row / 8)
                .tile::<m![R % 8], 1, m![R / 8 = 1 #{!} (R / 8), W / 16, R % 8 = 1 #{!} 8, W % 16]>(
                    row % 8,
                ),
        );
    }
}

/// A weight's live-row projection. Dense and row-scaled forms retain their existing band
/// contraction; native block FP8 uses the existing block contraction for each live row.
/// Callers select a live period or span no wider than the output row envelope.
pub(crate) trait Project {
    type In: AxisName;
    type Out: AxisName;

    fn project<R, W, S, O>(
        &self,
        device: &mut Device,
        live: Live<(), R>,
        input: &S,
        output: &mut O,
    ) where
        R: AxisName,
        W: AxisName,
        S: Rows<Rows = R, Width = Self::In>,
        O: Rows<Rows = W, Width = Self::Out>;
}

impl<T: Matrix> Project for T {
    type In = T::In;
    type Out = T::Out;

    fn project<R, W, S, O>(&self, device: &mut Device, live: Live<(), R>, input: &S, output: &mut O)
    where
        R: AxisName,
        W: AxisName,
        S: Rows<Rows = R, Width = Self::In>,
        O: Rows<Rows = W, Width = Self::Out>,
    {
        super::kernel::project_matrix(&Affine::new(self, ()), device, live, input, output);
    }
}

impl<I: AxisName, O: AxisName, K, V> Project
    for BlockScaled<I, O, f8e4m3, f32, Scales<I, O>, Block, Chip, K, V>
where
    K: Borrow<HbmTensor<f8e4m3, Chip, m![O, I]>>,
    V: Borrow<HbmTensor<f32, Chip, Scales<I, O>>>,
{
    type In = I;
    type Out = O;

    fn project<R, W, S, T>(&self, device: &mut Device, live: Live<(), R>, input: &S, output: &mut T)
    where
        R: AxisName,
        W: AxisName,
        S: Rows<Rows = R, Width = I>,
        T: Rows<Rows = W, Width = O>,
    {
        // Period::lines bounds the range by its period; output::span and swiglu use their
        // bounded span. This is the same caller contract as project_matrix: a dynamic
        // assertion here would become an unsupported device panic, not a host validation.
        if live.rows() == 0 {
            return;
        }
        // One reusable input row; the output envelope remains the caller's live-row shape.
        // The scalar block kernel keeps each 128-input sum's two FP32 scales before reduction.
        let mut row = HbmTensor::<bf16, Chip, m![I]>::new();
        for at in 0..live.rows() {
            input.read_row(device, live.start() + at, &mut row);
            let projected = self.forward(device, row.view());
            output.write_row(device, at, &projected);
        }
    }
}

#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;
