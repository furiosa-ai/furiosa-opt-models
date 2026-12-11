//! Depthwise causal 1D convolution with per-stream ring state over [`Module`].

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::load::Load;
use crate::ops::convolution::windowed::PadMode;
use crate::tensor::live::Small;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

/// Ring buffer holding the most recent `Taps` input rows (`Taps - 1` active history taps).
pub type ConvState<Taps, Channels, Chips = Chip> = HbmTensor<bf16, Chips, m![Taps, Channels]>;

type Cl<C> = m![C / (C / 2)];
type Sl<C> = m![C % (C / 2) / 16 # 256];
type RowDm<D, C, Chips> = DmTensor<D, Chips, Cl<C>, Sl<C>, m![C % 16]>;
type RowVrf<C, Chips> = VrfTensor<f32, Chips, Cl<C>, Sl<C>, m![C % 16]>;

/// Depthwise causal 1D convolution (`k = Taps`, default `4`) with mutable ring state.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(W))]
pub struct CausalConv1d<
    Taps: AxisName,
    Channels: AxisName,
    Chips: M = Chip,
    W = HbmTensor<bf16, Chips, m![Taps, Channels]>,
> {
    pub weight: W,
    shape: PhantomData<fn() -> (Taps, Channels, Chips)>,
}

impl<Taps: AxisName, Channels: AxisName, Chips: M, W> CausalConv1d<Taps, Channels, Chips, W> {
    pub const fn new(weight: W) -> Self {
        Self {
            weight,
            shape: PhantomData,
        }
    }
}

/// Stateful leaf, not a stateless op.
impl<X, Taps: AxisName, Channels: AxisName, Chips: M, W> !crate::Op<X>
    for CausalConv1d<Taps, Channels, Chips, W>
{
}

impl<Taps: AxisName, Channels: AxisName, Chips: M, W> CausalConv1d<Taps, Channels, Chips, W>
where
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    fn load_row<Rows: AxisName>(
        device: &mut Device,
        tensor: &HbmTensor<bf16, Chips, m![Rows, Channels]>,
        row: usize,
    ) -> RowDm<bf16, Channels, Chips> {
        tensor
            .view()
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Channels]>(row)
            .to_dm(&mut device.tdma)
    }

    fn store_row<Rows: AxisName>(
        device: &mut Device,
        src: &RowDm<bf16, Channels, Chips>,
        dst: &mut HbmTensor<bf16, Chips, m![Rows, Channels]>,
        row: usize,
    ) {
        src.view().to_hbm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Channels]>(row),
        );
    }

    fn to_vrf(device: &mut Device, src: &RowDm<bf16, Channels, Chips>) -> RowVrf<Channels, Chips> {
        device
            .sub
            .begin(src.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf()
    }

    fn mul_tap(
        device: &mut Device,
        src: &RowDm<bf16, Channels, Chips>,
        weight: &RowVrf<Channels, Chips>,
    ) -> RowDm<f32, Channels, Chips> {
        device
            .main
            .begin(src.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn add_f32(
        device: &mut Device,
        left: &RowDm<f32, Channels, Chips>,
        right: &RowDm<f32, Channels, Chips>,
    ) -> RowDm<f32, Channels, Chips> {
        let rhs: RowVrf<Channels, Chips> = device
            .sub
            .begin(right.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf();
        device
            .main
            .begin(left.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &rhs)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn cast_bf16(
        device: &mut Device,
        src: &RowDm<f32, Channels, Chips>,
    ) -> RowDm<bf16, Channels, Chips> {
        device
            .main
            .begin(src.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn convolve<R: AxisName>(
        &self,
        device: &mut Device,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &HbmTensor<bf16, Chips, m![R, Channels]>,
        live_rows: usize,
    ) -> HbmTensor<bf16, Chips, m![R, Channels]> {
        const {
            assert!(Taps::SIZE == 4, "causal conv1d ring expects 4 taps");
            assert!(PadMode::Causal.padding(Taps::SIZE).0 == 3);
            assert!(Channels::SIZE.is_multiple_of(32) && Channels::SIZE <= 8192);
        }
        let weight = self.weight.borrow();
        let w0_dm = Self::load_row(device, weight, 0);
        let w1_dm = Self::load_row(device, weight, 1);
        let w2_dm = Self::load_row(device, weight, 2);
        let w3_dm = Self::load_row(device, weight, 3);
        let w0 = Self::to_vrf(device, &w0_dm);
        let w1 = Self::to_vrf(device, &w1_dm);
        let w2 = Self::to_vrf(device, &w2_dm);
        let w3 = Self::to_vrf(device, &w3_dm);

        let mut h0 = Self::load_row(device, state, 0);
        let mut h1 = Self::load_row(device, state, 1);
        let mut h2 = Self::load_row(device, state, 2);
        let mut output: HbmTensor<bf16, Chips, m![R, Channels]> = HbmTensor::new();

        for row in 0..live_rows {
            let cur = Self::load_row(device, input, row);
            let p0 = Self::mul_tap(device, &h0, &w0);
            let p1 = Self::mul_tap(device, &h1, &w1);
            let s01 = Self::add_f32(device, &p0, &p1);
            let p2 = Self::mul_tap(device, &h2, &w2);
            let s012 = Self::add_f32(device, &s01, &p2);
            let p3 = Self::mul_tap(device, &cur, &w3);
            let sum = Self::add_f32(device, &s012, &p3);
            let y = Self::cast_bf16(device, &sum);
            Self::store_row(device, &y, &mut output, row);
            h0 = h1;
            h1 = h2;
            h2 = cur;
        }

        Self::store_row(device, &h0, state, 0);
        Self::store_row(device, &h1, state, 1);
        Self::store_row(device, &h2, state, 2);
        output
    }
}

impl<'x, Taps, Channels, R, Chips, W, Env>
    Module<&'x HbmTensor<bf16, Chips, m![R, Channels]>, Env, &mut ConvState<Taps, Channels, Chips>>
    for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Channels]>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x HbmTensor<bf16, Chips, m![R, Channels]>,
    ) -> Self::Output {
        self.convolve(device, state, input, R::SIZE)
    }
}

impl<'x, 'l, Taps, Channels, R, Chips, W, Env>
    Module<
        (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        Env,
        &mut ConvState<Taps, Channels, Chips>,
    > for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Channels]>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        (input, live): (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        let count = live.extent::<m![R]>().clamp(1, R::SIZE);
        self.convolve(device, state, input, count)
    }
}

impl<'x, Taps, Channels, R, Chips, W, Env>
    Module<
        &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
        Env,
        &mut ConvState<Taps, Channels, Chips>,
    > for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = Small<HbmTensor<bf16, Chips, m![R, Channels]>>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
    ) -> Self::Output {
        Small(self.convolve(device, state, &input.0, R::SIZE))
    }
}

impl<'x, 'l, Taps, Channels, R, Chips, W, Env>
    Module<
        (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        Env,
        &mut ConvState<Taps, Channels, Chips>,
    > for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = Small<HbmTensor<bf16, Chips, m![R, Channels]>>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        (input, live): (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        let count = live.extent::<m![R]>().clamp(1, R::SIZE);
        Small(self.convolve(device, state, &input.0, count))
    }
}
