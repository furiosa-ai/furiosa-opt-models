//! 1-cluster (`m![1]`, 256-slice) 4-PE linear projection and 2-layer SiLU MLP ops.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![Tile32 = 32, Half1024 = 1024, TwoHalves = 2];

type Dm1<D, S, E> = DmTensor<D, Chip, m![1], S, E>;
type Vrf1<D, S, E> = VrfTensor<D, Chip, m![1], S, E>;
type Trf1<D, S, L, E> = TrfTensor<D, Chip, m![1], S, L, E>;
type Hbm1<D, E> = HbmTensor<D, Chip, E>;

/// Number of 32-row tiles in `R`.
#[derive(Clone, Debug)]
pub struct RowTiles32Axis<R>(PhantomData<R>);

impl<R: AxisName> AxisName for RowTiles32Axis<R> {
    const NAME: Ident = Ident::new("RowTiles32");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(Tile32::SIZE));
        R::SIZE / Tile32::SIZE
    };
}

pub type Tiles32<R> = Symbol<RowTiles32Axis<R>>;

/// 1/16th of an input width (`OutBlocks=16 x InParts=16 = 256` slices on 1 cluster).
#[derive(Clone, Debug)]
pub struct SixteenthAxis<A>(PhantomData<A>);

impl<A: AxisName> AxisName for SixteenthAxis<A> {
    const NAME: Ident = Ident::new("SixteenthAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(16));
        A::SIZE / 16
    };
}

pub type SixteenthOf<A> = Symbol<SixteenthAxis<A>>;

/// 1-cluster (`m![1]`, 256-slice) biased affine projection `[R, In] -> [R, 1024]`:
/// `16` blocks of `64` x `16` parts of `In / 16`, `Broadcast1(8, 16)` (`InnerTime = 64`),
/// hoisted TRF weight + VRF bias across `R / 32` tiles.
#[derive(DeviceSend)]
pub struct SingleLinear1024Pe4<In: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![Half1024 / 64, In / ({ SixteenthOf<In> }), Half1024 % 64, In % ({ SixteenthOf<In> })],
    >,
    pub bias: HbmTensor<f32, Chip, m![Half1024]>,
}

impl<In: AxisName> SingleLinear1024Pe4<In> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        const { assert!(In::SIZE.is_multiple_of(256) && 64 * (In::SIZE / 16) <= 32768) };
        let packed = pack_weight_4d_pe4(Half1024::SIZE / 64, 16, 64, In::SIZE / 16, 0, coeff);
        let biases: Vec<f32> = (0..Half1024::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        Half1024 / 64,
                        In / ({ SixteenthOf<In> }),
                        Half1024 % 64,
                        In % ({ SixteenthOf<In> })
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Half1024]>::from_vec(biases))?,
        })
    }

    pub fn run<R: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, In]>,
    ) -> HbmTensor<bf16, Chip, m![R, Half1024]> {
        const { assert!(R::SIZE.is_multiple_of(Tile32::SIZE)) };
        type Sl<In> = m![Half1024 / 512, Half1024 % 512 / 64, In / ({ SixteenthOf<In> })];
        type SrcSl<In> = m![Half1024 / 512, Tile32 % 8, In / ({ SixteenthOf<In> })];
        type Red = m![Half1024 / 64, 1 # 16];

        let w_dm: Dm1<bf16, Sl<In>, m![Half1024 % 64, In % ({ SixteenthOf<In> })]> =
            self.weight.to_dm(&mut device.tdma);
        let w_trf: Trf1<
            bf16,
            Sl<In>,
            m![Half1024 % 8],
            m![Half1024 % 64 / 8, In % ({ SixteenthOf<In> }) / 16, In % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Half1024 % 8, Half1024 % 64 / 8, In % ({ SixteenthOf<In> }) / 16], m![In % 16]>()
            .collect::<m![Half1024 % 8, Half1024 % 64 / 8, In % ({ SixteenthOf<In> }) / 16], m![In % 16 # 16]>()
            .to_trf();
        drop(w_dm);

        let b_dm: Dm1<f32, Red, m![Half1024 % 64]> = self.bias.to_dm(&mut device.tdma);
        let b_vrf: Vrf1<f32, Red, m![Half1024 % 64]> = device
            .sub
            .begin(b_dm.view())
            .fetch::<m![Half1024 % 64 / 8], m![Half1024 % 8]>()
            .collect::<m![Half1024 % 64 / 8], m![Half1024 % 8]>()
            .to_vrf();

        // SAFETY: `R == Tiles32<R> * Tile32`.
        let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles32<R> }, Tile32, In]> =
            unsafe { input.view().reshape() };
        let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles32<R> }, Tile32, Half1024]> =
            HbmTensor::new();

        #[unroll]
        for tile in 0..RowTiles32Axis::<R>::SIZE {
            let x_src: Dm1<bf16, SrcSl<In>, m![Tile32 / 8, In % ({ SixteenthOf<In> })]> = x_tiled
                .tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    Tile32,
                    In
                ]>(tile)
                .to_dm(&mut device.tdma);
            let out_dm: Dm1<bf16, Red, m![Tile32 / 8, Tile32 % 8, Half1024 % 64]> = device
                .main
                .begin(x_src.view())
                .fetch::<m![Tile32 / 8, In % ({ SixteenthOf<In> }) / 16], m![In % 16]>()
                .switch::<Sl<In>, m![Tile32 / 8, In % ({ SixteenthOf<In> }) / 16, Tile32 % 8]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 16,
                    },
                )
                .collect::<m![Tile32 / 8, In % ({ SixteenthOf<In> }) / 16, Tile32 % 8], m![In % 16 # 16]>()
                .contract_outer::<
                    m![Tile32 / 8, In % ({ SixteenthOf<In> }) / 16, Tile32 % 8, Half1024 % 64 / 8],
                    m![In % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8]>()
                .contract_lane::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8], m![Half1024 % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<Red, m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 4], m![Half1024 % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &b_vrf)
                .vector_widen_concat::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8], m![Half1024 % 8]>()
                .vector_final()
                .cast::<bf16, m![Half1024 % 8 # 16]>()
                .commit_trim::<m![Half1024 % 8]>()
                .commit();
            out_dm.view().to_hbm_view(
                &mut device.tdma,
                out_tiled.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                    Tile32,
                    Half1024
                ]>(tile),
            );
        }

        // SAFETY: `Tiles32<R> * Tile32 == R`.
        unsafe { out_tiled.reshape() }
    }
}

/// 1-cluster (`m![1]`, 256-slice) single-launch 2-layer SiLU MLP (`fc1 -> SiLU -> fc2`,
/// `[R, In] -> [R, Inner] -> [R, Out]`) for 4-PE half-chip serving (`Inner == Out == 2048`).
#[derive(DeviceSend)]
pub struct TextProjPe4<In: AxisName, Inner: AxisName, Out: AxisName> {
    pub fc1: [SingleLinear1024Pe4<In>; TwoHalves::SIZE],
    pub fc2: [SingleLinear1024Pe4<Inner>; TwoHalves::SIZE],
    marker: PhantomData<Out>,
}

impl<In: AxisName, Inner: AxisName, Out: AxisName> TextProjPe4<In, Inner, Out> {
    pub fn load_paths(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        fc1_path: &str,
        fc2_path: &str,
    ) -> Result<Self, LoadError> {
        const { assert!(Inner::SIZE == 2 * Half1024::SIZE && Out::SIZE == 2 * Half1024::SIZE) };
        let (w1, b1) = cx.field("fc1", fc1_path, |cx| {
            let w = cx.field("weight", "weight", |cx| {
                cx.floats(from, &[Inner::SIZE, In::SIZE])
            })?;
            let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Inner::SIZE]))?;
            Ok::<_, LoadError>((w, b))
        })?;
        let (w2, b2) = cx.field("fc2", fc2_path, |cx| {
            let w = cx.field("weight", "weight", |cx| {
                cx.floats(from, &[Out::SIZE, Inner::SIZE])
            })?;
            let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Out::SIZE]))?;
            Ok::<_, LoadError>((w, b))
        })?;
        Ok(Self {
            fc1: pack_linear_pair::<In>(cx, &w1, &b1, In::SIZE)?,
            fc2: pack_linear_pair::<Inner>(cx, &w2, &b2, Inner::SIZE)?,
            marker: PhantomData,
        })
    }
}

impl<X, In: AxisName, Inner: AxisName, Out: AxisName> !Op<X> for TextProjPe4<In, Inner, Out> {}

impl<'x, R: AxisName, In: AxisName, Inner: AxisName, Out: AxisName, E>
    Module<&'x HbmTensor<bf16, Chip, m![R, In]>, E, &mut ()> for TextProjPe4<In, Inner, Out>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![R, In]>,
    ) -> Self::Output {
        const { assert!(R::SIZE <= 128 && Inner::SIZE == 2048 && Out::SIZE == 2048) };
        let mid: HbmTensor<bf16, Chip, m![R, Inner]> =
            run_linear_pair_pe4::<In, Inner, R>(device, &self.fc1, input);

        // Exact FP32 SiLU rounded once to BF16 across 256 slices (`m![Inner / 8]`).
        let mid_dm: Dm1<bf16, m![Inner / 8], m![R, Inner % 8]> = mid.to_dm(&mut device.tdma);
        let act_dm: Dm1<bf16, m![Inner / 8], m![R, Inner % 8]> = device
            .main
            .begin(mid_dm.view())
            .fetch::<m![R], m![Inner % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R], m![Inner % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R, Inner % 8 / 4], m![Inner % 4]>()
            .vector_silu()
            .vector_widen_concat::<m![R], m![Inner % 8]>()
            .vector_final()
            .cast::<bf16, m![Inner % 8 # 16]>()
            .commit_trim::<m![Inner % 8]>()
            .commit();
        let act: HbmTensor<bf16, Chip, m![R, Inner]> = act_dm.to_hbm(&mut device.tdma);

        run_linear_pair_pe4::<Inner, Out, R>(device, &self.fc2, &act)
    }
}

fn pack_weight_4d_pe4(
    out_blocks: usize,
    in_parts: usize,
    block_size: usize,
    part_size: usize,
    out_base: usize,
    coeff: impl Fn(usize, usize) -> f32,
) -> Vec<bf16> {
    let mut packed = Vec::with_capacity(out_blocks * block_size * in_parts * part_size);
    for b in 0..out_blocks {
        for ch in 0..in_parts {
            for w in 0..block_size {
                let out = out_base + b * block_size + w;
                for p in 0..part_size {
                    packed.push(bf16::from_f32(coeff(out, ch * part_size + p)));
                }
            }
        }
    }
    packed
}

fn pack_linear_pair<In: AxisName>(
    cx: &mut Context<'_>,
    w: &[f32],
    b: &[f32],
    in_stride: usize,
) -> Result<[SingleLinear1024Pe4<In>; TwoHalves::SIZE], LoadError> {
    let lo =
        SingleLinear1024Pe4::<In>::pack(cx, |out, inp| w[out * in_stride + inp], |out| b[out])?;
    let hi = SingleLinear1024Pe4::<In>::pack(
        cx,
        |out, inp| w[(Half1024::SIZE + out) * in_stride + inp],
        |out| b[Half1024::SIZE + out],
    )?;
    Ok([lo, hi])
}

fn run_linear_pair_pe4<In: AxisName, Out: AxisName, R: AxisName>(
    device: &mut Device,
    pair: &[SingleLinear1024Pe4<In>; TwoHalves::SIZE],
    input: &Hbm1<bf16, m![R, In]>,
) -> Hbm1<bf16, m![R, Out]> {
    const { assert!(TwoHalves::SIZE * Half1024::SIZE == Out::SIZE) };
    let h0 = pair[0].run(device, input);
    let h1 = pair[1].run(device, input);
    let mut halves: Hbm1<bf16, m![R, TwoHalves, Half1024]> = HbmTensor::new();
    h0.view().to_hbm_view(
        &mut device.tdma,
        halves
            .view_mut()
            .tile::<m![TwoHalves], 1, m![R, TwoHalves = 1 #{!} 2, Half1024]>(0),
    );
    h1.view().to_hbm_view(
        &mut device.tdma,
        halves
            .view_mut()
            .tile::<m![TwoHalves], 1, m![R, TwoHalves = 1 #{!} 2, Half1024]>(1),
    );
    // SAFETY: `TwoHalves * Half1024 == Out`.
    unsafe { halves.reshape() }
}

#[cfg(test)]
#[allow(clippy::arbitrary_source_item_ordering)]
mod tests {
    use super::{RowTiles32Axis, SixteenthAxis, pack_weight_4d_pe4};
    use furiosa_opt_std::prelude::*;

    axes![R32 = 32, R128 = 128, In1024 = 1024, In2048 = 2048];

    #[test]
    fn pe4_linear_axes_and_weight_packing() {
        assert_eq!(RowTiles32Axis::<R32>::SIZE, 1);
        assert_eq!(RowTiles32Axis::<R128>::SIZE, 4);
        assert_eq!(SixteenthAxis::<In1024>::SIZE, 64);
        assert_eq!(SixteenthAxis::<In2048>::SIZE, 128);

        let packed = pack_weight_4d_pe4(2, 4, 8, 16, 100, |o, i| (o * 1000 + i) as f32);
        assert_eq!(packed.len(), 2 * 4 * 8 * 16);
        // b=0, ch=0, w=0, p=0 -> out=100, in=0 -> 100000 (bf16 rounded)
        assert_eq!(packed[0], bf16::from_f32(100_000.0));
        // b=0, ch=1, w=0, p=0 -> out=100, in=16 -> index = 8 * 16 = 128
        assert_eq!(packed[8 * 16], bf16::from_f32(100_016.0));
    }
}
