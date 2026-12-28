//! Single-launch 4-PE framed waveform decoder (`WaveformSpanPe4` and concrete span aliases).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::super::*;
use super::{Block, Unit};

/// Single-launch 4-PE waveform synthesis (`block1 -> block2 -> block3 -> block4 -> output_head`).
#[derive(DeviceSend)]
pub struct WaveformSpanPe4<
    'a,
    R1: AxisName,
    R2: AxisName,
    R3: AxisName,
    R4: AxisName,
    ROut: AxisName,
    CopyTile: causal::FramedSlice,
    CopyStep: AxisName,
    B1T: causal::FramedSlice,
    B1U: causal::FramedSlice,
    B2T: causal::FramedSlice,
    B2U: causal::FramedSlice,
    B3T: causal::FramedSlice,
    B3U: causal::FramedSlice,
    B4T: causal::FramedSlice,
    B4U: causal::FramedSlice,
    const CRW: usize,
    const PAD0: usize,
    const PAD1: usize,
    const PAD2_IN: usize,
    const PAD2: usize,
    const PAD3_IN: usize,
    const PAD3: usize,
    const PAD4_IN: usize,
    const PAD4: usize,
    const PAD4_B: usize,
    const B1H1: usize,
    const B1H3: usize,
    const B1H9: usize,
    const B1URW: usize,
    const B2TRW: usize,
    const B2H1: usize,
    const B2H3: usize,
    const B2H9: usize,
    const B2URW: usize,
    const B3TRW: usize,
    const B3H1: usize,
    const B3H3: usize,
    const B3H9: usize,
    const B3URW: usize,
    const B4TRW: usize,
    const B4H1: usize,
    const B4H3: usize,
    const B4H9: usize,
    const B4URW: usize,
    const OUT_WAVE: usize,
> {
    pub block1_snake: &'a Snake<First>,
    pub block1_transpose: &'a [CausalConv<First, FirstOut, Tap2>; 4],
    pub block1_units: &'a [Unit<Second, CausalConv7Full<Second, SecondOut>>; 3],
    pub block2:
        &'a Block<CausalConv<Second, Phased2, Tap2>, Third, Second, CausalConv7<Third, ThirdOut>>,
    pub block3:
        &'a Block<CausalConv<Third, Phased3, Tap2>, Fourth, Third, CausalConv7<Fourth, FourthOut>>,
    pub block4: &'a Block<
        CausalConv2Full<Fourth, Phased4>,
        Fifth,
        Fourth,
        CausalConv7Full<Fifth, FifthOut>,
    >,
    pub snake: &'a Snake<Fifth>,
    pub output_head: &'a OutputConv7<Fifth>,
    pub marker: PhantomData<(
        R1,
        R2,
        R3,
        R4,
        ROut,
        CopyTile,
        CopyStep,
        B1T,
        B1U,
        B2T,
        B2U,
        B3T,
        B3U,
        B4T,
        B4U,
    )>,
}

macro_rules! define_waveform_span_pe4 {
    ($( $name:ident = ($($args:tt)*) );* $(;)?) => {
        $( pub type $name<'a> = WaveformSpanPe4<'a, $($args)*>; )*
    };
}

define_waveform_span_pe4!(
    WaveformSpan6Pe4  = (Rows1_6,  Rows2_6,  Rows3_6,  Rows4_6,  Rows4_8,  causal::CopyTile24, causal::Row3, Tile24, Tile192, Tile96,  Tile960,  Tile480, Tile3840, Tile3840,  Tile11520, 3, 24, 192, 192,  960,  960,  3840,  3840, 11520, 34560, 6, 24, 96,  96, 24, 6, 20, 60, 60, 30, 6, 20, 60, 60,  60, 6, 18, 90,  90, 15360);
    WaveformSpan8Pe4  = (Rows1_8,  Rows2_8,  Rows3_8,  Rows4_8,  Rows4_8,  causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile5120,  Tile15360, 4, 32, 256, 256, 1280, 2560, 10240, 20480, 61440, 61440, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80,  80, 6, 20, 60, 120, 15360);
    WaveformSpan16Pe4 = (Rows1_16, Rows2_16, Rows3_16, Rows4_16, Rows4_16, causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile5120,  Tile15360, 4, 32, 256, 256, 1280, 2560, 10240, 20480, 61440, 61440, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80,  80, 6, 20, 60, 120, 30720);
    WaveformSpan24Pe4 = (Rows1_24, Rows2_24, Rows3_24, Rows4_24, Rows4,    causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile5120,  Tile15360, 4, 32, 256, 256, 1280, 2560, 10240, 20480, 61440, 76800, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80,  80, 6, 20, 60, 120, 61440);
    WaveformSpan32Pe4 = (Rows1,    Rows2,    Rows3,    Rows4,    Rows4,    causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile10240, Tile30720, 4, 32, 256, 256, 1280, 2560, 10240, 20480, 61440, 61440, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80, 160, 6, 20, 60, 240, 61440);
    WaveformSpan48Pe4 = (Rows1_48, Rows2_48, Rows3_48, Rows4_48, Rows4_64, causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile10240, Tile30720, 4, 32, 256, 256, 1280, 2560, 10240, 10240, 30720, 92160, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80, 160, 6, 20, 60, 240, 61440);
    WaveformSpan64Pe4 = (Rows1_64, Rows2_64, Rows3_64, Rows4_64, Rows4_64, causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile10240, Tile30720, 4, 32, 256, 256, 1280, 2560, 10240, 20480, 61440, 61440, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80, 160, 6, 20, 60, 240, 61440);
    WaveformSpan80Pe4 = (Rows1_80, Rows2_80, Rows3_80, Rows4_80, Rows4_96, causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile10240, Tile30720, 4, 32, 256, 256, 1280, 2560, 10240, 10240, 30720, 92160, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80, 160, 6, 20, 60, 240, 61440);
    WaveformSpan96Pe4 = (Rows1_96, Rows2_96, Rows3_96, Rows4_96, Rows4_96, causal::CopyTile32, causal::Four, Tile32, Tile256, Tile128, Tile1280, Tile640, Tile5120, Tile10240, Tile30720, 4, 32, 256, 256, 1280, 2560, 10240, 10240, 30720, 61440, 8, 32, 64, 128, 32, 8, 20, 80, 80, 40, 8, 20, 80, 80, 160, 6, 20, 60, 240, 61440);
);

impl<
    X,
    R1: AxisName,
    R2: AxisName,
    R3: AxisName,
    R4: AxisName,
    ROut: AxisName,
    CopyTile: causal::FramedSlice,
    CopyStep: AxisName,
    B1T: causal::FramedSlice,
    B1U: causal::FramedSlice,
    B2T: causal::FramedSlice,
    B2U: causal::FramedSlice,
    B3T: causal::FramedSlice,
    B3U: causal::FramedSlice,
    B4T: causal::FramedSlice,
    B4U: causal::FramedSlice,
    const CRW: usize,
    const PAD0: usize,
    const PAD1: usize,
    const PAD2_IN: usize,
    const PAD2: usize,
    const PAD3_IN: usize,
    const PAD3: usize,
    const PAD4_IN: usize,
    const PAD4: usize,
    const PAD4_B: usize,
    const B1H1: usize,
    const B1H3: usize,
    const B1H9: usize,
    const B1URW: usize,
    const B2TRW: usize,
    const B2H1: usize,
    const B2H3: usize,
    const B2H9: usize,
    const B2URW: usize,
    const B3TRW: usize,
    const B3H1: usize,
    const B3H3: usize,
    const B3H9: usize,
    const B3URW: usize,
    const B4TRW: usize,
    const B4H1: usize,
    const B4H3: usize,
    const B4H9: usize,
    const B4URW: usize,
    const OUT_WAVE: usize,
> !Op<X>
    for WaveformSpanPe4<
        '_,
        R1,
        R2,
        R3,
        R4,
        ROut,
        CopyTile,
        CopyStep,
        B1T,
        B1U,
        B2T,
        B2U,
        B3T,
        B3U,
        B4T,
        B4U,
        CRW,
        PAD0,
        PAD1,
        PAD2_IN,
        PAD2,
        PAD3_IN,
        PAD3,
        PAD4_IN,
        PAD4,
        PAD4_B,
        B1H1,
        B1H3,
        B1H9,
        B1URW,
        B2TRW,
        B2H1,
        B2H3,
        B2H9,
        B2URW,
        B3TRW,
        B3H1,
        B3H3,
        B3H9,
        B3URW,
        B4TRW,
        B4H1,
        B4H3,
        B4H9,
        B4URW,
        OUT_WAVE,
    >
{
}

impl<
    'x,
    R0: AxisName,
    R1: AxisName,
    R2: AxisName,
    R3: AxisName,
    R4: AxisName,
    ROut: AxisName,
    CopyTile: causal::FramedSlice,
    CopyStep: AxisName,
    B1T: causal::FramedSlice,
    B1U: causal::FramedSlice,
    B2T: causal::FramedSlice,
    B2U: causal::FramedSlice,
    B3T: causal::FramedSlice,
    B3U: causal::FramedSlice,
    B4T: causal::FramedSlice,
    B4U: causal::FramedSlice,
    const CRW: usize,
    const PAD0: usize,
    const PAD1: usize,
    const PAD2_IN: usize,
    const PAD2: usize,
    const PAD3_IN: usize,
    const PAD3: usize,
    const PAD4_IN: usize,
    const PAD4: usize,
    const PAD4_B: usize,
    const B1H1: usize,
    const B1H3: usize,
    const B1H9: usize,
    const B1URW: usize,
    const B2TRW: usize,
    const B2H1: usize,
    const B2H3: usize,
    const B2H9: usize,
    const B2URW: usize,
    const B3TRW: usize,
    const B3H1: usize,
    const B3H3: usize,
    const B3H9: usize,
    const B3URW: usize,
    const B4TRW: usize,
    const B4H1: usize,
    const B4H3: usize,
    const B4H9: usize,
    const B4URW: usize,
    const OUT_WAVE: usize,
    E,
> Module<&'x HbmTensor<bf16, Chip, m![R0, First]>, E, &mut ()>
    for WaveformSpanPe4<
        '_,
        R1,
        R2,
        R3,
        R4,
        ROut,
        CopyTile,
        CopyStep,
        B1T,
        B1U,
        B2T,
        B2U,
        B3T,
        B3U,
        B4T,
        B4U,
        CRW,
        PAD0,
        PAD1,
        PAD2_IN,
        PAD2,
        PAD3_IN,
        PAD3,
        PAD4_IN,
        PAD4,
        PAD4_B,
        B1H1,
        B1H3,
        B1H9,
        B1URW,
        B2TRW,
        B2H1,
        B2H3,
        B2H9,
        B2URW,
        B3TRW,
        B3H1,
        B3H3,
        B3H9,
        B3URW,
        B4TRW,
        B4H1,
        B4H3,
        B4H9,
        B4URW,
        OUT_WAVE,
    >
{
    type Output = HbmTensor<bf16, Chip, m![ROut]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![R0, First]>,
    ) -> Self::Output {
        use causal::{
            Four, Pad128, frame_snake_input_pe4, run_block1_transpose_presnaked_pe4,
            run_output_framed_pe4, run_snake_residual_into_framed_pe4, run_snake2_full_framed_pe4,
            run_snake2_split_framed_pe4, run_snake7_framed_pe4, run_snake7_full_framed_pe4,
            zero_lead_at_pe4,
        };
        const {
            assert!(R1::SIZE == 8 * R0::SIZE && R2::SIZE == 5 * R1::SIZE);
            assert!(R3::SIZE == 4 * R2::SIZE && R4::SIZE == 3 * R3::SIZE);
            assert!(ROut::SIZE >= R4::SIZE && PAD4 + ROut::SIZE <= R4::SIZE + PAD4_B);
            assert!(PAD1 == 8 * PAD0 && PAD1 >= 128 && PAD2 == 5 * PAD2_IN && PAD2 >= 128);
            assert!(PAD3 == 4 * PAD3_IN && PAD3 >= 128 && PAD4 == 3 * PAD4_IN && PAD4 >= 128);
        }

        macro_rules! run_pingpong_units {
            ($conv_fn:ident, $units:expr, $r:ty, $fra:ty, $frb:ty, $ch:ty, $ch_out:ty, $tile:ty, $pad:expr, $h1:expr, $h3:expr, $h9:expr, $urw:expr, $a:ident, $b:ident) => {{
                let f0: HbmTensor<bf16, Chip, m![$r, $ch]> = unsafe {
                    $conv_fn::<$r, $fra, $ch, $ch_out, $tile, $pad, 1, $h1, $urw>(
                        device, &$units[0].act1, &$units[0].conv1, &$a,
                    ).reshape()
                };
                run_snake_residual_into_framed_pe4::<$r, $fra, $frb, $ch, $ch_out, Tap1, $tile, $pad>(
                    device, &$units[0].act2, &$units[0].conv2, &f0, &$a, &mut $b,
                );
                drop(f0);

                let f1: HbmTensor<bf16, Chip, m![$r, $ch]> = unsafe {
                    $conv_fn::<$r, $frb, $ch, $ch_out, $tile, $pad, 3, $h3, $urw>(
                        device, &$units[1].act1, &$units[1].conv1, &$b,
                    ).reshape()
                };
                run_snake_residual_into_framed_pe4::<$r, $frb, $fra, $ch, $ch_out, Tap1, $tile, $pad>(
                    device, &$units[1].act2, &$units[1].conv2, &f1, &$b, &mut $a,
                );
                drop(f1);

                let f2: HbmTensor<bf16, Chip, m![$r, $ch]> = unsafe {
                    $conv_fn::<$r, $fra, $ch, $ch_out, $tile, $pad, 9, $h9, $urw>(
                        device, &$units[2].act1, &$units[2].conv1, &$a,
                    ).reshape()
                };
                run_snake_residual_into_framed_pe4::<$r, $fra, $frb, $ch, $ch_out, Tap1, $tile, $pad>(
                    device, &$units[2].act2, &$units[2].conv2, &f2, &$a, &mut $b,
                );
                drop(f2);
            }};
        }

        // Block 1
        let mut first_buf: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R0, PAD0>> }, First]> =
            HbmTensor::new();
        frame_snake_input_pe4::<R0, FramedAxis<R0, PAD0>, CopyTile, CopyStep, First, PAD0, CRW>(
            device,
            self.block1_snake,
            x,
            &mut first_buf,
        );
        let mut second_phased: HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<FramedAxis<R0, PAD0>> }, Four, FirstOut],
        > = HbmTensor::new();
        run_block1_transpose_presnaked_pe4::<
            R0,
            FramedAxis<R0, PAD0>,
            FramedAxis<R0, PAD0>,
            First,
            FirstOut,
            Tap2,
            B1T,
            PAD0,
            PAD0,
        >(
            device,
            self.block1_transpose,
            &first_buf,
            &mut second_phased,
        );
        drop(first_buf);
        let mut second_a: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R1, PAD1>> }, Second]> =
            unsafe { second_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R1, PAD1>, Pad128, Second>(device, &mut second_a, PAD1 - 128);
        let mut second_b: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R1, PAD1>> }, Second]> =
            HbmTensor::new();
        zero_lead_at_pe4::<FramedAxis<R1, PAD1>, Pad128, Second>(device, &mut second_b, PAD1 - 128);
        run_pingpong_units!(
            run_snake7_full_framed_pe4, self.block1_units,
            R1, FramedAxis<R1, PAD1>, FramedAxis<R1, PAD1>, Second, SecondOut, B1U, PAD1, B1H1, B1H3, B1H9, B1URW, second_a, second_b
        );
        drop(second_a);

        macro_rules! run_split_block {
            ($blk:expr, $rin:ty, $rout:ty, $cin:ty, $ph:ty, $c:ty, $co:ty, $bt:ty, $bu:ty, $pin:expr, $pout_in:expr, $pout:expr, $trw:expr, $h1:expr, $h3:expr, $h9:expr, $urw:expr, $src:ident) => {{
                let mut phased: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<$rin, $pout_in>> }, $ph]> = HbmTensor::new();
                run_snake2_split_framed_pe4::<$rin, FramedAxis<$rin, $pin>, FramedAxis<$rin, $pout_in>, $cin, $ph, Tap2, $bt, $pin, $pout_in, $trw>(
                    device, &$blk.snake, &$blk.transpose, &$src, &mut phased,
                );
                drop($src);
                let mut a: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<$rout, $pout>> }, $c]> = unsafe { phased.reshape() };
                zero_lead_at_pe4::<FramedAxis<$rout, $pout>, Pad128, $c>(device, &mut a, $pout - 128);
                let mut b: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<$rout, $pout>> }, $c]> = HbmTensor::new();
                zero_lead_at_pe4::<FramedAxis<$rout, $pout>, Pad128, $c>(device, &mut b, $pout - 128);
                run_pingpong_units!(run_snake7_framed_pe4, $blk.units, $rout, FramedAxis<$rout, $pout>, FramedAxis<$rout, $pout>, $c, $co, $bu, $pout, $h1, $h3, $h9, $urw, a, b);
                drop(a);
                b
            }};
        }
        let third_b = run_split_block!(
            self.block2,
            R1,
            R2,
            Second,
            Phased2,
            Third,
            ThirdOut,
            B2T,
            B2U,
            PAD1,
            PAD2_IN,
            PAD2,
            B2TRW,
            B2H1,
            B2H3,
            B2H9,
            B2URW,
            second_b
        );
        let fourth_b = run_split_block!(
            self.block3,
            R2,
            R3,
            Third,
            Phased3,
            Fourth,
            FourthOut,
            B3T,
            B3U,
            PAD2,
            PAD3_IN,
            PAD3,
            B3TRW,
            B3H1,
            B3H3,
            B3H9,
            B3URW,
            third_b
        );

        // Block 4
        let mut fifth_phased: HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<FramedAxis<R3, PAD4_IN>> }, Phased4],
        > = HbmTensor::new();
        run_snake2_full_framed_pe4::<
            R3,
            FramedAxis<R3, PAD3>,
            FramedAxis<R3, PAD4_IN>,
            Fourth,
            Phased4,
            B4T,
            PAD3,
            PAD4_IN,
            B4TRW,
        >(
            device,
            &self.block4.snake,
            &self.block4.transpose,
            &fourth_b,
            &mut fifth_phased,
        );
        drop(fourth_b);
        let mut fifth_a: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R4, PAD4>> }, Fifth]> =
            unsafe { fifth_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R4, PAD4>, Pad128, Fifth>(device, &mut fifth_a, PAD4 - 128);
        let mut fifth_b: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R4, PAD4_B>> }, Fifth]> =
            HbmTensor::new();
        zero_lead_at_pe4::<FramedAxis<R4, PAD4_B>, Pad128, Fifth>(device, &mut fifth_b, PAD4 - 128);
        run_pingpong_units!(
            run_snake7_full_framed_pe4, self.block4.units,
            R4, FramedAxis<R4, PAD4>, FramedAxis<R4, PAD4_B>, Fifth, FifthOut, B4U, PAD4, B4H1, B4H3, B4H9, B4URW, fifth_a, fifth_b
        );
        drop(fifth_a);

        run_output_framed_pe4::<ROut, FramedAxis<R4, PAD4_B>, Fifth, PAD4, OUT_WAVE>(
            device,
            self.snake,
            self.output_head,
            &fifth_b,
        )
    }
}
