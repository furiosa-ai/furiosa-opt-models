//! 4-PE single-cluster fused 256-slice codebook gather + quantization projection launches.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::super::{CausalConv, CausalDense1, Frames, Frames32, Frames64, Tap1, Tile32, Tile64};
use super::*;

type Dm<T, S, E> = DmTensor<T, Chip, m![1], S, E>;

macro_rules! define_quantize_pe4 {
    ($name:ident, $picks:ident, $frames:ident, $per_slice:literal, $tile:ident) => {
        /// 4-PE single-cluster fused 256-slice codebook gather + `CausalDense1<..., 1>`.
        #[derive(DeviceSend)]
        pub struct $name<'a> {
            pub codebooks: &'a HbmTensor<bf16, Chip, m![Entries, Code]>,
            pub quantize: &'a CausalConv<Picked, Quantized, Tap1>,
        }

        impl<X> !Op<X> for $name<'_> {}

        impl<'x, E> Module<&'x HbmTensor<i32, Chip, m![$picks]>, E, &mut ()> for $name<'_> {
            type Output = HbmTensor<bf16, Chip, m![$frames, Quantized]>;

            fn forward(
                &self,
                device: &mut Device,
                _: E,
                _: &mut (),
                offsets: &'x HbmTensor<i32, Chip, m![$picks]>,
            ) -> Self::Output {
                let whole: Dm<bf16, m![$picks / $per_slice], m![$picks % $per_slice, Code]> = self
                    .codebooks
                    .gather::<m![Entries], m![Code]>()
                    .by_byte_offsets(offsets)
                    .to_dm(&mut device.tdma);
                let picked_hbm: HbmTensor<bf16, Chip, m![$picks, Code]> =
                    whole.to_hbm(&mut device.tdma);
                let picked: HbmTensor<bf16, Chip, m![$frames, Picked]> =
                    unsafe { picked_hbm.reshape() };
                Op::forward(
                    &CausalDense1::<Picked, Quantized, Tap1, $tile, 1> {
                        conv: self.quantize,
                        tile: PhantomData,
                    },
                    &mut *device,
                    &picked,
                )
            }
        }
    };
}

define_quantize_pe4!(QuantizeLaunch32Pe4, Picks32, Frames32, 2, Tile32);
define_quantize_pe4!(QuantizeLaunch64Pe4, Picks64, Frames64, 4, Tile64);
define_quantize_pe4!(QuantizeLaunchPe4, Picks, Frames, 8, Tile64);
