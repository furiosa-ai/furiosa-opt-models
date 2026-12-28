//! Quantize: rounds values into NVFP4, E2M1 codes with one E4M3 scale per 16 consecutive
//! values, bit for bit as the reference quantizer does.

use crate::Module;
use crate::ops::functional::activation::elementwise::cast::Finite;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Along, Contramap, Dense, Fold, Map, Monoid, Packets, Sink, ZipWith};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

// The 16 values one E4M3 scale covers, apart from the block they belong to.
axes![Group = 16];

/// An NVFP4 quantization's passes over BF16 values in DM: `Units` 16-input blocks of `Blocks`,
/// values `Grouped` in `Eighths` split into `Fourths`, scales in `Octets` and `Quads` packets.
pub(super) struct Quantization<Units, Grouped, Eighths, Fourths, Octets, Quads, Blocks>(
    PhantomData<(Units, Grouped, Eighths, Fourths, Octets, Quads, Blocks)>,
);

impl<Units: M, Grouped: M, Eighths: M, Fourths: M, Octets: M, Quads: M, Blocks: M>
    Quantization<Units, Grouped, Eighths, Fourths, Octets, Quads, Blocks>
{
    /// Each element of the `input` view as its E2M1 value in FP32, and each block's E4M3 scale in
    /// the vector registers: `global` puts block scales in E4M3 units, `restore` returns them.
    pub(super) fn codes<'i, X: M, C: M, S: M, E: M>(
        device: &mut Device,
        input: impl Fn() -> DmTensorView<'i, bf16, X, C, S, E>,
        (global, restore): (
            &VrfTensor<f32, X, C, S, m![1 # 8]>,
            &VrfTensor<f32, X, C, S, m![1 # 8]>,
        ),
    ) -> (
        DmTensor<f32, X, C, S, Grouped>,
        VrfTensor<f32, X, C, S, Units>,
    ) {
        // Rounding is monotone, so the largest rounded `|x| / 6 * global` of a block is the
        // reference's `global * (amax / 6)`.
        let scale: DmTensor<f8e4m3, X, C, S, Units> = Fold::<
            { Monoid::Max },
            DmTensor<f8e4m3, _, _, _, _>,
            Along<
                Group,
                Packets<Eighths, m![Group % 8], m![Group % 8], Units, m![Group]>,
                Units,
                Dense,
            >,
        >::on(
            Main,
            |x| {
                x.bits()
                    .and(i32::MAX)
                    .floats()
                    .narrow()
                    .mul(const { 1.0f32 / f4e2m1::LARGEST })
                    .mul1(global)
            },
            |largest| largest.pad().min(f8e4m3::LARGEST),
        )
        .forward(&mut *device, input());
        // A zero scale gives an infinite reciprocal; capping it keeps `0 * reciprocal` finite.
        let reciprocal: DmTensor<f32, X, C, S, Units> =
            Map::<DmTensor<f32, _, _, _, _>, Packets<Octets, m![{ Blocks } % 8]>>::on(Main, |x| {
                x.narrow().mul(restore).rdiv(1.0f32).widen().min(f32::MAX)
            })
            .forward(&mut *device, scale.view());
        let reciprocal: VrfTensor<f32, X, C, S, Units> =
            Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
                .forward(device, reciprocal.view());
        let scaled: DmTensor<f32, X, C, S, Grouped> =
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(Main, |x, reciprocal| {
                x.plain()
                    .narrow()
                    .mul(reciprocal)
                    .widen()
                    .max(-f4e2m1::LARGEST)
                    .min(f4e2m1::LARGEST)
            })
            .forward(device, (input(), &reciprocal));
        // Adding 1.5 * 2^(22 + k) rounds to the E2M1 spacing 2^(k - 1) of the value's binade,
        // to nearest even; subtracting it again is exact.
        let below = TagGuard::matches([One, One, Ignore, Ignore]);
        let within = TagGuard::matches([Ignore, Ignore, One, One]);
        let rounded: DmTensor<f32, X, C, S, Grouped> =
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(Main, |x, (below, within)| {
                x.compared([
                    Cmp::Less(2.0f32),
                    Cmp::Greater(-2.0f32),
                    Cmp::Less(4.0f32),
                    Cmp::Greater(-4.0f32),
                ])
                .narrow()
                .add(
                    Branched::imm(below, ROUND[0])
                        .imm(within, ROUND[1])
                        .imm(TagGuard::all(), ROUND[2]),
                )
                .widen()
                .plus(
                    Branched::imm(below, -ROUND[0])
                        .imm(within, -ROUND[1])
                        .imm(TagGuard::all(), -ROUND[2]),
                )
            })
            .forward(device, (scaled.view(), (below, within)));
        let scale: VrfTensor<f32, X, C, S, Units> =
            Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, scale.view());
        (rounded, scale)
    }

    /// The E2M1 `codes` times their blocks' `scale` in BF16, stored in `sink`.
    pub(super) fn restored<X: M, C: M, S: M, E: M, Elem: M, To>(
        device: &mut Device,
        codes: DmTensorView<'_, f32, X, C, S, E>,
        scale: &VrfTensor<f32, X, C, S, Units>,
        sink: To,
    ) -> To::Output
    where
        To: Sink<{ Tu::Main }, bf16, X, C, S, Elem>,
    {
        Map::<DmTensor<bf16, X, C, S, Elem>, Packets<Eighths, m![Group % 8]>>::on(Main, |x| {
            x.narrow().mul(scale).widen()
        })
        .forward(device, (codes, sink))
    }
}

/// Magic constants rounding magnitudes below 2, below 4 and up to 6 to E2M1 steps.
const ROUND: [f32; 3] = [
    1.5 * (1 << 22) as f32,
    1.5 * (1 << 23) as f32,
    1.5 * (1 << 24) as f32,
];
