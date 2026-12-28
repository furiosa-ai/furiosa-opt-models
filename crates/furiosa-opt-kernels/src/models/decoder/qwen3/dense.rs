//! Qwen3 with BF16 weights over the shared BF16 schedule, a module a size: the catalog's tree and
//! storage, and how a size's projections divide over a cluster's 256 slices.
//!
//! - `HiddenHalf` and `InterHalf` are a cluster's outputs of the hidden and of the feed-forward's
//!   width; a group of slices puts out one `Part` of them, a weight tile holds one `Tile` of that.
//! - `HeadsIn`, `KeysIn`, `OutputIn`, `MlpIn` and `DownIn` are the inputs one slice multiplies: `Wide`
//!   rows of them fill at most one register bank.
//! - `RowsIn` are the features of a row one slice holds between two projections.
//! - A `Pad` spreads a projection of few slices over the cluster.

use furiosa_opt_std::prelude::*;

use super::EPSILON;
use crate::models::decoder::{
    self,
    catalog::{Geometry, Head, KvHeads},
    dense::{HeadGainDm, affine},
    form::Affine,
    qwen3,
};
use crate::ops::functional::{
    activation::swiglu::Down as SwiGluDown,
    attention::full::head::{Scale, Stored},
    normalization::RmsNorm,
};
use crate::tensor::{
    memory::{Hbm, Layered},
    parallel::Chip,
};
use crate::{Module, modules::generic::Named};

/// Maps a Qwen3 size marker onto its BF16 tiling [`affine::Config`].
trait QwenConfig<const DEPTH: usize>:
    Geometry + qwen3::Front + decoder::Decode + Sized + 'static
{
    type Spec: affine::Config<EPSILON, Size = Self, HiddenAxis = Self::Hidden>;
}

impl<'i, 'a, 's, 'b, const N: &'static str, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, qwen3::Size<N>>,
        decoder::State<'s, qwen3::Size<N>, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for decoder::Scheduled<decoder::Model<qwen3::Size<N>, Affine>>
where
    qwen3::Size<N>: QwenConfig<DEPTH>,
    SwiGluDown<<qwen3::Size<N> as Geometry>::Intermediate>: AxisName,
    <qwen3::Size<N> as Geometry>::Layers<()>: qwen3::catalog::Depth<
            qwen3::Size<N>,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                qwen3::Size<N>,
                qwen3::Layer<qwen3::Size<N>, Affine, bf16, Layered<DEPTH, Hbm>>,
                EPSILON,
            >,
        >,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, qwen3::Size<N>>,
            decoder::State<'s, qwen3::Size<N>, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        affine::forward_lm::<<qwen3::Size<N> as QwenConfig<DEPTH>>::Spec, DEPTH, EPSILON>(
            device,
            &self.model,
            args,
        );
    }
}

impl<'i, 'a, 's, 'b, const N: &'static str, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, qwen3::Size<N>>,
        decoder::State<
            's,
            qwen3::Size<N>,
            decoder::Stack<'b, [decoder::Layer; DEPTH]>,
            decoder::Values<qwen3::Size<N>>,
        >,
    )> for decoder::Scheduled<decoder::Base<qwen3::Size<N>, Affine>>
where
    qwen3::Size<N>: QwenConfig<DEPTH>,
    SwiGluDown<<qwen3::Size<N> as Geometry>::Intermediate>: AxisName,
    <qwen3::Size<N> as Geometry>::Layers<()>: qwen3::catalog::Depth<
            qwen3::Size<N>,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                qwen3::Size<N>,
                qwen3::Layer<qwen3::Size<N>, Affine, bf16, Layered<DEPTH, Hbm>>,
                EPSILON,
            >,
        >,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, qwen3::Size<N>>,
            decoder::State<
                's,
                qwen3::Size<N>,
                decoder::Stack<'b, [decoder::Layer; DEPTH]>,
                decoder::Values<qwen3::Size<N>>,
            >,
        ),
    ) {
        affine::forward_base::<<qwen3::Size<N> as QwenConfig<DEPTH>>::Spec, DEPTH, EPSILON>(
            device,
            &self.model,
            args,
        );
    }
}

impl<'i, 'a, 's, 'b, const N: &'static str, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, qwen3::Size<N>>,
        decoder::State<
            's,
            qwen3::Size<N>,
            decoder::Stack<'b, [decoder::Layer; DEPTH]>,
            decoder::Scores<qwen3::Size<N>>,
        >,
    )> for decoder::Scheduled<decoder::Classifier<qwen3::Size<N>, Affine>>
where
    qwen3::Size<N>: QwenConfig<DEPTH>,
    SwiGluDown<<qwen3::Size<N> as Geometry>::Intermediate>: AxisName,
    <qwen3::Size<N> as Geometry>::Layers<()>: qwen3::catalog::Depth<
            qwen3::Size<N>,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                qwen3::Size<N>,
                qwen3::Layer<qwen3::Size<N>, Affine, bf16, Layered<DEPTH, Hbm>>,
                EPSILON,
            >,
        >,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, qwen3::Size<N>>,
            decoder::State<
                's,
                qwen3::Size<N>,
                decoder::Stack<'b, [decoder::Layer; DEPTH]>,
                decoder::Scores<qwen3::Size<N>>,
            >,
        ),
    ) {
        affine::forward_classifier::<<qwen3::Size<N> as QwenConfig<DEPTH>>::Spec, DEPTH, EPSILON>(
            device,
            &self.model,
            args,
        );
    }
}

/// Qwen3-0.6B.
pub mod b0_6 {
    use super::{
        Affine, EPSILON, HeadGainDm, QwenConfig, affine, decoder, head_gains, normalize_head,
    };
    use crate::Module;
    use crate::models::decoder::catalog::{Geometry, Head};
    use crate::ops::functional::attention::full::head::Stored;
    use crate::ops::functional::normalization::RmsNorm;
    use crate::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    pub type Size = super::super::Size<"0.6B">;
    pub type ForCausalLM = decoder::Scheduled<decoder::Model<Size, Affine>>;
    pub const DEPTH: usize = <Size as Geometry>::LAYERS;

    axes![
        HiddenHalf = 512,
        OPart = 32,
        DownPart = 64,
        DownTile = 64,
        InterHalf = 1536,
        InterPart = 192,
        InterTile = 192,
        Wide = 32
    ];

    pub struct Spec;

    impl affine::Config<EPSILON> for Spec {
        type Size = Size;
        type HiddenAxis = <Size as Geometry>::Hidden;
        type HiddenHalf = HiddenHalf;
        type OPart = OPart;
        type DownPart = DownPart;
        type DownTile = DownTile;
        type InterHalf = InterHalf;
        type InterPart = InterPart;
        type InterTile = InterTile;
        type Wide = Wide;
        type RowsIn = m![128];
        type RowsPad = m![32];
        type HeadsIn = m![128];
        type KeysIn = m![128];
        type OutputIn = m![256];
        type MlpIn = m![128];
        type DownIn = m![96];
        type HeadsPad = m![4];
        type KeysPad = m![8];
        type OutputPad = m![2];
        type GatePad = m![4];
        type HeadGain<S: M> = HeadGainDm<S>;

        #[inline]
        fn layer<const L: usize>(
            stack: &super::qwen3::Layer<Size, Affine, bf16, super::Layered<L, super::Hbm>>,
            index: usize,
        ) -> super::qwen3::Layer<Size, Affine, bf16, super::Hbm> {
            super::qwen3::layer::<
                Size,
                Affine,
                bf16,
                super::Hbm,
                <Size as Geometry>::Hidden,
                EPSILON,
                L,
            >(stack, index)
        }

        #[inline]
        fn head_gains<Q: M, K: M>(
            device: &mut Device,
            layer: &super::qwen3::Layer<Size, Affine, bf16, super::Hbm>,
        ) -> (HeadGainDm<Q>, HeadGainDm<K>) {
            head_gains(device, layer)
        }

        #[inline]
        fn normalize_head<T, S: M, const E: usize>(
            device: &mut Device,
            rows: T,
            gain: &HeadGainDm<S>,
        ) -> T
        where
            RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
        {
            normalize_head(device, rows, gain)
        }
    }

    impl QwenConfig<DEPTH> for Size {
        type Spec = Spec;
    }

    pub mod stack {
        pub mod serve {
            use super::super::{DEPTH, EPSILON, Size, Spec};
            use crate::models::decoder::{
                self, Decode,
                catalog::{Head, KvHeads},
                dense::affine,
                form::Affine,
                qwen3,
                serve::{HiddenHbm, Work},
            };
            use crate::ops::functional::rotary::Rotation;
            use crate::tensor::{
                cache::Blocks,
                memory::{Hbm, Layered},
                parallel::Chip,
                scalar::Value,
            };
            use furiosa_opt_std::prelude::*;

            type Stack = qwen3::Layer<Size, Affine, bf16, Layered<DEPTH, Hbm>>;

            #[device(chip = 1)]
            #[allow(clippy::too_many_arguments)]
            pub fn layers(
                device: &mut Device,
                stack: &Stack,
                rows: &Value,
                input: &HiddenHbm<Size>,
                rotation: &Rotation<Head, Chip, decoder::Capacity<Size>>,
                blocks: &mut Blocks<KvHeads, Head>,
                slots: &HbmTensor<i32, Chip, m![{ Symbol<<Size as Decode>::Reach> }]>,
                work: &Work<Size>,
            ) -> HiddenHbm<Size> {
                affine::run_layers::<Spec, DEPTH, EPSILON>(
                    device, stack, rows, input, rotation, blocks, slots, work,
                )
            }
        }
    }
}

/// Qwen3-1.7B.
pub mod b1_7 {
    use super::{
        Affine, EPSILON, HeadGainDm, QwenConfig, affine, decoder, head_gains, normalize_head,
    };
    use crate::Module;
    use crate::models::decoder::catalog::{Geometry, Head};
    use crate::ops::functional::attention::full::head::Stored;
    use crate::ops::functional::normalization::RmsNorm;
    use crate::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    pub type Size = super::super::Size<"1.7B">;
    pub type ForCausalLM = decoder::Scheduled<decoder::Model<Size, Affine>>;
    pub const DEPTH: usize = <Size as Geometry>::LAYERS;

    axes![
        HiddenHalf = 1024,
        OPart = 64,
        DownPart = 128,
        DownTile = 128,
        InterHalf = 3072,
        InterPart = 192,
        InterTile = 192,
        Wide = 32
    ];

    pub struct Spec;

    impl affine::Config<EPSILON> for Spec {
        type Size = Size;
        type HiddenAxis = <Size as Geometry>::Hidden;
        type HiddenHalf = HiddenHalf;
        type OPart = OPart;
        type DownPart = DownPart;
        type DownTile = DownTile;
        type InterHalf = InterHalf;
        type InterPart = InterPart;
        type InterTile = InterTile;
        type Wide = Wide;
        type RowsIn = m![128];
        type RowsPad = m![16];
        type HeadsIn = m![256];
        type KeysIn = m![128];
        type OutputIn = m![256];
        type MlpIn = m![256];
        type DownIn = m![192];
        type HeadsPad = m![4];
        type KeysPad = m![4];
        type OutputPad = m![2];
        type GatePad = m![2];
        type HeadGain<S: M> = HeadGainDm<S>;

        #[inline]
        fn layer<const L: usize>(
            stack: &super::qwen3::Layer<Size, Affine, bf16, super::Layered<L, super::Hbm>>,
            index: usize,
        ) -> super::qwen3::Layer<Size, Affine, bf16, super::Hbm> {
            super::qwen3::layer::<
                Size,
                Affine,
                bf16,
                super::Hbm,
                <Size as Geometry>::Hidden,
                EPSILON,
                L,
            >(stack, index)
        }

        #[inline]
        fn head_gains<Q: M, K: M>(
            device: &mut Device,
            layer: &super::qwen3::Layer<Size, Affine, bf16, super::Hbm>,
        ) -> (HeadGainDm<Q>, HeadGainDm<K>) {
            head_gains(device, layer)
        }

        #[inline]
        fn normalize_head<T, S: M, const E: usize>(
            device: &mut Device,
            rows: T,
            gain: &HeadGainDm<S>,
        ) -> T
        where
            RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
        {
            normalize_head(device, rows, gain)
        }
    }

    impl QwenConfig<DEPTH> for Size {
        type Spec = Spec;
    }

    pub mod stack {
        pub mod serve {
            use super::super::{DEPTH, EPSILON, Size, Spec};
            use crate::models::decoder::{
                self, Decode,
                catalog::{Head, KvHeads},
                dense::affine,
                form::Affine,
                qwen3,
                serve::{HiddenHbm, Work},
            };
            use crate::ops::functional::rotary::Rotation;
            use crate::tensor::{
                cache::Blocks,
                memory::{Hbm, Layered},
                parallel::Chip,
                scalar::Value,
            };
            use furiosa_opt_std::prelude::*;

            type Stack = qwen3::Layer<Size, Affine, bf16, Layered<DEPTH, Hbm>>;

            #[device(chip = 1)]
            #[allow(clippy::too_many_arguments)]
            pub fn layers(
                device: &mut Device,
                stack: &Stack,
                rows: &Value,
                input: &HiddenHbm<Size>,
                rotation: &Rotation<Head, Chip, decoder::Capacity<Size>>,
                blocks: &mut Blocks<KvHeads, Head>,
                slots: &HbmTensor<i32, Chip, m![{ Symbol<<Size as Decode>::Reach> }]>,
                work: &Work<Size>,
            ) -> HiddenHbm<Size> {
                affine::run_layers::<Spec, DEPTH, EPSILON>(
                    device, stack, rows, input, rotation, blocks, slots, work,
                )
            }
        }
    }
}

/// Qwen3-4B.
pub mod b4 {
    use super::{
        Affine, EPSILON, HeadGainDm, QwenConfig, affine, decoder, head_gains, normalize_head,
    };
    use crate::Module;
    use crate::models::decoder::catalog::{Geometry, Head};
    use crate::ops::functional::attention::full::head::Stored;
    use crate::ops::functional::normalization::RmsNorm;
    use crate::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    pub type Size = super::super::Size<"4B">;
    pub type ForCausalLM = decoder::Scheduled<decoder::Model<Size, Affine>>;
    pub const DEPTH: usize = <Size as Geometry>::LAYERS;

    axes![
        HiddenHalf = 1280,
        OPart = 80,
        DownPart = 80,
        DownTile = 40,
        InterHalf = 4864,
        InterPart = 152,
        InterTile = 152,
        Wide = 16
    ];

    pub struct Spec;

    impl affine::Config<EPSILON> for Spec {
        type Size = Size;
        type HiddenAxis = <Size as Geometry>::Hidden;
        type HiddenHalf = HiddenHalf;
        type OPart = OPart;
        type DownPart = DownPart;
        type DownTile = DownTile;
        type InterHalf = InterHalf;
        type InterPart = InterPart;
        type InterTile = InterTile;
        type Wide = Wide;
        type RowsIn = m![160];
        type RowsPad = m![16];
        type HeadsIn = m![320];
        type KeysIn = m![160];
        type OutputIn = m![256];
        type MlpIn = m![320];
        type DownIn = m![608];
        type HeadsPad = m![2];
        type KeysPad = m![4];
        type OutputPad = m![1];
        type GatePad = m![1];
        type HeadGain<S: M> = HeadGainDm<S>;

        #[inline]
        fn layer<const L: usize>(
            stack: &super::qwen3::Layer<Size, Affine, bf16, super::Layered<L, super::Hbm>>,
            index: usize,
        ) -> super::qwen3::Layer<Size, Affine, bf16, super::Hbm> {
            super::qwen3::layer::<
                Size,
                Affine,
                bf16,
                super::Hbm,
                <Size as Geometry>::Hidden,
                EPSILON,
                L,
            >(stack, index)
        }

        #[inline]
        fn head_gains<Q: M, K: M>(
            device: &mut Device,
            layer: &super::qwen3::Layer<Size, Affine, bf16, super::Hbm>,
        ) -> (HeadGainDm<Q>, HeadGainDm<K>) {
            head_gains(device, layer)
        }

        #[inline]
        fn normalize_head<T, S: M, const E: usize>(
            device: &mut Device,
            rows: T,
            gain: &HeadGainDm<S>,
        ) -> T
        where
            RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
        {
            normalize_head(device, rows, gain)
        }
    }

    impl QwenConfig<DEPTH> for Size {
        type Spec = Spec;
    }

    pub mod stack {
        pub mod serve {
            use super::super::{DEPTH, EPSILON, Size, Spec};
            use crate::models::decoder::{
                self, Decode,
                catalog::{Head, KvHeads},
                dense::affine,
                form::Affine,
                qwen3,
                serve::{HiddenHbm, Work},
            };
            use crate::ops::functional::rotary::Rotation;
            use crate::tensor::{
                cache::Blocks,
                memory::{Hbm, Layered},
                parallel::Chip,
                scalar::Value,
            };
            use furiosa_opt_std::prelude::*;

            type Stack = qwen3::Layer<Size, Affine, bf16, Layered<DEPTH, Hbm>>;

            #[device(chip = 1)]
            #[allow(clippy::too_many_arguments)]
            pub fn layers(
                device: &mut Device,
                stack: &Stack,
                rows: &Value,
                input: &HiddenHbm<Size>,
                rotation: &Rotation<Head, Chip, decoder::Capacity<Size>>,
                blocks: &mut Blocks<KvHeads, Head>,
                slots: &HbmTensor<i32, Chip, m![{ Symbol<<Size as Decode>::Reach> }]>,
                work: &Work<Size>,
            ) -> HiddenHbm<Size> {
                affine::run_layers::<Spec, DEPTH, EPSILON>(
                    device, stack, rows, input, rotation, blocks, slots, work,
                )
            }
        }
    }
}

/// Qwen3-8B.
pub mod b8 {
    use super::{
        Affine, EPSILON, HeadGainDm, QwenConfig, affine, decoder, head_gains, normalize_head,
    };
    use crate::Module;
    use crate::models::decoder::catalog::{Geometry, Head};
    use crate::ops::functional::attention::full::head::Stored;
    use crate::ops::functional::normalization::RmsNorm;
    use crate::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    pub type Size = super::super::Size<"8B">;
    pub type ForCausalLM = decoder::Scheduled<decoder::Model<Size, Affine>>;
    pub const DEPTH: usize = <Size as Geometry>::LAYERS;

    axes![
        HiddenHalf = 2048,
        OPart = 128,
        DownPart = 256,
        DownTile = 64,
        InterHalf = 6144,
        InterPart = 384,
        InterTile = 128,
        Wide = 32
    ];

    pub struct Spec;

    impl affine::Config<EPSILON> for Spec {
        type Size = Size;
        type HiddenAxis = <Size as Geometry>::Hidden;
        type HiddenHalf = HiddenHalf;
        type OPart = OPart;
        type DownPart = DownPart;
        type DownTile = DownTile;
        type InterHalf = InterHalf;
        type InterPart = InterPart;
        type InterTile = InterTile;
        type Wide = Wide;
        type RowsIn = m![128];
        type RowsPad = m![8];
        type HeadsIn = m![256];
        type KeysIn = m![128];
        type OutputIn = m![256];
        type MlpIn = m![256];
        type DownIn = m![384];
        type HeadsPad = m![1];
        type KeysPad = m![2];
        type OutputPad = m![1];
        type GatePad = m![1];
        type HeadGain<S: M> = HeadGainDm<S>;

        #[inline]
        fn layer<const L: usize>(
            stack: &super::qwen3::Layer<Size, Affine, bf16, super::Layered<L, super::Hbm>>,
            index: usize,
        ) -> super::qwen3::Layer<Size, Affine, bf16, super::Hbm> {
            super::qwen3::layer::<
                Size,
                Affine,
                bf16,
                super::Hbm,
                <Size as Geometry>::Hidden,
                EPSILON,
                L,
            >(stack, index)
        }

        #[inline]
        fn head_gains<Q: M, K: M>(
            device: &mut Device,
            layer: &super::qwen3::Layer<Size, Affine, bf16, super::Hbm>,
        ) -> (HeadGainDm<Q>, HeadGainDm<K>) {
            head_gains(device, layer)
        }

        #[inline]
        fn normalize_head<T, S: M, const E: usize>(
            device: &mut Device,
            rows: T,
            gain: &HeadGainDm<S>,
        ) -> T
        where
            RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
        {
            normalize_head(device, rows, gain)
        }
    }

    impl QwenConfig<DEPTH> for Size {
        type Spec = Spec;
    }

    pub mod stack {
        pub mod serve {
            use super::super::{DEPTH, EPSILON, Size, Spec};
            use crate::models::decoder::{
                self, Decode,
                catalog::{Head, KvHeads},
                dense::affine,
                form::Affine,
                qwen3,
                serve::{HiddenHbm, Work},
            };
            use crate::ops::functional::rotary::Rotation;
            use crate::tensor::{
                cache::Blocks,
                memory::{Hbm, Layered},
                parallel::Chip,
                scalar::Value,
            };
            use furiosa_opt_std::prelude::*;

            type Stack = qwen3::Layer<Size, Affine, bf16, Layered<DEPTH, Hbm>>;

            #[device(chip = 1)]
            #[allow(clippy::too_many_arguments)]
            pub fn layers(
                device: &mut Device,
                stack: &Stack,
                rows: &Value,
                input: &HiddenHbm<Size>,
                rotation: &Rotation<Head, Chip, decoder::Capacity<Size>>,
                blocks: &mut Blocks<KvHeads, Head>,
                slots: &HbmTensor<i32, Chip, m![{ Symbol<<Size as Decode>::Reach> }]>,
                work: &Work<Size>,
            ) -> HiddenHbm<Size> {
                affine::run_layers::<Spec, DEPTH, EPSILON>(
                    device, stack, rows, input, rotation, blocks, slots, work,
                )
            }
        }
    }
}

#[inline]
fn head_gains<const N: &'static str, Q: M, K: M>(
    device: &mut Device,
    layer: &qwen3::Layer<qwen3::Size<N>, Affine, bf16, Hbm>,
) -> (HeadGainDm<Q>, HeadGainDm<K>)
where
    qwen3::Size<N>: Geometry<Head = Head, Norm<Head, Hbm> = decoder::serve::Norm<Head, EPSILON>>,
    SwiGluDown<<qwen3::Size<N> as Geometry>::Intermediate>: AxisName,
{
    let heads = &layer.self_attn.qkv.projection;
    (
        gain(device, &heads.query_norm),
        gain(device, &heads.key_norm),
    )
}

#[inline]
fn gain<S: M, const NAME: &'static str>(
    device: &mut Device,
    norm: &Named<NAME, Stored<Head, EPSILON>>,
) -> HeadGainDm<S> {
    let gain: Scale<Head> = norm.0.weight.tensor.to_dm(&mut device.tdma);
    // SAFETY: every slice holds the same gain, whatever its coordinates are called.
    unsafe { gain.reshape() }
}

#[inline]
fn normalize_head<T, S: M, const E: usize>(device: &mut Device, rows: T, gain: &HeadGainDm<S>) -> T
where
    RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
{
    RmsNorm::<Head, E, Chip, ()>::new(()).forward(device, (&rows, gain))
}
