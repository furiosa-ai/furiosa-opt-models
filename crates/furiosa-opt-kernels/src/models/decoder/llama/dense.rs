//! Llama 3 and Mistral with BF16 weights over the shared BF16 schedule, a module a size: the
//! catalog's tree and storage, and how a size's projections divide over a cluster's 256 slices.
//!
//! - `HiddenHalf` and `InterHalf` are a cluster's outputs of the hidden and of the feed-forward's
//!   width; a group of slices puts out one `Part` of them, a weight tile holds one `Tile` of that.
//! - `HeadsIn`, `KeysIn`, `OutputIn`, `MlpIn` and `DownIn` are the inputs one slice multiplies: `Wide`
//!   rows of them fill at most one register bank.
//! - `RowsIn` are the features of a row one slice holds between two projections.
//! - A `Pad` spreads a projection of few slices over the cluster.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::EPSILON;
use crate::Module;
use crate::models::decoder::{
    self,
    catalog::{Geometry, Head},
    dense::{HeadGainDm, affine},
    form::Affine,
    qwen3,
};
use crate::ops::functional::activation::swiglu::Down as SwiGluDown;
use crate::ops::functional::normalization::RmsNorm;
use crate::tensor::{
    memory::{Hbm, Layered},
    parallel::Chip,
};

/// Maps a Llama/Mistral size marker onto its BF16 tiling [`affine::Config`].
trait LlamaConfig<const DEPTH: usize>:
    Geometry + qwen3::Front + decoder::Decode + Sized + 'static
{
    type Spec: affine::Config<EPSILON, Size = Self, HiddenAxis = Self::Hidden>;
}

impl<'i, 'a, 's, 'b, const N: &'static str, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, super::Size<N>>,
        decoder::State<'s, super::Size<N>, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for decoder::Scheduled<decoder::Model<super::Size<N>, Affine>>
where
    super::Size<N>: LlamaConfig<DEPTH>,
    SwiGluDown<<super::Size<N> as Geometry>::Intermediate>: AxisName,
    <super::Size<N> as Geometry>::Layers<()>: qwen3::catalog::Depth<
            super::Size<N>,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                super::Size<N>,
                qwen3::Layer<super::Size<N>, Affine, bf16, Layered<DEPTH, Hbm>>,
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
            &'i mut decoder::Input<'a, super::Size<N>>,
            decoder::State<'s, super::Size<N>, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        affine::forward_lm::<<super::Size<N> as LlamaConfig<DEPTH>>::Spec, DEPTH, EPSILON>(
            device,
            &self.model,
            args,
        );
    }
}

impl<'i, 'a, 's, 'b, const N: &'static str, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, super::Size<N>>,
        decoder::State<
            's,
            super::Size<N>,
            decoder::Stack<'b, [decoder::Layer; DEPTH]>,
            decoder::Values<super::Size<N>>,
        >,
    )> for decoder::Scheduled<decoder::Base<super::Size<N>, Affine>>
where
    super::Size<N>: LlamaConfig<DEPTH>,
    SwiGluDown<<super::Size<N> as Geometry>::Intermediate>: AxisName,
    <super::Size<N> as Geometry>::Layers<()>: qwen3::catalog::Depth<
            super::Size<N>,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                super::Size<N>,
                qwen3::Layer<super::Size<N>, Affine, bf16, Layered<DEPTH, Hbm>>,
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
            &'i mut decoder::Input<'a, super::Size<N>>,
            decoder::State<
                's,
                super::Size<N>,
                decoder::Stack<'b, [decoder::Layer; DEPTH]>,
                decoder::Values<super::Size<N>>,
            >,
        ),
    ) {
        affine::forward_base::<<super::Size<N> as LlamaConfig<DEPTH>>::Spec, DEPTH, EPSILON>(
            device,
            &self.model,
            args,
        );
    }
}

impl<'i, 'a, 's, 'b, const N: &'static str, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, super::Size<N>>,
        decoder::State<
            's,
            super::Size<N>,
            decoder::Stack<'b, [decoder::Layer; DEPTH]>,
            decoder::Scores<super::Size<N>>,
        >,
    )> for decoder::Scheduled<decoder::Classifier<super::Size<N>, Affine>>
where
    super::Size<N>: LlamaConfig<DEPTH>,
    SwiGluDown<<super::Size<N> as Geometry>::Intermediate>: AxisName,
    <super::Size<N> as Geometry>::Layers<()>: qwen3::catalog::Depth<
            super::Size<N>,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                super::Size<N>,
                qwen3::Layer<super::Size<N>, Affine, bf16, Layered<DEPTH, Hbm>>,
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
            &'i mut decoder::Input<'a, super::Size<N>>,
            decoder::State<
                's,
                super::Size<N>,
                decoder::Stack<'b, [decoder::Layer; DEPTH]>,
                decoder::Scores<super::Size<N>>,
            >,
        ),
    ) {
        affine::forward_classifier::<<super::Size<N> as LlamaConfig<DEPTH>>::Spec, DEPTH, EPSILON>(
            device,
            &self.model,
            args,
        );
    }
}

/// Llama 3 8B.
pub mod llama3_8b {
    use super::{Affine, EPSILON, HeadGainDm, LlamaConfig, PhantomData, affine, decoder};
    use crate::Module;
    use crate::models::decoder::catalog::{Geometry, Head};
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
        InterHalf = 7168,
        InterPart = 448,
        InterTile = 112,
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
        type DownIn = m![448];
        type HeadsPad = m![1];
        type KeysPad = m![2];
        type OutputPad = m![1];
        type GatePad = m![1];
        type HeadGain<S: M> = PhantomData<S>;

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
            _: &mut Device,
            _: &super::qwen3::Layer<Size, Affine, bf16, super::Hbm>,
        ) -> (PhantomData<Q>, PhantomData<K>) {
            (PhantomData, PhantomData)
        }

        #[inline]
        fn normalize_head<T, S: M, const E: usize>(_: &mut Device, rows: T, _: &PhantomData<S>) -> T
        where
            RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
        {
            rows
        }
    }

    impl LlamaConfig<DEPTH> for Size {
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

/// Mistral 7B: Llama 3 8B's widths over its own vocabulary.
pub mod mistral_7b {
    use super::{Affine, EPSILON, HeadGainDm, LlamaConfig, PhantomData, affine, decoder};
    use crate::Module;
    use crate::models::decoder::catalog::{Geometry, Head};
    use crate::ops::functional::normalization::RmsNorm;
    use crate::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    pub type Size = super::super::Size<"Mistral-7B">;
    pub type ForCausalLM = decoder::Scheduled<decoder::Model<Size, Affine>>;
    pub const DEPTH: usize = <Size as Geometry>::LAYERS;

    axes![
        HiddenHalf = 2048,
        OPart = 128,
        DownPart = 256,
        DownTile = 64,
        InterHalf = 7168,
        InterPart = 448,
        InterTile = 112,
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
        type DownIn = m![448];
        type HeadsPad = m![1];
        type KeysPad = m![2];
        type OutputPad = m![1];
        type GatePad = m![1];
        type HeadGain<S: M> = PhantomData<S>;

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
            _: &mut Device,
            _: &super::qwen3::Layer<Size, Affine, bf16, super::Hbm>,
        ) -> (PhantomData<Q>, PhantomData<K>) {
            (PhantomData, PhantomData)
        }

        #[inline]
        fn normalize_head<T, S: M, const E: usize>(_: &mut Device, rows: T, _: &PhantomData<S>) -> T
        where
            RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
        {
            rows
        }
    }

    impl LlamaConfig<DEPTH> for Size {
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
