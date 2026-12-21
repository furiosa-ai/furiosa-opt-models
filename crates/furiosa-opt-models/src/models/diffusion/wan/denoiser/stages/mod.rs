//! Learned denoiser boundaries for the shared Wan T2V 14B Diffusers transformer.
//!
//! The launch entries share the block's four-chip layout. Video and prompt rows
//! are contiguous across chips, and the boundary coefficients and timestep
//! operands are replicated. The sampler and the head use the same patch order.

use super::Chips;
use super::attention::Rows;
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::{self, Affine};
use furiosa_opt_std::prelude::*;

pub use super::readout::{HeadRows, OutputHead, PatchValues};
pub(super) use conditioning::BlockModulation;
pub(in crate::models::diffusion::wan) use conditioning::StepRows;
pub use conditioning::{
    Conditioning, PromptInput, Schedule, StepInput, TextWidth, Timestep, step_input,
};
pub use patch::{PatchGrid, PatchProjection, PatchRows};

mod conditioning {
    use super::super::super::sampling::Steps;
    use super::super::attention::{PromptRows, Rows};
    use super::super::residual::modulation::{FeaturePart, Table};
    use super::super::residual::{ShiftScale, Shifts};
    use super::super::{Chips, FREQUENCY, Hidden, TEXT};
    use super::Bf16Projection;
    use crate::load::{Context, Load, LoadError, Named};
    use crate::modules::feedforward::Mlp;
    use crate::ops::linear::{Outputs, Projection, split};
    use crate::ops::pointwise::{
        activation::{NewGelu, Silu},
        cast::convert,
    };
    use crate::tensor::form::split::{Sides, Stacked};
    use crate::tensor::memory::{Hbm, alias};
    use crate::{Module, Op};
    use furiosa_opt_std::prelude::*;
    use std::io;

    /// Diffusers' text embedder, timestep MLP and six-way timestep projection.
    #[derive(DeviceSend, Load)]
    pub struct Conditioning {
        text_embedder: TextProjection,
        time_embedder: TimeEmbedding,
        time_proj: Bf16Projection<Hidden, TimeWidth>,
    }

    type TextProjection = Mlp<
        Named<"linear_1", Bf16Projection<TextWidth, Hidden>>,
        NewGelu,
        Named<"linear_2", Bf16Projection<Hidden, Outputs<Hidden>>>,
    >;

    type TimeEmbedding = Mlp<
        Named<"linear_1", TimeProjection<split::Sinusoid>>,
        Silu,
        Named<"linear_2", TimeProjection<Hidden>>,
    >;

    /// Keep the stacked sums and the intermediate SiLU in FP32. The ordinary
    /// single-input split projection rounds the result to BF16.
    #[derive(DeviceSend, Load)]
    struct TimeProjection<I: AxisName>(
        #[load(rename = "")]
        split::Embedding<I, Hidden, Chips, Coefficients<Sides<I>, Stacked<Hidden>>>,
    );

    impl<I: AxisName> Op<&HbmTensor<f32, Chips, m![StepRows, I]>> for TimeProjection<I> {
        type Output = HbmTensor<f32, Chips, m![StepRows, Hidden]>;

        fn forward(
            &self,
            device: &mut Device,
            input: &HbmTensor<f32, Chips, m![StepRows, I]>,
        ) -> Self::Output {
            let parts = Op::forward(&Sides::<I>::new(), device, input);
            let mut sums =
                HbmTensor::<f32, Chips, m![StepRows, { Symbol<Stacked<Hidden>> }]>::new();
            Op::forward(&self.0, device, (&parts, &mut sums));
            Op::forward(&self.0, device, (&sums,))
        }
    }

    /// Contract the entire schedule using the row projection's 128-row tile.
    #[derive(DeviceSend, Load)]
    #[load(tree)]
    struct Coefficients<I: AxisName, O: AxisName>(HbmTensor<bf16, Chips, m![O, I]>);

    impl<I: AxisName, O: AxisName> Load<HostTensor<bf16, m![O, I]>> for Coefficients<I, O> {
        fn load(cx: &mut Context<'_>, host: HostTensor<bf16, m![O, I]>) -> Result<Self, LoadError> {
            HbmTensor::load(cx, host).map(Self)
        }
    }

    impl<I: AxisName, O: AxisName>
        Op<(
            &HbmTensor<bf16, Chips, m![StepRows, I]>,
            &mut HbmTensor<f32, Chips, m![StepRows, O]>,
        )> for Coefficients<I, O>
    {
        type Output = ();
        fn forward(
            &self,
            device: &mut Device,
            args: (
                &HbmTensor<bf16, Chips, m![StepRows, I]>,
                &mut HbmTensor<f32, Chips, m![StepRows, O]>,
            ),
        ) {
            Op::forward(
                &Projection::<I, O, StepRows, Chips, (), f32>::new(&self.0, &()),
                device,
                args,
            );
        }
    }

    /// Each block adds its learned FP32 table to the projected timestep.
    pub(in super::super) type BlockModulation<X = Hbm> = Table<BlockTerms, X>;

    impl Op<&Timestep> for BlockModulation {
        type Output = Shifts;

        fn forward(&self, device: &mut Device, timestep: &Timestep) -> Self::Output {
            let term = |device: &mut Device, index| {
                let projected = timestep.block_term(device, index);
                let sum = self.sum(device, index, &projected);
                convert::<_, bf16, _, _, _, _>(device, sum).to_hbm(&mut device.tdma)
            };
            Shifts {
                self_norm: ShiftScale {
                    shift: term(device, 0),
                    scale: term(device, 1),
                },
                self_gate: term(device, 2),
                ffn_norm: ShiftScale {
                    shift: term(device, 3),
                    scale: term(device, 4),
                },
                ffn_gate: term(device, 5),
            }
        }
    }

    /// Raw UMT5 embeddings, with 128 consecutive rows on each chip. Include the
    /// encoder's zero-padded suffix in the 512 rows so the projection applies its
    /// bias there too.
    pub type PromptInput = HbmTensor<bf16, Chips, m![PromptRows, TextWidth]>;

    /// Each scheduled timestep occupies lane zero of a row replicated on all chips.
    #[derive(DeviceSend)]
    pub struct StepInput(split::timestep::Timesteps<StepRows, Chips>);

    /// All head embeddings and per-block terms, with one row per scheduled call.
    pub type Schedule = (
        Rows<StepRows>,
        HbmTensor<bf16, Chips, m![StepRows, TimeWidth]>,
    );

    /// One step's two operands, borrowed from the immutable schedule by both CFG branches.
    #[derive(DeviceSend)]
    pub struct Timestep {
        pub(super) embedding: HbmTensor<bf16, Chips, m![Hidden]>,
        projected: HbmTensor<bf16, Chips, m![BlockTerms, Hidden]>,
    }

    axes![StepRows = 128, BlockTerms = 6];

    #[derive(Clone, Debug)]
    pub struct TextWidth;

    impl AxisName for TextWidth {
        const NAME: Ident = Ident::new("TextWidth");
        const SIZE: usize = TEXT;
    }

    #[derive(Clone, Debug)]
    pub struct TimeWidth;

    impl AxisName for TimeWidth {
        const NAME: Ident = Ident::new("TimeWidth");
        const SIZE: usize = BlockTerms::SIZE * Hidden::SIZE;
    }

    const _: () = assert!(split::Sinusoid::SIZE == FREQUENCY);

    impl Op<&PromptInput> for Conditioning {
        type Output = Rows<PromptRows>;

        fn forward(&self, device: &mut Device, prompt: &PromptInput) -> Self::Output {
            let projected = self
                .text_embedder
                .forward(device, (), &mut Default::default(), prompt);
            // SAFETY: Outputs<Hidden> only renames the contiguous feature axis.
            unsafe { projected.reshape() }
        }
    }

    impl Op<&StepInput> for Conditioning {
        type Output = Schedule;

        fn forward(&self, device: &mut Device, timestep: &StepInput) -> Self::Output {
            // Wan passes raw training timesteps up to 1000, so reduce the angles before sin/cos.
            let features = Op::forward(&timestep.0, device, ());
            let embedding =
                self.time_embedder
                    .forward(device, (), &mut Default::default(), &features);
            type TimeTile<D> = DmTensor<
                D,
                Chips,
                m![StepRows / 64],
                m![StepRows % 64, Hidden / 1280],
                m![Hidden % 1280],
            >;
            let embedding: TimeTile<f32> = embedding.view().to_dm(&mut device.tdma);
            let embedding =
                convert::<_, bf16, _, _, _, _>(device, embedding).to_hbm(&mut device.tdma);
            // This SiLU has a BF16 input and output. The head uses the pre-SiLU embedding.
            let activated = Op::forward(&Silu, device, &embedding);
            let projected = Op::forward(&self.time_proj, device, &activated);
            (embedding, projected)
        }
    }

    impl Timestep {
        /// Split the schedule storage without copying device data.
        pub fn rows(schedule: Schedule, steps: Steps) -> impl Iterator<Item = io::Result<Self>> {
            let embedding = schedule.0.into_buffer();
            let projected = schedule.1.into_buffer();
            let width = Hidden::SIZE * size_of::<bf16>();
            let terms = BlockTerms::SIZE * width;
            (0..steps.count()).map(move |row| {
                Ok(Self {
                    embedding: alias(&embedding, row * width..(row + 1) * width)?,
                    projected: alias(&projected, row * terms..(row + 1) * terms)?,
                })
            })
        }

        fn block_term(&self, device: &mut Device, term: usize) -> FeaturePart<bf16> {
            self.projected
                .view()
                .tile::<m![BlockTerms], 1, m![BlockTerms = 1 # BlockTerms, Hidden]>(term)
                .to_dm(&mut device.tdma)
        }
    }

    /// Compute the full schedule at once. The network uses raw training timesteps.
    pub async fn step_input(device: &mut Device, timesteps: &[f32]) -> io::Result<StepInput> {
        split::timestep::Timesteps::upload(device, timesteps)
            .await
            .map(StepInput)
    }
}
mod patch;

/// The learned boundary weights at the transformer's checkpoint root.
/// Load this within the same checkpoint traversal as the blocks and their
/// modulation tables so the full transformer remains subject to name accounting.
#[derive(DeviceSend, Load)]
pub struct Stages {
    #[load(rename = "patch_embedding")]
    pub patch: PatchProjection,
    #[load(rename = "condition_embedder")]
    pub conditioning: Conditioning,
    #[load(rename = "")]
    pub head: OutputHead,
}

impl<R: AxisName> Op<(&Timestep, &Rows<R>)> for OutputHead {
    type Output = HeadRows<R>;

    fn forward(&self, device: &mut Device, (time, hidden): (&Timestep, &Rows<R>)) -> Self::Output {
        self.forward(device, (time.embedding.view(), hidden))
    }
}

/// The reference runs these projections with BF16 coefficients and bias. ViSA
/// adds an FP32 bias to the accumulated sum, so widen the BF16 bias at load time.
#[derive(DeviceSend, Load)]
#[load(tree)]
struct Bf16Projection<I: AxisName, O: AxisName>(linear::Biased<I, O, Chips>);

impl<I: AxisName, O: AxisName> Load<&Checkpoint> for Bf16Projection<I, O> {
    fn load(context: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        load_projection(context, source, O::SIZE, |cx| HbmTensor::load(cx, source)).map(Self)
    }
}

impl<R: AxisName, I: AxisName, O: AxisName> Op<&HbmTensor<bf16, Chips, m![R, I]>>
    for Bf16Projection<I, O>
{
    type Output = HbmTensor<bf16, Chips, m![R, O]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, I]>,
    ) -> Self::Output {
        self.0.forward(device, input)
    }
}

/// Load a projection whose bias uses the same BF16 rounding as its weights.
/// The velocity head pads both to the physical output pitch.
pub(super) fn load_projection<I: AxisName, O: AxisName>(
    context: &mut Context<'_>,
    source: &Checkpoint,
    outputs: usize,
    weight: impl FnOnce(&mut Context<'_>) -> Result<HbmTensor<bf16, Chips, m![O, I]>, LoadError>,
) -> Result<linear::Biased<I, O, Chips>, LoadError> {
    context.checkpoint(source, |cx| {
        let weight = cx.field("weight", "weight", weight)?;
        let bias = cx.field("bias", "bias", |cx| {
            let mut bias = cx.floats(source, &[outputs])?;
            for value in &mut bias {
                *value = bf16::from_f32(*value).to_f32();
            }
            bias.resize(O::SIZE, 0.0);
            HbmTensor::load(cx, HostTensor::<f32, m![O]>::from_vec(bias))
        })?;
        Ok(Affine::new(weight, bias))
    })
}
