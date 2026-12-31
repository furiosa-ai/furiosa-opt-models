//! The scores of a sequence's labels.

use super::Selected;
use crate::Module;
use crate::functional::embedding::gather::Span;
use crate::functional::linear::affine;
use crate::functional::normalization::Blocked;
use crate::modules::linear::Linear;
use crate::primitives::{Transport, contramap};
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::{Chip, hbm, live::Live, prelude::*, scalar::Readable, view};

/// A sequence classifier's score head: one FP32 row of `H` coefficients per label, at most
/// [`affine::COLUMNS`] labels, whose scores are dot products plus any loaded per-label bias.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Classifier<H: AxisName, X: Memory = Dram>(
    pub Linear<Slice<X::Tensor<f32, m![1], m![H]>>, Slice<X::Tensor<f32, m![1], m![4]>>>,
);

impl<H: AxisName> Classifier<H> {
    /// The scores of the rows `selected` names among a launch's normalized rows `hidden`, label
    /// columns first, into the first rows of `scores`; called once the rows' last effect is issued.
    pub(crate) fn read<Capacity: AxisName>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<H, Capacity>>,
        selected: &Selected<Capacity>,
        scores: &mut HbmTensor<f32, Chip, m![Capacity, { Symbol<affine::Columns> }]>,
    ) {
        let chosen = Live::<(), Capacity>::read(&selected.live);
        for index in 0..chosen.count::<Span>() {
            let tile = chosen.tile::<Span>(index);
            let rows = selected.span(&mut *context, hidden, tile);
            let mut span = hbm::<f32, Chip, m![Span, { Symbol<affine::Columns> }]>();
            self.0.forward(&mut *context, (&rows, &mut span));
            contramap::<_, { Transport::Tdma }, (), _>(
                context,
                (
                    span.view(),
                    view::tile::<
                        m![Capacity],
                        { Span::SIZE },
                        m![ Capacity = { Span::SIZE } #{!} Capacity, { Symbol<affine::Columns> } ],
                        _,
                    >(scores.view_mut(), tile.start()),
                ),
            );
        }
    }
}

/// The scores of the gathered rows, label columns first.
impl<X: Readable, H: AxisName, R: AxisName> Module<&mut affine::Context<'_, X, H, R>>
    for Classifier<H>
{
    type Output = ();

    fn forward(&self, device: &mut Device, context: &mut affine::Context<'_, X, H, R>) {
        self.0.forward(device, context);
    }
}
