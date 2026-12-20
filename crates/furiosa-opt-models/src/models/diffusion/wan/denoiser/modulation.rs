//! Wan's learned timestep modulation tables and their per-feature device layout.

use super::{Chips, Hidden};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend, Load, Residency)]
#[residency(memory(X))]
#[load(tree)]
pub(super) struct Table<T: AxisName, X: Memory = Hbm>(X::Tensor<f32, Chips, m![T, Hidden]>);

impl<T: AxisName, X: Memory> Load<&Checkpoint> for Table<T, X>
where
    X::Tensor<f32, Chips, m![T, Hidden]>: Load<HostTensor<f32, m![T, Hidden]>>,
{
    fn load(context: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(source, |cx| {
            let values = cx.floats(source, &[1, T::SIZE, Hidden::SIZE])?;
            let host = HostTensor::<f32, m![T, Hidden]>::from_vec(values);
            Load::load(cx, host).map(Self)
        })
    }
}

pub(super) type FeaturePart<D> =
    DmTensor<D, Chips, m![1 # 2], m![Hidden / 128 # 256], m![Hidden % 128]>;

impl<T: AxisName> Table<T> {
    pub(super) fn sum(
        &self,
        device: &mut Device,
        index: usize,
        timestep: &FeaturePart<bf16>,
    ) -> FeaturePart<f32> {
        let table: FeaturePart<f32> = self
            .0
            .view()
            .tile::<m![T], 1, m![T = 1 # T, Hidden]>(index)
            .to_dm(&mut device.tdma);
        let timestep = device
            .sub
            .begin(timestep.view())
            .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .to_vrf::<m![Hidden % 128]>();
        device
            .main
            .begin(table.view())
            .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &timestep)
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit()
    }
}
