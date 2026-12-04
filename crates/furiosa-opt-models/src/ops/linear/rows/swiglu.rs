//! Contract two gate/up weights from one input tile and store their rounded SwiGLU product.

use super::live::{Projection, Slab};
use super::{B, Hr, InDm, Ks, Nr, Offset, Passes, Result, RowBlock, Rows, Sink, Source};
use crate::ops::vector::Silu as _;
use crate::tensor::live::BlockPrefix;
use furiosa_opt_std::prelude::*;

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Projection<'_, I, O, R, Chips, ()> {
    /// Project a SwiGLU pair from a shared input register and store only its rounded product.
    pub(crate) fn swiglu_prefix<LE, X, Y, U>(
        &self,
        device: &mut Device,
        up_weight: &HbmTensor<bf16, Chips, m![O, I]>,
        rows: &X,
        work: &BlockPrefix<(), impl AxisName, U>,
        output: &mut Y,
    ) where
        LE: M,
        X: Source<I, O, R, Chips, Order = LE>,
        Y: Sink<bf16, I, O, R, Chips, Order = Rows<I, O, R>>,
        U: AxisName,
    {
        const { assert!(U::SIZE == RowBlock::<R>::SIZE) };
        let blocks = work.blocks();
        if blocks == 0 {
            return;
        }
        #[unroll]
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            let mut first: InDm<I, O, R, Chips, LE> = DmTensor::new();
            let mut second: InDm<I, O, R, Chips, LE> = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let gate_weights = self.weight.slab(device, pass);
            let up_weights = up_weight.slab(device, pass);
            if blocks > 1 {
                rows.to_dm(device, 1, &mut second);
            }
            let mut gate: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            let mut up = DmTensor::new();
            let mut kept = DmTensor::new();
            let mut held = DmTensor::new();
            let mut project =
                |device: &mut Device,
                 landed: &InDm<I, O, R, Chips, LE>,
                 product: &mut Result<bf16, I, O, R, Chips, Rows<I, O, R>>| {
                    let register = device.sub.begin(landed.view())
                    .fetch::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
                    .collect::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
                    .to_trf();
                    <() as Offset<I, O, R, Chips>>::contract(
                        device,
                        (&gate_weights, &()),
                        &register,
                        &mut gate,
                    );
                    <() as Offset<I, O, R, Chips>>::contract(
                        device,
                        (&up_weights, &()),
                        &register,
                        &mut up,
                    );
                    swiglu::<I, O, R, Chips>(device, (&gate, &up), product);
                };
            let last = blocks - 1;
            project(device, &first, &mut kept);
            rows.to_dm(device, 2.min(last), &mut first);
            for pair in 0..last / 2 {
                let block = 2 * pair + 1;
                project(device, &second, &mut held);
                rows.to_dm(device, (block + 2).min(last), &mut second);
                output.store(device, &kept, (block - 1, pass));
                project(device, &first, &mut kept);
                rows.to_dm(device, (block + 3).min(last), &mut first);
                output.store(device, &held, (block, pass));
            }
            if blocks % 2 == 0 {
                project(device, &second, &mut held);
                output.store(device, &kept, (last - 1, pass));
                output.store(device, &held, (last, pass));
            } else {
                output.store(device, &kept, (last, pass));
            }
        }
    }
}

fn swiglu<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    (gate, up): (
        &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
        &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
    ),
    output: &mut Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
) {
    type Time<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> }) / 8];
    type Narrow<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> }) / 4];
    let active: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = device
        .main
        .begin(gate.view())
        .fetch::<Time<I, O, R>, m![O % 8]>()
        .fetch_cast::<f32>()
        .collect::<Time<I, O, R>, m![O % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Narrow<I, O, R>, m![O % 4]>()
        .vector_silu()
        .vector_widen_concat::<Time<I, O, R>, m![O % 8]>()
        .vector_final()
        .cast::<bf16, m![O % 8 # 16]>()
        .commit_trim::<m![O % 8]>()
        .commit();
    let up = device
        .sub
        .begin(up.view())
        .fetch::<Time<I, O, R>, m![O % 8]>()
        .fetch_cast::<f32>()
        .collect::<Time<I, O, R>, m![O % 8]>()
        .to_vrf::<Rows<I, O, R>>();
    device
        .main
        .begin(active.view())
        .fetch::<Time<I, O, R>, m![O % 8]>()
        .fetch_cast::<f32>()
        .collect::<Time<I, O, R>, m![O % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Narrow<I, O, R>, m![O % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up)
        .vector_widen_concat::<Time<I, O, R>, m![O % 8]>()
        .vector_final()
        .cast::<bf16, m![O % 8 # 16]>()
        .commit_trim::<m![O % 8]>()
        .commit_view(output.view_mut());
}
