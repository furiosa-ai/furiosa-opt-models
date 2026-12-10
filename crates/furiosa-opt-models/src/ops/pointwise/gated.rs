//! The gated residual: a branch, times a gate, added to the residual stream.

use crate::Op;
use crate::load::Load;
use crate::ops::index::packed::{self, Join, Packed, Table};
use crate::ops::normalization::adaptive::blocks::{Block, Part};
use crate::ops::normalization::adaptive::{gated_pairs, rows, table_row};
use crate::tensor::image::{Rows, Vector};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;

/// Add a residual multiplied by a broadcast scalar or per-channel gate.
#[derive(Default, DeviceSend, Load, Residency)]
pub struct Add;

impl<W: AxisName, R: AxisName> Op<(&Rows<W, R>, &Rows<W, R>, &Vector<W>)> for Add {
    type Output = Rows<W, R>;

    fn forward(&self, _: &mut Device, _: (&Rows<W, R>, &Rows<W, R>, &Vector<W>)) -> Self::Output {
        todo!("NPU residual addition with a broadcast per-channel gate")
    }
}

impl<D: Scalar, W: AxisName, R: AxisName>
    Op<(
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<f32, m![1], m![1]>,
    )> for Add
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<D, m![1], m![R, W]>,
            &HbmTensor<D, m![1], m![R, W]>,
            &HbmTensor<f32, m![1], m![1]>,
        ),
    ) -> Self::Output {
        todo!("NPU residual addition with a broadcast scalar gate")
    }
}

/// `bf16(x + gate * branch)` per row, FP32 inside, the gate the table row of the row's span.
impl<'x, 'b, 'g, T: AxisName, A: AxisName, V: AxisName, W: AxisName, Chips: M>
    Op<(
        &'x packed::Rows<Packed<T, A, V>, W, Chips>,
        &'b packed::Rows<Packed<T, A, V>, W, Chips>,
        &'g Table<W, Chips>,
    )> for Add
{
    type Output = packed::Rows<Packed<T, A, V>, W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (
            &'x packed::Rows<Packed<T, A, V>, W, Chips>,
            &'b packed::Rows<Packed<T, A, V>, W, Chips>,
            &'g Table<W, Chips>,
        ),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        self.forward(device, (input, branch, &mut output, gate));
        output
    }
}

/// Every span of a packed sequence with its branch added under the span's gate row: its edge
/// strips as strips, its whole blocks as blocks.
impl<T: AxisName, A: AxisName, V: AxisName, W: AxisName, X: M>
    Op<(
        &packed::Rows<Packed<T, A, V>, W, X>,
        &packed::Rows<Packed<T, A, V>, W, X>,
        &mut packed::Rows<Packed<T, A, V>, W, X>,
        &Table<W, X>,
    )> for Add
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, output, gate): (
            &packed::Rows<Packed<T, A, V>, W, X>,
            &packed::Rows<Packed<T, A, V>, W, X>,
            &mut packed::Rows<Packed<T, A, V>, W, X>,
            &Table<W, X>,
        ),
    ) {
        let plan = const {
            Block::<Packed<T, A, V>>::plan(Join::spans::<T, A, V>(), Packed::<T, A, V>::STRIP)
        };
        if const { Packed::<T, A, V>::STRIP == 64 } {
            self.apply_spans::<Packed<T, A, V>, W, X, 64>(
                device, input, branch, output, gate, plan,
            );
        } else {
            self.apply_spans::<Packed<T, A, V>, W, X, 16>(
                device, input, branch, output, gate, plan,
            );
        }
    }
}

impl Add {
    pub(crate) fn apply_spans<R: AxisName, W: AxisName, X: M, const EDGE: usize>(
        &self,
        device: &mut Device,
        input: &packed::Rows<R, W, X>,
        branch: &packed::Rows<R, W, X>,
        output: &mut packed::Rows<R, W, X>,
        gate: &Table<W, X>,
        plan: [[(usize, usize, usize); 3]; 3],
    ) {
        const { assert!(EDGE == 16 || EDGE == 64) };
        let block = Block::<R>::new();
        #[unroll]
        for span in 0..3 {
            #[unroll]
            for region in 0..3 {
                let (first, count, index) = plan[span][region];
                if count > 0 {
                    if region == 1 {
                        let gate = block.forward(&mut *device, table_row(gate, index));
                        gated_pairs(
                            device,
                            &block,
                            (input, branch, output),
                            &gate,
                            (first, count),
                            || Part::<bf16, R, W, X>::new(),
                        );
                    } else if const { EDGE == 64 } {
                        rows::Wide::<W>::new().forward(
                            &mut *device,
                            (input, branch, &mut *output, gate, (first, count, index)),
                        );
                    } else {
                        rows::Narrow::<W>::new().forward(
                            &mut *device,
                            (input, branch, &mut *output, gate, (first, count, index)),
                        );
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct DualElems<R, W>(core::marker::PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> AxisName for DualElems<R, W> {
    const NAME: Ident = Ident::new("DualElems");
    const SIZE: usize = (R::SIZE * W::SIZE) / 512;
}

axes![SigPair = 2];

/// Dual-cluster fused `out * sigmoid(gate)` in FP32, rounded once to BF16.
#[derive(Clone, Copy, Default, DeviceSend, Load, Residency)]
pub struct SigmoidMul;

impl<R: AxisName, W: AxisName, Chips: M>
    Op<(
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, W]>,
    )> for SigmoidMul
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (value, gate): (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
        ),
    ) -> Self::Output {
        type E<R, W> = Symbol<DualElems<R, W>>;
        const {
            assert!((R::SIZE * W::SIZE).is_multiple_of(512 * 8));
        }
        let mut value_dm: DmTensor<bf16, Chips, m![2], m![256], m![{ E<R, W> }]> = DmTensor::new();
        let mut gate_dm: DmTensor<bf16, Chips, m![2], m![256], m![{ E<R, W> }]> = DmTensor::new();
        // SAFETY: flattening `[R, W]` into `[2, 256, E]` preserves contiguous cell order.
        unsafe { value.view().reshape::<Chips, m![2, 256, { E<R, W> }]>() }
            .to_dm_view(&mut device.tdma, value_dm.view_mut());
        // SAFETY: flattening `[R, W]` into `[2, 256, E]` preserves contiguous cell order.
        unsafe { gate.view().reshape::<Chips, m![2, 256, { E<R, W> }]>() }
            .to_dm_view(&mut device.tdma, gate_dm.view_mut());

        let prod_dm: DmTensor<bf16, Chips, m![2], m![256], m![{ E<R, W> }]> =
            if const { DualElems::<R, W>::SIZE * 4 <= 6144 } {
                let value_vrf: VrfTensor<f32, Chips, m![2], m![256], m![{ E<R, W> }]> = device
                    .sub
                    .begin(value_dm.view())
                    .fetch::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(gate_dm.view())
                    .fetch::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ E<R, W> } / 4], m![{ E<R, W> } % 4]>()
                    .vector_fp_unary(FpUnaryOp::Sigmoid)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &value_vrf)
                    .vector_widen_concat::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .vector_final()
                    .cast::<bf16, m![{ E<R, W> } % 8 # 16]>()
                    .commit_trim::<m![{ E<R, W> } % 8]>()
                    .commit()
            } else {
                use crate::ops::vector::Zip;
                let sig_dm: DmTensor<f32, Chips, m![2], m![256], m![{ E<R, W> }]> = device
                    .main
                    .begin(gate_dm.view())
                    .fetch::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ E<R, W> } / 4], m![{ E<R, W> } % 4]>()
                    .vector_fp_unary(FpUnaryOp::Sigmoid)
                    .vector_widen_concat::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .vector_final()
                    .commit_trim::<m![{ E<R, W> } % 8]>()
                    .commit();
                let val_f32: DmTensor<f32, Chips, m![2], m![256], m![{ E<R, W> }]> = device
                    .main
                    .begin(value_dm.view())
                    .fetch::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .commit_trim::<m![{ E<R, W> } % 8]>()
                    .commit();
                device
                    .main
                    .begin_interleaved::<SigPair, _, _, _, _, _>(val_f32.view(), sig_dm.view())
                    .fetch::<m![{ E<R, W> } / 8, SigPair], m![{ E<R, W> } % 8]>()
                    .collect::<m![{ E<R, W> } / 8, SigPair], m![{ E<R, W> } % 8]>()
                    .vector_init()
                    .vector_zip::<
                        SigPair,
                        m![{ E<R, W> } / 8],
                        m![{ E<R, W> } / 4],
                        m![{ E<R, W> } % 4],
                    >(FpBinaryOp::MulF(FpMulAlu::Mul0))
                    .vector_final()
                    .cast::<bf16, m![{ E<R, W> } % 8 # 16]>()
                    .commit_trim::<m![{ E<R, W> } % 8]>()
                    .commit()
            };

        let mut out: HbmTensor<bf16, Chips, m![R, W]> = HbmTensor::new();
        // SAFETY: inverse of the `[2, 256, E]` flattening above.
        prod_dm.view().to_hbm_view(&mut device.tdma, unsafe {
            out.view_mut().reshape::<Chips, m![2, 256, { E<R, W> }]>()
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::index::packed::Group;
    use crate::ops::normalization::tests::random;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    struct Fixture;

    axes![Text = 64, Audio = 64, Video = 128, Hidden = 5376];

    impl Fixture {
        async fn span_rows_gate<T: AxisName, A: AxisName, V: AxisName>() {
            let _lease = DEVICE.lock().await;
            type Sequence<T, A, V> = Packed<T, A, V>;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let width = Hidden::SIZE;
            let inputs = random(Sequence::<T, A, V>::SIZE * width, 0x2545_f491_4f6c_dd1d);
            let branches = random(Sequence::<T, A, V>::SIZE * width, 0x0123_4567_89ab_cdef);
            let gates = random(Group::SIZE * width, 0x7f4a_7c15_9e37_79b9);
            let rows = async |device: &mut Device, values: &[bf16]| {
                HostTensor::<bf16, m![{ Symbol<Sequence<T, A, V>> }, Hidden]>::from_vec(
                    values.to_vec(),
                )
                .to_hbm::<m![1], m![{ Symbol<Sequence<T, A, V>> }, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
            };
            let (input, branch) = (
                rows(&mut device, &inputs).await,
                rows(&mut device, &branches).await,
            );
            let gate = HostTensor::<bf16, m![Group, Hidden]>::from_vec(gates.clone())
                .to_hbm::<m![1], m![Group, Hidden]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(gated_rows, (&mut device, &input, &branch, &gate))
                .await
                .unwrap()
                .to_host::<m![{ Symbol<Sequence<T, A, V>> }, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in output.iter().enumerate() {
                let (row, column) = (index / width, index % width);
                let table = match row {
                    row if row < T::SIZE => 1,
                    row if row < T::SIZE + A::SIZE => 5,
                    _ => 0,
                };
                let expected = f64::from(inputs[index].to_f32())
                    + f64::from(gates[table * width + column].to_f32())
                        * f64::from(branches[index].to_f32());
                let got = f64::from(got.to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 1e-4,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    axes![
        TextEnvelope = 128,
        AudioEnvelope = 448,
        ShortVideo = 384,
        LongVideo = 960,
        MidVideo = 704
    ];

    #[device(chip = 1)]
    fn gated_rows<T: AxisName, A: AxisName, V: AxisName>(
        device: &mut Device,
        input: &packed::Rows<Packed<T, A, V>, Hidden>,
        branch: &packed::Rows<Packed<T, A, V>, Hidden>,
        gate: &Table<Hidden>,
    ) -> packed::Rows<Packed<T, A, V>, Hidden> {
        Add.forward(device, (input, branch, gate))
    }
    /// Every row adds its branch times its span's gate row, as the FP64 sum rounded once, over
    /// spans of strips only and of strips and whole blocks.
    #[tokio::test(flavor = "current_thread")]
    async fn spans_gate_their_branch() {
        Fixture::span_rows_gate::<Text, Audio, ShortVideo>().await;
        Fixture::span_rows_gate::<TextEnvelope, AudioEnvelope, LongVideo>().await;
        Fixture::span_rows_gate::<TextEnvelope, AudioEnvelope, MidVideo>().await;
    }
}
