use super::*;
use crate::Module;
use crate::ops::functional::linear::vector::Quantization;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};

/// Only the activation quantizer differs: Qwen's BF16 partition scales or native FP32 token
/// scales agreed across input-half clusters. Weight staging and projection scheduling are shared.
pub trait Tokens {
    type Scale: MaterializableScalar + FetchCast<f32>;
    type Packet: M + Count;
    fn pass<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        weight: &Resident<H, Q>,
        input: &Source<H, Q, R>,
        output: &mut tiles::Partial<H, Q, R>,
        offset: usize,
        _rows: usize,
    ) {
        Module::forward(
            &contract::Pass::<8>,
            device,
            ((weight, input), (output, offset)),
        );
    }
    fn first<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        input: &InDm<H, Q, R>,
        output: (
            &mut Source<H, Q, R>,
            &mut ReplicatedScales<H, Q, R, Self::Scale>,
        ),
        rows: usize,
    );
    fn rest<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        input: &InDm<H, Q, R>,
        output: (
            &mut Source<H, Q, R>,
            &mut ReplicatedScales<H, Q, R, Self::Scale>,
        ),
        rows: usize,
    );
}

impl Tokens for crate::tensor::quant::fp8::Block {
    type Scale = bf16;
    type Packet = m![16];
    fn first<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        input: &InDm<H, Q, R>,
        output: (&mut Source<H, Q, R>, &mut ReplicatedScales<H, Q, R>),
        _: usize,
    ) {
        Module::forward(&First, device, (input, output));
    }
    fn rest<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        input: &InDm<H, Q, R>,
        output: (&mut Source<H, Q, R>, &mut ReplicatedScales<H, Q, R>),
        rows: usize,
    ) {
        Module::forward(&All, device, ((input, output), rows.div_ceil(32)));
    }
}

impl Tokens for crate::tensor::quant::fp8::Channel {
    type Scale = f32;
    type Packet = m![8];
    fn pass<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        weight: &Resident<H, Q>,
        input: &Source<H, Q, R>,
        output: &mut tiles::Partial<H, Q, R>,
        offset: usize,
        rows: usize,
    ) {
        if rows <= 32 {
            match rows.div_ceil(8) {
                1 => channel::contract::<H, Q, R, 1>(device, weight, input, output),
                2 => channel::contract::<H, Q, R, 2>(device, weight, input, output),
                3 => channel::contract::<H, Q, R, 3>(device, weight, input, output),
                _ => channel::contract::<H, Q, R, 4>(device, weight, input, output),
            }
        } else {
            Module::forward(
                &contract::Pass::<8>,
                device,
                ((weight, input), (output, offset)),
            );
        }
    }
    fn first<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        input: &InDm<H, Q, R>,
        output: (&mut Source<H, Q, R>, &mut ReplicatedScales<H, Q, R, f32>),
        rows: usize,
    ) {
        let (codes, scales) = channel::quantize(device, input, rows.min(128));
        *output.0 = codes;
        *output.1 = scales;
    }
    fn rest<H: AxisName, Q: AxisName, R: AxisName>(
        device: &mut Device,
        input: &InDm<H, Q, R>,
        output: (&mut Source<H, Q, R>, &mut ReplicatedScales<H, Q, R, f32>),
        rows: usize,
    ) {
        let (codes, scales) = channel::quantize(device, input, rows);
        *output.0 = codes;
        *output.1 = scales;
    }
}

/// The copied rows' first wave as E4M3 rows and their BF16 row scales.
pub(super) struct First;

/// The copied rows and the quantized rows and scales a quantization writes.
type Operands<'a, Hidden, QWidth, Capacity> = (
    &'a InDm<Hidden, QWidth, Capacity>,
    (
        &'a mut Source<Hidden, QWidth, Capacity>,
        &'a mut ReplicatedScales<Hidden, QWidth, Capacity>,
    ),
);

/// The quantization of the first wave of each chunk's quarter of the copied rows.
type Tile<Hidden, QWidth, Capacity> = Quantization<
    m![Capacity % 32, QWidth % 128 / 8],
    m![Capacity % 32, QWidth % 128 / 4],
    QWidth,
    m![Capacity % 32],
    m![Hidden / 1024, Capacity / (Capacity / 4), Replicas],
    m![Capacity % 32 / 4],
    m![Capacity % 4],
>;

/// The quantization of each chunk's quarter of the copied rows.
pub(super) type Quarter<Hidden, QWidth, Capacity> = Quantization<
    m![Capacity % (Capacity / 4), QWidth % 128 / 8],
    m![Capacity % (Capacity / 4), QWidth % 128 / 4],
    QWidth,
    m![Capacity % (Capacity / 4)],
    m![Hidden / 1024, Capacity / (Capacity / 4), Replicas],
    m![Capacity % (Capacity / 4) / 4],
    m![Capacity % 4],
>;

impl<'a, Hidden: AxisName, QWidth: AxisName, Capacity: AxisName>
    Module<Operands<'a, Hidden, QWidth, Capacity>> for First
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (input, (quantized, scales)): Operands<'a, Hidden, QWidth, Capacity>,
    ) {
        let window = || {
            input.view().tile::<m![Capacity % (Capacity / 4) / 32], 1,
            m![Capacity % (Capacity / 4) / 32 = 1 # 4, Capacity % 32, QWidth % 128]>(0)
        };
        Tile::<Hidden, QWidth, Capacity>::scales(
            context,
            window(),
            scales.view_mut().tile::<m![Capacity % (Capacity / 4) / 32], 1,
                    m![Capacity % (Capacity / 4) / 32 = 1 #{!} 4, Capacity % 32]>(0),
        );
        // SAFETY: the reduction broadcasts each row's scale to every chunk's slice of its quarter.
        let broadcast = unsafe {
            scales
                .view()
                .reshape::<
                    Chip,
                    Cluster<QWidth>,
                    RowWise<Hidden, QWidth, Capacity>,
                    m![Capacity % (Capacity / 4)],
                >()
        };
        let scale: VrfTensor<f32, Chip, Cluster<QWidth>, RowWise<Hidden, QWidth, Capacity>,
            m![Capacity % 32]> =
            Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(context, broadcast.tile::<m![Capacity % (Capacity / 4) / 32], 1,
                m![Capacity % (Capacity / 4) / 32 = 1 # 4, Capacity % 32]>(0));
        Tile::<Hidden, QWidth, Capacity>::rows(
            context,
            window(),
            &scale,
            quantized.view_mut().tile::<m![Capacity % (Capacity / 4) / 32], 1,
                    m![Capacity % (Capacity / 4) / 32 = 1 #{!} 4, Capacity % 32,
                        QWidth % 128]>(0),
        );
    }
}

/// The first `waves` waves of the copied rows as E4M3 rows and their BF16 row scales.
pub(super) struct All;

impl<'a, Hidden: AxisName, QWidth: AxisName, Capacity: AxisName>
    Module<(Operands<'a, Hidden, QWidth, Capacity>, usize)> for All
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        ((input, (quantized, scales)), waves): (Operands<'a, Hidden, QWidth, Capacity>, usize),
    ) {
        Quarter::<Hidden, QWidth, Capacity>::scales(
            context,
            input.view(),
            (
                scales.view_mut(),
                crate::ops::primitives::Prefix::<m![Capacity % (Capacity / 4) / 4]>::new(2 * waves),
            ),
        );
        // SAFETY: the reduction broadcasts each row's scale to every chunk's slice of its quarter.
        let broadcast = unsafe {
            scales
                .view()
                .reshape::<
                    Chip,
                    Cluster<QWidth>,
                    RowWise<Hidden, QWidth, Capacity>,
                    m![Capacity % (Capacity / 4)],
                >()
        };
        let scale: VrfTensor<
            f32,
            Chip,
            Cluster<QWidth>,
            RowWise<Hidden, QWidth, Capacity>,
            m![Capacity % (Capacity / 4)],
        > = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(context, broadcast);
        Quarter::<Hidden, QWidth, Capacity>::rows(
            context,
            input.view(),
            &scale,
            (
                quantized.view_mut(),
                crate::ops::primitives::Prefix::<m![Capacity % (Capacity / 4)]>::new(8 * waves),
            ),
        );
    }
}
