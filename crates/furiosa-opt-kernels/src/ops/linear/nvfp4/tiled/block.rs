//! Exact NVFP4 restoration shared by tiled projections. Each local feature run consists of
//! whole 16-feature blocks; BF16 holds E2M1 code times E4M3 block scale exactly.
use super::Scales;
pub(crate) use crate::ops::pointwise::Flat;
use crate::ops::vector;
use crate::tensor::parallel::Chip;
use crate::tensor::quantization::nvfp4::Scale;
use crate::tensor::scalar;
use furiosa_opt_std::prelude::*;

type Blocks<E> = m![{ Symbol<Flat<E>> } / 16];
type Register<E, C, S> = VrfTensor<f32, Chip, C, S, Blocks<E>>;

/// Land a scale once per cluster, then broadcast on the switch ring. A direct
/// replicated DMA issues hundreds of tiny transfers for each scalar.
pub(crate) fn scalar<C: M, S: M>(
    device: &mut Device,
    value: &Scale,
) -> VrfTensor<f32, Chip, C, S, m![1 # 8]> {
    const {
        assert!(C::SIZE == 2 && matches!(S::SIZE, 32 | 256));
    }
    if const { S::SIZE == 32 } {
        let landed: DmTensor<f32, Chip, C, S, m![1 # 8]> = value.to_dm(&mut device.tdma);
        return scalar::register(device, &landed);
    }
    let landed: DmTensor<f32, Chip, m![2], m![1 # 256], m![1 # 8]> = value.to_dm(&mut device.tdma);
    let broadcast: VrfTensor<f32, Chip, m![2], m![256], m![1 # 8]> = device
        .sub
        .begin(landed.view())
        .fetch::<m![1], m![1 # 8]>()
        .switch::<m![256], m![1]>(SwitchConfig::CustomBroadcast { ring_size: 256 })
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    // SAFETY: every physical slice of both clusters carries the same packet;
    // the checked geometry only renames these cluster/slice owners.
    unsafe { broadcast.reshape() }
}

/// Apply the tensor-scale product once, after every contraction partial has accumulated in FP32.
pub(crate) fn finish<C: M, S: M, E: M + 'static>(
    device: &mut Device,
    scales: &Scales,
    input: DmTensor<f32, Chip, C, S, E>,
) -> DmTensor<bf16, Chip, C, S, E> {
    let factor = scalar::<C, S>(device, &scales.output);
    // SAFETY: flatten the same contiguous local elements without changing chip/slice ownership.
    let input = unsafe { input.reshape::<Chip, C, S, m![{ Symbol<Flat<E>> }]>() };
    let stream = device
        .main
        .begin(input.view())
        .fetch::<m![{ Symbol<Flat<E>> } / 8], m![{ Symbol<Flat<E>> } % 8]>()
        .collect::<m![{ Symbol<Flat<E>> } / 8], m![{ Symbol<Flat<E>> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Symbol<Flat<E>> } / 4], m![{ Symbol<Flat<E>> } % 4]>();
    let output: DmTensor<bf16, Chip, C, S, m![{ Symbol<Flat<E>> }]> =
        vector::restore::<
            m![{ Symbol<Flat<E>> } / 8],
            m![{ Symbol<Flat<E>> } % 8],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(stream, &factor, |stream| stream)
        .commit();
    // SAFETY: restore the original local axes after the elementwise scale and cast.
    unsafe { output.reshape() }
}

pub(crate) fn restore<C: M, S: M, E: M + 'static, B: M>(
    device: &mut Device,
    codes: DmTensor<f4e2m1, Chip, C, S, E>,
    scales: DmTensor<f8e4m3, Chip, C, S, B>,
) -> DmTensor<bf16, Chip, C, S, E> {
    restore_view(device, codes.view(), scales.view())
}

pub(crate) fn restore_view<C: M, S: M, E: M + 'static, B: M>(
    device: &mut Device,
    codes: DmTensorView<'_, f4e2m1, Chip, C, S, E>,
    scales: DmTensorView<'_, f8e4m3, Chip, C, S, B>,
) -> DmTensor<bf16, Chip, C, S, E> {
    const {
        assert!(E::SIZE == B::SIZE * 16 && B::SIZE * 4 <= 8192);
    }
    // SAFETY: flattening preserves each local row's consecutive 16-feature blocks.
    let codes = unsafe { codes.reshape::<Chip, C, S, m![{ Symbol<Flat<E>> }]>() };
    let scales = unsafe { scales.reshape::<Chip, C, S, Blocks<E>>() };
    let scales: Register<E, C, S> = device
        .sub
        .begin(scales)
        .fetch::<m![{ Blocks<E> } / 8], m![{ Blocks<E> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Blocks<E> } / 8], m![{ Blocks<E> } % 8]>()
        .to_vrf();
    let stream = device
        .main
        .begin(codes)
        .fetch::<m![{ Symbol<Flat<E>> } / 32], m![{ Symbol<Flat<E>> } % 32]>()
        .fetch_table_lookup::<f8e4m3>()
        .fetch_cast::<f32>()
        .collect::<m![{ Symbol<Flat<E>> } / 8], m![{ Symbol<Flat<E>> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Symbol<Flat<E>> } / 4], m![{ Symbol<Flat<E>> } % 4]>();
    let restored: DmTensor<bf16, Chip, C, S, m![{ Symbol<Flat<E>> }]> =
        vector::restore::<
            m![{ Symbol<Flat<E>> } / 8],
            m![{ Symbol<Flat<E>> } % 8],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(stream, &scales, |stream| stream)
        .commit();
    // SAFETY: inverse of the local flattening above.
    unsafe { restored.reshape() }
}
