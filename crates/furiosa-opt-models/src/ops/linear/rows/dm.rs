//! Dual-tier DM/HBM row activations (`DmRows`) and dynamic-FP8 activations (`DmQuantized`):
//! - For `live <= 128`: strictly DM-resident (`0` HBM traffic, `256/256` slices even for `C0 = 8`,
//!   and `sub` `SwitchConfig::Broadcast1` directly into TRF for `C0 = 64, 128`).
//! - For `live > 128` (`P1024`): uses burst-aligned HBM `QuantizedRows` / `HbmTensor` so multi-pass
//!   projections (`gate_up`, `down_proj`) cache `all_coded` once without `40x` `Broadcast1` or
//!   `ParallelMemSet`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Bs, KChunk, QuantizeRows, QuantizedRows};
use crate::tensor::memory::Dm;
use crate::{Begin, Op};

axes![DmHalf2 = 2, DmLane8 = 8, DmRowGrp8 = 8];

/// Broadcast copy-parts axis for per-row FP8 scales across K-chunk slices.
#[derive(Clone, Debug)]
pub struct DmParts<const P: usize>;

impl<const P: usize> AxisName for DmParts<P> {
    const NAME: Ident = Ident::new("DmScaleParts");
    const SIZE: usize = P;
}

/// Generic wrapper pairing an op's output with an uninitialized carry tensor for rolled loops.
#[derive(DeviceSend)]
pub struct InitCarry<Inner, K>(pub Inner, PhantomData<fn() -> K>);

impl<Inner, K> InitCarry<Inner, K> {
    pub const fn new(inner: Inner) -> Self {
        Self(inner, PhantomData)
    }
}

impl<I, Inner, D, Chips, E> Op<I> for InitCarry<Inner, HbmTensor<D, Chips, E>>
where
    Inner: Op<I>,
    D: MaterializableScalar,
    Chips: M,
    E: M,
{
    type Output = (Inner::Output, HbmTensor<D, Chips, E>);

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        (self.0.forward(device, input), HbmTensor::new())
    }
}

/// Row carrier: DM-resident block 0 for `live <= 128`, HBM for `live > 128`.
pub struct DmRows<R: AxisName, W: AxisName, const P: usize, Chips: M = m![1]> {
    pub dm: DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
    pub hbm: HbmTensor<bf16, Chips, m![R, W]>,
}

/// Quantized row carrier: DM-resident block 0 for `live <= 128`, HBM `QuantizedRows` for `live > 128`.
pub struct DmQuantized<R: AxisName, W: AxisName, const P: usize, Chips: M = m![1]> {
    pub codes: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
    pub scales:
        DmTensor<f32, Chips, m![2], m![DmRowGrp8, { Symbol<DmParts<P>> }], m![DmHalf2, DmLane8]>,
    pub hbm: QuantizedRows<R, W, P, Chips>,
}

/// Staged HBM -> DM input buffer loaded by `Dm<QuantizeRows<P>>::Begin` before `o_slab` enters TDMA.
pub struct QuantStaged<R: AxisName, W: AxisName, const P: usize, Chips: M = m![1]> {
    pub dm: DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
    pub hbm: QuantizedRows<R, W, P, Chips>,
}

/// Stores final rows to HBM once at step exit (`live <= 128` from DM, `live > 128` passes HBM through).
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct StoreDmRows<const P: usize>;

impl<const P: usize> StoreDmRows<P> {
    pub const fn new() -> Self {
        Self
    }
}

#[derive(Clone, Debug)]
struct C0Rows<const N: usize>;

impl<const N: usize> AxisName for C0Rows<N> {
    const NAME: Ident = Ident::new("DmC0Rows");
    const SIZE: usize = N;
}

#[derive(Clone, Debug)]
struct C0Halves<const N: usize>;

impl<const N: usize> AxisName for C0Halves<N> {
    const NAME: Ident = Ident::new("DmC0Halves");
    const SIZE: usize = if N >= 128 { 2 } else { 1 };
}

#[derive(Clone, Debug)]
struct C0Span<const N: usize>;

impl<const N: usize> AxisName for C0Span<N> {
    const NAME: Ident = Ident::new("DmC0Span");
    const SIZE: usize = if N >= 64 { 64 } else { N };
}

impl<R: AxisName, W: AxisName, const P: usize, Chips: M> Op<(&DmRows<R, W, P, Chips>, usize)>
    for StoreDmRows<P>
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, live): (&DmRows<R, W, P, Chips>, usize),
    ) -> Self::Output {
        const {
            assert!(P == 32);
            assert!(R::SIZE.is_multiple_of(256));
            assert!(W::SIZE.is_multiple_of(P));
        }
        let mut output: HbmTensor<bf16, Chips, m![R, W]> = HbmTensor::new();
        if live <= 8 {
            store_dm_c0_8::<R, W, P, Chips>(device, input, &mut output);
        } else if live <= 32 {
            store_dm_c0::<R, W, P, Chips, 32>(device, input, &mut output);
        } else if live <= 64 {
            store_dm_c0::<R, W, P, Chips, 64>(device, input, &mut output);
        } else if live <= 128 {
            store_dm_c0::<R, W, P, Chips, 128>(device, input, &mut output);
        } else {
            input
                .hbm
                .view()
                .to_hbm_view(&mut device.tdma, output.view_mut());
        }
        output
    }
}

fn add_hbm_2cl<R: AxisName, W: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    residual: &HbmTensor<bf16, Chips, m![R, W]>,
    branch: &HbmTensor<bf16, Chips, m![R, W]>,
    live_tiles256: usize,
    output: &mut HbmTensor<bf16, Chips, m![R, W]>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Tile2Cl<R0, W0, C, const P0: usize> = DmTensor<
        bf16,
        C,
        m![R0 % 256 / 128],
        m![R0 % 128 / 16, W0 / ({ Kc<W0, P0> })],
        m![R0 % 16, W0 % ({ Kc<W0, P0> })],
    >;
    axes![Summand = 2];
    let tiles = R::SIZE / 256;
    for at in 0..tiles {
        if at < live_tiles256 {
            let lhs: Tile2Cl<R, W, Chips, P> = residual
                .view()
                .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), R % 256, W]>(at)
                .to_dm(&mut device.tdma);
            let rhs: Tile2Cl<R, W, Chips, P> = branch
                .view()
                .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), R % 256, W]>(at)
                .to_dm(&mut device.tdma);
            let sum: Tile2Cl<R, W, Chips, P> = crate::ops::pointwise::add::Add::stream::<
                bf16,
                m![R % 16, W % ({ Kc<W, P> }) / 8, Summand],
                m![R % 16, W % ({ Kc<W, P> }) / 8],
                m![W % 8],
                Summand,
                _,
                _,
                _,
                _,
            >(device, (lhs.view(), rhs.view()))
            .cast::<bf16, m![W % 8 # 16]>()
            .commit_trim::<m![W % 8]>()
            .commit();
            sum.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / 256], 1, m![R / 256 = 1 #{!} (R / 256), R % 256, W]>(at),
            );
        }
    }
}

impl<R: AxisName, W: AxisName, const P: usize, Chips: M>
    Op<(&DmRows<R, W, P, Chips>, &DmRows<R, W, P, Chips>, usize)> for StoreDmRows<P>
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (residual, branch, live): (&DmRows<R, W, P, Chips>, &DmRows<R, W, P, Chips>, usize),
    ) -> Self::Output {
        use crate::ops::normalization::dm_rms::{residual_add_c0, residual_add_c0_8};
        const {
            assert!(P == 32);
            assert!(R::SIZE.is_multiple_of(256));
            assert!(W::SIZE.is_multiple_of(P));
            assert!(KChunk::<W, P>::SIZE.is_multiple_of(16));
        }
        let mut output: HbmTensor<bf16, Chips, m![R, W]> = HbmTensor::new();
        let mut updated = DmRows::<R, W, P, Chips> {
            dm: DmTensor::new(),
            hbm: HbmTensor::new(),
        };
        if live <= 8 {
            residual_add_c0_8::<W, P, Chips>(device, &residual.dm, &branch.dm, &mut updated.dm);
            store_dm_c0_8::<R, W, P, Chips>(device, &updated, &mut output);
        } else if live <= 32 {
            residual_add_c0::<W, P, Chips, 32>(device, &residual.dm, &branch.dm, &mut updated.dm);
            store_dm_c0::<R, W, P, Chips, 32>(device, &updated, &mut output);
        } else if live <= 64 {
            residual_add_c0::<W, P, Chips, 64>(device, &residual.dm, &branch.dm, &mut updated.dm);
            store_dm_c0::<R, W, P, Chips, 64>(device, &updated, &mut output);
        } else if live <= 128 {
            residual_add_c0::<W, P, Chips, 128>(device, &residual.dm, &branch.dm, &mut updated.dm);
            store_dm_c0::<R, W, P, Chips, 128>(device, &updated, &mut output);
        } else {
            let live_tiles256 = (live + 255) / 256;
            add_hbm_2cl::<R, W, P, Chips>(
                device,
                &residual.hbm,
                &branch.hbm,
                live_tiles256,
                &mut output,
            );
        }
        output
    }
}

/// Phase 1 (`Begin`) of `quant_o`: loads `attn` into DM (`live <= 128`) BEFORE `o_slab` enters TDMA,
/// so `quant_o` compute runs with zero TDMA in parallel with `o_slab`! For `live > 128`, runs
/// double-buffered 2-cluster 256-row quantization directly into `hbm` (zero HBM->HBM copy).
impl<'a, R: AxisName, W: AxisName, const P: usize, Chips: M>
    Op<Begin<(&'a HbmTensor<bf16, Chips, m![R, W]>, usize)>> for Dm<QuantizeRows<P>>
{
    type Output = (QuantStaged<R, W, P, Chips>, ());

    fn forward(
        &self,
        device: &mut Device,
        Begin((input, live)): Begin<(&'a HbmTensor<bf16, Chips, m![R, W]>, usize)>,
    ) -> Self::Output {
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        const {
            assert!(P == 32);
            assert!(R::SIZE.is_multiple_of(256));
            assert!(W::SIZE.is_multiple_of(P));
            assert!(KChunk::<W, P>::SIZE.is_multiple_of(16));
        }
        let mut dm: DmTensor<
            bf16,
            Chips,
            m![2],
            m![DmRowGrp8, W / ({ Kc<W, P> })],
            m![DmHalf2, DmLane8, W % ({ Kc<W, P> })],
        > = DmTensor::new();
        let mut hbm_codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
        > = HbmTensor::new();
        let mut hbm_scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
        if live <= 8 {
            stage_hbm_c0_8::<R, W, P, Chips>(device, input, &mut dm);
        } else if live <= 32 {
            stage_hbm_c0::<R, W, P, Chips, 32>(device, input, &mut dm);
        } else if live <= 64 {
            stage_hbm_c0::<R, W, P, Chips, 64>(device, input, &mut dm);
        } else if live <= 128 {
            stage_hbm_c0::<R, W, P, Chips, 128>(device, input, &mut dm);
        } else {
            let live_tiles256 = (live + 255) / 256;
            quantize_rows_2cl_kchunk::<R, W, P, Chips>(
                device,
                input,
                live_tiles256,
                &mut hbm_codes,
                &mut hbm_scales,
            );
        }
        let _ = core::marker::PhantomData::<Bs<R>>;
        (
            QuantStaged {
                dm,
                hbm: QuantizedRows {
                    codes: hbm_codes,
                    scales: hbm_scales,
                },
            },
            (),
        )
    }
}

impl<'a, R: AxisName, W: AxisName, const P: usize, Chips: M> Op<(&'a DmRows<R, W, P, Chips>, usize)>
    for Dm<QuantizeRows<P>>
{
    type Output = DmQuantized<R, W, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, live): (&'a DmRows<R, W, P, Chips>, usize),
    ) -> Self::Output {
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        const {
            assert!(P == 32);
            assert!(R::SIZE.is_multiple_of(256));
            assert!(W::SIZE.is_multiple_of(P));
            assert!(KChunk::<W, P>::SIZE.is_multiple_of(16));
        }
        let mut codes: DmTensor<
            f8e4m3,
            Chips,
            m![2],
            m![DmRowGrp8, W / ({ Kc<W, P> })],
            m![DmHalf2, DmLane8, W % ({ Kc<W, P> })],
        > = DmTensor::new();
        let mut scales: DmTensor<
            f32,
            Chips,
            m![2],
            m![DmRowGrp8, { Symbol<DmParts<P>> }],
            m![DmHalf2, DmLane8],
        > = DmTensor::new();
        let mut hbm_codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
        > = HbmTensor::new();
        let mut hbm_scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
        if live <= 8 {
            quant_dm_c0_8::<R, W, P, Chips>(device, &input.dm, &mut codes, &mut scales);
        } else if live <= 32 {
            quant_dm_c0::<R, W, P, Chips, 32>(device, &input.dm, &mut codes, &mut scales);
        } else if live <= 64 {
            quant_dm_c0::<R, W, P, Chips, 64>(device, &input.dm, &mut codes, &mut scales);
        } else if live <= 128 {
            quant_dm_c0::<R, W, P, Chips, 128>(device, &input.dm, &mut codes, &mut scales);
        } else {
            let live_tiles256 = (live + 255) / 256;
            quantize_rows_2cl_kchunk::<R, W, P, Chips>(
                device,
                &input.hbm,
                live_tiles256,
                &mut hbm_codes,
                &mut hbm_scales,
            );
        }
        DmQuantized {
            codes,
            scales,
            hbm: QuantizedRows {
                codes: hbm_codes,
                scales: hbm_scales,
            },
        }
    }
}

/// Phase 1 (`Begin`) of `quant_o` on `DmRows`: zero-DMA pass-through on `live <= 128` (data is
/// already DM-resident in `input.dm`!) and double-buffered 2-cluster quantization on `live > 128`.
impl<'a, R: AxisName, W: AxisName, const P: usize, Chips: M>
    Op<Begin<(&'a DmRows<R, W, P, Chips>, usize)>> for Dm<QuantizeRows<P>>
{
    type Output = (QuantizedRows<R, W, P, Chips>, ());

    fn forward(
        &self,
        device: &mut Device,
        Begin((input, live)): Begin<(&'a DmRows<R, W, P, Chips>, usize)>,
    ) -> Self::Output {
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        const {
            assert!(P == 32);
            assert!(R::SIZE.is_multiple_of(256));
            assert!(W::SIZE.is_multiple_of(P));
            assert!(KChunk::<W, P>::SIZE.is_multiple_of(16));
        }
        let mut hbm_codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
        > = HbmTensor::new();
        let mut hbm_scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
        if live > 128 {
            let live_tiles256 = (live + 255) / 256;
            quantize_rows_2cl_kchunk::<R, W, P, Chips>(
                device,
                &input.hbm,
                live_tiles256,
                &mut hbm_codes,
                &mut hbm_scales,
            );
        }
        (
            QuantizedRows {
                codes: hbm_codes,
                scales: hbm_scales,
            },
            (),
        )
    }
}

/// Phase 2 (`Run`) of `quant_o` on `DmRows`: zero-TDMA quantization directly from `input.dm`
/// on `live <= 128` (100% parallel with `o_slab`), or passes through `staged_hbm` on `live > 128`.
impl<'a, R: AxisName, W: AxisName, const P: usize, Chips: M>
    Op<(
        &'a DmRows<R, W, P, Chips>,
        QuantizedRows<R, W, P, Chips>,
        usize,
    )> for Dm<QuantizeRows<P>>
{
    type Output = DmQuantized<R, W, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, staged_hbm, live): (
            &'a DmRows<R, W, P, Chips>,
            QuantizedRows<R, W, P, Chips>,
            usize,
        ),
    ) -> Self::Output {
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        let mut codes: DmTensor<
            f8e4m3,
            Chips,
            m![2],
            m![DmRowGrp8, W / ({ Kc<W, P> })],
            m![DmHalf2, DmLane8, W % ({ Kc<W, P> })],
        > = DmTensor::new();
        let mut scales: DmTensor<
            f32,
            Chips,
            m![2],
            m![DmRowGrp8, { Symbol<DmParts<P>> }],
            m![DmHalf2, DmLane8],
        > = DmTensor::new();
        if live <= 8 {
            quant_dm_c0_8::<R, W, P, Chips>(device, &input.dm, &mut codes, &mut scales);
        } else if live <= 32 {
            quant_dm_c0::<R, W, P, Chips, 32>(device, &input.dm, &mut codes, &mut scales);
        } else if live <= 64 {
            quant_dm_c0::<R, W, P, Chips, 64>(device, &input.dm, &mut codes, &mut scales);
        } else if live <= 128 {
            quant_dm_c0::<R, W, P, Chips, 128>(device, &input.dm, &mut codes, &mut scales);
        }
        DmQuantized {
            codes,
            scales,
            hbm: staged_hbm,
        }
    }
}

/// Phase 2 (`Run`) of `quant_o`: zero-TDMA compute on `main`+`sub` in parallel with `o_slab`!
impl<R: AxisName, W: AxisName, const P: usize, Chips: M> Op<(QuantStaged<R, W, P, Chips>, usize)>
    for Dm<QuantizeRows<P>>
{
    type Output = DmQuantized<R, W, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (staged, live): (QuantStaged<R, W, P, Chips>, usize),
    ) -> Self::Output {
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        let mut codes: DmTensor<
            f8e4m3,
            Chips,
            m![2],
            m![DmRowGrp8, W / ({ Kc<W, P> })],
            m![DmHalf2, DmLane8, W % ({ Kc<W, P> })],
        > = DmTensor::new();
        let mut scales: DmTensor<
            f32,
            Chips,
            m![2],
            m![DmRowGrp8, { Symbol<DmParts<P>> }],
            m![DmHalf2, DmLane8],
        > = DmTensor::new();
        if live <= 8 {
            quant_dm_c0_8::<R, W, P, Chips>(device, &staged.dm, &mut codes, &mut scales);
        } else if live <= 32 {
            quant_dm_c0::<R, W, P, Chips, 32>(device, &staged.dm, &mut codes, &mut scales);
        } else if live <= 64 {
            quant_dm_c0::<R, W, P, Chips, 64>(device, &staged.dm, &mut codes, &mut scales);
        } else if live <= 128 {
            quant_dm_c0::<R, W, P, Chips, 128>(device, &staged.dm, &mut codes, &mut scales);
        }
        DmQuantized {
            codes,
            scales,
            hbm: staged.hbm,
        }
    }
}

fn store_dm_c0_8<R: AxisName, W: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    input: &DmRows<R, W, P, Chips>,
    output: &mut HbmTensor<bf16, Chips, m![R, W]>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cr = Symbol<C0Rows<8>>;
    // SAFETY: for `C0 = 8`, `DmRowGrp8` holds the 8 rows (1 row/slice = 256/256 slices).
    let src = unsafe {
        input
            .dm
            .view()
            .cluster_tile::<m![2], 1, m![1 # 2]>(0)
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, W % ({ Kc<W, P> })]>(0)
            .reshape::<
                Chips,
                m![1 # 2],
                m![{ Cr }, W / ({ Kc<W, P> })],
                m![DmHalf2 = 1 # DmHalf2, 1 # DmLane8, W % ({ Kc<W, P> })],
            >()
    };
    // SAFETY: `8 # R` writes rows `0..8` to HBM.
    let dst = unsafe { output.view_mut().reshape::<Chips, m![{ Cr } # R, W]>() };
    src.to_hbm_view(&mut device.tdma, dst);
}

fn store_dm_c0<R: AxisName, W: AxisName, const P: usize, Chips: M, const C0: usize>(
    device: &mut Device,
    input: &DmRows<R, W, P, Chips>,
    output: &mut HbmTensor<bf16, Chips, m![R, W]>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cr<const N: usize> = Symbol<C0Rows<N>>;
    type Cs<const N: usize> = Symbol<C0Span<N>>;
    // SAFETY: cluster 0 holds `C0` rows laid out as `[C0 / C0Span # 2, C0 % C0Span / 8 # 8, 8, W]`.
    let src = unsafe {
        input
            .dm
            .view()
            .cluster_tile::<m![2], 1, m![1 # 2]>(0)
            .reshape::<
                Chips,
                m![1 # 2],
                m![{ Cr<C0> } % ({ Cs<C0> }) / 8 # DmRowGrp8, W / ({ Kc<W, P> })],
                m![
                    { Cr<C0> } / ({ Cs<C0> }) # DmHalf2,
                    { Cr<C0> } % 8,
                    W % ({ Kc<W, P> })
                ],
            >()
    };
    // SAFETY: `C0 # R` writes rows `0..C0` to HBM.
    let dst = unsafe { output.view_mut().reshape::<Chips, m![{ Cr<C0> } # R, W]>() };
    src.to_hbm_view(&mut device.tdma, dst);
}

fn stage_hbm_c0_8<R: AxisName, W: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![R, W]>,
    dm: &mut DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cr = Symbol<C0Rows<8>>;
    // SAFETY: `8 # R` loads rows `0..8` into `DmRowGrp8` (1 row/slice = 256/256 slices).
    let dst = unsafe {
        dm.view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, W % ({ Kc<W, P> })]>(0)
            .reshape::<
                Chips,
                m![2],
                m![{ Cr }, W / ({ Kc<W, P> })],
                m![DmHalf2 = 1 #{!} DmHalf2, 1 # DmLane8, W % ({ Kc<W, P> })],
            >()
    };
    // SAFETY: `8 # R` selects rows `0..8`.
    unsafe { input.view().reshape::<Chips, m![{ Cr } # R, W]>() }.to_dm_view(&mut device.tdma, dst);
}

fn stage_hbm_c0<R: AxisName, W: AxisName, const P: usize, Chips: M, const C0: usize>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![R, W]>,
    dm: &mut DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cr<const N: usize> = Symbol<C0Rows<N>>;
    type Cs<const N: usize> = Symbol<C0Span<N>>;
    // SAFETY: `C0 # R` loads rows `0..C0` directly into `dm`.
    let dst = unsafe {
        dm.view_mut().reshape::<
            Chips,
            m![2],
            m![{ Cr<C0> } % ({ Cs<C0> }) / 8 # DmRowGrp8, W / ({ Kc<W, P> })],
            m![
                { Cr<C0> } / ({ Cs<C0> }) # DmHalf2,
                { Cr<C0> } % 8,
                W % ({ Kc<W, P> })
            ],
        >()
    };
    unsafe { input.view().reshape::<Chips, m![{ Cr<C0> } # R, W]>() }
        .to_dm_view(&mut device.tdma, dst);
}

fn quantize_rows_2cl_kchunk<R: AxisName, W: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![R, W]>,
    live_tiles256: usize,
    codes: &mut HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, W / ({ Symbol<KChunk<W, P>> }), R % 128, W % ({ Symbol<KChunk<W, P>> })],
    >,
    scales: &mut HbmTensor<f32, Chips, m![R]>,
) {
    #[derive(Clone, Debug)]
    struct Q2ClParts<const P0: usize>;
    impl<const P0: usize> AxisName for Q2ClParts<P0> {
        const NAME: Ident = Ident::new("Quant2ClParts");
        const SIZE: usize = P0;
    }
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Kp<const P0: usize> = Symbol<Q2ClParts<P0>>;
    type Cl<R0> = m![R0 % 256 / 128];
    type Sl<R0, W0, const P0: usize> = m![R0 % 128 / 16, W0 / ({ Kc<W0, P0> })];
    type Tile2Cl<D0, R0, W0, C, const P0: usize, E = m![R0 % 16, W0 % ({ Kc<W0, P0> })]> =
        DmTensor<D0, C, Cl<R0>, Sl<R0, W0, P0>, E>;

    let load_tile = |device: &mut Device, at: usize, dst: &mut Tile2Cl<bf16, R, W, Chips, P>| {
        input
            .view()
            .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), R % 256, W]>(at)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let mut run_tile = |device: &mut Device, src: &Tile2Cl<bf16, R, W, Chips, P>, at: usize| {
        let row_scale: DmTensor<f32, Chips, Cl<R>, m![R % 128 / 16, { Kp<P> }], m![R % 16, 1 # 8]> =
            device
                .main
                .begin(src.view())
                .fetch::<m![R % 16, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![R % 16, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                .vector_narrow_split::<m![R % 16, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                .vector_intra_slice_reduce::<W, m![R % 16], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                .vector_fp_div(448.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                .vector_inter_slice_reduce::<m![R % 128 / 16, { Kp<P> }], m![R % 16]>(
                    InterSliceReduceOpF32::Max,
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        // SAFETY: every KChunk slice of a row holds the identical reduced FP8 row scale.
        let scale_tile: Tile2Cl<f32, R, W, Chips, P, m![R % 16, 1 # 8]> =
            unsafe { row_scale.reshape() };
        let inv_vrf: VrfTensor<f32, Chips, Cl<R>, Sl<R, W, P>, m![R % 16, 1 # 8]> = device
            .sub
            .begin(scale_tile.view())
            .fetch::<m![R % 16], m![1 # 8]>()
            .collect::<m![R % 16], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        let q_tile: Tile2Cl<f8e4m3, R, W, Chips, P> = device
            .main
            .begin(src.view())
            .fetch::<m![R % 16, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R % 16, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R % 16, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
            .vector_widen_concat::<m![R % 16, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![W % 8 # 32]>()
            .commit_trim::<m![W % 8]>()
            .commit();
        drop(inv_vrf);
        // SAFETY: `R / 128 == (R / 256) * (R % 256 / 128)`.
        let codes_dst = unsafe {
            codes.view_mut().reshape::<Chips, m![
                R / 256,
                R % 256 / 128,
                W / ({ Kc<W, P> }),
                R % 128,
                W % ({ Kc<W, P> })
            ]>()
        }
        .tile::<m![R / 256], 1, m![
            R / 256 = 1 #{!} (R / 256),
            R % 256 / 128,
            W / ({ Kc<W, P> }),
            R % 128,
            W % ({ Kc<W, P> })
        ]>(at);
        q_tile.view().to_hbm_view(&mut device.tdma, codes_dst);
        drop(q_tile);
        let packed: DmTensor<f32, Chips, Cl<R>, Sl<R, W, P>, m![R % 16]> = device
            .main
            .begin(scale_tile.view())
            .fetch::<m![R % 16], m![1 # 8]>()
            .collect::<m![R % 16], m![1 # 8]>()
            .transpose::<m![R % 16 / 2], m![R % 2 # 8]>()
            .commit_trim::<m![R % 2]>()
            .commit();
        drop(scale_tile);
        packed
            .view()
            .slice_tile::<m![W / ({ Kc<W, P> })], 1, m![
                R % 128 / 16,
                W / ({ Kc<W, P> }) = 1 # (W / ({ Kc<W, P> }))
            ]>(0)
            .to_hbm_view(
                &mut device.tdma,
                scales
                    .view_mut()
                    .tile::<m![R / 256], 1, m![R / 256 = 1 #{!} (R / 256), R % 256]>(at),
            );
    };

    let tiles = R::SIZE / 256;
    if live_tiles256 == tiles {
        let (mut a, mut b): (Tile2Cl<bf16, R, W, Chips, P>, Tile2Cl<bf16, R, W, Chips, P>) =
            (DmTensor::new(), DmTensor::new());
        load_tile(device, 0, &mut a);
        #[unroll]
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            load_tile(device, at + 1, &mut b);
            run_tile(device, &a, at);
            if at + 2 < tiles {
                load_tile(device, at + 2, &mut a);
            }
            run_tile(device, &b, at + 1);
        }
    } else {
        let mut a: Tile2Cl<bf16, R, W, Chips, P> = DmTensor::new();
        for at in 0..live_tiles256 {
            load_tile(device, at, &mut a);
            run_tile(device, &a, at);
        }
    }
}

fn quant_dm_c0_8<R: AxisName, W: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    src_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
    codes: &mut DmTensor<
        f8e4m3,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
    scales: &mut DmTensor<
        f32,
        Chips,
        m![2],
        m![DmRowGrp8, { Symbol<DmParts<P>> }],
        m![DmHalf2, DmLane8],
    >,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Sl<W0, const P0: usize> = m![DmRowGrp8, W0 / ({ Kc<W0, P0> })];
    type CpSl<const P0: usize> = m![DmRowGrp8, { Symbol<DmParts<P0>> }];
    // SAFETY: half 0, lane 0 (`1 # 8`) holds 1 row/slice across all 256/256 slices.
    let src_v = unsafe {
        src_dm
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, W % ({ Kc<W, P> })]>(0)
            .reshape::<Chips, m![2], Sl<W, P>, m![DmHalf2 = 1 # DmHalf2, 1 # DmLane8, W % ({ Kc<W, P> })]>()
    };
    let sc_dst = unsafe {
        scales
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8]>(0)
            .reshape::<Chips, m![2], CpSl<P>, m![DmHalf2 = 1 #{!} DmHalf2, 1 # 8]>()
    };
    device
        .main
        .begin(src_v.clone())
        .fetch::<m![1, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![1, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<m![1, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
        .vector_intra_slice_reduce::<W, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_fp_div(448.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
        .vector_inter_slice_reduce::<CpSl<P>, m![1]>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(sc_dst);
    // SAFETY: read back `1 # 8` scale directly from `scales` half 0 (zero TDMA!).
    let sc_vrf_in = unsafe {
        scales
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8]>(0)
            .reshape::<Chips, m![2], Sl<W, P>, m![DmHalf2 = 1 # DmHalf2, 1 # 8]>()
    };
    let inv_sc: VrfTensor<f32, Chips, m![2], Sl<W, P>, m![1, 1 # 8]> = device
        .sub
        .begin(sc_vrf_in)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let codes_dst = unsafe {
        codes
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, W % ({ Kc<W, P> })]>(0)
            .reshape::<Chips, m![2], Sl<W, P>, m![DmHalf2 = 1 #{!} DmHalf2, 1 # DmLane8, W % ({ Kc<W, P> })]>()
    };
    device
        .main
        .begin(src_v)
        .fetch::<m![1, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![1, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![1, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_sc)
        .vector_widen_concat::<m![1, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![W % 8 # 32]>()
        .commit_trim::<m![W % 8]>()
        .commit_view(codes_dst);
}

fn quant_dm_c0<R: AxisName, W: AxisName, const P: usize, Chips: M, const C0: usize>(
    device: &mut Device,
    src_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
    codes: &mut DmTensor<
        f8e4m3,
        Chips,
        m![2],
        m![DmRowGrp8, W / ({ Symbol<KChunk<W, P>> })],
        m![DmHalf2, DmLane8, W % ({ Symbol<KChunk<W, P>> })],
    >,
    scales: &mut DmTensor<
        f32,
        Chips,
        m![2],
        m![DmRowGrp8, { Symbol<DmParts<P>> }],
        m![DmHalf2, DmLane8],
    >,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cr<const N: usize> = Symbol<C0Rows<N>>;
    type Cs<const N: usize> = Symbol<C0Span<N>>;
    type Ch<const N: usize> = Symbol<C0Halves<N>>;
    type Sl<W0, const N: usize, const P0: usize> =
        m![{ Cr<N> } % ({ Cs<N> }) / 8 # DmRowGrp8, W0 / ({ Kc<W0, P0> })];
    type CpSl<const N: usize, const P0: usize> =
        m![{ Cr<N> } % ({ Cs<N> }) / 8 # DmRowGrp8, { Symbol<DmParts<P0>> }];
    type RowE<const N: usize> = m![{ Ch<N> }, { Cr<N> } % 8];
    // SAFETY: `src_dm` holds `C0` rows laid out as `[C0Halves # 2, C0 % C0Span / 8 # 8, 8, W]`.
    let src_v = unsafe {
        src_dm.view().reshape::<
            Chips,
            m![2],
            Sl<W, C0, P>,
            m![{ Ch<C0> } # DmHalf2, { Cr<C0> } % 8, W % ({ Kc<W, P> })],
        >()
    };
    let sc_dm: DmTensor<f32, Chips, m![2], CpSl<C0, P>, m![{ Ch<C0> }, { Cr<C0> } % 8, 1 # 8]> =
        device
            .main
            .begin(src_v.clone())
            .fetch::<m![{ Ch<C0> }, { Cr<C0> } % 8, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Ch<C0> }, { Cr<C0> } % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
            .vector_narrow_split::<m![{ Ch<C0> }, { Cr<C0> } % 8, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
            .vector_intra_slice_reduce::<W, RowE<C0>, m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_fp_div(448.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
            .vector_inter_slice_reduce::<CpSl<C0, P>, RowE<C0>>(InterSliceReduceOpF32::Max)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    // SAFETY: every K-chunk slice holds identical reduced row scales.
    let sc_vrf_in = unsafe {
        sc_dm
            .view()
            .reshape::<Chips, m![2], Sl<W, C0, P>, m![{ Ch<C0> }, { Cr<C0> } % 8, 1 # 8]>()
    };
    let inv_sc: VrfTensor<f32, Chips, m![2], Sl<W, C0, P>, m![{ Ch<C0> }, { Cr<C0> } % 8, 1 # 8]> =
        device
            .sub
            .begin(sc_vrf_in)
            .fetch::<RowE<C0>, m![1 # 8]>()
            .collect::<RowE<C0>, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
    let codes_dst = unsafe {
        codes.view_mut().reshape::<
            Chips,
            m![2],
            Sl<W, C0, P>,
            m![{ Ch<C0> } # DmHalf2, { Cr<C0> } % 8, W % ({ Kc<W, P> })],
        >()
    };
    device
        .main
        .begin(src_v)
        .fetch::<m![{ Ch<C0> }, { Cr<C0> } % 8, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Ch<C0> }, { Cr<C0> } % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Ch<C0> }, { Cr<C0> } % 8, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_sc)
        .vector_widen_concat::<m![{ Ch<C0> }, { Cr<C0> } % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![W % 8 # 32]>()
        .commit_trim::<m![W % 8]>()
        .commit_view(codes_dst);
    let scales_dst = unsafe {
        scales
            .view_mut()
            .reshape::<Chips, m![2], CpSl<C0, P>, m![{ Ch<C0> } # DmHalf2, { Cr<C0> } % 8]>()
    };
    device
        .main
        .begin(sc_dm.view())
        .fetch::<RowE<C0>, m![1 # 8]>()
        .collect::<RowE<C0>, m![1 # 8]>()
        .transpose::<m![{ Ch<C0> }, { Cr<C0> } % 8 / 2], m![{ Cr<C0> } % 2 # 8]>()
        .commit_trim::<m![{ Cr<C0> } % 2]>()
        .commit_view(scales_dst);
}
