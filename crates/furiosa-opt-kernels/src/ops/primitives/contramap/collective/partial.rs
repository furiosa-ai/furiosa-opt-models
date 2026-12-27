//! Some rows of each chip's part exchanged with every other chip, the rest of HBM left alone.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::hbm::HbmDma;
use super::{AllToAll, SlicePrefix};
use crate::Module;
use crate::ops::primitives::contramap::Contramap;
use crate::ops::primitives::method::{Tdma, TransferMethod};
use crate::tensor::map::SizeOf;

/// `Chips` under a second name, for the chip on the other side of an exchange.
#[derive(Clone, Debug)]
struct PeerAxis<Chips>(PhantomData<fn() -> Chips>);

impl<Chips: M + 'static> AxisName for PeerAxis<Chips> {
    const NAME: Ident = Ident::new("PeerChip");
    const SIZE: usize = Chips::SIZE;
}

type PeerSym<Chips> = Symbol<PeerAxis<Chips>>;

/// Panel `.1` of the output receives each cluster's rows on the chip of that cluster's number.
impl<'a, D, Chips, PeerAxisOut, PanelAxis, Rest, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>,
        usize,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Contramap<HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>, AllToAll<Tdma>>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    PeerAxisOut: M + 'static,
    PanelAxis: M + 'static,
    Rest: M + 'static,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, panel, src): (
            HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>,
            usize,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(Chips::SIZE, 2 | 4 | 8)
                    && PeerAxisOut::SIZE == Chips::SIZE
                    && Cluster::SIZE == Chips::SIZE
                    && PanelAxis::SIZE > 0,
                "DM->HBM panel AllToAll requires matching chip/cluster/peer counts"
            );
        }
        let panel = panel % PanelAxis::SIZE;
        // SAFETY: Cluster::SIZE == Chips::SIZE; relabels destination chip axis to PeerSym<Chips>
        // so each cluster c on chip x writes directly into chip c's slot x at panel.
        let src_view = unsafe { src.view().reshape::<Chips, PeerSym<Chips>, Slice, Elem>() };
        let dst_view = unsafe {
            dst.view_mut()
                .reshape::<PeerSym<Chips>, m![{ Chips }, { PanelAxis }, { Rest }]>()
        }
        .tile::<
            PanelAxis,
            1,
            m![{ Chips }, { PanelAxis } = 1 #{!} ({ Symbol<SizeOf<PanelAxis>> }), { Rest }],
        >(panel);
        src_view.to_hbm_view(&mut device.tdma, dst_view);
        dst
    }
}

/// Exchanges the one row `OFF`.
impl<'a, D, X, DX, Head, Pass, Rest, SrcElem, E, const OFF: usize>
    Module<(
        HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>,
        &'a HbmTensor<D, X, SrcElem>,
        SlicePrefix<OFF, 1>,
    )> for Contramap<HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>, AllToAll<E>>
where
    D: MaterializableScalar,
    X: M + 'static,
    DX: M,
    Head: M + 'static,
    Pass: AxisName,
    Rest: M + 'static,
    SrcElem: M,
    E: HbmDma,
    AllToAll<E>: TransferMethod,
{
    type Output = HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, _): (
            HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>,
            &'a HbmTensor<D, X, SrcElem>,
            SlicePrefix<OFF, 1>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(X::SIZE, 2 | 4 | 8) && DX::SIZE == X::SIZE,
                "AllToAll requires 2, 4, or 8 chips with matching destination width"
            );
            assert!(
                Head::SIZE == X::SIZE && SrcElem::SIZE == Head::SIZE * Pass::SIZE * Rest::SIZE,
                "AllToAll slice requires matching peer partition and volume"
            );
            assert!(OFF < Pass::SIZE, "AllToAll slice offset out of range");
        }
        // SAFETY: X::SIZE == Head::SIZE and SrcElem::SIZE == Head * Pass * Rest.
        let src_p = unsafe {
            src.view()
                .reshape::<X, m![{ PeerSym<X> }, Pass, { Rest }]>()
        }
        .tile::<m![Pass], 1, m![{ PeerSym<X> }, Pass = 1 # Pass, { Rest }]>(OFF);
        // SAFETY: DX::SIZE == X::SIZE and destination holds [Head, Pass, Rest].
        let dst_p = unsafe {
            dst.view_mut()
                .reshape::<PeerSym<X>, m![{ X }, Pass, { Rest }]>()
        }
        .tile::<m![Pass], 1, m![{ X }, Pass = 1 #{!} Pass, { Rest }]>(OFF);
        E::copy(device, src_p, dst_p);
        dst
    }
}

/// Exchanges the first `.3` rows of the `LEN` from `OFF`.
impl<'a, D, X, DX, Head, R, T, SrcElem, E, const OFF: usize, const LEN: usize>
    Module<(
        HbmTensor<D, DX, Pair<Head, Pair<R, T>>>,
        &'a HbmTensor<D, X, SrcElem>,
        SlicePrefix<OFF, LEN>,
        usize,
    )> for Contramap<HbmTensor<D, DX, Pair<Head, Pair<R, T>>>, AllToAll<E>>
where
    D: MaterializableScalar,
    X: M + 'static,
    DX: M,
    Head: M + 'static,
    R: M + 'static,
    T: M + 'static,
    SrcElem: M,
    E: HbmDma,
    AllToAll<E>: TransferMethod,
{
    type Output = HbmTensor<D, DX, Pair<Head, Pair<R, T>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, _, prefix): (
            HbmTensor<D, DX, Pair<Head, Pair<R, T>>>,
            &'a HbmTensor<D, X, SrcElem>,
            SlicePrefix<OFF, LEN>,
            usize,
        ),
    ) -> Self::Output {
        type RowTop<R> = Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
        type RowBot<R> =
            Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;
        type WinTop<R, const LEN: usize> =
            Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
        type WinBot<R, const LEN: usize> =
            Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;
        const {
            assert!(
                matches!(X::SIZE, 2 | 4 | 8) && DX::SIZE == X::SIZE,
                "AllToAll requires 2, 4, or 8 chips with matching destination width"
            );
            assert!(
                Head::SIZE == X::SIZE && SrcElem::SIZE == Head::SIZE * R::SIZE * T::SIZE,
                "AllToAll slice requires matching peer partition and volume"
            );
            assert!(
                LEN > 0 && OFF + LEN <= R::SIZE,
                "AllToAll slice exceeds row capacity"
            );
        }
        // ponytail: pinned std lacks HbmTensorView::to_hbm_prefix; use it directly after std pin bump.
        if prefix >= LEN {
            // SAFETY: X::SIZE == Head::SIZE and SrcElem::SIZE == Head * R * T.
            let src_w = unsafe { src.view().reshape::<X, m![{ PeerSym<X> }, { R }, { T }]>() }
                .tile::<R, LEN, m![{ PeerSym<X> }, { WinTop<R, LEN> }, { T }]>(OFF);
            // SAFETY: DX::SIZE == X::SIZE and destination holds [Head, R, T].
            let dst_w = unsafe {
                dst.view_mut()
                    .reshape::<PeerSym<X>, m![{ X }, { R }, { T }]>()
            }
            .tile::<R, LEN, m![{ X }, { WinBot<R, LEN> }, { T }]>(OFF);
            E::copy(device, src_w, dst_w);
        } else {
            for row in 0..prefix {
                // SAFETY: X::SIZE == Head::SIZE and SrcElem::SIZE == Head * R * T.
                let src_r = unsafe { src.view().reshape::<X, m![{ PeerSym<X> }, { R }, { T }]>() }
                    .tile::<R, 1, m![{ PeerSym<X> }, { RowTop<R> }, { T }]>(OFF + row);
                // SAFETY: DX::SIZE == X::SIZE and destination holds [Head, R, T].
                let dst_r = unsafe {
                    dst.view_mut()
                        .reshape::<PeerSym<X>, m![{ X }, { R }, { T }]>()
                }
                .tile::<R, 1, m![{ X }, { RowBot<R> }, { T }]>(OFF + row);
                E::copy(device, src_r, dst_r);
            }
        }
        dst
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_std::runtime::{HbmBuffer, launch};

    use super::*;
    use crate::ops::primitives::method::Pdma;
    use crate::tensor::scalar::Value;
    use crate::tests::DEVICE;

    axes![Source = 2, Target = 2, Lines = 8, Channels = 32];

    type Sent = HbmTensor<bf16, m![Source], m![Target, Lines, Channels]>;
    type Received = HbmTensor<bf16, m![Target], m![Source, Lines, Channels]>;

    #[device(chip = 2)]
    fn exchange_line<E>(device: &mut Device, input: &Sent, _: &PhantomData<E>) -> Received
    where
        AllToAll<E>: TransferMethod,
        Contramap<Received, AllToAll<E>>:
            for<'a> Module<(Received, &'a Sent, SlicePrefix<5, 1>), Output = Received>,
    {
        Contramap::<Received, AllToAll<E>>::new()
            .forward(device, (HbmTensor::new(), input, SlicePrefix))
    }

    #[device(chip = 2)]
    fn exchange_prefix<E>(
        device: &mut Device,
        input: &Sent,
        count: &Value<m![Source]>,
        _: &PhantomData<E>,
    ) -> Received
    where
        AllToAll<E>: TransferMethod,
        Contramap<Received, AllToAll<E>>:
            for<'a> Module<(Received, &'a Sent, SlicePrefix<2, 4>, usize), Output = Received>,
    {
        let count = count.extent::<m![Lines]>();
        Contramap::<Received, AllToAll<E>>::new()
            .forward(device, (HbmTensor::new(), input, SlicePrefix, count))
    }

    fn sent(index: usize) -> bf16 {
        bf16::from_bits(0x3c00 + index as u16)
    }

    async fn buffers(device: &mut Device) -> (Sent, Received) {
        let size = 4 * Lines::SIZE * Channels::SIZE;
        let input =
            HostTensor::<bf16, m![Source, Target, Lines, Channels]>::from_vec((0..size).map(sent))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        // The other chip writes the output, so its buffer is shared.
        let mut output: Received = HbmBuffer::alloc_shared(device, size / 2 * size_of::<bf16>())
            .unwrap()
            .try_into()
            .unwrap();
        HostTensor::<bf16, m![Target, Source, Lines, Channels]>::from_vec(std::iter::repeat_n(
            bf16::from_f32(-3.0),
            size,
        ))
        .to_hbm(&mut device.pdma)
        .output(&mut output)
        .await
        .unwrap();
        (input, output)
    }

    async fn assert_exchanged(
        device: &mut Device,
        output: &Received,
        lines: std::ops::Range<usize>,
    ) {
        let output = output
            .to_host::<m![Target, Source, Lines, Channels]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let block = Lines::SIZE * Channels::SIZE;
        for (at, got) in output.iter().enumerate() {
            let (target, source, rest) = (at / (2 * block), at / block % 2, at % block);
            let want = if lines.contains(&(rest / Channels::SIZE)) {
                sent((2 * source + target) * block + rest)
            } else {
                bf16::from_f32(-3.0)
            };
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "lines {lines:?}: target {target} source {source} element {rest}"
            );
        }
    }

    async fn exchanges_selected_lines<E>(device: &mut Device)
    where
        E: DeviceSend,
        AllToAll<E>: TransferMethod,
        Contramap<Received, AllToAll<E>>: for<'a> Module<(Received, &'a Sent, SlicePrefix<5, 1>), Output = Received>
            + for<'a> Module<(Received, &'a Sent, SlicePrefix<2, 4>, usize), Output = Received>,
    {
        let method = PhantomData::<E>;
        let (input, mut output) = buffers(device).await;
        launch(exchange_line, (&mut *device, &input, &method))
            .output(&mut output)
            .await
            .unwrap();
        assert_exchanged(device, &output, 5..6).await;
        for count in [0, 1, 3, 4, 8] {
            let (input, mut output) = buffers(device).await;
            let rows = HostTensor::<i32, m![Source]>::from_vec([count as i32; 2])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            launch(exchange_prefix, (&mut *device, &input, &rows, &method))
                .output(&mut output)
                .await
                .unwrap();
            assert_exchanged(device, &output, 2..2 + count.min(4)).await;
        }
    }

    /// A sliced exchange sends each chip its lines of the slice and leaves every other line alone.
    #[tokio::test(flavor = "current_thread")]
    async fn all_to_all_exchanges_only_selected_lines() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        exchanges_selected_lines::<Tdma>(&mut device).await;
        exchanges_selected_lines::<Pdma>(&mut device).await;
    }

    axes![Panels = 4];

    type Paneled = HbmTensor<bf16, m![Target], m![Source, Panels, Lines, Channels]>;

    #[device(chip = 2)]
    fn exchange_panel(device: &mut Device, input: &Sent, panel: &Value<m![Source]>) -> Paneled {
        let panel = panel.extent::<m![Panels]>();
        let input: DmTensor<bf16, m![Source], m![Target], m![Lines # 256], m![Channels]> =
            input.to_dm(&mut device.tdma);
        // SAFETY: both names number the two chips.
        let output: HbmTensor<bf16, m![Source], m![Target, Panels, Lines, Channels]> =
            Contramap::<_, AllToAll<Tdma>>::new()
                .forward(device, (HbmTensor::new(), panel, &input));
        unsafe { output.reshape() }
    }

    /// A panel exchange sends each cluster's rows to its chip and leaves the other panels alone.
    #[tokio::test(flavor = "current_thread")]
    async fn all_to_all_writes_only_its_panel() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let block = Lines::SIZE * Channels::SIZE;
        let size = 4 * Panels::SIZE * block;
        for panel in 0..Panels::SIZE {
            let (input, _) = buffers(&mut device).await;
            let mut output: Paneled =
                HbmBuffer::alloc_shared(&mut device, size / 2 * size_of::<bf16>())
                    .unwrap()
                    .try_into()
                    .unwrap();
            HostTensor::<bf16, m![Target, Source, Panels, Lines, Channels]>::from_vec(
                std::iter::repeat_n(bf16::from_f32(-3.0), size),
            )
            .to_hbm(&mut device.pdma)
            .output(&mut output)
            .await
            .unwrap();
            let at = HostTensor::<i32, m![Source]>::from_vec([panel as i32; 2])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            launch(exchange_panel, (&mut device, &input, &at))
                .output(&mut output)
                .await
                .unwrap();
            let output = output
                .to_host::<m![Target, Source, Panels, Lines, Channels]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in output.iter().enumerate() {
                let (slot, rest) = (index / block, index % block);
                let (target, source) = (slot / (2 * Panels::SIZE), slot / Panels::SIZE % 2);
                let want = if slot % Panels::SIZE == panel {
                    sent((2 * source + target) * block + rest)
                } else {
                    bf16::from_f32(-3.0)
                };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "panel {panel}: target {target} source {source} slot {slot} element {rest}"
                );
            }
        }
    }
}
