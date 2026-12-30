//! The dense forms of the output projection: a matrix the contraction reads as BF16 tiles where it
//! is stored, BF16 coefficients or E4M3 codes it restores by their rows' scales, over each span's
//! live attended rows where they are stored, whose projection lands as the span's rows.

use crate::Module;
use crate::functional::Begin;
use crate::functional::linear::{Matrix, fp8};
use crate::functional::normalization::span::{Fill, Owned, Span};
use crate::modules::linear::Affine;
use crate::modules::lora;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::Dram;
use crate::tensor::{Chip, Parameter};
use furiosa_opt_std::prelude::*;

/// A launch's attended rows in HBM: `Groups` query heads of `Head` features for each of `KvHeads`.
type Attended<Reach, KvHeads, Groups, Head> =
    HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;

/// The output projection's channel-scaled weight: `Hidden` rows over `QWidth` inputs, the E4M3
/// codes and the FP32 scale of each row in memory `X`.
pub type ChannelScaled<QWidth, Hidden, X = Dram> =
    Parameter<m![Hidden, QWidth], Chip, fp8::ChannelScaled<QWidth, Hidden, X>>;

impl<W> Affine<W, ()> {
    /// Span tile `tile` of the `attended` rows projected through HBM into the span's rows: the
    /// tile's live rows only.
    fn span<QWidth, Hidden, Capacity, Reach, KvHeads, Groups, Head>(
        &self,
        device: &mut Device,
        attended: &Attended<Reach, KvHeads, Groups, Head>,
        tile: Live<(), Capacity>,
    ) -> Owned<Hidden, Span>
    where
        W: Matrix<In = QWidth, Out = Hidden>,
        QWidth: AxisName,
        Hidden: AxisName,
        Capacity: AxisName,
        Reach: AxisName,
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
    {
        const { assert!(KvHeads::SIZE * Groups::SIZE * Head::SIZE == QWidth::SIZE) };
        // SAFETY: QWidth is the same contiguous KV-head, query-group and head product.
        let attended: HbmTensor<bf16, Chip, m![Reach, QWidth]> = unsafe { attended.view().alias() };
        let live = Live::<(), Reach>::all().subrange(tile.start(), tile.rows());
        let mut lines = HbmTensor::<bf16, Chip, m![Span, Hidden]>::new();
        self.forward(&mut *device, (live, &attended, &mut lines));
        Fill.forward(device, (&lines, Live::all().subrange(0, tile.rows())))
    }
}

/// The dense projection lands nothing before the attended rows arrive: the contraction reads each
/// span's weight slabs from HBM, so no live layer holds BF16 weights in DM.
impl<Hidden: AxisName, QWidth: AxisName> Module<Begin<()>>
    for Affine<HbmTensor<bf16, Chip, m![Hidden, QWidth]>, ()>
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<()>) {}
}

/// Nor does it stage anything while an attention's last history is in flight.
impl<Hidden: AxisName, QWidth: AxisName> Module<&mut ()>
    for Affine<HbmTensor<bf16, Chip, m![Hidden, QWidth]>, ()>
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: &mut ()) {}
}

/// Span tile `attended` of the attended rows as the steps take it, with what the projection landed.
type Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head> = (
    &'l mut (),
    Live<&'a Attended<Reach, KvHeads, Groups, Head>, Capacity>,
);

/// The dense projection takes the block-scaled form's steps, its first two doing nothing: begun,
/// a tile is given back for its second step...
impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Module<Begin<Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>>>
    for Affine<HbmTensor<bf16, Chip, m![Hidden, QWidth]>, ()>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(tile): Begin<Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>>,
    ) -> Self::Output {
        tile
    }
}

/// ...and after it for its last.
impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Module<Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>>
    for Affine<HbmTensor<bf16, Chip, m![Hidden, QWidth]>, ()>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(tile): Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>,
    ) -> Self::Output {
        tile
    }
}

/// A tile's last step: the tile's live rows projected, through HBM into the span's rows.
impl<'l, 'a, 'x, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Module<(
        Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>,
        &'x mut (),
    )> for Affine<HbmTensor<bf16, Chip, m![Hidden, QWidth]>, ()>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Owned<Hidden, Span>;

    fn forward(
        &self,
        device: &mut Device,
        (((), attended), ()): (
            Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>,
            &'x mut (),
        ),
    ) -> Self::Output {
        let tile = attended.with(());
        Affine::new(&self.weight, ()).span(device, attended.into_value(), tile)
    }
}

/// A tile's last step in a call that runs adapters: the tile's live rows projected, plus each
/// adapter's update of them, through HBM into the span's rows.
impl<
    's,
    'l,
    'a,
    't,
    Hidden,
    QWidth,
    Capacity,
    Reach,
    KvHeads,
    Groups,
    Head,
    A,
    B,
    K,
    const N: usize,
>
    Module<(
        Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>,
        &'s mut lora::Adapters<'t, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
    )> for Affine<HbmTensor<bf16, Chip, m![Hidden, QWidth]>, ()>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    K: AxisName,
    Affine<A, ()>: for<'i, 'o> Module<
            (
                Live<(), Reach>,
                &'i HbmTensor<bf16, Chip, m![Reach, QWidth]>,
                &'o mut HbmTensor<bf16, Chip, m![Span, K]>,
            ),
            Output = (),
        >,
    Affine<B, ()>: for<'r, 'o> Module<
            (
                Live<(), Span>,
                &'r HbmTensor<bf16, Chip, m![Span, K]>,
                &'o mut HbmTensor<bf16, Chip, m![Span, Hidden]>,
            ),
            Output = (),
        >,
{
    type Output = Owned<Hidden, Span>;

    fn forward(
        &self,
        device: &mut Device,
        (((), attended), adapters): (
            Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>,
            &'s mut lora::Adapters<'t, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
        ),
    ) -> Self::Output {
        const { assert!(KvHeads::SIZE * Groups::SIZE * Head::SIZE == QWidth::SIZE) };
        let tile = attended.with(());
        // SAFETY: as for the tile's projection without adapters.
        let attended: HbmTensor<bf16, Chip, m![Reach, QWidth]> =
            unsafe { attended.into_value().view().alias() };
        let live = Live::<(), Reach>::all().subrange(tile.start(), tile.rows());
        let mut lines = HbmTensor::<bf16, Chip, m![Span, Hidden]>::new();
        Affine::new(&self.weight, ()).forward(&mut *device, (live, &attended, &mut lines));
        let lines = adapters.add(device, live, &attended, tile.start(), lines);
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &lines)
    }
}

/// The channel-scaled projection takes the dense projection's steps over its codes: it lands
/// nothing before the attended rows arrive...
impl<Hidden: AxisName, QWidth: AxisName> Module<Begin<()>> for ChannelScaled<QWidth, Hidden> {
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<()>) {}
}

/// ...nor while an attention's last history is in flight...
impl<Hidden: AxisName, QWidth: AxisName> Module<&mut ()> for ChannelScaled<QWidth, Hidden> {
    type Output = ();

    fn forward(&self, _: &mut Device, _: &mut ()) {}
}

/// ...gives a begun tile back for its second step and after it for its last...
impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Module<Begin<Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>>>
    for ChannelScaled<QWidth, Hidden>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(tile): Begin<Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>>,
    ) -> Self::Output {
        tile
    }
}

impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Module<Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>>
    for ChannelScaled<QWidth, Hidden>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(tile): Begin<Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>>,
    ) -> Self::Output {
        tile
    }
}

/// ...and projects the tile's live attended rows in the last, restoring each weight slab from its
/// codes.
impl<'l, 'a, 'x, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Module<(
        Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>,
        &'x mut (),
    )> for ChannelScaled<QWidth, Hidden>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Owned<Hidden, Span>;

    fn forward(
        &self,
        device: &mut Device,
        (((), attended), ()): (
            Tile<'l, 'a, Capacity, Reach, KvHeads, Groups, Head>,
            &'x mut (),
        ),
    ) -> Self::Output {
        let tile = attended.with(());
        Affine::new(self.held(), ()).span(device, attended.into_value(), tile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::geometry::{Hidden, QueryGroups, QueryWidth};
    use crate::functional::normalization::Blocked as Rows;
    use crate::functional::normalization::span::Spill;
    use crate::functional::normalization::tests::random;
    use crate::tensor::live::{self, tests::count};
    use crate::tensor::scalar::Value;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![KvHeads = 8, Head = 128];

    type H = Hidden<4096>;
    type QWidth = QueryWidth<4096>;
    type Groups = QueryGroups<4>;
    type All = live::Rows<1024>;
    type Attended = HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>;
    type Projected<H = Hidden<4096>> = HbmTensor<bf16, Chip, Rows<H, All>>;
    type Dense<H = Hidden<4096>> = Affine<HbmTensor<bf16, Chip, m![H, QWidth]>, ()>;

    /// The projection of the live rows `count` names of a launch's attended rows as a schedule
    /// takes it: begun, its weights landed, then each span in its three steps, stored at its rows.
    macro_rules! project {
        ($name:ident, $projection:ty) => {
            #[device(chip = 1)]
            fn $name(
                device: &mut Device,
                projection: &$projection,
                attended: &Attended,
                count: &Value,
            ) -> Projected {
                let live = Live::<(), All>::read(count);
                let mut stored = Projected::new();
                let mut landed = projection.forward(&mut *device, Begin(()));
                projection.forward(&mut *device, &mut landed);
                for span in 0..live.count::<Span>() {
                    let tile = live.tile::<Span>(span);
                    let begun = Begin(Begin((&mut landed, tile.with(attended))));
                    let begun = projection.forward(&mut *device, begun);
                    let begun = projection.forward(&mut *device, begun);
                    let rows = projection.forward(&mut *device, (begun, &mut ()));
                    Spill.forward(&mut *device, (&mut stored, &rows, tile));
                }
                stored
            }
        };
    }

    project!(dense, Dense);

    /// The dense projection into `W` hidden features of the live rows `count` names of a launch's
    /// attended rows, each span in its three steps, stored at its rows.
    #[device(chip = 1)]
    fn dense_into<W: AxisName>(
        device: &mut Device,
        projection: &Dense<W>,
        attended: &Attended,
        count: &Value,
    ) -> Projected<W> {
        let live = Live::<(), All>::read(count);
        let mut stored = Projected::<W>::new();
        // The dense weights land nothing: each span's last step reads them from HBM.
        projection.forward(&mut *device, Begin(()));
        projection.forward(&mut *device, &mut ());
        for span in 0..live.count::<Span>() {
            let tile = live.tile::<Span>(span);
            let begun = Begin(Begin((&mut (), tile.with(attended))));
            let begun = projection.forward(&mut *device, begun);
            let begun = projection.forward(&mut *device, begun);
            let rows = projection.forward(&mut *device, (begun, &mut ()));
            Spill.forward(&mut *device, (&mut stored, &rows, tile));
        }
        stored
    }

    /// The RMS of `got - expected` relative to that of `expected`.
    fn error(got: &[f64], expected: &[f64]) -> f64 {
        let (difference, norm) = got.iter().zip(expected).fold((0.0, 0.0), |(d, n), (g, e)| {
            (d + (g - e) * (g - e), n + e * e)
        });
        (difference / norm).sqrt()
    }

    /// One output projection fixture over both weight forms of the same logical `[H, QWidth]`
    /// weights, E4M3-representable coefficients times a power-of-two scale of each output: at one
    /// row and at two spans, the second partial, each live row matches the dense reference within the
    /// form's `tolerance` of its RMS, and rows past the live ones never reach them.
    async fn check<H: AxisName, P: DeviceSend>(
        device: &mut Device,
        projection: &P,
        run: impl AsyncFn(&mut Device, &P, &Value, &Attended) -> Projected<H>,
        weights: &[f32],
        tolerance: f64,
    ) {
        let width = QWidth::SIZE;
        let values = random(All::SIZE * width, 0x2545_f491_4f6c_dd1d);
        let rows: Vec<f32> = values.iter().map(|v| v.to_f32()).collect();
        let outputs = async |device: &mut Device, live: usize, padding: f32| {
            let mut padded = values.clone();
            padded[live * width..].fill(bf16::from_f32(padding));
            let attended = HostTensor::<bf16, m![All, KvHeads, Groups, Head]>::from_vec(padded)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let count = count(live).to_hbm(&mut device.pdma).await.unwrap();
            run(&mut *device, projection, &count, &attended)
                .await
                .to_host::<m![All, H]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
        };
        for live in [1, 600] {
            let got = outputs(&mut *device, live, 0.0).await;
            let padded = outputs(&mut *device, live, 1000.0).await;
            assert_eq!(
                got[..live * H::SIZE],
                padded[..live * H::SIZE],
                "{live} live rows: padding reached live rows"
            );
            for row in [0, live / 2, live - 1, 511, 512] {
                if row >= live {
                    continue;
                }
                let x = &rows[row * width..][..width];
                let expected: Vec<f64> = weights
                    .chunks_exact(width)
                    .map(|w| {
                        w.iter()
                            .zip(x)
                            .map(|(w, x)| f64::from(*w) * f64::from(*x))
                            .sum()
                    })
                    .collect();
                let got: Vec<f64> = got[row * H::SIZE..][..H::SIZE]
                    .iter()
                    .map(|v| f64::from(v.to_f32()))
                    .collect();
                let error = error(&got, &expected);
                assert!(
                    error <= tolerance,
                    "{live} live rows, row {row}: relative error {error}"
                );
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn projects_each_row_in_both_forms() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let codes: Vec<f8e4m3> = random(H::SIZE * QWidth::SIZE, 0x9e37)
            .iter()
            .map(|v| f8e4m3::from_f32(v.to_f32()))
            .collect();
        let channels: Vec<f32> = (0..H::SIZE)
            .map(|o| 1.0 / f32::from(1u16 << (4 + o % 3)))
            .collect();
        let weights: Vec<f32> = codes
            .iter()
            .zip(channels.iter().flat_map(|&s| [s; QWidth::SIZE]))
            .map(|(c, s)| c.to_f32() * s)
            .collect();
        let matrix = Affine::new(
            HostTensor::<bf16, m![H, QWidth]>::from_vec(
                weights
                    .iter()
                    .map(|w| bf16::from_f32(*w))
                    .collect::<Vec<_>>(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            (),
        );
        let run = async |device: &mut Device, p: &Dense, live: &Value, attended: &Attended| {
            launch(dense, (device, p, attended, live)).await.unwrap()
        };
        check(&mut device, &matrix, run, &weights, 0.004).await;
    }

    /// The dense projection into each listed hidden width, padded feature slices included,
    /// matches the reference on the live rows of two spans.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_into_every_width() {
        async fn projects<W: AxisName>(device: &mut Device) {
            let weights: Vec<f32> = random(W::SIZE * QWidth::SIZE, 0x9e37)
                .iter()
                .map(|v| v.to_f32() / 16.0)
                .collect();
            let matrix = Affine::new(
                HostTensor::<bf16, m![W, QWidth]>::from_vec(
                    weights
                        .iter()
                        .map(|w| bf16::from_f32(*w))
                        .collect::<Vec<_>>(),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                (),
            );
            let run = async |device: &mut Device, p: &Dense<W>, live: &Value, a: &Attended| {
                launch(dense_into, (device, p, a, live)).await.unwrap()
            };
            check(&mut *device, &matrix, run, &weights, 0.004).await;
        }
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        projects::<Hidden<2560>>(&mut device).await;
        projects::<Hidden<5120>>(&mut device).await;
        projects::<Hidden<6656>>(&mut device).await;
    }
}
