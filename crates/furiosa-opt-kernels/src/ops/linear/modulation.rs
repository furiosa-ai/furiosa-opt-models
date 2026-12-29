//! Projections of a time embedding into the modulation of packed rows: a layer's tables, a row
//! per timestep and modality, and the final norm's shift and scale of one timestep.

use crate::Module;
use crate::ops::index::packed::{Modality, Table, Timestep};
use crate::ops::linear::kernel;
use crate::ops::normalization::Shift;
use crate::ops::pointwise::activation::Silu;
use crate::tensor::memory::Transfer;
use crate::tensor::parallel::{self, Shard};
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

axes![Chunks = 6, Part = 2];

/// A shift, then a scale, of each feature.
#[derive(Clone, Debug)]
pub struct ShiftScale<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ShiftScale<W> {
    const NAME: Ident = Ident::new("ShiftScale");
    const SIZE: usize = 2 * W::SIZE;
}

/// The final norm's `(shift, scale)` of timestep `TIMESTEP` (video 0, audio 1): `bf16(silu(t))`
/// projected with an FP32 bias by `weight` and `bias`, rounded once, the shift features first.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct HeadModulation<
    In: AxisName,
    W: AxisName,
    const TIMESTEP: usize,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>,
    B = HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>,
> {
    pub weight: T,
    pub bias: B,
    pub shape: PhantomData<fn() -> (In, W, Chips)>,
}

impl<In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M>
    HeadModulation<In, W, TIMESTEP, Chips>
{
    pub const fn new(
        weight: HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>,
        bias: HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>,
    ) -> Self {
        Self {
            weight,
            bias,
            shape: PhantomData,
        }
    }
}

impl<'x, In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M, T, B>
    Module<&'x HbmTensor<f32, Chips, m![Timestep, In]>>
    for HeadModulation<In, W, TIMESTEP, Chips, T, B>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>>,
{
    type Output = Shift<W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        time: &'x HbmTensor<f32, Chips, m![Timestep, In]>,
    ) -> Self::Output {
        let activated = Silu.forward(&mut *device, time.view());
        let projected = kernel::Biased::<Timestep>(PhantomData).forward(
            &mut *device,
            ((self.weight.borrow(), self.bias.borrow()), activated.view()),
        );
        let mut packed: HbmTensor<bf16, Chips, m![Timestep, { Symbol<ShiftScale<W>> }]> =
            HbmTensor::new();
        projected
            .view()
            .to_hbm_view(&mut device.tdma, packed.view_mut());
        // SAFETY: a timestep's outputs are its shift, then its scale.
        let packed = unsafe { packed.view().reshape::<Chips, m![Timestep, Part, W]>() };
        let part = |device: &mut Device, part: usize| -> HbmTensor<bf16, Chips, m![W]> {
            let mut vector = HbmTensor::new();
            packed
                .tile::<m![Timestep], 1, m![Timestep = 1 # 2, Part, W]>(TIMESTEP)
                .tile::<m![Part], 1, m![Timestep = 1 # 2, Part = 1 # 2, W]>(part)
                .to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: a part is its features in order.
                    unsafe {
                        vector
                            .view_mut()
                            .reshape::<Chips, m![Timestep = 1 # 2, Part = 1 # 2, W]>()
                    },
                );
            vector
        };
        (part(device, 0), part(device, 1))
    }
}

/// Six modulation chunks of each modality: one projection output per timestep.
#[derive(Clone, Debug)]
pub struct Modulations<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Modulations<W> {
    const NAME: Ident = Ident::new("Modulations");
    const SIZE: usize = Modality::SIZE * Chunks::SIZE * W::SIZE;
}

type Outputs<W> = Symbol<Modulations<W>>;

/// The chips of an `N`-way split.
type Chips<const N: usize> = m![{ Symbol<Shard<N>> }];

/// A layer's attention or feed-forward `((shift, scale), gate)` tables.
type Tables<W, Chips = m![1]> = ((Table<W, Chips>, Table<W, Chips>), Table<W, Chips>);

/// A layer's modulation tables, `bf16(silu(t))` projected by `weight` with an FP32 `bias`: feature
/// `modality * 6W + chunk * W + j` lies in table `chunk`, row `timestep * 3 + modality`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Projection<
    In: AxisName,
    W: AxisName,
    Chips: M = m![1],
    L: AxisName = W,
    T = HbmTensor<bf16, Chips, m![{ Outputs<L> }, In]>,
    B = HbmTensor<f32, Chips, m![{ Outputs<L> }, 1 # 8]>,
> {
    pub weight: T,
    pub bias: B,
    pub shape: PhantomData<fn() -> (In, W, Chips, L)>,
}

impl<In: AxisName, W: AxisName, Chips: M, L: AxisName> Projection<In, W, Chips, L> {
    pub const fn new(
        weight: HbmTensor<bf16, Chips, m![{ Outputs<L> }, In]>,
        bias: HbmTensor<f32, Chips, m![{ Outputs<L> }, 1 # 8]>,
    ) -> Self {
        Self {
            weight,
            bias,
            shape: PhantomData,
        }
    }
}

impl<In: AxisName, W: AxisName, Chips: M, L: AxisName, T, B>
    Module<(HbmTensorView<'_, f32, Chips, m![Timestep, In]>,)> for Projection<In, W, Chips, L, T, B>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Outputs<L> }, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![{ Outputs<L> }, 1 # 8]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Timestep, { Outputs<L> }]>;

    fn forward(
        &self,
        device: &mut Device,
        (time,): (HbmTensorView<'_, f32, Chips, m![Timestep, In]>,),
    ) -> Self::Output {
        let activated = Silu.forward(&mut *device, time);
        let projected = kernel::Biased::<Timestep>(PhantomData).forward(
            &mut *device,
            ((self.weight.borrow(), self.bias.borrow()), activated.view()),
        );
        let mut packed = HbmTensor::new();
        projected
            .view()
            .to_hbm_view(&mut device.tdma, packed.view_mut());
        packed
    }
}

impl<'x, In: AxisName, W: AxisName, Chips: M, T, B>
    Module<&'x HbmTensor<f32, Chips, m![Timestep, In]>> for Projection<In, W, Chips, W, T, B>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Outputs<W> }, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![{ Outputs<W> }, 1 # 8]>>,
{
    type Output = (Tables<W, Chips>, Tables<W, Chips>);

    fn forward(
        &self,
        device: &mut Device,
        time: &'x HbmTensor<f32, Chips, m![Timestep, In]>,
    ) -> Self::Output {
        let packed = self.forward(&mut *device, (time.view(),));
        // SAFETY: an output feature is its modality, its chunk and its feature, in that order.
        let packed = unsafe {
            packed
                .view()
                .reshape::<Chips, m![Timestep, Modality, Chunks, W]>()
        };
        let table = |device: &mut Device, chunk: usize| -> Table<W, Chips> {
            let mut table: Table<W, Chips> = HbmTensor::new();
            packed
                .tile::<m![Chunks], 1, m![Timestep, Modality, Chunks = 1 # 6, W]>(chunk)
                .to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: a table row is `timestep * 3 + modality`.
                    unsafe {
                        table
                            .view_mut()
                            .reshape::<Chips, m![Timestep, Modality, W]>()
                    },
                );
            table
        };
        let attention = ((table(device, 0), table(device, 1)), table(device, 2));
        let feedforward = ((table(device, 3), table(device, 4)), table(device, 5));
        (attention, feedforward)
    }
}

/// A chip's projection weight: its rows of every modality's and chunk's features.
type Rows<In, L, Chips> = HostTensor<bf16, m![{ Chips }, { m![{ Outputs<L> }, In] }]>;

/// A chip's widened bias: its values of every modality's and chunk's features.
type Lanes<L, Chips> = HostTensor<f32, m![{ Chips }, { m![{ Outputs<L> }, 1 # 8] }]>;

/// Features split over `N` chips: each chip projects its part, and every table is written on every
/// chip with the parts in chip order, one transfer from each chip to each chip.
impl<'x, In: AxisName, W: AxisName, const N: usize, T, B>
    Module<&'x HbmTensor<f32, Chips<N>, m![Timestep, In]>>
    for Projection<In, W, Chips<N>, parallel::Part<W, N>, T, B>
where
    T: Borrow<HbmTensor<bf16, Chips<N>, m![{ Outputs<parallel::Part<W, N>> }, In]>>,
    B: Borrow<HbmTensor<f32, Chips<N>, m![{ Outputs<parallel::Part<W, N>> }, 1 # 8]>>,
{
    type Output = (Tables<W, Chips<N>>, Tables<W, Chips<N>>);

    fn forward(
        &self,
        device: &mut Device,
        time: &'x HbmTensor<f32, Chips<N>, m![Timestep, In]>,
    ) -> Self::Output {
        type L<W, const N: usize> = Symbol<parallel::Part<W, N>>;
        let packed = self.forward(&mut *device, (time.view(),));
        // SAFETY: an output feature is its modality, its chunk and its part's feature, in order.
        let packed = unsafe {
            packed
                .view()
                .reshape::<Chips<N>, m![Timestep, Modality, Chunks, { L<W, N> }]>()
        };
        let table = |device: &mut Device, chunk: usize| -> Table<W, Chips<N>> {
            let mut table: HbmTensor<
                bf16,
                Broadcast<N>,
                m![Timestep, Modality, { Symbol<Shard<N>> }, { L<W, N> }],
            > = HbmTensor::new();
            packed
                .tile::<m![Chunks], 1, m![Timestep, Modality, Chunks = 1 # 6, { L<W, N> }]>(chunk)
                .to_hbm_view(&mut device.tdma, table.view_mut());
            // SAFETY: a table row is `timestep * 3 + modality`, its features the parts in chip
            // order, on every chip.
            unsafe { table.reshape() }
        };
        let attention = ((table(device, 0), table(device, 1)), table(device, 2));
        let feedforward = ((table(device, 3), table(device, 4)), table(device, 5));
        (attention, feedforward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::index::packed::Group;
    use crate::ops::normalization::tests::random;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Hidden = 5376];
    axes![Time = 2688];

    #[device(chip = 1)]
    fn projected(
        device: &mut Device,
        projection: &Projection<Time, Hidden>,
        time: &HbmTensor<f32, m![1], m![Timestep, Time]>,
    ) -> (Tables<Hidden>, Tables<Hidden>) {
        projection.forward(device, time)
    }

    /// Each table row is `bf16(bf16(silu(t)) . w + b)` of its timestep and of its modality's
    /// chunk, the sum FP64 and rounded once, within FP32 accumulation error.
    #[tokio::test(flavor = "current_thread")]
    async fn tables_take_their_modality_chunk() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let (width, inputs) = (Hidden::SIZE, Time::SIZE);
        let outputs = Modulations::<Hidden>::SIZE;
        let time: Vec<f32> = random(Timestep::SIZE * inputs, 0x2545_f491_4f6c_dd1d)
            .iter()
            .map(|v| v.to_f32() * 4.0)
            .collect();
        let weight = random(outputs * inputs, 0x9e37_79b9_7f4a_7c15);
        let bias = random(outputs, 0x0123_4567_89ab_cdef);
        let projection = Projection::new(
            HostTensor::<bf16, m![{ Outputs<Hidden> }, Time]>::from_vec(weight.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![{ Outputs<Hidden> }, 1 # 8]>::from_vec(
                bias.iter()
                    .flat_map(|b| [b.to_f32(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                    .collect::<Vec<f32>>(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        );
        let input = HostTensor::<f32, m![Timestep, Time]>::from_vec(time.clone())
            .to_hbm::<m![1], m![Timestep, Time]>(&mut device.pdma)
            .await
            .unwrap();
        let (attention, feedforward) = launch(projected, (&mut device, &projection, &input))
            .await
            .unwrap();
        let ((shift, scale), gate) = attention;
        let ((shift2, scale2), gate2) = feedforward;
        let mut tables = Vec::new();
        for table in [shift, scale, gate, shift2, scale2, gate2] {
            tables.push(
                table
                    .to_host::<m![Group, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec(),
            );
        }
        let activated: Vec<f64> = time
            .iter()
            .map(|t| {
                let t = f64::from(*t);
                f64::from(bf16::from_f32((t / (1.0 + (-t).exp())) as f32).to_f32())
            })
            .collect();
        for (chunk, table) in tables.iter().enumerate() {
            for group in 0..Group::SIZE {
                let (timestep, modality) = (group / 3, group % 3);
                let a = &activated[timestep * inputs..][..inputs];
                for j in 0..width {
                    let output = modality * 6 * width + chunk * width + j;
                    let expected: f64 = a
                        .iter()
                        .zip(&weight[output * inputs..][..inputs])
                        .map(|(a, w)| a * f64::from(w.to_f32()))
                        .sum::<f64>()
                        + f64::from(bias[output].to_f32());
                    let got = f64::from(table[group * width + j].to_f32());
                    assert!(
                        (got - expected).abs() <= expected.abs() / 256.0 + 0.01,
                        "chunk {chunk} row {group} feature {j}: {got} vs {expected}"
                    );
                }
            }
        }
    }

    #[device(chip = 1)]
    fn shifted(
        device: &mut Device,
        modulation: &HeadModulation<Time, Hidden, 1>,
        time: &HbmTensor<f32, m![1], m![Timestep, Time]>,
    ) -> Shift<Hidden> {
        modulation.forward(device, time)
    }

    /// The head modulation is `bf16(bf16(silu(t)) . w + b)` of the audio timestep, shift then
    /// scale; the video timestep's row differs, so taking it fails.
    #[tokio::test(flavor = "current_thread")]
    async fn head_takes_its_timestep_row() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let (width, inputs) = (Hidden::SIZE, Time::SIZE);
        let time: Vec<f32> = random(Timestep::SIZE * inputs, 0x2545_f491_4f6c_dd1d)
            .iter()
            .map(|v| v.to_f32() * 4.0)
            .collect();
        let weight = random(2 * width * inputs, 0x9e37_79b9_7f4a_7c15);
        let bias = random(2 * width, 0x0123_4567_89ab_cdef);
        let modulation = HeadModulation::new(
            HostTensor::<bf16, m![{ Symbol<ShiftScale<Hidden>> }, Time]>::from_vec(weight.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![{ Symbol<ShiftScale<Hidden>> }, 1 # 8]>::from_vec(
                bias.iter()
                    .flat_map(|b| [b.to_f32(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                    .collect::<Vec<f32>>(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        );
        let input = HostTensor::<f32, m![Timestep, Time]>::from_vec(time.clone())
            .to_hbm::<m![1], m![Timestep, Time]>(&mut device.pdma)
            .await
            .unwrap();
        let (shift, scale) = launch(shifted, (&mut device, &modulation, &input))
            .await
            .unwrap();
        let activated: Vec<f64> = time[inputs..]
            .iter()
            .map(|t| {
                let t = f64::from(*t);
                f64::from(bf16::from_f32((t / (1.0 + (-t).exp())) as f32).to_f32())
            })
            .collect();
        for (part, vector) in [shift, scale].iter().enumerate() {
            let got = vector
                .to_host::<m![Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for j in 0..width {
                let output = part * width + j;
                let expected: f64 = activated
                    .iter()
                    .zip(&weight[output * inputs..][..inputs])
                    .map(|(a, w)| a * f64::from(w.to_f32()))
                    .sum::<f64>()
                    + f64::from(bias[output].to_f32());
                let got = f64::from(got[j].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 0.01,
                    "part {part} feature {j}: {got} vs {expected}"
                );
            }
        }
    }
}
