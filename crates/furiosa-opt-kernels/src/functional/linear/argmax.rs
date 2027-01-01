//! Indexed reductions over explicitly supplied device operands.

use crate::functional::elementwise;
use crate::functional::linear::Groups;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::layout::BroadcastClusters as Cluster;
use crate::tensor::{Chip, prelude::*, view};
use core::marker::PhantomData;

pub(crate) mod projected;

/// Scores of a vocabulary, or the rows and the matrix they are products of: [`argmax`](super::argmax()).
pub trait Argmax {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

type Segment<V> = Symbol<Part<V>>;
type Window<V> = Symbol<Extent<V>>;
type Slices<V> = m![V % ({ Window<V> }) / ({ Segment<V> }) # 256];
pub type Elements<V> = m![V / ({ Window<V> }), V % ({ Segment<V> })];
type Time<V> = m![V / ({ Window<V> }), V % ({ Segment<V> }) / 8];
type Rows<D, V, Chips = Chip> = DmTensor<D, Chips, Cluster, Slices<V>, Elements<V>>;
type Reduced<D, Chips = Chip> = DmTensor<D, Chips, Cluster, m![1 # 256], m![1 # 8]>;

/// Each row's token in one slice of the first cluster, as the argmax of a projection leaves it.
pub type Selected<Rows, Chips = Chip> =
    DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![Rows # ({ Symbol<Selection<Rows>> })]>;

/// A row's token cells: several rows keep each group's eight token lanes, the cells the argmax of
/// a projection leaves its tokens in, so it returns those cells in place.
#[derive(Debug, Clone)]
pub struct Selection<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for Selection<Rows> {
    const NAME: Ident = Rows::NAME;

    const SIZE: usize = if Rows::SIZE < 2 {
        2
    } else {
        <Groups<Rows> as M>::SIZE * 8
    };
}

/// One slice's contiguous elements: a 256th of a spread vocabulary, its pointwise part of every
/// window when the windows fill fewer than 256 slices, otherwise its pointwise part of a window.
#[derive(Clone, Debug)]
pub struct Part<V>(PhantomData<V>);

impl<V: AxisName> AxisName for Part<V> {
    const NAME: Ident = Ident::new("Part");

    // A narrow vocabulary spreads when 256 slices of whole eight-element vectors hold it within the
    // index operand's 1024 elements per slice.
    const SIZE: usize =
        if Extent::<V>::NARROW && V::SIZE.is_multiple_of(256 * 8) && V::SIZE / 256 <= 1024 {
            V::SIZE / 256
        } else if Extent::<V>::NARROW {
            elementwise::Part::<m![V]>::SIZE * (V::SIZE / elementwise::Window::<m![V]>::SIZE)
        } else {
            elementwise::Part::<m![V]>::SIZE
        };
}

/// The elements of one transfer window, which every slice shares: the whole vocabulary unless its
/// pointwise windows fill all 256 slices.
#[derive(Clone, Debug)]
pub struct Extent<V>(PhantomData<V>);

impl<V: AxisName> Extent<V> {
    /// A vocabulary whose pointwise windows fill fewer than 256 slices: it transfers as one window,
    /// since the tensor DMA cannot factor a window index beside the padded slice axis.
    const NARROW: bool =
        elementwise::Window::<m![V]>::SIZE / elementwise::Part::<m![V]>::SIZE < 256;
}

impl<V: AxisName> AxisName for Extent<V> {
    const NAME: Ident = Ident::new("Window");

    const SIZE: usize = if Self::NARROW {
        V::SIZE
    } else {
        elementwise::Window::<m![V]>::SIZE
    };
}

/// First maximum of a finite vocabulary vector, by `indices`, the reversed token IDs
/// `V::SIZE - 1 - token`: the largest rank among the tied is the lowest index.
impl<V: AxisName, Chip: M> Argmax
    for (&HbmTensor<bf16, Chip, m![V]>, &HbmTensor<i32, Chip, m![V]>)
{
    type Output = HbmTensor<i32, Chip, m![1 # 4]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (logits, indices) = self;
        let logits = contramap::<Rows<bf16, V, Chip>, { Transport::Tdma }, (), _>(device, logits);
        type Order<V> = Packets<Time<V>, m![V % 8]>;
        type Whole<V> = Along<V, Order<V>, m![1], m![1 # 8], true>;
        let maximum = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, Reduced<f32, Chip>, Whole<V>>::on(
                |logit| logit.fours(),
                |maximum| maximum.pad(),
            ),
            logits.view(),
        );
        // Every reduced slice holds the same scalar; restore the original slice labels.
        let maximum: DmTensor<f32, Chip, Cluster, Slices<V>, m![1 # 8]> = view::relabel(maximum);
        let maximum =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                maximum.view(),
            );
        // Canonicalize -0 so equal signed zeros obey the same first-index rule.
        let shifted = map(
            &mut *device,
            Map::<Rows<f32, V, Chip>, Order<V>>::on(|logit| {
                logit.fp(|logit| logit.sub(&maximum)).plus(0.0_f32)
            }),
            logits.view(),
        );
        let indices = contramap::<Rows<i32, V, Chip>, { Transport::Tdma }, (), _>(device, indices);
        let indices = contramap::<
            VrfTensor<i32, Chip, Cluster, Slices<V>, Elements<V>>,
            { Transport::Direct(Tu::Sub) },
            Order<V>,
            _,
        >(&mut *device, indices.view());
        // Zero differences rank by reverse index. Negative differences remain negative even
        // after adding the largest index, including a subtraction that overflows to -infinity.
        let ranked = map(
            &mut *device,
            Map::<Rows<i32, V, Chip>, Order<V>>::on(|difference| {
                difference.bits().add_sat(&indices)
            }),
            shifted.view(),
        );
        let rank = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, Reduced<i32, Chip>, Whole<V>>::words(
                |rank| rank.fours(),
                |rank| rank.pad(),
            ),
            ranked.view(),
        );
        let token = map(
            &mut *device,
            Map::<
                DmTensor<i32, Chip, Cluster, m![1 # 256], m![1 # 4]>,
                Packets<m![1], m![1 # 8], m![1 # 4]>,
            >::words(|rank| rank.rsub(const { V::SIZE as i32 - 1 })),
            rank.view(),
        );
        contramap::<HbmTensor<i32, Chip, m![1 # 4]>, { Transport::Tdma }, (), _>(device, &token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::modules::language::Argmax;
    use furiosa_opt_std::prelude::launch;

    axes![Vocabulary = 262144];

    #[device(chip = 1)]
    fn argmax(
        device: &mut Device,
        selector: &Argmax<Vocabulary>,
        logits: &HbmTensor<bf16, Chip, m![Vocabulary]>,
    ) -> HbmTensor<i32, Chip, m![1 # 4]> {
        selector.forward(device, logits)
    }

    /// Finite BF16 maxima select the first index across signed-zero ties and window boundaries.
    #[tokio::test(flavor = "current_thread")]
    async fn selects_first_finite_maximum() {
        let mut device = crate::tests::open(argmax.topology());
        let indices = HostTensor::<i32, m![Vocabulary]>::from_vec(
            (0..Vocabulary::SIZE).map(|i| (Vocabulary::SIZE - 1 - i) as i32),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let selector = Argmax::<Vocabulary>::new(indices);
        let cases: &[(&[(usize, f32)], usize)] = &[
            (&[(Vocabulary::SIZE - 1, 3.0)], Vocabulary::SIZE - 1),
            (&[(7, 2.0), (131_079, 2.0)], 7),
            (&[(1, -0.0), (Vocabulary::SIZE - 1, 0.0)], 1),
            (&[(1, 0.0), (Vocabulary::SIZE - 1, -0.0)], 1),
            (
                &[(0, bf16::from_bits(0x3f7f).to_f32()), (131_072, 1.0)],
                131_072,
            ),
            (&[(0, -0.5), (Vocabulary::SIZE - 1, -0.5)], 0),
            (&[(123, bf16::from_bits(0x7f7f).to_f32())], 123),
        ];
        for &(updates, expected) in cases {
            let mut values = vec![bf16::from_bits(0xff7f); Vocabulary::SIZE];
            for &(index, value) in updates {
                values[index] = bf16::from_f32(value);
            }
            let logits = HostTensor::<bf16, m![Vocabulary]>::from_vec(values)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let selected = launch(argmax, (&mut device, &selector, &logits))
                .await
                .unwrap()
                .to_host::<m![1 # 4]>(&mut device.pdma)
                .await
                .unwrap();
            assert_eq!(
                selected.into_vec()[0],
                expected as i32,
                "updates: {updates:?}"
            );
        }
    }
}
