//! [`Transport::Te`]: a pass whose lanes leave as packets. A contraction and a rotary read whole columns of what a
//! projection wrote as rows, and this turns one into the other in one pass.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::layout::Packet;
use crate::primitives::hardware::ve::{Alone, Call, Order, Packets, VeOutput};

/// The packets of `Order` turned: `Time` packets of the values `Kept`.
pub struct Transposed<Order, Time, Kept>(PhantomData<fn() -> (Order, Time, Kept)>);

/// `[Outer, Row, Column]` of `D`, read row by row, turned into its columns: a packet of `Row` leaves
/// as one value of each of its rows. A source without `Row` or `Column` repeats.
pub type Columns<D, Outer, Row, Column> = Transposed<
    Packets<
        m![{ Outer }, { Row } / ({ Symbol<Wide<D>> }), { Column }],
        m![{ Row } % ({ Symbol<Wide<D>> }) # ({ Symbol<Packet<D>> })],
        m![{ Row } % ({ Symbol<Wide<D>> })],
        m![{ Outer }, { Row } / ({ Symbol<Wide<D>> }), { Column }],
        m![{ Row } % ({ Symbol<Wide<D>> })],
    >,
    m![
        { Outer },
        { Row } / ({ Symbol<Wide<D>> }),
        { Column } / ({ Symbol<Tall<D>> }),
        { Row } % ({ Symbol<Wide<D>> })
    ],
    m![{ Column } % ({ Symbol<Tall<D>> })],
>;

/// The values of `D` a fetch takes from a row.
#[derive(Clone, Debug)]
pub struct Wide<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Wide<D> {
    const NAME: Ident = Ident::new("TurnWide");
    const SIZE: usize = if D::BITS == 32 { 8 } else { 16 };
}

/// The values of `D` a turned packet stores.
#[derive(Clone, Debug)]
pub struct Tall<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Tall<D> {
    const NAME: Ident = Ident::new("TurnTall");
    const SIZE: usize = 64 / D::BITS;
}

impl<'a, Args, K, R, D, X: M, C: M, S: M, Source: M, E: M, O, Turned: M, Kept: M> Command<Args>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Te(Tu::Main) }, Transposed<O, Turned, Kept>>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, D, X, C, S, Source>, Sink = K>,
    K: VeOutput<E> + CommitTarget<D, X, C, S, <K as VeOutput<E>>::Element, Output = R>,
    D: MaterializableScalar,
    O: Order<D>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (source, sink) = args.split();
        turn::<_, O, Turned, Kept, _, _, _, _, _, E, _>(&mut device.main, source, sink)
    }
}

impl<'a, Args, K, R, D, X: M, C: M, S: M, Source: M, E: M, O, Turned: M, Kept: M> Command<Args>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Te(Tu::Sub) }, Transposed<O, Turned, Kept>>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, D, X, C, S, Source>, Sink = K>,
    K: VeOutput<E> + CommitTarget<D, X, C, S, <K as VeOutput<E>>::Element, Output = R>,
    D: MaterializableScalar,
    O: Order<D>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (source, sink) = args.split();
        turn::<_, O, Turned, Kept, _, _, _, _, _, E, _>(&mut device.sub, source, sink)
    }
}

fn turn<const T: Tu, O, Turned: M, Kept: M, D, X: M, C: M, S: M, Source: M, E: M, K>(
    unit: &mut TuContext<T>,
    source: DmTensorView<'_, D, X, C, S, Source>,
    sink: K,
) -> K::Output
where
    O: Order<D>,
    D: MaterializableScalar,
    K: VeOutput<E> + CommitTarget<D, X, C, S, <K as VeOutput<E>>::Element>,
{
    const {
        assert!(
            O::Packet::SIZE * D::BITS == 256,
            "a transpose packet must be one 32-byte flit"
        );
    }
    unit.begin(source)
        .fetch::<O::FetchTime, O::Fetch>()
        .collect::<O::Time, O::Packet>()
        .transpose::<Turned, m![{ Kept } # ({ Symbol<Packet<D>> })]>()
        .commit_trim::<Kept>()
        .commit_to(sink)
}

#[cfg(test)]
mod tests {
    use super::Columns;
    use crate::functional::normalization::tests::random;
    use crate::primitives::{Transport, contramap};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Lane = 128, Padded = 136, Key = 80];
    type Squares = m![Key / 8, Lane / 8, Key % 8, Lane % 8];
    type Stored = Pair<Padding<Symbol<Lane>, Symbol<Padded>, { PaddingKind::Bottom }>, Symbol<Key>>;
    type Turned = DmTensor<bf16, m![1], m![1 # 2], m![1 # 256], Stored>;

    #[device(chip = 1)]
    fn turn(
        device: &mut Device,
        squares: &HbmTensor<bf16, m![1], Squares>,
    ) -> HbmTensor<bf16, m![1], Stored> {
        let squares: DmTensor<bf16, m![1], m![1 # 2], m![1 # 256], Squares> =
            squares.to_dm(&mut device.tdma);
        let mut turned = Turned::new();
        contramap::<Turned, { Transport::Te(Tu::Sub) }, Columns<bf16, m![1], m![Lane], m![Key]>, _>(
            &mut *device,
            (squares.view(), turned.view_mut()),
        );
        turned.to_hbm(&mut device.tdma)
    }

    /// Rows stored in eight-by-eight squares come out as whole columns.
    #[tokio::test(flavor = "current_thread")]
    async fn turns_squares_into_columns() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(turn.topology());
        let rows = random(80 * 128, 7);
        let squares = HostTensor::<bf16, m![Key, Lane]>::from_vec(rows.iter().copied())
            .to_hbm::<m![1], Squares>(&mut device.pdma)
            .await
            .unwrap();
        let columns = launch(turn, (&mut device, &squares))
            .await
            .unwrap()
            .to_host::<m![Lane, Key]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, value) in columns.iter().enumerate() {
            let (lane, key) = (at / 80, at % 80);
            assert_eq!(
                value.to_bits(),
                rows[key * 128 + lane].to_bits(),
                "lane {lane}, key {key}"
            );
        }
    }
}
