//! [`Transport::Te`]: a pass whose lanes leave as packets. A contraction and a rotary read whole columns of what a
//! projection wrote as rows, and this turns one into the other in one pass.

use furiosa_opt_std::prelude::*;

use super::{Contramap, HalfPacket};
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::ve::{Order, Packets, Sink, Turned};
use crate::tensor::layout::Packet;

/// `[Outer, Row, Column]` of `D`, read row by row, turned into its columns: a packet of `Row` leaves
/// as one value of each of its rows. A source without `Row` or `Column` repeats.
pub type Columns<D, Outer, Row, Column> = Packets<
    m![{ Outer }, { Row } / ({ Symbol<HalfPacket<D>> }), { Column }],
    m![{ Row } % ({ Symbol<HalfPacket<D>> }) # ({ Symbol<Packet<D>> })],
    Turned<
        m![
            { Outer },
            { Row } / ({ Symbol<HalfPacket<D>> }),
            { Column } / ({ <D as CommitScalar>::Word }),
            { Row } % ({ Symbol<HalfPacket<D>> })
        ],
        m![{ Column } % ({ <D as CommitScalar>::Word })],
    >,
    m![{ Outer }, { Row } / ({ Symbol<HalfPacket<D>> }), { Column }],
    m![{ Row } % ({ Symbol<HalfPacket<D>> })],
>;

impl<D: MaterializableScalar, X: M, C: M, S: M, E: M, O, const BY: Transport>
    Contramap<DmTensor<D, X, C, S, E>, BY, O>
{
    /// The packets of `source` turned by `unit`.
    fn turn<const T: Tu, Source: M, Time: M, Kept: M, K>(
        unit: &mut TuContext<T>,
        source: DmTensorView<'_, D, X, C, S, Source>,
        sink: K,
    ) -> K::Output
    where
        O: Order<D, Kept = Turned<Time, Kept>>,
        K: Sink<D, X, C, S, E>,
    {
        const {
            assert!(
                O::Packet::SIZE * D::BITS == 256,
                "a transpose packet must be one 32-byte flit"
            );
        }
        let turned = unit
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .collect::<O::Time, O::Packet>()
            .transpose::<Time, m![{ Kept } # ({ Symbol<Packet<D>> })]>();
        sink.commit(turned.commit_trim::<Kept>())
    }
}

impl<'a, K, R, D, X: M, C: M, S: M, Source: M, E: M, O, Time: M, Kept: M>
    Command<(DmTensorView<'a, D, X, C, S, Source>, K)>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Te(Tu::Main) }, O>
where
    K: Sink<D, X, C, S, E, Output = R>,
    D: MaterializableScalar,
    O: Order<D, Kept = Turned<Time, Kept>>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, D, X, C, S, Source>, K),
    ) -> R {
        Self::turn(&mut device.main, source, sink)
    }
}

impl<'a, K, R, D, X: M, C: M, S: M, Source: M, E: M, O, Time: M, Kept: M>
    Command<(DmTensorView<'a, D, X, C, S, Source>, K)>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Te(Tu::Sub) }, O>
where
    K: Sink<D, X, C, S, E, Output = R>,
    D: MaterializableScalar,
    O: Order<D, Kept = Turned<Time, Kept>>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, D, X, C, S, Source>, K),
    ) -> R {
        Self::turn(&mut device.sub, source, sink)
    }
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
