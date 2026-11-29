//! Bind the numerical consumers' work to one checked H3 request before uploading metadata.

use super::packing::{
    Capacity, DEFAULT_MAX_TEXT, FIRST_TRANSFER, LAST_TRANSFER, PARTS, Plan, ROW_BLOCK, TABLE_ROWS,
    TEXT_STRIP,
};
use super::{embeddings::Chips, positions::Positions};
use crate::ops::attention::{
    flash,
    full::{PackInputs, PackPlan},
};
use crate::ops::collective::Pieces;
use crate::ops::index::packed::{RowInputs, RowPlan, SpanPlan, live::SpanInputs};
use crate::ops::rotary::Rotation;
use crate::tensor::{
    axis::Rows,
    live::{BlockPrefix, ExtentRange, PrefixInputs, PrefixPlan},
};
use furiosa_opt_std::prelude::*;
use std::{io, marker::PhantomData};

/// Bind the pipeline's checked capacity to its compiled joint rows and key spans once.
pub struct Envelope<R, K> {
    capacity: Capacity,
    axes: PhantomData<fn() -> (R, K)>,
}

impl<R: AxisName, K: AxisName> Envelope<R, K> {
    pub fn new(capacity: Capacity) -> io::Result<Self> {
        if capacity.max_text() > DEFAULT_MAX_TEXT {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("joint execution supports maximum text capacity {DEFAULT_MAX_TEXT}"),
            ));
        }
        capacity.check_rows::<R>()?;
        if K::SIZE != capacity.key_spans() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "compiled key spans differ from the request capacity",
            ));
        }
        Ok(Self {
            capacity,
            axes: PhantomData,
        })
    }

    fn check(&self, plan: Plan) -> io::Result<()> {
        if plan.capacity() != self.capacity {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "packing plan differs from the pipeline capacity",
            ));
        }
        Ok(())
    }

    /// Check the largest request geometry before the engine places any weights.
    pub fn check_maximum<T: AxisName, A: AxisName, V: AxisName>(&self) -> io::Result<Plan> {
        let plan = self.capacity.plan(self.capacity.max_text())?;
        BlockPlan::<R, K>::from_checked(plan)?;
        plan.row_plan::<R, T, A, V>()?;
        Ok(plan)
    }
}

/// Host checks finish before the first transfer. Every numerical reader derives from `plan`;
/// callers cannot mix another request's row transfers, modulation spans or packed-key order.
pub struct Prepared<R, K, T, A, V> {
    blocks: BlockPlan<R, K>,
    rows: RowPlan<R, T, A, V>,
    positions: Positions,
}

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> Prepared<R, K, T, A, V> {
    /// Return the one packing plan shared by all prepared numerical inputs.
    pub fn plan(&self) -> Plan {
        self.blocks.packing()
    }

    /// Check joint geometry and positions from the caller's validated packing plan before
    /// allocating any device storage.
    pub fn new(
        envelope: &Envelope<R, K>,
        plan: Plan,
        positions: &[[f64; 3]],
        theta: f32,
    ) -> io::Result<Self> {
        envelope.check(plan)?;
        let blocks = BlockPlan::from_checked(plan)?;
        let rows = plan.row_plan()?;
        let positions = Positions::new(plan, positions, theta)?;
        Ok(Self {
            blocks,
            rows,
            positions,
        })
    }

    pub fn blocks(&self) -> &BlockPlan<R, K> {
        &self.blocks
    }

    pub fn rows(&self) -> &RowPlan<R, T, A, V> {
        &self.rows
    }

    /// Supply formatted coefficients for the same checked metadata.
    pub fn into_coefficients(self) -> ([RotarySource<R>; 2], VisibleSource<K>) {
        let (_, rotation, visible) = self.positions.into_parts();
        let rotation = rotation.map(|values| {
            RotarySource::from_vec(
                values
                    .into_iter()
                    .map(|value| bf16::from_bits(value.to_bits())),
            )
        });
        let visible = VisibleSource::from_vec(
            visible
                .into_iter()
                .map(|value| bf16::from_bits(value.to_bits())),
        );
        (rotation, visible)
    }
}

/// Host coefficient image for one half of the joint rotary table.
pub type RotarySource<R> =
    HostTensor<bf16, m![{ Symbol<Pieces<R, PARTS>> }, { Symbol<flash::Head> }]>;
/// Host image of the visibility mask in packed key order.
pub type VisibleSource<K> = HostTensor<bf16, m![K, { Symbol<flash::Span> }]>;

/// Host preparation for a single compiled local-row and key-span allocation.
///
/// Modulation, projection and K/V plans all derive from the same [`Plan`]. Construction checks
/// the compiled capacities and every transport field before the first upload. This describes
/// addresses and initialized work; positions, visibility, hidden tensors and weights are separate.
pub struct BlockPlan<R, K> {
    plan: Plan,
    spans: SpanPlan<R, TEXT_STRIP, TABLE_ROWS>,
    prefix: WorkPlan<R>,
    keys: Keys<R, K>,
}

impl<R: AxisName, K: AxisName> BlockPlan<R, K> {
    pub fn new(plan: Plan) -> io::Result<Self> {
        Envelope::<R, K>::new(plan.capacity())?;
        Self::from_checked(plan)
    }

    fn from_checked(plan: Plan) -> io::Result<Self> {
        let spans = plan.spans::<R>()?;
        let prefix = Prefix::try_over(spans.work_rows()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "work must consist of whole projection blocks",
            )
        })?;
        let prefix = PrefixPlan::new(prefix)?;
        let keys = Keys::try_from_runs(
            0..plan.query_rows(),
            plan.key_runs().map(|run| (run.source(), run.destination())),
        )?;
        spans.strip_counts()?;
        Ok(Self {
            plan,
            spans,
            prefix,
            keys,
        })
    }

    pub fn packing(&self) -> Plan {
        self.plan
    }

    pub fn spans(&self) -> &SpanPlan<R, TEXT_STRIP, TABLE_ROWS> {
        &self.spans
    }

    pub fn prefix(&self) -> &Prefix<R> {
        self.prefix.prefix()
    }

    pub fn keys(&self) -> &Keys<R, K> {
        &self.keys
    }

    /// Upload outside the repeated block loop. Keep the returned owner through every launch
    /// borrowing it. A failed upload drops only this preparation's completed partial inputs.
    pub async fn upload(&self, device: &mut Device) -> io::Result<BlockInputs<R, K>> {
        let spans = SpanInputs::upload(device, &self.spans).await?;
        let keys = PackInputs::upload(device, &self.keys).await?;
        let blocks = PrefixInputs::upload(device, &self.prefix).await?;
        Ok(BlockInputs {
            spans,
            blocks,
            keys,
        })
    }
}

/// Immutable numerical transport. A request's flight guard retains this complete owner rather
/// than only aliases of individual readers; the entry decodes block and row plans once.
/// The engine binds the uploaded fields from a single [`Prepared`] request.
#[derive(DeviceSend)]
pub struct Inputs<R: AxisName, K: AxisName, T, A, V> {
    /// Checked spans, initialized work and packed-key metadata.
    pub(crate) blocks: BlockInputs<R, K>,
    /// Checked text/audio/video row transfers.
    pub(crate) rows: RowInputs<R, T, A, V, Chips>,
    /// Paired rotary coefficients for the joined rows.
    pub(crate) rotation: Rotation<flash::Head, Chips, Pieces<R, PARTS>>,
    /// Attention visibility for the packed key spans.
    pub(crate) visible: flash::Visible<K, Chips>,
}

impl<R: AxisName, K: AxisName, T, A, V> Inputs<R, K, T, A, V> {
    /// Bind the transports produced from one checked request to its numerical entry.
    pub fn new(
        blocks: BlockInputs<R, K>,
        rows: RowInputs<R, T, A, V, Chips>,
        rotation: Rotation<flash::Head, Chips, Pieces<R, PARTS>>,
        visible: flash::Visible<K, Chips>,
    ) -> Self {
        Self {
            blocks,
            rows,
            rotation,
            visible,
        }
    }
}

/// Immutable block metadata owned by request state. Fields are private: construction is only
/// through [`BlockPlan::upload`], and consumers receive shared readers.
#[derive(DeviceSend)]
pub struct BlockInputs<R, K> {
    spans: SpanInputs<R, Chips, TEXT_STRIP, TABLE_ROWS>,
    blocks: PrefixInputs<R, Transfers, Rows<ROW_BLOCK>, Chips>,
    keys: PackInputs<Pieces<R, PARTS>, K, Chips, KEY_RUNS, { flash::SINGLE_PASS_MIN_KEYS }>,
}

impl<R: AxisName, K: AxisName> BlockInputs<R, K> {
    /// Decode once at numerical entry and reuse the resulting call through the layer stack.
    /// Metadata is prepared as one unit; do not bind another request's tensor work to this call.
    pub fn read(&self) -> BlockCall<'_, R, K> {
        BlockCall {
            spans: self.spans.read(),
            prefix: self.blocks.read(),
            keys: self.keys.read(),
            key_count: self.keys.flash_key_count(),
        }
    }
}

/// Local decoded readers, shared by the block's norms, projections and attention. The key-count
/// reference retains its request owner; this value does not own or initialize any hidden rows.
pub struct BlockCall<'a, R, K> {
    spans: SpanPlan<R, TEXT_STRIP, TABLE_ROWS>,
    prefix: WorkPlan<R>,
    keys: Keys<R, K>,
    key_count: &'a flash::KeyCount<K, Chips>,
}

impl<R: AxisName, K: AxisName> BlockCall<'_, R, K> {
    pub fn spans(&self) -> &SpanPlan<R, TEXT_STRIP, TABLE_ROWS> {
        &self.spans
    }

    pub fn prefix(&self) -> &Prefix<R> {
        self.prefix.prefix()
    }

    pub(crate) fn prefix_plan(&self) -> &WorkPlan<R> {
        &self.prefix
    }

    pub fn keys(&self) -> &Keys<R, K> {
        &self.keys
    }

    pub fn key_count(&self) -> &flash::KeyCount<K, Chips> {
        self.key_count
    }
}

/// A block's local initialized work, within the compiled gather allocation.
pub type Prefix<R> = BlockPrefix<(), R, Rows<ROW_BLOCK>>;
/// Valid semantic K/V transfers from the compact joined projection.
pub type Keys<R, K> = PackPlan<Pieces<R, PARTS>, K, KEY_RUNS>;

/// Whole-transfer work extents inside the Live envelope, derived from the modality geometry.
/// These are not token buckets: every valid text length still supplies its own keys and spans.
pub(crate) type Transfers = ExtentRange<Rows<FIRST_TRANSFER>, Rows<LAST_TRANSFER>, Rows<ROW_BLOCK>>;

type WorkPlan<R> = PrefixPlan<(), R, Transfers, Rows<ROW_BLOCK>>;

/// At most one valid run per modality and part. Empty part spans contribute no run.
pub const KEY_RUNS: usize = 3 * PARTS;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::minimax_h3::packing::Capacity;

    axes![Twenty = 20, Nineteen = 19];
    type Local = Rows<10496>;

    #[test]
    fn all_consumer_intervals_derive_from_the_same_validated_request() {
        for tokens in 1..=2048 {
            let source = Capacity::default().plan(tokens).unwrap();
            let prepared = BlockPlan::<Local, Twenty>::new(source).unwrap();
            assert_eq!(prepared.packing(), source);
            assert_eq!(prepared.spans().work_rows(), prepared.prefix().rows());
            assert_eq!(
                prepared.keys().source_work().rows(),
                PARTS * prepared.prefix().rows()
            );
            assert_eq!(prepared.keys().key_count(), source.key_count());
            assert_eq!(
                prepared.keys().runs().collect::<Vec<_>>(),
                source
                    .key_runs()
                    .map(|run| (run.source(), run.destination()))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn preparation_refuses_capacity_mismatches_before_any_device_is_opened() {
        let source = Capacity::default().plan(77).unwrap();
        assert_eq!(
            BlockPlan::<Rows<9984>, Twenty>::new(source)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            BlockPlan::<Local, Nineteen>::new(source)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        let exact = Capacity::new(1202).unwrap().plan(1202).unwrap();
        let prepared = BlockPlan::<Local, Nineteen>::new(exact).unwrap();
        assert_eq!(prepared.keys().key_count(), 38912);
        assert_eq!(prepared.keys().runs().last().unwrap().1.end, 38912);
    }

    #[test]
    fn joint_preparation_refuses_uncompiled_text_capacities() {
        let source = Capacity::new(DEFAULT_MAX_TEXT + 1)
            .unwrap()
            .plan(1)
            .unwrap();
        let error = BlockPlan::<Local, Twenty>::new(source).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert!(error.to_string().contains("maximum text capacity 2048"));
    }
}
