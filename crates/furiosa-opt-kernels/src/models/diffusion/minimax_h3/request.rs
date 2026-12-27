//! Bind the numerical consumers' work to one checked H3 request before uploading metadata.

use super::embeddings::Chips;
use super::joint_v2;
use super::packing::{
    Capacity, DEFAULT_MAX_TEXT, FIRST_TRANSFER, LAST_TRANSFER, PARTS, Plan, ROW_BLOCK, TABLE_ROWS,
    TEXT_STRIP,
};
use super::positions::Positions;
use crate::Error;
use crate::ops::functional::attention::flash;
use crate::ops::functional::attention::full::{PackInputs, PackPlan};
use crate::ops::functional::attention::packed::live::SpanInputs;
use crate::ops::functional::attention::packed::{RowInputs, RowPlan, SpanPlan};
use crate::ops::functional::linear::collective::Pieces;
use crate::ops::functional::rotary::Rotation;
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, ExtentRange, PrefixInputs, PrefixPlan};
use furiosa_opt_std::prelude::*;
use std::fmt;
use std::marker::PhantomData;

/// Bind the pipeline's checked capacity to its compiled joint rows and key spans once.
pub struct Envelope<R, K> {
    capacity: Capacity,
    axes: PhantomData<fn() -> (R, K)>,
}

impl<R, K> fmt::Debug for Envelope<R, K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Envelope")
            .field("capacity", &self.capacity)
            .finish()
    }
}

impl<R: AxisName, K: AxisName> Envelope<R, K> {
    pub fn new(capacity: Capacity) -> Result<Self, Error> {
        if capacity.max_text() > DEFAULT_MAX_TEXT {
            return Err(Error::Unsupported(format!(
                "joint execution supports maximum text capacity {DEFAULT_MAX_TEXT}"
            )));
        }
        capacity.check_rows::<R>()?;
        if K::SIZE != capacity.key_spans() {
            return Err(Error::invalid(
                "compiled key spans differ from the request capacity",
            ));
        }
        Ok(Self {
            capacity,
            axes: PhantomData,
        })
    }

    fn check(&self, plan: Plan) -> Result<(), Error> {
        if plan.capacity() != self.capacity {
            return Err(Error::invalid(
                "packing plan differs from the pipeline capacity",
            ));
        }
        Ok(())
    }

    /// Check the largest request geometry before the engine places any weights.
    pub fn check_maximum<T: AxisName, A: AxisName, V: AxisName>(&self) -> Result<Plan, Error> {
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

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> fmt::Debug
    for Prepared<R, K, T, A, V>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Prepared")
            .field("blocks", &self.blocks)
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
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
    ) -> Result<Self, Error> {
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

    /// Upload the same checked rows, angles and visibility for the joint blocks.
    pub async fn upload_joint(&self, device: &mut Device) -> Result<joint_v2::Request, Error> {
        let rotation = self.positions.low().iter();
        let rotation: Vec<_> = rotation.map(|v| bf16::from_bits(v.to_bits())).collect();
        Ok(joint_v2::Request::upload(device, &self.plan(), &rotation).await?)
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

impl<R: AxisName, K: AxisName> fmt::Debug for BlockPlan<R, K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlockPlan")
            .field("plan", &self.plan)
            .field("spans", &self.spans)
            .field("prefix", &self.prefix)
            .field("keys", &self.keys)
            .finish()
    }
}

impl<R: AxisName, K: AxisName> BlockPlan<R, K> {
    pub fn new(plan: Plan) -> Result<Self, Error> {
        Envelope::<R, K>::new(plan.capacity())?;
        Self::from_checked(plan)
    }

    fn from_checked(plan: Plan) -> Result<Self, Error> {
        let spans = plan.spans::<R>()?;
        let prefix = Prefix::try_over(spans.work_rows())
            .ok_or_else(|| Error::invalid("work must consist of whole projection blocks"))?;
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
    pub async fn upload(&self, device: &mut Device) -> Result<BlockInputs<R, K>, Error> {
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

impl<R: AxisName, K: AxisName, T, A, V> fmt::Debug for Inputs<R, K, T, A, V> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Inputs")
            .field("blocks", &self.blocks)
            .finish_non_exhaustive()
    }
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
    keys: PackInputs<Pieces<R, PARTS>, K, Chips, KEY_RUNS, { flash::MULTI_SPAN_MIN_KEYS }>,
}

impl<R, K> fmt::Debug for BlockInputs<R, K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlockInputs")
            .field("blocks", &self.blocks)
            .finish_non_exhaustive()
    }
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

impl<R: AxisName, K: AxisName> fmt::Debug for BlockCall<'_, R, K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlockCall")
            .field("spans", &self.spans)
            .field("prefix", &self.prefix)
            .field("keys", &self.keys)
            .finish_non_exhaustive()
    }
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
    fn prepared_consumers_match_the_supported_row_layout() {
        use super::super::packing::tests::RequestRows;

        for tokens in [1, 64, 65, 77, 128, 129, 1152, 1153, 1202, 2048] {
            let source = Capacity::default().plan(tokens).unwrap();
            let prepared = BlockPlan::<Local, Twenty>::new(source).unwrap();
            let rows = RequestRows::new(tokens);
            assert_eq!(prepared.spans().work_rows(), rows.work);
            assert_eq!(prepared.prefix().rows(), rows.work);
            assert_eq!(prepared.keys().source_work().rows(), 4 * rows.work);
            assert_eq!(prepared.keys().key_count(), 37296 + 414 + tokens);
            assert!(
                prepared
                    .keys()
                    .runs()
                    .flat_map(|(source, _)| source)
                    .eq(rows.keys().map(|(_, _, query)| query)),
                "request key order at {tokens} text tokens"
            );
        }
    }

    #[test]
    fn preparation_refuses_capacity_mismatches_before_any_device_is_opened() {
        let source = Capacity::default().plan(77).unwrap();
        assert!(matches!(
            BlockPlan::<Rows<9984>, Twenty>::new(source),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            BlockPlan::<Local, Nineteen>::new(source),
            Err(Error::Invalid(_))
        ));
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
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(error.to_string().contains("maximum text capacity 2048"));
    }
}

#[cfg(test)]
mod device_tests {
    use super::super::packing::{Modality, tests::RequestRows};
    use super::{BlockInputs, BlockPlan, Capacity, Chips, Rows};
    use crate::Module;
    use crate::ops::functional::activation::SwiGlu;
    use crate::ops::functional::activation::swiglu::{GateUp, Intermediate};
    use crate::ops::functional::attention::packed::{Group, Rows as PackedRows, Table};
    use crate::ops::functional::attention::{flash, full};
    use crate::ops::functional::linear::collective::Pieces;
    use crate::ops::functional::normalization::AdaptiveRms;
    use crate::tensor::Weight;
    use crate::tests::DEVICE;
    use flash::{Duo, Head, Span};
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Width = 256, Twenty = 20, Nineteen = 19];
    type Local = Rows<10496>;
    type Joined = Pieces<Local, 4>;
    type Input = PackedRows<Local, Width, Chips>;
    type Source = PackedRows<Joined, Width, Chips>;
    type Product = PackedRows<Local, Intermediate<128>, Chips>;
    type Keys<K> = flash::Tokens<K, flash::HeadPairs<Width>, Chips>;
    type Modulation = (Table<Width, Chips>, Table<Width, Chips>);
    type Norm = AdaptiveRms<Width, EPSILON, Chips>;
    const EPSILON: usize = (1e-5f32).to_bits() as usize;
    const POISON: u16 = 0x7fc1;

    #[device(chip = 4)]
    fn consume<K: AxisName>(
        device: &mut Device,
        inputs: &BlockInputs<Local, K>,
        norm: &Norm,
        tables: &Modulation,
        local: &Input,
        source: &Source,
        keys: &mut Keys<K>,
    ) -> Product {
        let call = inputs.read();
        let normalized = norm.forward(&mut *device, (local, tables, call.spans()));
        // SAFETY: this synthetic consumer interprets the same 256 features as consecutive
        // gate/up halves of 128 features, without changing physical layout or initialized rows.
        let normalized: PackedRows<Local, GateUp<Intermediate<128>>, Chips> =
            unsafe { normalized.into_value().reshape() };
        let product = SwiGlu.forward(&mut *device, &call.prefix().with(&normalized));
        full::PackKeys::<K>::default().write(
            device,
            call.keys().source_work().with(source),
            call.keys(),
            keys,
        );
        product.into_value()
    }

    fn stream_value(modality: Modality) -> f32 {
        match modality {
            Modality::Text => 1.,
            Modality::Audio => 2.,
            Modality::Video => 4.,
        }
    }

    fn payload(chip: usize, modality: Modality, token: usize, column: usize) -> bf16 {
        let stream = match modality {
            Modality::Text => 0x3c00,
            Modality::Audio => 0x4000,
            Modality::Video => 0x4400,
        };
        // Adjacent columns encode different parts of the semantic token number.
        // A row swap cannot disappear behind a short-period payload.
        let bits = (((token >> (column % 8 * 2)) + chip * 71 + column * 17) & 511) as u16;
        bf16::from_bits(stream | bits)
    }

    async fn run<K: AxisName>(
        device: &mut Device,
        norm: &Norm,
        tables: &Modulation,
        maximum: usize,
        lengths: &[usize],
    ) {
        let mut keys = Keys::<K>::alloc(device).unwrap();
        for &length in lengths {
            let fixture = RequestRows::new(length);
            let expected_keys: Vec<_> = fixture.keys().collect();
            let mut rows = vec![None; Joined::SIZE];
            for &(modality, token, at) in &expected_keys {
                assert!(rows[at].replace((modality, token)).is_none());
            }
            let plan = Capacity::new(maximum).unwrap().plan(length).unwrap();
            let prepared = BlockPlan::<Local, K>::new(plan).unwrap();
            let inputs = prepared.upload(device).await.unwrap();
            let local: Input =
                HostTensor::<bf16, m![{ Chips }, Local, Width]>::from_vec((0..4).flat_map(|_| {
                    let fixture = &fixture;
                    (0..Local::SIZE).flat_map(move |row| {
                        (0..Width::SIZE).map(move |_| {
                            bf16::from_bits(if fixture.modality(row).is_some() {
                                0x3f80
                            } else {
                                POISON
                            })
                        })
                    })
                }))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let source: Source =
                HostTensor::<bf16, m![{ Chips }, { Symbol<Joined> }, Width]>::from_vec(
                    (0..4).flat_map(|chip| {
                        rows.iter().flat_map(move |row| {
                            (0..Width::SIZE).map(move |column| match *row {
                                Some((modality, token)) => payload(chip, modality, token, column),
                                None => bf16::from_bits(POISON),
                            })
                        })
                    }),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let result = launch(
                consume,
                (
                    &mut *device,
                    &inputs,
                    norm,
                    tables,
                    &local,
                    &source,
                    &mut keys,
                ),
            )
            .await
            .unwrap();
            // The result's allocation tail is deliberately uninitialized: read only computed work.
            let bytes = result
                .into_buffer()
                .slice(.., ..fixture.work * 128 * 2)
                .unwrap()
                .to_host(&mut device.pdma)
                .await
                .unwrap();
            let activated = bf16::from_f32((1_f64 / (1. + (-1_f64).exp())) as f32).to_f32();
            for chip in 0..4 {
                for row in 0..fixture.work {
                    let expected = fixture.modality(row).map_or(0, |modality| {
                        bf16::from_f32(activated * stream_value(modality)).to_bits()
                    });
                    for column in 0..128 {
                        let at = ((chip * fixture.work + row) * 128 + column) * 2;
                        assert_eq!(
                            u16::from_le_bytes([bytes[at], bytes[at + 1]]),
                            expected,
                            "text={length} local chip={chip} row={row} column={column}"
                        );
                    }
                }
            }
            let packed = keys
                .to_host::<m![{ Chips }, { Symbol<flash::HeadPairs<Width>> }, Duo, K, Span, Head]>(
                    &mut device.pdma,
                )
                .await
                .unwrap()
                .into_vec();
            let capacity = K::SIZE * flash::Span::SIZE;
            for chip in 0..4 {
                for head in 0..2 {
                    for key in 0..capacity {
                        let source = expected_keys.get(key);
                        for column in 0..128 {
                            let expected = source.map_or(0, |&(modality, token, _)| {
                                payload(chip, modality, token, head * 128 + column).to_bits()
                            });
                            let at = ((chip * 2 + head) * capacity + key) * 128 + column;
                            assert_eq!(
                                packed[at].to_bits(),
                                expected,
                                "text={length} key chip={chip} head={head} key={key} column={column}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn prepared_request_metadata_drives_all_three_consumers() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let weight = HostTensor::<bf16, m![Width]>::from_vec(vec![bf16::from_f32(1.); Width::SIZE])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let norm = Norm::new(Weight::new(weight));
        // Scale -1 makes the norm output exactly the shift. Select a different up
        // operand for each stream so an incorrect modulation table row is observable.
        let shift = HostTensor::<bf16, m![Group, Width]>::from_vec(
            [4., 1., 8., 8., 8., 2.].into_iter().flat_map(|up| {
                (0..Width::SIZE).map(move |lane| bf16::from_f32(if lane < 128 { 1. } else { up }))
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let scale = HostTensor::<bf16, m![Group, Width]>::from_vec(vec![
            bf16::from_f32(-1.);
            Group::SIZE * Width::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let tables: Modulation = (shift, scale);
        run::<Twenty>(&mut device, &norm, &tables, 2048, &[77, 2048, 129, 77]).await;
        run::<Nineteen>(&mut device, &norm, &tables, 1202, &[1202]).await;
    }
}
