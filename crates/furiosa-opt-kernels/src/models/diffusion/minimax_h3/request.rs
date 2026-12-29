//! Bind the numerical consumers' work to one checked H3 request before uploading metadata.

use super::embeddings::Chips;
use super::joint;
use super::packing::{
    Capacity, DEFAULT_MAX_TEXT, FIRST_TRANSFER, LAST_TRANSFER, PARTS, Packing, ROW_BLOCK,
};
use super::positions::Positions;
use crate::Error;
use crate::ops::functional::attention::flash;
use crate::ops::functional::attention::packed::{RowInputs, RowLayout};
use crate::ops::functional::linear::collective::Pieces;
use crate::ops::functional::rotary::Rotation;
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, ExtentRange, FixedPrefix, PrefixInputs};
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

    fn check(&self, packing: Packing) -> Result<(), Error> {
        if packing.capacity() != self.capacity {
            return Err(Error::invalid("packing differs from the pipeline capacity"));
        }
        Ok(())
    }

    /// Check the largest request geometry before the engine places any weights.
    pub fn check_maximum<T: AxisName, A: AxisName, V: AxisName>(&self) -> Result<Packing, Error> {
        let packing = self.capacity.pack(self.capacity.max_text())?;
        BlockSpans::<R, K>::from_checked(packing)?;
        packing.row_layout::<R, T, A, V>()?;
        Ok(packing)
    }
}

/// Host checks finish before the first transfer. Every numerical reader derives from `packing`;
/// callers cannot mix another request's row transfers, modulation spans or packed-key order.
pub struct Prepared<R, K, T, A, V> {
    blocks: BlockSpans<R, K>,
    rows: RowLayout<R, T, A, V>,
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
    /// Return the one packing shared by all prepared numerical inputs.
    pub fn packing(&self) -> Packing {
        self.blocks.packing()
    }

    /// Check joint geometry and positions from the caller's validated packing before
    /// allocating any device storage.
    pub fn new(
        envelope: &Envelope<R, K>,
        packing: Packing,
        positions: &[[f64; 3]],
        theta: f32,
    ) -> Result<Self, Error> {
        envelope.check(packing)?;
        let blocks = BlockSpans::from_checked(packing)?;
        let rows = packing.row_layout()?;
        let positions = Positions::new(packing, positions, theta)?;
        Ok(Self {
            blocks,
            rows,
            positions,
        })
    }

    pub fn blocks(&self) -> &BlockSpans<R, K> {
        &self.blocks
    }

    pub fn rows(&self) -> &RowLayout<R, T, A, V> {
        &self.rows
    }

    /// Upload the same checked rows, angles and visibility for the joint blocks.
    pub async fn upload_joint(&self, device: &mut Device) -> Result<joint::Request, Error> {
        let rotation = self.positions.low().iter();
        let rotation: Vec<_> = rotation.map(|v| bf16::from_bits(v.to_bits())).collect();
        Ok(joint::Request::upload(device, &self.packing(), &rotation).await?)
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
/// Modulation, projection and K/V layouts all derive from the same [`Packing`]. Construction checks
/// the compiled capacities and every transport field before the first upload. This describes
/// addresses and initialized work; positions, visibility, hidden tensors and weights are separate.
pub struct BlockSpans<R, K> {
    packing: Packing,
    prefix: WorkPrefix<R>,
    keys: PhantomData<fn() -> K>,
}

impl<R: AxisName, K: AxisName> fmt::Debug for BlockSpans<R, K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlockSpans")
            .field("packing", &self.packing)
            .field("prefix", &self.prefix)
            .finish()
    }
}

impl<R: AxisName, K: AxisName> BlockSpans<R, K> {
    pub fn new(packing: Packing) -> Result<Self, Error> {
        Envelope::<R, K>::new(packing.capacity())?;
        Self::from_checked(packing)
    }

    fn from_checked(packing: Packing) -> Result<Self, Error> {
        let prefix = Prefix::try_over(packing.work_rows())
            .ok_or_else(|| Error::invalid("work must consist of whole projection blocks"))?;
        let prefix = FixedPrefix::new(prefix)?;
        Ok(Self {
            packing,
            prefix,
            keys: PhantomData,
        })
    }

    pub fn packing(&self) -> Packing {
        self.packing
    }

    pub fn prefix(&self) -> &Prefix<R> {
        self.prefix.prefix()
    }

    /// Upload outside the repeated block loop. Keep the returned owner through every launch
    /// borrowing it. A failed upload drops only this preparation's completed partial inputs.
    pub async fn upload(&self, device: &mut Device) -> Result<BlockInputs<R, K>, Error> {
        let blocks = PrefixInputs::upload(device, &self.prefix).await?;
        Ok(BlockInputs {
            blocks,
            keys: PhantomData,
        })
    }
}

/// Immutable numerical transport. A request's flight guard retains this complete owner rather
/// than only aliases of individual readers; the entry decodes block and row layouts once.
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
/// through [`BlockSpans::upload`], and consumers receive shared readers.
#[derive(DeviceSend)]
pub struct BlockInputs<R, K> {
    blocks: PrefixInputs<R, Transfers, Rows<ROW_BLOCK>, Chips>,
    keys: PhantomData<K>,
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
    pub fn read(&self) -> BlockCall<R, K> {
        BlockCall {
            prefix: self.blocks.read(),
            keys: PhantomData,
        }
    }
}

/// Local decoded readers, shared by the block's cache operations.
pub struct BlockCall<R, K> {
    prefix: WorkPrefix<R>,
    keys: PhantomData<fn() -> K>,
}

impl<R: AxisName, K: AxisName> fmt::Debug for BlockCall<R, K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlockCall")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

impl<R: AxisName, K: AxisName> BlockCall<R, K> {
    pub fn prefix(&self) -> &Prefix<R> {
        self.prefix.prefix()
    }
}

/// A block's local initialized work, within the compiled gather allocation.
pub type Prefix<R> = BlockPrefix<(), R, Rows<ROW_BLOCK>>;

/// Whole-transfer work extents inside the Live envelope, derived from the modality geometry.
pub(crate) type Transfers = ExtentRange<Rows<FIRST_TRANSFER>, Rows<LAST_TRANSFER>, Rows<ROW_BLOCK>>;

type WorkPrefix<R> = FixedPrefix<(), R, Transfers, Rows<ROW_BLOCK>>;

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
            let source = Capacity::default().pack(tokens).unwrap();
            let prepared = BlockSpans::<Local, Twenty>::new(source).unwrap();
            let rows = RequestRows::new(tokens);
            assert_eq!(prepared.prefix().rows(), rows.work);
        }
    }

    #[test]
    fn preparation_refuses_capacity_mismatches_before_any_device_is_opened() {
        let source = Capacity::default().pack(77).unwrap();
        assert!(matches!(
            BlockSpans::<Rows<9984>, Twenty>::new(source),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            BlockSpans::<Local, Nineteen>::new(source),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn joint_preparation_refuses_uncompiled_text_capacities() {
        let source = Capacity::new(DEFAULT_MAX_TEXT + 1)
            .unwrap()
            .pack(1)
            .unwrap();
        let error = BlockSpans::<Local, Twenty>::new(source).err().unwrap();
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(error.to_string().contains("maximum text capacity 2048"));
    }
}
