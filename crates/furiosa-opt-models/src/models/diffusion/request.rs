//! What the denoising steps of one prompt share: a [`Prompt`] packs it on the host alone, and a
//! [`Request`] holds it on the chips.

use super::packing::{
    AudioRows, Capacity, DEFAULT_MAX_TEXT, JointRows, Packing, TextRows, VideoRows,
    positions::Positions,
};
use super::{condition, occupied};
use crate::{Error, Tensor};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    RowInputs, RowLayout,
    block::{
        self,
        mapping::{
            self, Chip, ChipAxis, Head, JoinedCap, KeySpan, KeySpans, LocalCap, ModRows, Ones, Row,
            RowTile, Time, TimeFeatures,
        },
    },
    denoiser::Denoiser,
    embeddings::{Chips, Width},
};
use furiosa_opt_kernels::tensor::{memory::Dram, scalar::Index};
use furiosa_opt_std::prelude::*;
use std::sync::{Mutex, PoisonError};
use tokio::sync::OnceCell;

/// One prompt packed on the host: what every launch of its request reads, all derived from its
/// `packing`, and its encoded rows.
pub(crate) struct Prompt {
    packing: Packing,
    rows: RowLayout<JointRows, TextRows, AudioRows, VideoRows>,
    positions: Positions,
    condition: Tensor,
}

impl Prompt {
    /// Packs the metadata of `packing`, whose rows lie at `positions` that rotate by `theta`; refuses
    /// one the compiled rows do not hold before any device memory is allocated.
    pub(super) fn new(
        packing: Packing,
        positions: &[[f64; 3]],
        theta: f32,
        condition: Tensor,
    ) -> Result<Self, Error> {
        Ok(Self {
            packing,
            rows: Self::layout(packing)?,
            positions: Positions::new(packing, positions, theta)?,
            condition,
        })
    }

    /// Copies the metadata to `device`, which refines the prompt's rows when a step first reads
    /// them.
    pub(crate) async fn to_device(&self, device: &mut Device) -> Result<Request, Error> {
        let rotation = self.positions.low().iter();
        let rotation: Vec<_> = rotation.map(|v| bf16::from_bits(v.to_bits())).collect();
        Ok(Request {
            packing: self.packing,
            rows: Rows::upload(device, &self.rows).await?,
            joint: Self::upload(device, &self.packing, &rotation).await?,
            condition: Mutex::new(Some(self.condition.clone())),
            text: OnceCell::new(),
        })
    }

    /// The longest prompt's packing, refused unless the compiled rows hold it.
    pub(super) fn longest() -> Result<Packing, Error> {
        let capacity = Capacity::default();
        let packing = capacity.pack(capacity.max_text())?;
        Self::layout::<JointRows, TextRows, AudioRows, VideoRows>(packing)?;
        Ok(packing)
    }

    /// The row transfers of `packing`, refused unless the compiled local rows `R` and modality rows hold
    /// them.
    fn layout<R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
        packing: Packing,
    ) -> Result<RowLayout<R, T, A, V>, Error> {
        if packing.capacity().max_text() > DEFAULT_MAX_TEXT {
            return Err(Error::Unsupported {
                name: "text capacity".into(),
                reason: format!(
                    "joint execution supports maximum text capacity {DEFAULT_MAX_TEXT}"
                ),
            });
        }
        packing.capacity().check_rows::<R>()?;
        packing.row_layout()
    }

    /// What the joint blocks read of a request, from its `packing` and `rotation`, 64 cosines then 64 sines a
    /// joined row.
    async fn upload(
        device: &mut Device,
        packing: &Packing,
        rotation: &[bf16],
    ) -> Result<block::Request, Error> {
        let (local_rows, text_rows) = (packing.work_rows(), packing.text_rows());
        let joined = CHIPS * local_rows;
        assert!(
            local_rows.is_multiple_of(RowTile::SIZE)
                && (2 * RowTile::SIZE..=LocalCap::SIZE).contains(&local_rows)
                && text_rows.is_multiple_of(Row::SIZE)
                && rotation.len() >= joined * HEAD,
            "the blocks take whole row tiles, whole text groups, and one angle row a joined row"
        );
        let token = |chip, row| {
            if packing.token(chip, row).is_some() {
                ONE
            } else {
                ZERO
            }
        };
        let keep: Vec<bf16> = (0..CHIPS * LocalCap::SIZE)
            .flat_map(|at| [token(at / LocalCap::SIZE, at % LocalCap::SIZE); Ones::SIZE])
            .collect();
        let visible: Vec<bf16> = (0..KeySpans::SIZE * KeySpan::SIZE * Ones::SIZE)
            .map(|at| {
                let block = KeySpan::SIZE / 32;
                let span = at / (KeySpan::SIZE * Ones::SIZE);
                let (slice, key) = (at / (block * Ones::SIZE) % 32, at % block);
                let row = span * KeySpan::SIZE + slice * block + key;
                if row < joined {
                    token(row / local_rows, row % local_rows)
                } else {
                    ZERO
                }
            })
            .collect();
        let table = |half: usize, fill: bf16| -> Vec<bf16> {
            let mut table = Vec::with_capacity(JoinedCap::SIZE * HEAD / 2);
            for row in rotation.chunks_exact(HEAD).take(joined) {
                table.extend_from_slice(&row[half * HEAD / 2..][..HEAD / 2]);
            }
            table.resize(JoinedCap::SIZE * HEAD / 2, fill);
            table
        };
        let mut bias = vec![ZERO; ModRows::SIZE * Time::SIZE];
        for lane in bias.iter_mut().skip(TIME).step_by(Time::SIZE) {
            *lane = ONE;
        }
        Ok(block::Request {
            cos: Self::replicate(device, &table(0, ONE)).await?,
            sin: Self::replicate(device, &table(1, ZERO)).await?,
            visible: Self::replicate(device, &visible).await?,
            keep: Self::place(device, keep).await?,
            time: Self::replicate(device, &bias).await?,
            text_groups: Self::replicate(device, &[(text_rows / Row::SIZE) as i32]).await?,
            local_rows: Self::replicate(device, &[local_rows as i32]).await?,
            joined_rows: Self::replicate(device, &[joined as i32]).await?,
        })
    }

    async fn place<D: MaterializableScalar, E: M>(
        device: &mut Device,
        data: Vec<D>,
    ) -> Result<HbmTensor<D, Chip, E>, Error> {
        Ok(HostTensor::<D, Pair<Chip, E>>::from_vec(data)
            .to_hbm(&mut device.pdma)
            .await?)
    }

    /// The same image on every chip.
    async fn replicate<D: MaterializableScalar, E: M>(
        device: &mut Device,
        image: &[D],
    ) -> Result<HbmTensor<D, Chip, E>, Error> {
        Self::place(device, image.repeat(CHIPS)).await
    }
}

/// One prompt placed on the chips, which every denoising step of its request reads.
pub(crate) struct Request {
    packing: Packing,
    rows: Rows,
    joint: block::Request,
    /// The encoded rows, released once they are refined: a step's memory does not count them.
    condition: Mutex<Option<Tensor>>,
    text: OnceCell<Text>,
}

impl Request {
    pub(super) fn packing(&self) -> Packing {
        self.packing
    }

    /// The rows each modality takes in the joint rows.
    pub(super) fn rows(&self) -> &Rows {
        &self.rows
    }

    /// What the joint blocks read of the request.
    pub(super) fn joint(&self) -> &block::Request {
        &self.joint
    }

    /// The prompt's rows, which `parameters` refine on the first call.
    pub(super) async fn text(
        &self,
        parameters: &Denoiser<Dram>,
        device: &mut Device,
    ) -> Result<&Text, Error> {
        let held = || {
            self.condition
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        let refine = || async move {
            let condition =
                (held().clone()).expect("a request holds its encoded rows until they are refined");
            let text = condition::refine(parameters, device, self.packing, &condition).await?;
            *held() = None;
            Ok::<_, Error>(text)
        };
        self.text.get_or_try_init(refine).await
    }

    /// Bytes a chip gives up for one request.
    pub(super) fn bytes(device: &Device) -> usize {
        let metadata = Self::metadata_bytes(device);
        metadata + occupied(device, [Text::size()])
    }

    fn metadata_bytes(device: &Device) -> usize {
        let tables = [
            mapping::Rotation::size(),
            mapping::Rotation::size(),
            mapping::Visible::size(),
            mapping::Keep::size(),
            block::TimeHbm::size(),
        ];
        let counts = [Index::<Chips>::size(); COUNTS];
        occupied(device, tables.into_iter().chain(counts))
    }
}

pub(super) type Rows = RowInputs<JointRows, TextRows, AudioRows, VideoRows, Chips>;
/// Refined text rows of each chip.
pub(super) type Text = HbmTensor<bf16, Chips, m![TextRows, Width]>;

/// Counts a request uploads one by one: 10 of rows and 3 of the joint blocks.
const COUNTS: usize = 13;

const CHIPS: usize = ChipAxis::SIZE;
const HEAD: usize = Head::SIZE;
const TIME: usize = TimeFeatures::SIZE;
const ZERO: bf16 = bf16::from_bits(0);
const ONE: bf16 = bf16::from_bits(0x3f80);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Condition;
    use furiosa_opt_kernels::tensor::live::Rows;

    /// The bytes reserved for a request's metadata are those its placement takes.
    #[tokio::test]
    async fn reserves_placement_bytes() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let packing = Prompt::longest()?;
        let positions = vec![[0.0; 3]; packing.key_count()];
        let shape = vec![packing.text_tokens(), Condition::SIZE];
        let condition = Tensor::<crate::device::Dram>::empty(&device, shape, Dtype::Bf16)?;
        let prompt = Prompt::new(packing, &positions, 10_000.0, condition)?;
        let before = device.memory().usage().available;
        let request = prompt.to_device(&mut device).await?;
        let taken = before - device.memory().usage().available;
        assert_eq!(taken, Request::metadata_bytes(&device));
        drop(request);
        Ok(())
    }

    /// A packing whose capacity differs from the compiled rows is refused.
    #[test]
    fn refuses_a_capacity_the_rows_are_not_compiled_for() {
        let source = Capacity::default().pack(77).unwrap();
        assert!(matches!(
            Prompt::layout::<Rows<9984>, Rows<128>, Rows<112>, Rows<9328>>(source),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A text capacity past the compiled maximum is refused as unsupported.
    #[test]
    fn refuses_text_past_the_compiled_maximum() {
        let source = Capacity::new(DEFAULT_MAX_TEXT + 1)
            .unwrap()
            .pack(1)
            .unwrap();
        let error = Prompt::layout::<Rows<10496>, Rows<128>, Rows<112>, Rows<9328>>(source)
            .err()
            .unwrap();
        assert!(matches!(error, Error::Unsupported { .. }));
        assert!(error.to_string().contains("maximum text capacity 2048"));
    }
}
