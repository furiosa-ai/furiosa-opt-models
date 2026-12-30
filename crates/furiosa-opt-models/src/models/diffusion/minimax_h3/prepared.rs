//! One H3 request's host metadata, checked against the compiled rows before its first upload.

use super::joint;
use super::packing::{DEFAULT_MAX_TEXT, Packing};
use super::positions::Positions;
use crate::Error;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{RowLayout, block};
use furiosa_opt_std::prelude::*;
use std::fmt;

/// What every launch of one request reads derives from its `packing`, so no two launches can mix
/// requests: the row transfers of the stages around the blocks, and the blocks' angles and masks.
pub(super) struct Prepared<R, T, A, V> {
    packing: Packing,
    rows: RowLayout<R, T, A, V>,
    positions: Positions,
}

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName> fmt::Debug for Prepared<R, T, A, V> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Prepared")
            .field("packing", &self.packing)
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName> Prepared<R, T, A, V> {
    /// Checks the rows and positions of `packing` against the compiled local rows `R` and modality
    /// rows, before any device storage is allocated.
    pub(super) fn new(packing: Packing, positions: &[[f64; 3]], theta: f32) -> Result<Self, Error> {
        let rows = Self::layout(packing)?;
        let positions = Positions::new(packing, positions, theta)?;
        Ok(Self {
            packing,
            rows,
            positions,
        })
    }

    /// The row transfers of `packing`, which the compiled rows must hold.
    pub(super) fn layout(packing: Packing) -> Result<RowLayout<R, T, A, V>, Error> {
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

    pub(super) fn packing(&self) -> Packing {
        self.packing
    }

    pub(super) fn rows(&self) -> &RowLayout<R, T, A, V> {
        &self.rows
    }

    /// Uploads the checked rows, angles and visibility of the joint blocks.
    pub(super) async fn upload_joint(&self, device: &mut Device) -> Result<block::Request, Error> {
        let rotation = self.positions.low().iter();
        let rotation: Vec<_> = rotation.map(|v| bf16::from_bits(v.to_bits())).collect();
        joint::upload(device, &self.packing, &rotation).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::minimax_h3::packing::Capacity;
    use furiosa_opt_kernels::tensor::live::Rows;

    type Layout<R> = Prepared<R, Rows<128>, Rows<112>, Rows<9328>>;

    /// A packing whose capacity differs from the compiled rows is refused.
    #[test]
    fn refuses_a_capacity_the_rows_are_not_compiled_for() {
        let source = Capacity::default().pack(77).unwrap();
        assert!(matches!(
            Layout::<Rows<9984>>::layout(source),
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
        let error = Layout::<Rows<10496>>::layout(source).err().unwrap();
        assert!(matches!(error, Error::Unsupported { .. }));
        assert!(error.to_string().contains("maximum text capacity 2048"));
    }
}
