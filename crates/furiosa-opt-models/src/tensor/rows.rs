//! Typed views of the rows a device tensor stores.

use super::bounds::Bounds;
use super::{DeviceBuffer, Dtype, Tensor, share};
use crate::Error;
use furiosa_opt_std::prelude::*;
use std::{marker::PhantomData, ops::Range, sync::Arc};

/// Device rows of `Row`-mapped `D` elements stored one after another, as many as run time gives:
/// a request's tokens, or the rows a call returns.
pub(crate) struct Rows<D, Row> {
    /// Exactly the rows' bytes.
    buffer: HbmBuffer,
    row: PhantomData<fn() -> (D, Row)>,
}

impl<D, Row> Clone for Rows<D, Row> {
    fn clone(&self) -> Self {
        Self {
            buffer: share(&self.buffer),
            row: PhantomData,
        }
    }
}

impl<D: Scalar, Row: M> Rows<D, Row> {
    /// Bytes of one row.
    pub(crate) fn bytes() -> usize {
        D::size_in_bytes_from_length(Row::SIZE)
    }

    /// Rows `rows` of the rows stored from the start of `buffer`, sharing storage; a reversed
    /// range, or one past the buffer, is invalid input.
    pub(crate) fn new(buffer: &HbmBuffer, rows: Range<usize>) -> Result<Self, Error> {
        let invalid = |message: &str| Error::InvalidInput(message.into());
        if rows.start > rows.end {
            return Err(invalid("rows end before they start"));
        }
        let end = (rows.end.checked_mul(Self::bytes()))
            .filter(|&end| end <= buffer.size())
            .ok_or_else(|| invalid("rows exceed device storage"))?;
        Ok(Self {
            buffer: buffer.alias(rows.start * Self::bytes()..end)?,
            row: PhantomData,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.buffer.size() / Self::bytes()
    }

    pub(crate) fn buffer(&self) -> &HbmBuffer {
        &self.buffer
    }

    pub(crate) fn into_buffer(self) -> HbmBuffer {
        self.buffer
    }

    /// The rows as a tensor of `D`'s dtype on the chips `Chip`; refuses a scalar no dtype stores.
    pub(crate) fn into_tensor<Chip: M>(self) -> Result<Tensor, Error> {
        let count = self.len();
        let shape = match Row::SIZE {
            1 => vec![count],
            width => vec![count, width],
        };
        let element = DeviceBuffer::axis(0, count).pair(Row::to_value());
        let buffer = DeviceBuffer {
            buffer: self.buffer,
            mapping: Arc::new((Chip::to_value(), element)),
            bounds: Bounds::default(),
            whole: None,
        };
        Tensor::mapped(buffer, shape, Dtype::of::<D>()?)
    }

    /// The rows of a two-dimensional `tensor`, refused unless each is of the width `Row` maps.
    pub(crate) fn of(tensor: &Tensor) -> Result<Self, Error> {
        match tensor.shape() {
            &[count, width] if width == Row::SIZE => Self::new(tensor.buffer(), 0..count),
            shape => Err(Error::InvalidInput(format!(
                "a tensor of shape {shape:?} does not hold rows of {} values",
                Row::SIZE
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;

    axes![Width = 4];

    /// Rows view the storage they lie in: a range ending at its end is accepted; one past it, one
    /// whose bytes overflow and a reversed one are refused as invalid input.
    #[test]
    fn refuses_rows_past_their_storage() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let bytes = 4 * Rows::<i32, m![1]>::bytes();
        let buffer = HbmBuffer::alloc(&device, bytes)?;
        assert_eq!(Rows::<i32, m![1]>::new(&buffer, 1..4)?.len(), 3);
        for (rows, reason) in [
            (2..5, "rows exceed device storage"),
            (0..usize::MAX, "rows exceed device storage"),
            (Range { start: 3, end: 2 }, "rows end before they start"),
        ] {
            let error = Rows::<i32, m![1]>::new(&buffer, rows.clone())
                .err()
                .unwrap();
            assert!(
                matches!(&error, Error::InvalidInput(found) if found == reason),
                "{rows:?}: {error}"
            );
        }
        Ok(())
    }

    /// A tensor of rows has an axis of them and one of each row's elements, which `Row` maps; rows
    /// of one element have the first alone.
    #[test]
    fn maps_rows_of_a_tensor() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let buffer = HbmBuffer::alloc(&device, 32)?;
        let wide = Rows::<i32, m![Width]>::new(&buffer, 0..2)?.into_tensor::<m![1]>()?;
        assert_eq!((wide.shape(), wide.dtype()), (&[2, 4][..], Dtype::I32));
        let element = DeviceBuffer::axis(0, 2).pair(<m![Width]>::to_value());
        assert_eq!(wide.mapping(), (&Mapping::identity(), &element));
        let single = Rows::<i32, m![1]>::new(&buffer, 0..3)?.into_tensor::<m![1]>()?;
        assert_eq!(single.shape(), [3]);
        assert_eq!(
            single.mapping(),
            (&Mapping::identity(), &DeviceBuffer::axis(0, 3))
        );
        Ok(())
    }
}
