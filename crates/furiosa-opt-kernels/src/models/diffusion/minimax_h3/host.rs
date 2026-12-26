//! Fallible host storage shared by H3 request preparation and media adapters.

use crate::Error;
use std::{io, mem::size_of};

/// Fill host storage, returning invalid-input errors for unrepresentable byte sizes and
/// out-of-memory errors when its exact reservation fails.
pub fn filled<T: Clone>(count: usize, value: T) -> io::Result<Vec<T>> {
    try_filled(count, value).map_err(Error::into_io)
}

pub(super) fn try_filled<T: Clone>(count: usize, value: T) -> Result<Vec<T>, Error> {
    let bytes = count
        .checked_mul(size_of::<T>())
        .ok_or_else(|| Error::invalid("host buffer byte count overflows usize"))?;
    if bytes > isize::MAX as usize {
        return Err(Error::invalid("host buffer exceeds isize::MAX bytes"));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(Error::OutOfMemory)?;
    values.resize(count, value);
    Ok(values)
}
