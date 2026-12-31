//! The copies of one tensor between host and device memory.

use super::{Device, Submitted, Tensor};
use crate::Error;
use furiosa_opt_models::{self as models, Dtype};
use furiosa_opt_std::prelude;
use pyo3::prelude::*;
use std::sync::Arc;

impl Tensor {
    /// `stored` copied into host memory a transfer reads.
    pub(super) fn stage(
        stored: &models::Tensor<models::host::Storage>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let host = py.detach(|| stored.to_host()).map_err(Error::from)?;
        Ok(Self::from_host(host))
    }

    pub(super) fn submit_to_device(
        &self,
        py: Python<'_>,
        device: &Device,
        target: &models::Tensor,
    ) -> PyResult<Submitted> {
        let (source, shape, dtype) = self.as_host()?;
        Self::alike(target, shape, dtype)?;
        if source.len() == 0 {
            return Ok(Submitted::ended());
        }
        let (memory, mut target) = (Arc::clone(&source.memory), target.clone());
        let bytes = source.bytes.clone();
        let copy = device.transfer(py, async move |device| {
            let memory = memory.lend()?;
            let host = memory.slice(bytes)?;
            let copy = models::ToDevice::from_slice(host, shape, dtype, device);
            Ok::<_, Error>(copy.output(&mut target).submit())
        })?;
        Submitted::on(py, copy, [source])
    }

    pub(super) fn submit_to_host(
        py: Python<'_>,
        device: &Device,
        source: &models::Tensor,
        target: &Tensor,
    ) -> PyResult<Submitted> {
        let (host, shape, dtype) = target.as_host()?;
        Self::alike(source, shape, dtype)?;
        if host.len() == 0 {
            return Ok(Submitted::ended());
        }
        let memory = Arc::clone(&host.memory);
        let bytes = host.bytes.clone();
        let copy = device.transfer(py, async move |device| {
            let mut memory = memory.lend()?;
            let host = memory.slice_mut(bytes)?;
            Ok::<_, Error>(source.to_host(device).output(host).submit())
        })?;
        Submitted::on(py, copy, [host])
    }

    /// Refuses `placed` unless it has the shape and dtype of the host values a copy moves.
    fn alike(placed: &models::Tensor, shape: &[usize], dtype: Dtype) -> Result<(), Error> {
        if placed.shape() != shape || placed.dtype() != dtype {
            let refused = "the host and device tensors differ in shape or dtype";
            return Err(prelude::Error::Invalid(refused).into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::run_on_device;

    /// A copy of unequal lengths raises `ValueError` and leaves the tensor unchanged.
    #[test]
    fn refuses_transfers_of_unequal_length() {
        run_on_device(
            c"
placed = engine.Tensor.empty([4], 'int32', device=device)
short = engine.Tensor([1, 2])
shape = 'invalid request: the host and device tensors differ in shape or dtype'
length = 'invalid request: the host bytes do not match the memory on its chips'
for transfer, reason in (
    (lambda: short.to_device(device, placed), shape),
    (lambda: placed.to_host(device, short), shape),
    (lambda: device.to_device([(short, placed)]), length),
    (lambda: device.to_host([(placed, short)]), length),
):
    try:
        transfer()
    except ValueError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError('a transfer between unequal lengths must be refused')
assert short.numpy().tolist() == [1, 2]
",
        );
    }

    /// A tensor keeps its values through all three memories; a wrong operand raises `TypeError`.
    #[test]
    fn moves_through_each_memory() {
        run_on_device(
            c"
stored = engine.Tensor.from_bytes('uint8', [2], b'ab')
host = stored.to_host()
placed = host.to_device(device)
assert stored.to_device(device).to_host(device).numpy().tolist() == [97, 98]
assert placed.to_host(device).numpy().tolist() == [97, 98]
assert bytes(stored.detach()) == bytes(stored) == bytes(host) == b'ab'
assert stored.nbytes == host.nbytes == placed.nbytes == 2
assert host.is_pinned is True
assert engine.Tensor.empty([2], 'uint8', pinned=False).is_pinned is False
try:
    engine.Tensor.empty([2], 'uint8', device=device, pinned=False)
except ValueError as error:
    assert str(error) == 'pinned applies only to host memory', error
else:
    raise AssertionError('pinned=False with a device must be refused')
back = placed.to_host(device)
for moved in (host, placed, back):
    moved.wait()
    assert moved.done() is True
for call, reason in (
    (lambda: stored.to_host(device), 'tensor is in host memory; pass no device'),
    (lambda: stored.to_host(out=host), 'tensor is in host.Storage; to_host() takes no out'),
    (lambda: host.to_host(), 'tensor is already in host.Dram'),
    (lambda: placed.to_host(), 'tensor is in device.Dram; pass its device'),
    (lambda: placed.to_device(device), 'tensor is already in device.Dram'),
    (lambda: host.detach(), 'expected a Tensor[host.Storage]'),
    (lambda: stored.wait(), 'tensor is in host.Storage; no transfer uses it'),
    (lambda: stored.done(), 'tensor is in host.Storage; no transfer uses it'),
    (lambda: stored[:1], 'expected a Tensor[host.Dram] or a Tensor[device.Dram]'),
    (lambda: placed.is_pinned, 'expected a Tensor[host.Dram]'),
    (lambda: host.mapping, 'expected a Tensor[device.Dram]'),
    (lambda: stored.mapping, 'expected a Tensor[device.Dram]'),
    (lambda: device.to_device([(stored, placed)]), 'expected a Tensor[host.Dram]'),
    (lambda: device.copy([(placed, host)]), 'expected a Tensor[device.Dram]'),
):
    try:
        call()
    except TypeError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(reason)
",
        );
    }
}
