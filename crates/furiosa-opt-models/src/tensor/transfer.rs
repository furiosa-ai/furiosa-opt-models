//! Copies of tensors between a host and a device: one tensor's values as [`Prepared`] work, or the
//! bytes of many on every chip in one batch.

use std::future;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use furiosa_opt_std::prelude::{self, Device, HostBuffer, HostBufferSlice, HostBufferSliceMut};
use furiosa_opt_std::runtime::{IntoOutput, Prepared, Returned, Submitted, Work};

use super::{DeviceBuffer, Dtype, Tensor, device, host};
use crate::Error;

/// A started copy, which borrows nothing.
pub(crate) type Running<T> = Pin<Box<dyn Future<Output = Result<T, prelude::Error>> + Send>>;

/// The host bytes a copy to a device reads: a caller's, or a page-locked copy it owns.
enum Bytes<'a> {
    Slice(HostBufferSlice<'a>),
    Owned(Result<HostBuffer, prelude::Error>),
}

/// A copy of host values to every chip of a device, as a [`Prepared`] holds it: into a new tensor,
/// or into `output` once [`Prepared::output`] names it.
pub struct ToDevice<'a, Output = Returned> {
    source: Bytes<'a>,
    shape: &'a [usize],
    dtype: Dtype,
    device: &'a mut Device,
    output: Output,
}

impl<'a> ToDevice<'a> {
    /// Prepares a copy of `bytes`, exactly `shape` of `dtype`, from page-locked memory of its own.
    pub(super) fn from_bytes(
        bytes: &[u8],
        shape: &'a [usize],
        dtype: Dtype,
        device: &'a mut Device,
    ) -> Prepared<Self> {
        Prepared::new(Self {
            source: Bytes::Owned(HostBuffer::copy(bytes)),
            shape,
            dtype,
            device,
            output: Returned,
        })
    }

    /// Prepares a copy of `source`, the row-major `shape` elements of `dtype`, to `device`; it fails
    /// if they do not fill `source`.
    pub fn from_slice(
        source: HostBufferSlice<'a>,
        shape: &'a [usize],
        dtype: Dtype,
        device: &'a mut Device,
    ) -> Prepared<Self> {
        Prepared::new(Self {
            source: Bytes::Slice(source),
            shape,
            dtype,
            device,
            output: Returned,
        })
    }

    /// Starts a copy of the values `source` holds to every chip of `target`, or to each chip its run.
    fn submit_to(
        device: &mut Device,
        source: Bytes<'_>,
        target: &mut Tensor,
    ) -> Result<Running<()>, prelude::Error> {
        let owned;
        let source = match source {
            Bytes::Slice(source) => source,
            Bytes::Owned(buffer) => {
                owned = buffer?;
                HostBufferSlice::from(&owned)
            }
        };
        let end = target.end_of(&source);
        if target.buffer().size() == 0 {
            return match source.bytes()?.is_empty() {
                true => Ok(Box::pin(future::ready(Ok(())))),
                false => Err(prelude::Error::Invalid("the tensor holds no elements")),
            };
        }
        let chips = usize::from(device.topology().chips);
        let shards = target.buffer.shards();
        if shards > 1 && shards != chips {
            return Err(prelude::Error::Invalid(
                "sharded tensor chip count does not match device",
            ));
        }
        let buffer = &mut target.buffer.buffer;
        let copy: Running<()> = if chips == 1 || shards == chips {
            Box::pin(device.pdma.to_hbm([(source, buffer)]).submit())
        } else {
            let copies = HostBuffer::copy(&source.bytes()?.repeat(chips))?;
            let pairs = [(HostBufferSlice::from(&copies), buffer)];
            Box::pin(device.pdma.to_hbm(pairs).submit())
        };
        let copy = accepted(copy)?;
        target.set_end(end);
        Ok(copy)
    }
}

impl Work for ToDevice<'_> {
    type Output = Tensor<device::Dram>;
    type Future = Running<Self::Output>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            shape,
            dtype,
            device,
            output: Returned,
        } = self;
        let copy = (|| {
            let size = dtype
                .nbytes(shape)
                .map_err(|_| prelude::Error::Invalid("the tensor's size overflows"))?;
            let mut target = Tensor::<device::Dram> {
                buffer: DeviceBuffer::replicated(DeviceBuffer::alloc(device, size)?, device, shape),
                shape: shape.to_vec(),
                dtype,
            };
            let copy = ToDevice::submit_to(device, source, &mut target)?;
            Ok::<_, prelude::Error>((copy, target))
        })();
        Submitted::new(Box::pin(async move {
            let (copy, target) = copy?;
            copy.await?;
            Ok(target)
        }))
    }
}

impl Work for ToDevice<'_, &mut Tensor<device::Dram>> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            shape,
            dtype,
            device,
            output,
        } = self;
        let copy = output
            .check_alike(shape, dtype)
            .and_then(|()| ToDevice::submit_to(device, source, output));
        Submitted::new(Box::pin(async move { copy?.await }))
    }
}

/// A copy of a device tensor's values to host memory, as a [`Prepared`] holds it: into a new
/// tensor, or into `output` once [`Prepared::output`] names it.
pub struct ToHost<'a, Output = Returned> {
    source: &'a Tensor<device::Dram>,
    device: &'a mut Device,
    output: Output,
}

impl<'a> ToHost<'a> {
    pub(super) fn new(source: &'a Tensor, device: &'a mut Device) -> Prepared<Self> {
        Prepared::new(Self {
            source,
            device,
            output: Returned,
        })
    }

    /// Starts a copy of the values of `source` to `host`: the first chip's when every chip holds them,
    /// or each chip's run in turn.
    fn submit_to(
        device: &mut Device,
        source: &Tensor,
        host: HostBufferSliceMut<'_>,
    ) -> Result<Running<()>, prelude::Error> {
        if source.buffer().size() == 0 {
            return Ok(Box::pin(future::ready(Ok(()))));
        }
        let values = match source.buffer.shards() {
            1 => source.buffer().slice(0usize, ..)?,
            _ => source.buffer().slice(.., ..)?,
        };
        Ok(Box::pin(device.pdma.to_host([(values, host)]).submit()))
    }
}

impl Work for ToHost<'_> {
    type Output = Tensor<host::Dram>;
    type Future = Running<Self::Output>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            device,
            output: Returned,
        } = self;
        let copy = (|| {
            let shards = source.buffer.shards();
            let mut host = HostBuffer::zero(source.buffer().size() * shards)?;
            let copy = ToHost::submit_to(device, source, host.slice_mut(..)?)?;
            Ok::<_, prelude::Error>((copy, host))
        })();
        let (shape, dtype) = (source.shape.clone(), source.dtype);
        Submitted::new(Box::pin(async move {
            let (copy, host) = copy?;
            copy.await?;
            Ok(Tensor::<host::Dram> {
                buffer: Arc::new(host),
                shape,
                dtype,
            })
        }))
    }
}

impl Work for ToHost<'_, &mut Tensor<host::Dram>> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            device,
            output,
        } = self;
        let copy = source
            .check_alike(&output.shape, output.dtype)
            .and_then(|()| HostBufferSliceMut::try_from(output))
            .and_then(|host| ToHost::submit_to(device, source, host));
        Submitted::new(Box::pin(async move { copy?.await }))
    }
}

impl Work for ToHost<'_, HostBufferSliceMut<'_>> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let copy = ToHost::submit_to(self.device, self.source, self.output);
        Submitted::new(Box::pin(async move { copy?.await }))
    }
}

/// Fails if the target has another shape or dtype.
impl<'a, 'h> IntoOutput<&'h mut Tensor<device::Dram>> for ToDevice<'a> {
    type Write = ToDevice<'a, &'h mut Tensor<device::Dram>>;

    fn output(self, output: &'h mut Tensor<device::Dram>) -> Self::Write {
        let Self {
            source,
            shape,
            dtype,
            device,
            output: Returned,
        } = self;
        ToDevice {
            source,
            shape,
            dtype,
            device,
            output,
        }
    }
}

/// Fails if the target has another shape or dtype, or shares its host memory with another owner.
impl<'a, 'h> IntoOutput<&'h mut Tensor<host::Dram>> for ToHost<'a> {
    type Write = ToHost<'a, &'h mut Tensor<host::Dram>>;

    fn output(self, output: &'h mut Tensor<host::Dram>) -> Self::Write {
        ToHost {
            source: self.source,
            device: self.device,
            output,
        }
    }
}

/// Fails if the target is not as long as the tensor's values.
impl<'a, 'h> IntoOutput<HostBufferSliceMut<'h>> for ToHost<'a> {
    type Write = ToHost<'a, HostBufferSliceMut<'h>>;

    fn output(self, output: HostBufferSliceMut<'h>) -> Self::Write {
        ToHost {
            source: self.source,
            device: self.device,
            output,
        }
    }
}

/// Copies the bytes of each `(source, target)` pair on every chip of `device` as if in turn and
/// returns once submitted, with a future of their result; a later read of a target waits for its
/// copy, whether or not the future is awaited.
///
/// Refuses the whole batch when a pair's byte lengths differ or its target overlaps its own source.
pub fn copy<'a>(
    device: &mut Device,
    pairs: impl IntoIterator<Item = (&'a Tensor, &'a mut Tensor)>,
) -> Result<Submitted<Running<()>>, Error> {
    let pairs: Vec<(&Tensor, &mut Tensor)> = pairs.into_iter().collect();
    // Each buffer's start, its end and whether the batch writes it.
    let mut spans = Vec::with_capacity(2 * pairs.len());
    for (source, target) in &pairs {
        let (source, target) = (source.buffer(), target.buffer());
        let (from, to, size) = (source.addr(), target.addr(), source.size());
        if size != target.size() {
            return Err(Error::InvalidInput(format!(
                "a copy of {size} bytes has a target of {} bytes",
                target.size()
            )));
        }
        if from < to + size && to < from + size {
            return Err(Error::InvalidInput(
                "a copy's target overlaps its source".into(),
            ));
        }
        spans.extend([(from, from + size, false), (to, to + size, true)]);
    }
    spans.sort_unstable();
    let (mut read, mut written) = (0, 0);
    let dependent = spans.into_iter().any(|(start, end, write)| {
        let overlaps = start < written || (write && start < read);
        let last = if write { &mut written } else { &mut read };
        *last = end.max(*last);
        overlaps
    });
    // The runtime refuses a batch whose pairs conflict, so dependent pairs take a batch each.
    let batches = if dependent {
        pairs.into_iter().map(|pair| vec![pair]).collect()
    } else {
        vec![pairs]
    };
    let copies = (batches.into_iter())
        .map(|mut pairs: Vec<(&Tensor, &mut Tensor)>| {
            let moved = (pairs.iter_mut())
                .map(|(source, target)| (source.buffer(), &mut target.buffer.buffer));
            let copy = accepted(Box::pin(device.pdma.copy(moved).submit()))?;
            for (source, target) in pairs {
                target.set_end(source.known_end());
            }
            Ok::<_, prelude::Error>(copy)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Submitted::new(Box::pin(async move {
        for copy in copies {
            copy.await?;
        }
        Ok(())
    })))
}

/// `copy` once the device accepted it, or the error it refused it with.
///
/// A copy that failed later also fails every later launch and transfer, so a caller may drop it.
pub(crate) fn accepted(mut copy: Running<()>) -> Result<Running<()>, prelude::Error> {
    match copy.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(ended) => ended.map(|()| -> Running<()> { Box::pin(future::ready(Ok(()))) }),
        Poll::Pending => Ok(copy),
    }
}

/// Copies the bytes each source holds on every chip, chip after chip, to its host memory in one
/// batch, a tensor's or part of a [`HostBuffer`]; returns once submitted, with a future of the
/// result.
///
/// Refuses a host tensor whose memory another owner shares, and, through the future, the whole batch
/// when a pair's lengths differ.
pub fn to_host<'a, H>(
    device: &'a mut Device,
    pairs: impl IntoIterator<Item = (&'a Tensor, H)>,
) -> Result<Submitted<Running<()>>, Error>
where
    H: TryInto<HostBufferSliceMut<'a>>,
    Error: From<H::Error>,
{
    let pairs = (pairs.into_iter())
        .map(|(source, host)| Ok((source.buffer(), host.try_into()?)))
        .collect::<Result<Vec<(_, HostBufferSliceMut<'a>)>, Error>>()?;
    Ok(Submitted::new(Box::pin(
        device.pdma.to_host(pairs).submit(),
    )))
}

/// Copies host memory, a tensor's or part of a [`HostBuffer`], that holds every chip's bytes in turn
/// to its target in one batch: the reverse of [`to_host`].
///
/// Refuses, through the future, the whole batch when a pair's lengths differ.
pub fn to_device<'a, H>(
    device: &'a mut Device,
    pairs: impl IntoIterator<Item = (H, &'a mut Tensor)>,
) -> Result<Submitted<Running<()>>, Error>
where
    H: TryInto<HostBufferSlice<'a>>,
    Error: From<H::Error>,
{
    let pairs = (pairs.into_iter())
        .map(|(host, target)| Ok((host.try_into()?, target)))
        .collect::<Result<Vec<_>, Error>>()?;
    let (sources, mut targets): (Vec<HostBufferSlice<'a>>, Vec<&mut Tensor>) =
        pairs.into_iter().unzip();
    let ends: Vec<_> = (sources.iter().zip(&targets))
        .map(|(source, target)| target.end_of(source))
        .collect();
    let buffers = targets.iter_mut().map(|target| &mut target.buffer.buffer);
    let copy = device
        .pdma
        .to_hbm(sources.into_iter().zip(buffers))
        .submit();
    let copy = accepted(Box::pin(copy));
    if copy.is_ok() {
        for (target, end) in targets.iter().zip(ends) {
            target.set_end(end);
        }
    }
    Ok(Submitted::new(Box::pin(async move { copy?.await })))
}

/// The tensor's bytes, to copy to a device.
impl<'a> From<&'a Tensor<host::Dram>> for HostBufferSlice<'a> {
    fn from(tensor: &'a Tensor<host::Dram>) -> Self {
        Self::from(&*tensor.buffer)
    }
}

/// The tensor's memory, to copy from a device into; refused while another owner shares it.
impl<'a> TryFrom<&'a mut Tensor<host::Dram>> for HostBufferSliceMut<'a> {
    type Error = prelude::Error;

    fn try_from(tensor: &'a mut Tensor<host::Dram>) -> Result<Self, prelude::Error> {
        let buffer = Arc::get_mut(&mut tensor.buffer).ok_or(prelude::Error::Invalid(
            "another owner shares the target tensor's host memory",
        ))?;
        buffer.slice_mut(..)
    }
}

/// Runs `transfer` to its end on this thread, which may be a runtime's worker.
pub(crate) fn block_on<F: Future>(transfer: F) -> F::Output {
    struct Unpark(thread::Thread);

    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }

    // A runtime's budget would leave a transfer this thread blocks on pending for good.
    let mut transfer = pin!(tokio::task::unconstrained(transfer));
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut context = Context::from_waker(&waker);
    loop {
        match transfer.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Error;
    use crate::tensor::{Dtype, Tensor, copy, device, host, to_device, to_host};
    use furiosa_opt_std::prelude::{self, Device, Topology};
    use std::ops::Range;

    /// A batch leaves on every chip the bytes its pairs copied in turn leave, also when a pair reads
    /// or writes bytes another writes; a pair it cannot copy is refused before any other moves.
    #[tokio::test]
    async fn copies_pairs_in_turn() -> Result<(), Error> {
        let chips = 2;
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips, pes: 8 });
        let bytes: Vec<u8> = (0..64).collect();
        let stored =
            Tensor::<host::Storage>::from_bytes(bytes.clone(), vec![bytes.len()], Dtype::U8)?;
        let submit =
            |device: &mut Device, values: &Tensor, batch: &[(Range<usize>, Range<usize>)]| {
                let mut pairs = batch
                    .iter()
                    .map(|(source, target)| {
                        Ok((values.slice(source.clone())?, values.slice(target.clone())?))
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                copy(
                    device,
                    pairs.iter_mut().map(|(source, target)| (&*source, target)),
                )
            };
        for batch in [
            vec![],
            vec![(0..4, 32..36), (4..20, 36..52)],
            vec![(1..4, 33..36), (5..12, 42..49), (3..3, 0..0)],
            // A longer second copy writes the first's target, reads it, or writes its source.
            vec![(0..4, 36..40), (4..20, 32..48)],
            vec![(0..4, 16..20), (16..32, 32..48)],
            vec![(16..20, 0..4), (32..48, 16..32)],
        ] {
            let values = stored.to_device(&mut device).await?;
            drop(submit(&mut device, &values, &batch)?);
            let mut expected = bytes.clone();
            for (source, target) in &batch {
                expected.copy_within(source.clone(), target.start);
            }
            let mut copied = prelude::HostBuffer::zero(usize::from(chips) * bytes.len())?;
            to_host(&mut device, [(&values, copied.slice_mut(..)?)])?.await?;
            assert_eq!(*copied, expected.repeat(chips.into()), "{batch:?}");
        }

        let values = stored.to_device(&mut device).await?;
        for pair in [(0..8, 16..20), (0..8, 4..12)] {
            let refused = submit(&mut device, &values, &[(0..4, 60..64), pair]).map(drop);
            assert!(
                matches!(refused, Err(Error::InvalidInput(_))),
                "{refused:?}"
            );
        }
        assert_eq!(values.to_host(&mut device).await?.bytes()?, bytes);
        Ok(())
    }

    /// A batch moves every chip's bytes in turn between device tensors and host memory, a tensor's or
    /// any other; a host tensor whose memory another owner shares is refused as a target.
    #[tokio::test]
    async fn moves_the_bytes_of_every_chip() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 2, pes: 8 });
        let bytes: Vec<u8> = (0..32).collect();
        let source = Tensor::<host::Dram>::from_bytes(&bytes, vec![2, 4], Dtype::I32)?;
        let mut placed = Tensor::<device::Dram>::empty(&device, vec![4], Dtype::I32)?;
        to_device(&mut device, [(&source, &mut placed)])?.await?;

        let mut whole = Tensor::<host::Dram>::empty(vec![2, 4], Dtype::I32)?;
        to_host(&mut device, [(&placed, &mut whole)])?.await?;
        assert_eq!(whole.bytes()?, bytes);
        let mut first = [0; 16];
        let values = placed.to_host(&mut device);
        let target = prelude::HostBufferSliceMut::from(&mut first);
        values.output(target).await?;
        assert_eq!(first, bytes[..16]);

        let owner = whole.clone();
        assert!(to_host(&mut device, [(&placed, &mut whole)]).is_err());
        assert_eq!(owner.bytes()?, bytes);
        Ok(())
    }

    /// A copy between a host and a device, awaited or submitted first, moves the values into a new
    /// tensor of the same shape and dtype, or into an existing one.
    #[tokio::test]
    async fn copies_into_new_and_existing_tensors() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let stored = Tensor::<host::Storage>::from_bytes((0..16).collect(), vec![4], Dtype::I32)?;
        let mut placed = stored.to_device(&mut device).await?;
        placed.ready().await?;
        let submitted = placed.to_host(&mut device).submit();
        let mut host = submitted.await?;
        assert_eq!(host.bytes()?, stored.bytes());
        assert_eq!((host.dtype(), host.shape()), (Dtype::I32, &[4][..]));

        let ones = Tensor::<host::Storage>::from_bytes(vec![1; 16], vec![4], Dtype::I32)?;
        ones.to_device(&mut device).output(&mut placed).await?;
        placed.to_host(&mut device).output(&mut host).await?;
        assert_eq!(host.bytes()?, ones.bytes());

        let copied = host.to_device(&mut device).submit().await?;
        assert_eq!(copied.to_host(&mut device).await?.bytes()?, ones.bytes());
        Ok(())
    }

    /// Each chip of a sharded tensor holds its own run of the leading axes, and a copy to the host
    /// joins the runs; axes that do not split over the chips are refused.
    #[tokio::test]
    async fn splits_leading_axes_over_chips() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let shape = vec![1, 3, 4, 2];
        let stored =
            Tensor::<host::Storage>::from_bytes((0..96).collect(), shape.clone(), Dtype::I32)?;
        let mut placed = Tensor::<device::Dram>::sharded(&device, shape.clone(), 3, Dtype::I32)?;
        assert_eq!(placed.buffer().size(), stored.bytes().len() / 4);
        assert!(!placed.is_replicated());
        stored.to_device(&mut device).output(&mut placed).await?;
        assert_eq!(placed.to_host(&mut device).await?.bytes()?, stored.bytes());
        let error = Tensor::<device::Dram>::sharded(&device, shape, 2, Dtype::I32).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        Ok(())
    }

    /// A copy into a tensor of another shape or dtype, or into host memory another tensor shares,
    /// fails and leaves the target as it was.
    #[tokio::test]
    async fn refuses_unfit_targets() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let values = Tensor::<host::Storage>::from_bytes(vec![1; 16], vec![4], Dtype::I32)?;
        let placed = values.to_device(&mut device).await?;
        let zeros = |shape, dtype| Tensor::<host::Storage>::from_bytes(vec![0; 16], shape, dtype);
        for other in [zeros(vec![2, 2], Dtype::I32)?, zeros(vec![4], Dtype::F32)?] {
            let mut target = other.to_device(&mut device).await?;
            let refused = values.to_device(&mut device).output(&mut target).await;
            assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
            assert_eq!(target.to_host(&mut device).await?.bytes()?, other.bytes());

            let mut target = other.to_host()?;
            let refused = placed.to_host(&mut device).output(&mut target).await;
            assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
            assert_eq!(target.bytes()?, other.bytes());
        }
        let mut shared = zeros(vec![4], Dtype::I32)?.to_host()?;
        let owner = shared.clone();
        let refused = placed.to_host(&mut device).output(&mut shared).await;
        assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
        assert_eq!(owner.bytes()?, [0; 16]);
        Ok(())
    }

    /// A device tensor without elements copies to a new host tensor or an existing one.
    #[tokio::test]
    async fn copies_empty_tensors_to_the_host() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let empty = Tensor::<device::Dram>::empty(&device, vec![0, 4], Dtype::Bf16)?;
        let mut host = empty.to_host(&mut device).await?;
        assert_eq!((host.bytes()?.len(), host.shape()), (0, &[0, 4][..]));
        empty.to_host(&mut device).output(&mut host).await?;
        Ok(())
    }
}
