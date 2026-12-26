//! Accepted row launches keep their input and request buffers until every reader ends.

use crate::Error;
use crate::model::diffusion::Completion;
use furiosa_opt_std::prelude::{Device, DeviceError, DeviceFn, DeviceSend, HbmBuffer, launch};
use furiosa_opt_std::runtime::DeviceOutput;
use std::sync::Arc;

/// Submits a launch allocating a fresh output on `device`, returning both output and completion.
pub(super) fn submit<M, F, Args, O>(
    device: &mut Device,
    module: M,
    entry: F,
    args: Args,
) -> Result<(O, Arc<Completion>), Error>
where
    M: DeviceSend,
    Args: DeviceSend,
    O: DeviceOutput,
    F: Copy + for<'d, 'm> DeviceFn<(&'d mut Device, &'m M, Args), Output = O>,
{
    let mut output = O::alloc(device).map_err(Error::device("pipeline"))?;
    let work = submit_into(device, module, entry, args, &mut output)?;
    Ok((output, work))
}

/// Submits a launch into caller-owned `output` storage and returns its completion handle.
pub(super) fn submit_into<M, F, Args, O>(
    device: &mut Device,
    module: M,
    entry: F,
    args: Args,
    output: &mut O,
) -> Result<Arc<Completion>, Error>
where
    M: DeviceSend,
    Args: DeviceSend,
    O: DeviceOutput,
    F: Copy + for<'d, 'm> DeviceFn<(&'d mut Device, &'m M, Args), Output = O>,
{
    let accepted = launch(entry, (device, &module, args))
        .output(output)
        .submit()
        .accepted()
        .map_err(Error::device("pipeline"))?;
    Ok(Arc::new(Completion::new(accepted)))
}

/// The failure of accepted work, of which a [`Completion`] retains the message alone.
pub(super) fn failed(message: String) -> Error {
    Error::Device {
        path: "pipeline".into(),
        source: furiosa_opt_std::Error::Device(DeviceError::Device(message)),
    }
}

/// One layer's inputs and accepted outputs. On cancellation or submission/execution failure,
/// Drop drains the accepted work before Rust releases any held input, cache or metadata owner.
pub(super) struct Flight<T> {
    held: T,
    rows: Vec<HbmBuffer>,
    work: Vec<Arc<Completion>>,
}

impl<T> Flight<T> {
    pub(super) fn new(held: T, rows: usize) -> Self {
        Self {
            held,
            rows: Vec::with_capacity(rows),
            work: Vec::with_capacity(rows),
        }
    }

    pub(super) fn held_mut(&mut self) -> &mut T {
        &mut self.held
    }

    /// Both vectors were reserved before submission. Call immediately after acceptance.
    pub(super) fn accepted(&mut self, row: HbmBuffer, work: Arc<Completion>) {
        self.rows.push(row);
        self.submitted(work);
    }

    /// A queued launch into workspace storage already retained in `held`. Reserve the maximum
    /// launch count before submission, as for row outputs, and record immediately on acceptance.
    pub(super) fn submitted(&mut self, work: Arc<Completion>) {
        self.work.push(work);
    }

    /// Inspect accepted work without retiring its input, state or output owners.
    pub(super) async fn wait(&self) -> Result<(), Error> {
        for work in &self.work {
            work.ended().await.map_err(failed)?;
        }
        Ok(())
    }

    /// A layer's completed rows can replace the previous input set without retaining a chain
    /// of all prior layers. Cache storage may be reused only after these completions finish.
    pub(super) async fn finish(mut self) -> Result<Vec<HbmBuffer>, Error> {
        self.wait().await?;
        Ok(std::mem::take(&mut self.rows))
    }
}

impl<T> Drop for Flight<T> {
    fn drop(&mut self) {
        for work in &self.work {
            // Finish every accepted reader even when another reader failed. The normal path
            // already reports failures; cancellation cannot return one, but must drain safely.
            let _ = work.wait();
        }
    }
}
