//! Run modules of loaded trees on the device: a `Function` binds a borrowed tree to the compiled
//! entry that runs it, and its `forward` launches that entry.
//!
//! - The entry: `forward`, which runs any module on one chip.
//! - A call returns once the runtime accepted its launch. A refusal at submission is the call's
//!   error; a failure after that surfaces where a result is read, which waits for the launch.
//! - A [`Submission`] pairs an accepted launch's HBM output handle with its [`Completion`],
//!   exposing the output immediately for device-queue chaining.
//! - Nothing loads an entry before a call, and loading a tree binds none; a binary that loads
//!   through the registry still compiles every listed decoder's kernels, which a load may return.

use std::io;

pub use crate::residency::Completion;
use furiosa_opt_models::Module;
use furiosa_opt_std::prelude::{Device, DeviceFn, DeviceSend, device, launch};
use furiosa_opt_std::runtime::DeviceOutput;

/// Accepted device work paired with its HBM output handle, available immediately for device-queue
/// chaining; dropping it never frees storage still used by accepted work.
pub struct Submission<O> {
    output: O,
    completion: Completion,
}

impl<O> Submission<O> {
    /// Pair an accepted output handle with its work completion.
    pub fn new(output: O, completion: Completion) -> Self {
        Self { output, completion }
    }

    /// Borrow the HBM output handle immediately for dependent device work.
    pub fn output(&self) -> &O {
        &self.output
    }

    /// Take ownership of the HBM output handle without waiting for completion.
    pub fn into_output(self) -> O {
        self.output
    }

    /// Borrow the underlying completion tracker.
    pub fn completion(&self) -> &Completion {
        &self.completion
    }

    /// Separate the HBM output handle from its completion tracker.
    pub fn split(self) -> (O, Completion) {
        (self.output, self.completion)
    }

    /// Wait until accepted device work ends, returning the output handle or the device failure.
    pub async fn wait(self) -> io::Result<O> {
        self.completion.ended().await.map_err(io::Error::other)?;
        Ok(self.output)
    }
}

/// A computation the host runs by launching device work: `Module`'s arguments, and a result the
/// call returns once the runtime accepted the launches.
pub trait AsyncModule<I, E, S> {
    /// The result; a read of its device values waits for the launches that write them.
    type Output;

    /// Launches the computation of `input` under `env` on `state`.
    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: S,
        input: I,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send;
}

/// A borrowed tree and the entry that runs it on the device.
pub struct Function<M, F> {
    module: M,
    entry: F,
}

impl<M, F> Function<M, F> {
    /// `module` run by `entry`.
    pub fn new(module: M, entry: F) -> Self {
        Self { module, entry }
    }

    /// Submit a call and return its output paired with its completion handle.
    pub fn submit<I, E, S, O>(
        &self,
        device: &mut Device,
        env: E,
        state: S,
        input: I,
    ) -> io::Result<Submission<O>>
    where
        M: DeviceSend + Module<I, E, S, Output = O> + Sync,
        I: DeviceSend + Send,
        E: DeviceSend + Send,
        S: DeviceSend + Send,
        O: DeviceOutput,
        F: Copy + Sync + for<'d, 'm> DeviceFn<(&'d mut Device, &'m M, E, S, I), Output = O>,
    {
        let (output, completion) = self.forward_tracked(device, env, state, input)?;
        Ok(Submission::new(output, completion))
    }

    /// Submit a call and retain its completion for weight residency. Submission refusal returns
    /// an error immediately; an accepted call returns its output and work without waiting.
    /// The caller keeps every movable weight it reads until the completion ends.
    /// Returned tensors may still be written. Before passing one to a dependent multi-chip
    /// launch, wait for its `ready()` future outside the device lock; the runtime refuses
    /// overlapping accesses to peer-shared return storage. Independent prefetch can run first.
    pub fn forward_tracked<I, E, S, O>(
        &self,
        device: &mut Device,
        env: E,
        state: S,
        input: I,
    ) -> io::Result<(O, Completion)>
    where
        M: DeviceSend + Module<I, E, S, Output = O> + Sync,
        I: DeviceSend + Send,
        E: DeviceSend + Send,
        S: DeviceSend + Send,
        O: DeviceOutput,
        F: Copy + Sync + for<'d, 'm> DeviceFn<(&'d mut Device, &'m M, E, S, I), Output = O>,
    {
        let mut output = O::alloc(device).map_err(io::Error::other)?;
        let work = self.forward_into_tracked(device, env, state, input, &mut output)?;
        Ok((output, work))
    }

    /// Submit into the caller's retained output, returning only its accepted-work completion.
    /// The caller retains inputs and output until completion, including on failure/cancellation.
    /// Explicit local allocations support ordered workspace/ring reuse for entries whose output
    /// writes stay on each chip; the ordinary return path keeps its shared allocation policy.
    pub fn forward_into_tracked<I, E, S, O>(
        &self,
        device: &mut Device,
        env: E,
        state: S,
        input: I,
        output: &mut O,
    ) -> io::Result<Completion>
    where
        M: DeviceSend + Module<I, E, S, Output = O> + Sync,
        I: DeviceSend + Send,
        E: DeviceSend + Send,
        S: DeviceSend + Send,
        O: DeviceOutput,
        F: Copy + Sync + for<'d, 'm> DeviceFn<(&'d mut Device, &'m M, E, S, I), Output = O>,
    {
        let accepted = launch(self.entry, (device, &self.module, env, state, input))
            .output(output)
            .submit()
            .accepted()
            .map_err(io::Error::other)?;
        Ok(Completion::new(accepted))
    }
}

impl<M, F, I, E, S, O> AsyncModule<I, E, S> for Function<M, F>
where
    M: DeviceSend + Module<I, E, S, Output = O> + Sync,
    I: DeviceSend + Send,
    E: DeviceSend + Send,
    S: DeviceSend + Send,
    O: DeviceOutput,
    F: Copy + Sync + for<'d, 'm> DeviceFn<(&'d mut Device, &'m M, E, S, I), Output = O>,
{
    type Output = O;

    async fn forward(&self, device: &mut Device, env: E, state: S, input: I) -> io::Result<O> {
        // The output takes new memory before the launch, as a launch into returned storage does,
        // so the call returns it at acceptance instead of at completion.
        let mut output = O::alloc(device).map_err(io::Error::other)?;
        launch(self.entry, (device, &self.module, env, state, input))
            .output(&mut output)
            .submit()
            .accepted()
            .map(drop)
            .map_err(io::Error::other)?;
        Ok(output)
    }
}

// --8<-- [start:entry]
/// Runs a module on one chip, on the env, state and input its launch passes.
#[device(chip = 1)]
pub fn forward<M, I, E, S, O>(device: &mut Device, module: &M, env: E, state: S, input: I) -> O
where
    M: DeviceSend + Module<I, E, S, Output = O>,
    I: DeviceSend,
    E: DeviceSend,
    S: DeviceSend,
    O: DeviceOutput,
{
    module.forward(device, env, state, input)
}
// --8<-- [end:entry]

/// Runs a module on four chips, on the env, state and input its launch passes.
#[device(chip = 4)]
pub fn forward_four<M, I, E, S, O>(device: &mut Device, module: &M, env: E, state: S, input: I) -> O
where
    M: DeviceSend + Module<I, E, S, Output = O>,
    I: DeviceSend,
    E: DeviceSend,
    S: DeviceSend,
    O: DeviceOutput,
{
    module.forward(device, env, state, input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::{Broadcast, HbmTensor, Topology, m};

    type Scalar = HbmTensor<f32, m![1], m![1]>;

    /// Returns a copy of its input; its call also reads an env and borrows a state.
    #[derive(DeviceSend)]
    struct Echo;

    impl<'a> Module<&'a Scalar, &'a Scalar, &'a mut Scalar> for Echo {
        type Output = Scalar;

        fn forward(
            &self,
            device: &mut Device,
            _: &'a Scalar,
            _: &'a mut Scalar,
            input: &'a Scalar,
        ) -> Scalar {
            input.to_hbm(&mut device.tdma)
        }
    }

    /// The same module contract on two chips.
    #[device(chip = 2)]
    fn two<M, I, E, S, O>(device: &mut Device, module: &M, env: E, state: S, input: I) -> O
    where
        M: DeviceSend + Module<I, E, S, Output = O>,
        I: DeviceSend,
        E: DeviceSend,
        S: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, env, state, input)
    }

    /// A function keeps the topology of the entry it launches.
    #[test]
    fn topology_follows_entry() {
        fn topology<F>(_: Function<Echo, F>) -> Topology
        where
            F: DeviceFn<
                    (
                        &'static mut Device,
                        &'static Echo,
                        &'static Scalar,
                        &'static mut Scalar,
                        &'static Scalar,
                    ),
                    Output = Scalar,
                >,
        {
            F::TOPOLOGY
        }

        assert_eq!(
            topology(Function::new(Echo, forward)),
            Topology { chips: 1, pes: 8 }
        );
        assert_eq!(
            topology(Function::new(Echo, two)),
            Topology { chips: 2, pes: 8 }
        );
        assert_eq!(
            topology(Function::new(Echo, forward_four)),
            Topology { chips: 4, pes: 8 }
        );
    }

    /// A submission exposes its output immediately and returns it once completion ends.
    #[test]
    fn submission_resolves_output() {
        let submission = Submission::new(42u32, Completion::new(std::future::ready(Ok(()))));
        assert_eq!(*submission.output(), 42);
        assert_eq!(submission.completion().result(), Some(Ok(())));
        assert_eq!(crate::residency::block_on(submission.wait()).unwrap(), 42);
    }

    /// Consuming or splitting a submission keeps both its output handle and completion.
    #[test]
    fn submission_splits_output() {
        let direct = Submission::new("ready", Completion::new(std::future::ready(Ok(()))));
        assert_eq!(direct.into_output(), "ready");

        let paired = Submission::new(7u8, Completion::new(std::future::ready(Ok(()))));
        let (output, completion) = paired.split();
        assert_eq!(output, 7);
        assert_eq!(completion.wait(), Ok(()));
    }

    /// A failed completion surfaces from `Submission::wait` as an I/O error.
    #[test]
    fn submission_propagates_failure() {
        let completion = Completion::new(std::future::ready(Err(furiosa_opt_std::Error::Invalid(
            "launch rejected",
        ))));
        let submission = Submission::new(99u16, completion);
        let error = crate::residency::block_on(submission.wait()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Other);
        assert!(error.to_string().contains("launch rejected"));
    }
}
