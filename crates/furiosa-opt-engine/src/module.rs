//! Run modules of loaded trees on the device: a `Function` binds a borrowed tree to the compiled
//! entry that runs it, and its `forward` launches that entry.
//!
//! - The entries: `entry::one` and `entry::four`, which run any module on one or four chips.
//! - A call returns once the runtime accepted its launch. A refusal at submission is the call's
//!   error; a failure after that surfaces where a result is read, which waits for the launch.
//! - Nothing loads an entry before a call, and loading a tree binds none; a binary that loads
//!   through the registry still compiles every listed decoder's kernels, which a load may return.

use std::io;

use furiosa_opt_models::Module;
use furiosa_opt_std::prelude::{Device, DeviceFn, DeviceSend, launch};
use furiosa_opt_std::runtime::{DeviceOutput, Launch, Prepared};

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
pub(crate) struct Function<M, F> {
    module: M,
    entry: F,
}

impl<M, F> Function<M, F> {
    /// `module` run by `entry`.
    pub(crate) fn new(module: M, entry: F) -> Self {
        Self { module, entry }
    }

    pub(crate) fn prepare<'d, 'm, I, E, S>(
        &'m self,
        device: &'d mut Device,
        env: E,
        state: S,
        input: I,
    ) -> Prepared<Launch<F, (&'d mut Device, &'m M, E, S, I)>>
    where
        F: Copy + DeviceFn<(&'d mut Device, &'m M, E, S, I)>,
        (&'d mut Device, &'m M, E, S, I): DeviceSend,
    {
        launch(self.entry, (device, &self.module, env, state, input))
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
        self.prepare(device, env, state, input)
            .output(&mut output)
            .submit()
            .accepted()
            .map(drop)
            .map_err(io::Error::other)?;
        Ok(output)
    }
}

pub(crate) mod entry {
    use furiosa_opt_models::Module;
    use furiosa_opt_std::prelude::{Device, DeviceSend, device};
    use furiosa_opt_std::runtime::DeviceOutput;

    // --8<-- [start:entry]
    /// Runs a module on one chip, on the env, state and input its launch passes.
    #[device(chip = 1)]
    pub(crate) fn one<M, I, E, S, O>(
        device: &mut Device,
        module: &M,
        env: E,
        state: S,
        input: I,
    ) -> O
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
    pub(crate) fn four<M, I, E, S, O>(
        device: &mut Device,
        module: &M,
        env: E,
        state: S,
        input: I,
    ) -> O
    where
        M: DeviceSend + Module<I, E, S, Output = O>,
        I: DeviceSend,
        E: DeviceSend,
        S: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, env, state, input)
    }
}

#[cfg(test)]
mod tests {
    use super::{AsyncModule, Function, entry};
    use crate::residency::Completion;
    use furiosa_opt_models::Module;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::DeviceOutput;

    type Scalar = HbmTensor<f32, m![1], m![1]>;
    axes![Width = 8];
    type Rows = HbmTensor<f32, m![1], m![Width]>;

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

    #[derive(DeviceSend)]
    struct RowEcho;

    impl<'x, 's> Module<&'x Rows, (), &'s mut ()> for RowEcho {
        type Output = Rows;

        fn forward(&self, device: &mut Device, _: (), _: &'s mut (), input: &'x Rows) -> Rows {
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
            topology(Function::new(Echo, entry::one)),
            Topology { chips: 1, pes: 8 }
        );
        assert_eq!(
            topology(Function::new(Echo, two)),
            Topology { chips: 2, pes: 8 }
        );
        assert_eq!(
            topology(Function::new(Echo, entry::four)),
            Topology { chips: 4, pes: 8 }
        );
    }

    /// A completion survives dropping the returned output, and a later call still produces correct
    /// rows. Ordinary acceptance-only calls preserve their existing result behavior.
    #[test]
    fn tracks_accepted_work_independently_of_output() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let expected: Vec<f32> = (0..Width::SIZE).map(|at| at as f32 - 3.0).collect();
            let input: Rows = HostTensor::<f32, m![Width]>::from_vec(expected.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let function = Function::new(RowEcho, entry::one);
            let submit = |device: &mut Device| {
                let mut output = Rows::alloc(device).unwrap();
                let accepted = function
                    .prepare(device, (), &mut (), &input)
                    .output(&mut output)
                    .submit()
                    .accepted()
                    .unwrap();
                (output, Completion::new(accepted))
            };
            let (output, work) = submit(&mut device);
            drop(output);
            work.ended().await.unwrap();
            assert_eq!(work.result(), Some(Ok(())));
            assert_eq!(work.wait(), Ok(()));

            let (output, work) = submit(&mut device);
            work.ended().await.unwrap();
            assert_eq!(
                output
                    .to_host::<m![Width]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec(),
                expected
            );
            let output = function
                .forward(&mut device, (), &mut (), &input)
                .await
                .unwrap();
            assert_eq!(
                output
                    .to_host::<m![Width]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec(),
                expected
            );
        });
    }
}
