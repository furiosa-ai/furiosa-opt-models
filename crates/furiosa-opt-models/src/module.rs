//! Run modules of loaded trees on the device through compiled entries.
//!
//! - The entries: `entry::one` and `entry::four`, which run any module on one or four chips via
//!   `launch(entry::one, (device, &module, args))`.
//! - A call returns once the runtime accepted its launch. A refusal at submission is the call's
//!   error; a failure after that surfaces where a result is read, which waits for the launch.
//! - Nothing loads an entry before a call, and loading a tree binds none; a binary that loads
//!   through the registry still compiles every listed decoder's kernels, which a load may return.

pub(crate) mod entry {
    use furiosa_opt_kernels::Module;
    use furiosa_opt_std::prelude::{Device, DeviceSend, device};
    use furiosa_opt_std::runtime::DeviceOutput;

    // --8<-- [start:entry]
    /// Runs a module on one chip, on the arguments its launch passes.
    #[device(chip = 1)]
    pub(crate) fn one<M, Args, O>(device: &mut Device, module: &M, args: Args) -> O
    where
        M: DeviceSend + Module<Args, Output = O>,
        Args: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, args)
    }
    // --8<-- [end:entry]

    /// Runs a module on four chips, on the arguments its launch passes.
    #[device(chip = 4)]
    pub(crate) fn four<M, Args, O>(device: &mut Device, module: &M, args: Args) -> O
    where
        M: DeviceSend + Module<Args, Output = O>,
        Args: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, args)
    }
}

#[cfg(test)]
mod tests {
    use super::entry;
    use crate::diffusion::Completion;
    use furiosa_opt_kernels::Module;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::DeviceOutput;

    type Scalar = HbmTensor<f32, m![1], m![1]>;
    axes![Width = 8];
    type Rows = HbmTensor<f32, m![1], m![Width]>;

    /// Returns a copy of its input; its call also reads an env and borrows a state.
    #[derive(DeviceSend)]
    struct Echo;

    impl<'a> Module<(&'a Scalar, &'a Scalar, &'a mut Scalar)> for Echo {
        type Output = Scalar;

        fn forward(
            &self,
            device: &mut Device,
            (input, _, _): (&'a Scalar, &'a Scalar, &'a mut Scalar),
        ) -> Scalar {
            input.to_hbm(&mut device.tdma)
        }
    }

    #[derive(DeviceSend)]
    struct RowEcho;

    impl<'x> Module<&'x Rows> for RowEcho {
        type Output = Rows;

        fn forward(&self, device: &mut Device, input: &'x Rows) -> Rows {
            input.to_hbm(&mut device.tdma)
        }
    }

    /// The same module contract on two chips.
    #[device(chip = 2)]
    fn two<M, Args, O>(device: &mut Device, module: &M, args: Args) -> O
    where
        M: DeviceSend + Module<Args, Output = O>,
        Args: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, args)
    }

    /// Each entry carries the chip topology declared on its `#[device]` attribute.
    #[test]
    fn topology_follows_entry() {
        fn topology<F>(_: F) -> Topology
        where
            F: DeviceFn<
                    (
                        &'static mut Device,
                        &'static Echo,
                        (&'static Scalar, &'static Scalar, &'static mut Scalar),
                    ),
                    Output = Scalar,
                >,
        {
            F::TOPOLOGY
        }

        assert_eq!(topology(entry::one), Topology { chips: 1, pes: 8 });
        assert_eq!(topology(two), Topology { chips: 2, pes: 8 });
        assert_eq!(topology(entry::four), Topology { chips: 4, pes: 8 });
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
            let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
            let expected: Vec<f32> = (0..Width::SIZE).map(|at| at as f32 - 3.0).collect();
            let input: Rows = HostTensor::<f32, m![Width]>::from_vec(expected.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let submit = |device: &mut Device| {
                let mut output = Rows::alloc(device).unwrap();
                let accepted = launch(entry::one, (device, &RowEcho, &input))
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
            let mut output = Rows::alloc(&mut device).unwrap();
            launch(entry::one, (&mut device, &RowEcho, &input))
                .output(&mut output)
                .submit()
                .accepted()
                .map(drop)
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
