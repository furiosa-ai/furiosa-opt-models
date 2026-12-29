//! Serve loaded trees: decoders, media encoders and pipelines, each launching its modules through
//! one compiled entry.
//!
//! - `launch(forward, (device, &module, args))` runs any module on the chips and processing
//!   elements its `Module::TOPOLOGY` declares.
//! - A call returns once the runtime accepted its launch. A refusal at submission is the call's
//!   error; a failure after that surfaces where a result is read, which waits for the launch.
//! - Nothing loads an entry before a call, and loading a tree binds none; a binary that loads
//!   through the registry still compiles every listed decoder's kernels, which a load may return.
//! - `State` is where a root's weights lie; `HbmWeights` holds a loaded tree and refuses writes to shared or torn weights.

pub mod decoder;
pub mod diffusion;
pub mod encoder;

use crate::Error;
use crate::checkpoint::Checkpoint;
use furiosa_opt_kernels::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend, device};
use furiosa_opt_std::runtime::DeviceOutput;
use std::sync::Arc;

// --8<-- [start:entry]
/// Runs a module on the topology it declares, on the arguments its launch passes.
#[device(
    chip = <M as Module<Args>>::TOPOLOGY.chips as usize,
    pe = <M as Module<Args>>::TOPOLOGY.pes as usize,
)]
pub(crate) fn forward<M, Args, O>(device: &mut Device, module: &M, args: Args) -> O
where
    M: DeviceSend + Module<Args, Output = O>,
    Args: DeviceSend,
    O: DeviceOutput,
{
    module.forward(device, args)
}
// --8<-- [end:entry]

/// The weights of a root in the memory it is in: a checkpoint none of them is read from yet, `H` on
/// the host, or `D` on a device.
#[derive(Clone)]
pub(crate) enum State<H, D> {
    Storage(Arc<Checkpoint>),
    Host(H),
    Dram(D),
}

/// Exclusive ownership and poison state for HBM-resident weight trees.
pub(crate) struct HbmWeights<T> {
    inner: T,
    ownership: Arc<()>,
    poisoned: bool,
}

impl<T> HbmWeights<T> {
    pub(crate) fn new(inner: T) -> Self {
        Self {
            inner,
            ownership: Arc::new(()),
            poisoned: false,
        }
    }

    /// The weights, refused once a failed overwrite may have torn them.
    pub(crate) fn check(&self) -> Result<&T, Error> {
        if self.poisoned {
            return Err(Error::Device {
                path: "weights".into(),
                source: furiosa_opt_std::Error::Poisoned,
            });
        }
        Ok(&self.inner)
    }

    pub(crate) fn replace(
        &self,
        build: impl FnOnce(&T) -> Result<T, Error>,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: build(self.check()?)?,
            ownership: Arc::clone(&self.ownership),
            poisoned: false,
        })
    }

    /// Refuses torn weights and weights another handle shares, which no overwrite may write.
    pub(crate) fn check_exclusive(&self) -> Result<(), Error> {
        self.check()?;
        if Arc::strong_count(&self.ownership) > 1 {
            return Err(Error::InvalidInput(
                "HBM weights are shared with another handle; use replace instead".into(),
            ));
        }
        Ok(())
    }

    /// Writes the weights in place. They stay poisoned unless `write` returns `Ok`, so an error or
    /// an unwind of it leaves no torn weights to serve; its caller parses the update before this.
    pub(crate) fn overwrite(
        &mut self,
        write: impl FnOnce(&mut T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.check_exclusive()?;
        self.poisoned = true;
        write(&mut self.inner)?;
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{HbmWeights, forward};
    use crate::Error;
    use crate::work::Completion;
    use furiosa_opt_kernels::Module;
    use furiosa_opt_std::prelude::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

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

    /// A module that declares a four-chip launch.
    #[derive(DeviceSend)]
    struct Sharded;

    impl Module<()> for Sharded {
        type Output = ();

        const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

        fn forward(&self, _: &mut Device, (): ()) {}
    }

    /// A launch runs on the topology its module declares, also behind a reference.
    #[test]
    fn topology_follows_module() {
        fn topology<F: DeviceFn<A>, A: DeviceSend>(_: F) -> Topology {
            F::TOPOLOGY
        }

        let one = Topology { chips: 1, pes: 8 };
        let four = Topology { chips: 4, pes: 8 };
        assert_eq!(
            topology::<_, (&mut Device, &Echo, (&Scalar, &Scalar, &mut Scalar))>(forward),
            one
        );
        assert_eq!(topology::<_, (&mut Device, &Sharded, ())>(forward), four);
        assert_eq!(topology::<_, (&mut Device, &&Sharded, ())>(forward), four);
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
                let accepted = launch(forward, (device, &RowEcho, &input))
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
            launch(forward, (&mut device, &RowEcho, &input))
                .output(&mut output)
                .submit()
                .accepted()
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

    /// `HbmWeights::overwrite` refuses shared aliases before writing and resumes once exclusive.
    #[test]
    fn refuses_overwrite_when_hbm_weights_are_shared() {
        let mut parent = HbmWeights::new(0usize);
        parent
            .overwrite(|writes| {
                *writes += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(*parent.check().unwrap(), 1);

        let mut child = parent.replace(|&writes| Ok(writes)).unwrap();
        let mut touched = false;
        let refused = parent.overwrite(|_| {
            touched = true;
            Ok(())
        });
        assert!(matches!(
            refused,
            Err(Error::InvalidInput(reason)) if reason.starts_with("HBM weights are shared")
        ));
        assert!(!touched);

        let refused_child = child.overwrite(|_| {
            touched = true;
            Ok(())
        });
        assert!(matches!(
            refused_child,
            Err(Error::InvalidInput(reason)) if reason.starts_with("HBM weights are shared")
        ));
        assert!(!touched);

        let mut grandchild = child.replace(|&writes| Ok(writes)).unwrap();
        drop(child);
        assert!(matches!(
            grandchild.overwrite(|_| Ok(())),
            Err(Error::InvalidInput(reason)) if reason.starts_with("HBM weights are shared")
        ));

        drop(parent);
        grandchild
            .overwrite(|writes| {
                *writes += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(*grandchild.check().unwrap(), 2);
    }

    /// Any error or panic of an `HbmWeights::overwrite` poisons all later operations so torn HBM
    /// weights can never be served.
    #[test]
    fn poisons_hbm_weights_on_any_failed_overwrite() {
        let check_poisoned = |weights: &mut HbmWeights<usize>| {
            assert!(matches!(
                weights.check(),
                Err(Error::Device {
                    source: furiosa_opt_std::Error::Poisoned,
                    ..
                })
            ));
            let mut ran = false;
            assert!(matches!(
                weights.replace(|_| {
                    ran = true;
                    Ok(0)
                }),
                Err(Error::Device {
                    source: furiosa_opt_std::Error::Poisoned,
                    ..
                })
            ));
            assert!(matches!(
                weights.overwrite(|_| {
                    ran = true;
                    Ok(())
                }),
                Err(Error::Device {
                    source: furiosa_opt_std::Error::Poisoned,
                    ..
                })
            ));
            assert!(!ran);
        };

        for error in [
            Error::InvalidData {
                name: "weight".into(),
                reason: "bad shape".into(),
            },
            Error::Unexpected(vec!["extra".into()]),
            Error::Device {
                path: "layers.0.weight".into(),
                source: furiosa_opt_std::Error::Poisoned,
            },
        ] {
            let expected = std::mem::discriminant(&error);
            let mut weights = HbmWeights::new(0usize);
            let returned = weights
                .overwrite(|writes| {
                    *writes += 1;
                    Err(error)
                })
                .unwrap_err();
            assert_eq!(std::mem::discriminant(&returned), expected);
            check_poisoned(&mut weights);
        }

        let mut weights = HbmWeights::new(0usize);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            weights.overwrite(|writes| {
                *writes += 1;
                panic!("controlled writer panic");
            })
        }));
        assert!(unwound.is_err());
        check_poisoned(&mut weights);
    }
}
