//! [`upload`]: the values of a host, placed in HBM before a kernel runs.

use furiosa_opt_std::prelude::*;

/// The values of `host` in the HBM of each chip of `X`, in the order of `E`, by the PCIe DMA.
///
/// It runs on the host, not in a kernel, so it is no [`contramap`](super::contramap): its caller
/// awaits it.
///
/// # Errors
///
/// The device refuses the memory or the transfer.
pub async fn upload<D: MaterializableScalar, Host: M, X: M, E: M>(
    device: &mut Device,
    host: &HostTensor<D, Host>,
) -> Result<HbmTensor<D, X, E>, Error> {
    host.to_hbm(&mut device.pdma).await
}
