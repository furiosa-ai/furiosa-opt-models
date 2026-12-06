use std::io;

use memmap2::{Advice, MmapMut};

const SIZE: usize = 2 << 20;
const THREADS: usize = 8;
const EXCEPT_ADVISED: libc::c_ulong = 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ThpMode {
    Enabled,
    Disabled,
    DisabledExceptAdvised,
}

impl ThpMode {
    fn from_prctl(value: libc::c_ulong) -> io::Result<Self> {
        match value {
            0 => Ok(Self::Enabled),
            1 => Ok(Self::Disabled),
            3 => Ok(Self::DisabledExceptAdvised),
            value => Err(io::Error::other(format!(
                "unsupported PR_GET_THP_DISABLE value {value}"
            ))),
        }
    }

    fn prctl_args(self) -> (libc::c_ulong, libc::c_ulong) {
        match self {
            Self::Enabled => (0, 0),
            Self::Disabled => (1, 0),
            Self::DisabledExceptAdvised => (1, EXCEPT_ADVISED),
        }
    }
}

struct RestoreMode(Option<ThpMode>);

impl RestoreMode {
    fn enable() -> io::Result<Self> {
        let inherited = get_mode()?;
        set_mode(ThpMode::Enabled)?;
        Ok(Self(Some(inherited)))
    }

    fn restore(mut self) -> io::Result<()> {
        let inherited = self.0.expect("THP mode guard was already restored");
        set_mode(inherited)?;
        self.0 = None;
        Ok(())
    }
}

impl Drop for RestoreMode {
    fn drop(&mut self) {
        if let Some(inherited) = self.0.take() {
            // Best-effort fallback for unwinding or a failed explicit restore.
            let _ = set_mode(inherited);
        }
    }
}

/// Prefault a temporary region, restore the inherited THP policy, then release the region.
/// This is best-effort and does not guarantee DMA-BUF backing or physical contiguity.
pub(super) fn prefault(bytes: usize) -> io::Result<()> {
    let mode = RestoreMode::enable()?;
    let touched = touch(bytes);
    let restore = mode.restore();
    match (touched, restore) {
        (Ok(region), Ok(())) => {
            drop(region);
            Ok(())
        }
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(restore)) => Err(io::Error::new(
            error.kind(),
            format!("{error}; restoring the inherited THP setting also failed: {restore}"),
        )),
    }
}

fn touch(bytes: usize) -> io::Result<MmapMut> {
    let mut region = MmapMut::map_anon(bytes + SIZE)?;
    region.advise(Advice::HugePage)?;
    let start = region.as_ptr().addr().next_multiple_of(SIZE) - region.as_ptr().addr();
    let share = bytes.div_ceil(THREADS).next_multiple_of(SIZE);
    std::thread::scope(|scope| {
        for part in region[start..start + bytes].chunks_mut(share) {
            std::thread::Builder::new().spawn_scoped(scope, || {
                for page in part.chunks_mut(SIZE) {
                    // SAFETY: each thread exclusively faults its borrowed part of the mapping.
                    unsafe { page.as_mut_ptr().write_volatile(1) };
                }
            })?;
        }
        Ok::<_, io::Error>(())
    })?;
    Ok(region)
}

fn get_mode() -> io::Result<ThpMode> {
    // SAFETY: PR_GET_THP_DISABLE reads the calling thread's THP setting.
    let value = unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0) };
    if value == -1 {
        return Err(io::Error::last_os_error());
    }
    ThpMode::from_prctl(value as libc::c_ulong)
}

fn set_mode(mode: ThpMode) -> io::Result<()> {
    let (disable, flags) = mode.prctl_args();
    // SAFETY: PR_SET_THP_DISABLE updates the calling thread's THP fault policy.
    match unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, disable, flags, 0, 0) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_all_linux_thp_disable_modes() {
        assert_eq!(ThpMode::from_prctl(0).unwrap(), ThpMode::Enabled);
        assert_eq!(ThpMode::from_prctl(1).unwrap(), ThpMode::Disabled);
        assert_eq!(
            ThpMode::from_prctl(3).unwrap(),
            ThpMode::DisabledExceptAdvised
        );
        assert!(ThpMode::from_prctl(2).is_err());
        assert_eq!(ThpMode::DisabledExceptAdvised.prctl_args(), (1, 1));
    }

    #[test]
    fn prefault_restores_inherited_thp_disable() {
        std::thread::spawn(|| {
            set_mode(ThpMode::Disabled).unwrap();
            prefault(SIZE).unwrap();
            assert_eq!(get_mode().unwrap(), ThpMode::Disabled);
        })
        .join()
        .unwrap();
    }
}
