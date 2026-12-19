use serde::{Deserialize, Serialize};

/// Stable logical serving-group identifier; it does not expose a physical chip ID.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct GroupId(u32);

impl GroupId {
    /// Construct a logical group ID from its stable ordinal.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Return the stable logical group ordinal.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// One autoregressive continuation, including one choice from an `n` request.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct SequenceId(u64);

impl SequenceId {
    /// Construct a sequence ID from its scheduler-local ordinal.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the scheduler-local sequence ordinal.
    pub const fn get(self) -> u64 {
        self.0
    }
}
