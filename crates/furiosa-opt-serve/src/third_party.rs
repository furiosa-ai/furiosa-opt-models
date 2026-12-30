//! Third-party license text embedded in the opt-serve executable.

pub(crate) const NOTICES: &str = concat!(
    "Third-party software notices for furiosa-opt-serve\n",
    "\n",
    "ZeroMQ libzmq 4.3.4 is statically linked through the locked Rust dependency\n",
    "zeromq-src 0.2.6+4.3.4 (zmq 0.10.0, zmq-sys 0.12.0). It is licensed\n",
    "under LGPL-3.0-or-later with the upstream linking exception below.\n",
    "\n",
    "--- Upstream linking exception ---\n",
    include_str!("../licenses/libzmq-4.3.4/LINKING-EXCEPTION.txt"),
    "\n",
    "--- LGPL-3.0-or-later (upstream COPYING.LESSER) ---\n",
    include_str!("../licenses/libzmq-4.3.4/COPYING.LESSER"),
    "\n",
    "--- GPL-3.0-or-later (upstream COPYING, incorporated by LGPL) ---\n",
    include_str!("../licenses/libzmq-4.3.4/COPYING"),
);
