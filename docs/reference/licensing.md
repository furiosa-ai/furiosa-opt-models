# Licensing and distribution

This repository's source is licensed under Apache-2.0. That permits proprietary changes and
commercial distribution under Apache-2.0's terms. Third-party components keep their own licenses;
an approved license does not remove its notice, attribution, source, or relinking conditions.

## Third-party license policy

The project accepts licenses that permit commercial use and closed-source product changes, subject
to each license's conditions. Common permissive licenses such as Apache-2.0, MIT, BSD, ISC, and
Unicode licenses generally require retaining notices or attribution. Other licenses can be
compatible with a proprietary product while placing obligations on the covered component:

- **MPL-2.0** keeps source obligations at the covered-file level. Preserve notices and make any
  modified MPL-covered files available under MPL-2.0 when distributing them; unrelated product
  source may remain proprietary.
- **LGPL** permits proprietary combined works when its conditions are met. Distribution requires
  the applicable notices and component source, plus a replaceable library or the relinking materials
  required by the exact LGPL version.
- **GPL with the GCC Runtime Library Exception** permits proprietary applications to use the
  covered runtime when the exception's conditions are met. If the runtime is redistributed, retain
  its notices and provide the corresponding source as required by its license.
- **Attribution and data licenses** can require credit, license links, or notices of changes without
  requiring unrelated product source to be published.

Unknown terms, licenses that restrict the intended commercial use, and licenses whose conditions
cannot be met remain blocked pending resolution. The accepted-license policy and the collected
third-party notices are separate: the first determines whether terms are acceptable; the second
preserves the information and materials those terms require.

These descriptions explain the licenses' terms and do not imply that CI currently accepts them.
The CI allowlists do not include LGPL or GPL with the GCC Runtime Library Exception, so a dependency
using either license currently fails the audit. CI can allow these terms only after the required
source and any LGPL relinking materials are collected and verified, and the relevant product
profile explicitly gates that support.

## What the automated audit covers

CI checks the Rust dependency graph, repository Python package declarations, and resolved Python
dependency profiles used to build and test the plugins. A finite scanner inventories selected
native or embedded components in NumPy, SciPy, SoundFile, SymPy, OpenCV, ONNX Runtime, and Apache
TVM FFI distributions; it does not discover native components in arbitrary Python wheels. PyTorch
receives an aggregate SPDX expression check and an exact check of its SLEEF BSL-1.0 license text,
not a component-level native inventory. CI also inventories the npm packages bundled by the
development-only `basedpyright` tool. That Node.js bundle is not repository source or a product
runtime dependency; it is included in the development dependency audit and rejected from product
profiles.

The engine wheel includes a generated Rust third-party license inventory. Python wheels retain the
repository `LICENSE` and `NOTICE`, and the engine wheel also retains its Rust inventory. CI artifacts
record exact dependency and license evidence for the tested profiles. They are audit evidence, not
customer release bundles, and their resolved transitive versions are not product lockfiles.

An on-premises release must carry equivalent notices and any required component source,
replacement, or relinking materials for the exact artifacts it distributes. Clearance is blocked
when a required material is missing or unverified. Hosted services do not by themselves trigger
network-source obligations for these licenses, but distributed or modified third-party components
must still meet their terms. Neither CI reports nor this policy establish blanket legal clearance
for every composed deployment.

## Separate rights and terms

These checks do not establish copyright ownership, contributor authority, or rights in third-party
model checkpoints, proprietary SDKs, runtimes, firmware, drivers, or trademarks. Model weights are
downloaded separately and are not included in this repository or its wheels; each checkpoint's
terms govern its use and redistribution. The tracked documentation media also has its own copyright
and trademark boundaries. Review those exact contents and terms for each release.
