# Commercial use and release guide

Use this page as the repository's source of truth for commercial use and redistribution. Apply the
rules to the exact code, dependencies, models, and binaries in each delivery. The repository source
is licensed under Apache-2.0; third-party components keep their own terms.

## Private modifications

You may modify and use this repository commercially under Apache-2.0. Keeping those changes
private does not by itself require publishing them. This permission covers the repository's code,
not separately licensed dependencies, model weights, proprietary SDKs, runtimes, firmware, or
drivers; check their terms for your intended use.

## Hosted service

Providing a hosted service without giving customers copies of the software does not by itself
require publishing source under Apache-2.0, MPL-2.0, LGPL, or GPL with the GCC Runtime Library
Exception. This does not clear separately licensed models, SDKs, runtimes, or other service inputs.
If you provide customers a container, package, agent, or other copy of software, treat those
contents as a distribution and follow the on-premises release steps below.

## On-premises or binary distribution

Before shipment, audit the exact release artifacts and the dependencies they contain. Produce a
release-specific dependency inventory or SBOM, review every resolved license and bundled
component, and prepare all required notices and source materials. The CI report is evidence for
the profiles it tested; it is not a customer notice bundle, release lockfile, or blanket clearance
for a different build.

For this repository's Apache-2.0 code, provide recipients a copy of the
[LICENSE](https://github.com/furiosa-ai/furiosa-opt-models/blob/main/LICENSE), preserve relevant
copyright, attribution, patent, and trademark notices, and include a readable copy of the
[NOTICE](https://github.com/furiosa-ai/furiosa-opt-models/blob/main/NOTICE). Mark files you modified
with prominent change notices. Keep each third-party license and notice with the component that
requires it. Do not ship until the exact artifact has all required notices, source, and relinking
materials.

### Component obligations

- **MPL-2.0:** Preserve the component's notices. When distributing its executable form, make the
  corresponding Source Code Form available under MPL-2.0 and tell recipients how to obtain it, even
  when you did not modify the component. Make source for modified MPL-covered files available under
  MPL-2.0 as well. The rest of a Larger Work can remain closed source if you meet the license's
  requirements for the covered software.
- **LGPL:** Proprietary product code may remain closed. Preserve notices and provide the exact
  LGPL-covered component source, including changes. For dynamically linked components, keep the
  library replaceable and provide the source and installation/relinking instructions required by
  the exact LGPL version. If LGPL code is statically incorporated, also provide the relinkable
  application object files or equivalent materials required by that version.
- **GPL with the GCC Runtime Library Exception:** The exception permits proprietary applications
  to use covered GCC runtime libraries without licensing the application under GPL. Preserve the
  GPL and exception notices and provide the corresponding runtime library source when distributing
  the runtime. The exception does not cover unrelated GPL components.
- **Other third-party terms:** Retain the notices, attribution, source, and other materials required
  by each component's exact license. Unknown or unverified terms block shipment until resolved.

## Audit coverage and limits

CI checks the Rust dependency graph, repository Python declarations, and resolved Python profiles
used to build and test the plugins. A finite scanner covers selected native or embedded components
in NumPy, SciPy, SoundFile, SymPy, OpenCV, ONNX Runtime, and Apache TVM FFI; it does not discover
native components in arbitrary Python wheels. PyTorch receives an aggregate SPDX expression check
and an exact check of its SLEEF BSL-1.0 license text, not a component-level native inventory. CI
also inventories npm packages bundled by the development-only `basedpyright` tool. The engine wheel
retains a generated Rust license inventory, and Python wheels retain the repository `LICENSE` and
`NOTICE`.

`deny.toml` is the shared license allowlist and Cargo Deny policy. Rust crate clarifications use
Cargo Deny's schema there; `python-license-clarifications.toml` records exact Python releases and
source evidence for the Python metadata audit. The Rust inventory generator creates its temporary
Cargo About configuration from `deny.toml`, keeping the accepted-license policy in one place.

The resolved transitive versions in CI are evidence for tested profiles, not a release-specific
lockfile. Re-run the inventory and license review for the exact artifacts you ship. CI does not
establish copyright ownership, contributor authority, or rights to third-party model checkpoints,
proprietary SDKs, runtimes, firmware, drivers, or trademarks. Check those rights and terms
separately for each release.

## Reading the audit result

`SPDX match` and `Source-reviewed` mean the license expression is identified and accepted by the
repository policy. They do not mean an on-premises release is cleared. `Unresolved` means the
expression or required license evidence is incomplete; resolve it before relying on that profile.
For a known MPL, LGPL, or GCC-exception component, follow the component obligations above. Every
CI report marks on-premises release clearance `Not evaluated` because it is not the exact customer
bundle and does not verify that bundle's source, notices, or relinking materials.
