# Commercial use and release guide

Use this page as the repository's source of truth for commercial use and redistribution. Apply the
rules to the exact code, dependencies, models, and binaries in each delivery. The repository source
is licensed under Apache-2.0; third-party components keep their own terms.

CI audits the repository's Rust dependency graph, direct Python declarations, and plugin wheel
profiles; exact profile coverage and limits are described below. The plugin wheels do not declare
vLLM or SGLang; separately installed framework releases and their transitive runtime dependencies
are outside this repository's dependency audit. The framework install profiles in the installation
guide keep that boundary explicit while still testing each plugin with its supported framework
version and target. A release bundle that includes either framework must run a separate
composed-release SBOM and license review. The plugin profiles'
combined observed license union includes Apache-2.0 (the
Python aggregate includes
`Apache-2.0 WITH LLVM-exception`), BSD-2-Clause, BSD-3-Clause (including BSD-3-Clause-Open-MPI),
ISC, MIT (including MIT-CMU), Zlib, PSF-2.0, Unicode-3.0, Unicode-DFS-2016, CNRI-Python,
Python-2.0.1, MPL-2.0, LGPL variants, and GPL-3.0 with GCC-exception-3.1. Python profiles also
include 0BSD, MIT-0, CC0-1.0, Unlicense, BSL-1.0, and the custom `LicenseRef-Supervisor-4.3.0`
term. Unlicense is observed in vLLM Omni product profiles and development-only test profiles;
profile reports distinguish product from development scope. This union does not mean every profile
contains every term; inspect the exact profile report and component license for the artifact being
shipped. The allowlist in `deny.toml` is policy, not evidence that a license occurs in a release.

### Obligations by observed license family

| Topic | No software copy delivered: private use or hosted service | Software copy delivered: on-premises or binary distribution |
| --- | --- | --- |
| All repository code and dependencies | Apache-2.0 permits commercial private changes to this repository. Private use and hosted access without giving a software copy do not, by themselves, trigger the distribution duties in the rows below. Review separate rights for bundled dependencies, models, SDKs, runtimes, firmware, and drivers. | Before giving customers a source tree, binary, container, package, or agent, audit the exact artifact, dependencies, and bundled components; produce a release-specific inventory or SBOM; and meet the applicable notice, source, and relinking duties below. Provide this repository's [LICENSE](https://github.com/furiosa-ai/furiosa-opt-models/blob/main/LICENSE) and readable [NOTICE](https://github.com/furiosa-ai/furiosa-opt-models/blob/main/NOTICE). CI reports cover tested profiles; they are not a customer notice bundle or release clearance. |
| Apache-2.0 components | No source publication duty arises solely from private use or hosted access. | Include the component license and retain notices required by §4; reproduce applicable upstream NOTICE attributions in a NOTICE, source, or documentation; mark modified files. Apache-2.0 grants no general permission to use trademarks. |
| MIT, BSD, ISC, Zlib, PSF, Unicode, CNRI-Python, Python-2.0.1, and Supervisor 4.3.0 | No distribution-triggered recipient notice duty arises without providing a copy. | Retain the exact copyright, license conditions, and disclaimer where required. BSD-3 bars endorsement using contributors' names; Zlib requires marking altered source and not misrepresenting it; PSF/Unicode restrict endorsement; MIT-CMU has an advertising restriction. Supervisor requires binary notices and prominent change/date notices on modified files; its `LICENSES.txt` has separate terms for bundled code. |
| 0BSD, MIT-0, CC0-1.0, and Unlicense | No attribution condition arises without providing a copy. | These terms impose no attribution condition; identify the exact component and license text, and meet any additional terms in a combined expression. |
| BSL-1.0 | No distribution-triggered source duty arises without providing a copy. | Include the copyright notice, license conditions, and disclaimer in materials accompanying object code. It requires neither source publication nor application relinking. CI checks the bundled SLEEF license text. |
| MPL-2.0 | No distribution source duty arises solely from private use or network access. | For executable distributions, make the corresponding Source Code Form available under MPL-2.0 and tell recipients how to obtain it, even if unmodified; also provide source for modified covered files. Unrelated parts of a Larger Work may remain closed. |
| LGPL | No distribution source duty arises solely from private use or network access. | Proprietary product code may stay closed when the exact LGPL duties are met: preserve notices; provide covered library source and changes; for dynamic linking, keep the library replaceable and provide required source and installation/relink instructions; for static incorporation, provide relinkable application object files or equivalent materials. |
| GPL-3.0 with GCC Runtime Library Exception | No distribution source duty arises solely from private use or network access. | Preserve GPL and exception notices and provide source for the distributed GCC runtime library. The exception allows proprietary application code to remain closed when using the covered runtime; it does not extend to unrelated GPL components. |

For SPDX expressions joined with `AND`, meet each license's conditions; for `OR`, identify the
alternative used. An exception in `WITH` applies only to its paired license. Other terms allowed by
`deny.toml` are not evidence of release contents; review the exact profile report and packaged
license before shipment when a release includes an unlisted license family.

## Audit coverage and limits

CI checks the Rust dependency graph, direct repository Python declarations, and resolved plugin
base, each runtime extra, and combined deployment profiles at each profile's supported Python
versions, subject to upstream extra constraints. It checks the plugin test extras in one CPython
3.11 development profile. Source-only direct dependencies are resolved from pinned sdist metadata
and their declared license files without running package build hooks. The matrix does not install
separately distributed framework releases; audit their transitive dependencies in a
composed-release SBOM whenever a release bundle includes them.

The Python audit checks wheel metadata and selected embedded components because package metadata
alone does not establish the license of native or bundled files. Exact Python clarifications bind
the reviewed expression to a package release and artifact digest; a changed artifact must be
reviewed again. A finite scanner covers selected native or embedded components in NumPy, SciPy,
SoundFile, SymPy, OpenCV, ONNX Runtime, and Apache TVM FFI; it does not discover native components
in arbitrary Python wheels. PyTorch receives an aggregate SPDX expression check and an exact check
of its SLEEF BSL-1.0 license text, not a component-level native inventory. CI also inventories npm
packages bundled by the development-only `basedpyright` tool. Standard Cargo tools remain the
Rust policy and inventory sources: Cargo Deny checks the dependency license policy, and Cargo About
generates the Rust license texts.

The generated Rust inventory is checked in because Maturin packages the declared
`license-files` from the source tree, including for direct source-checkout builds. Replacing it
with a release-only generation step would require an additional pre-build mechanism for every
wheel build path. CI regenerates the inventory from the locked graph and verifies that the checked
in file matches; Python wheels retain that inventory and the repository `LICENSE` and `NOTICE`.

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
For MPL, LGPL, and GPL with the GCC exception, CI identifies the license and checks available
license evidence; it does not verify the exact release's required source, relinking materials, or
recipient instructions. Treat those duties as shipment prerequisites and check the exact component
terms. Every CI report marks on-premises release clearance `Not evaluated` because it is not the
customer bundle.
