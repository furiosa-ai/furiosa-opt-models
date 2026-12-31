# Commercial use and release guide

Use this page as the repository's source of truth for commercial use and redistribution. Apply the
rules to the exact code, dependencies, models, and binaries in each delivery. The repository source
is licensed under Apache-2.0; third-party components keep their own terms.

Apache-2.0 permits commercial private modifications; keeping your changes private alone does not
require publishing them. A hosted service that gives customers no software copy does not trigger
the distribution source duties listed below. Separately licensed dependencies, models, SDKs,
runtimes, firmware, and drivers still need review. A container, package, agent, or other copy given
to a customer is a distribution. Before shipment, audit the exact artifact and dependencies,
produce a release-specific inventory or SBOM, and prepare required notices and source or relinking
materials. CI covers only its tested profiles; it is not a customer notice bundle, release lockfile,
or blanket clearance for another build.

For this repository's Apache-2.0 code, provide recipients a copy of the
[LICENSE](https://github.com/furiosa-ai/furiosa-opt-models/blob/main/LICENSE), preserve the
notices Apache-2.0 §4 requires, and include a readable copy of the
[NOTICE](https://github.com/furiosa-ai/furiosa-opt-models/blob/main/NOTICE). Mark files you
modified with prominent change notices. Keep each third-party license and notice with the
component that requires it.

### Obligations by observed license family

The checked-in Rust inventory and tested Python product-profile reports together have observed
Apache-2.0 (including a Python aggregate with LLVM-exception), BSD-2-Clause, BSD-3-Clause
(including BSD-3-Clause-Open-MPI), ISC, MIT (including MIT-CMU), Zlib, PSF-2.0, Unicode-3.0,
Unicode-DFS-2016, CNRI-Python, Python-2.0.1, MPL-2.0, LGPL variants, and GPL-3.0 with
GCC-exception-3.1. Python reports also include 0BSD, MIT-0, CC0-1.0, Unlicense, BSL-1.0, and the
custom `LicenseRef-Supervisor-4.3.0` term. This is the observed union, not a promise that every
release profile contains every term; inspect the exact report and component license for the
artifact being shipped. The allowlist in `deny.toml` is policy, not evidence that a license occurs
in a release. Other allowed identifiers, including Artistic-2.0, BlueOak-1.0.0, and
CDLA-Permissive-2.0, are not shown in the current Rust inventory or tested Python product reports.

| License family | No customer copy: private use or hosted service | Customer copy: on-premises or binary distribution |
| --- | --- | --- |
| Apache-2.0 | Private commercial modifications and hosted access alone do not require publishing source. | Provide the license; retain notices required by §4; reproduce applicable upstream NOTICE attributions in a NOTICE, source, or documentation; mark modified files. Apache-2.0 grants no general permission to use trademarks and does not require source publication. |
| MIT, BSD, ISC, Zlib, PSF, Unicode, CNRI-Python, Python-2.0.1, and Supervisor 4.3.0 | No distribution-triggered recipient notice duty arises solely from private use or hosted access without a copy. | Retain the exact copyright, license conditions, and disclaimer where required. BSD-3 bars endorsement using contributors' names; Zlib requires marking altered source and not misrepresenting it; PSF/Unicode restrict endorsement; MIT-CMU has an advertising restriction. Supervisor requires binary notices and prominent change/date notices on modified files; its `LICENSES.txt` has separate terms for bundled code. |
| 0BSD, MIT-0, CC0-1.0, and Unlicense | No attribution condition arises solely from private use or hosted access. | These terms impose no attribution condition; identify the exact component and license text, and meet any additional terms in a combined expression. |
| BSL-1.0 | No distribution-triggered source duty arises solely from private use or hosted access without a copy. | Include the copyright notice, license conditions, and disclaimer in materials accompanying object code. It requires neither source publication nor application relinking. CI checks the bundled SLEEF license text. |
| MPL-2.0 | Private use or network access without giving a copy does not trigger its distribution source duty. | For executable distributions, make the corresponding Source Code Form available under MPL-2.0 and tell recipients how to obtain it, even if unmodified; also provide source for modified covered files. Unrelated parts of a Larger Work may remain closed. |
| LGPL | Private use or network access without giving a copy does not trigger its distribution source duty. | Proprietary product code may stay closed when the exact LGPL duties are met: preserve notices; provide covered library source and changes; for dynamic linking, keep the library replaceable and provide required source and installation/relink instructions; for static incorporation, provide relinkable application object files or equivalent materials. |
| GPL-3.0 with GCC Runtime Library Exception | Private use or network access without giving a copy does not trigger its distribution source duty. | Preserve GPL and exception notices and provide source for the distributed GCC runtime library. The exception allows proprietary application code to remain closed when using the covered runtime; it does not extend to unrelated GPL components. |

CC-BY-3.0 is allowed by policy but is not listed in the checked-in Rust inventory or tested Python
product reports. If an exact release report includes it, credit the creator, name the work, link the
license, and indicate changes; do not imply endorsement. Other allowed identifiers, including
Artistic-2.0, BlueOak-1.0.0, and CDLA-Permissive-2.0, are likewise not shown in those inventories;
review their exact terms if they occur in a release.

For SPDX expressions joined with `AND`, meet each license's conditions; for `OR`, identify the
alternative used. An exception in `WITH` applies only to its paired license. Other terms allowed by
`deny.toml` are not evidence of release contents; review the exact profile report and packaged
license before shipment when a release includes an unlisted license family.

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
For MPL, LGPL, and GPL with the GCC exception, CI identifies the license and checks available
license evidence; it does not verify the exact release's required source, relinking materials, or
recipient instructions. Treat those duties as shipment prerequisites and check the exact component
terms. Every CI report marks on-premises release clearance `Not evaluated` because it is not the
customer bundle.
