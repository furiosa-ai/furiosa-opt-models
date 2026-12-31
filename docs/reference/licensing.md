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

### Obligations by observed license family

The checked-in Rust inventory currently records Apache-2.0, BSD-2-Clause, CC0-1.0, ISC, MIT,
MPL-2.0, Unicode-DFS-2016, Unicode-3.0, and Zlib. Python audit reports vary by framework and
profile; they identify resolved packages and scanned components for that exact environment. The
allowlist in `deny.toml` is policy, not proof that a license is present in a release.
Other allowed identifiers, including Artistic-2.0, BlueOak-1.0.0, and CDLA-Permissive-2.0, are not
shown by the checked-in Rust inventory or Python source-review records; consult the exact profile
report before deciding whether their terms apply to a release.

- **Apache-2.0:** For distributed components, include the license and preserve relevant copyright,
  patent, trademark, and attribution notices. If the source includes a NOTICE, reproduce its
  applicable attributions in a NOTICE file, source, or accompanying documentation. Prominently mark
  modified files. Apache-2.0 grants no general trademark permission and does not require publishing
  source for a binary distribution.
- **MIT, BSD, ISC, Zlib, PSF-2.0, and Unicode licenses:** Reproduce the exact copyright, license
  conditions, and disclaimers in the distribution or its accompanying materials. BSD-3-Clause
  prohibits using contributors' names to endorse a product; Zlib requires marking altered source
  and not misrepresenting it as the original. PSF and Unicode terms also restrict using their names
  to endorse or promote products without permission.
- **CC0-1.0:** It imposes no attribution condition. Keep any separate terms in a combined
  expression; the release inventory should still identify the component and exact license text.
- **Unlicense:** It dedicates the work to the public domain where possible and otherwise grants
  broad permission, without an attribution condition. Meet any other conditions in a combined
  license expression.
- **CC-BY-3.0:** It is allowed by policy but is not listed in the checked-in Rust inventory or
  source-reviewed Python records. If the exact release report includes it, credit the creator, name
  the work, link the license, and indicate changes; do not imply endorsement.
- **BSL-1.0:** The Python artifact audit checks the bundled SLEEF license text. For binary
  redistribution, provide the copyright notice, license conditions, and disclaimer in accompanying
  materials as required by the license. BSL-1.0 does not require source publication or application
  relinking.
- **MPL-2.0:** Preserve notices. When distributing executable form, make the corresponding Source
  Code Form available under MPL-2.0 and tell recipients how to obtain it, even if the component is
  unmodified. Also provide source for modified covered files. Unrelated parts of a Larger Work may
  remain closed if the MPL requirements for covered files are met.
- **LGPL:** Proprietary product code may remain closed when the exact LGPL obligations are met.
  Preserve notices and provide the covered component source, including changes. For dynamic
  linking, keep the library replaceable and provide the source and installation or relinking
  instructions required by that LGPL version. For static incorporation, provide the relinkable
  application object files or equivalent materials required by that version.
- **GPL-3.0 with GCC Runtime Library Exception:** Preserve the GPL and exception notices and provide
  source for the distributed GCC runtime library. The exception permits proprietary application
  code to remain closed when using a covered runtime; it does not extend to unrelated GPL
  components.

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
