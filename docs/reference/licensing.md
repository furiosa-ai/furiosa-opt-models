# License checks and distribution scope

The repository's original source code is licensed under Apache-2.0, which permits proprietary modifications and commercial redistribution subject to its license, attribution, and patent terms. CI checks repository code and the dependency environments used by its build and test workflows; it does not clear every item in a deployed product for commercial distribution.

## Rust dependencies

`cargo-deny` checks all workspace features and target-specific dependencies, including build, development, and test dependencies. It rejects unknown license expressions and unapproved sources. `deny.toml` is the single license policy source for Rust, Python, and Go checks. An allowed license permits the intended commercial use under its own terms; the allowlist does not fulfill attribution, notice, or source obligations.

The engine wheel includes `LICENSE`, `NOTICE`, and a generated `THIRD-PARTY-LICENSES.md`; each plugin wheel includes `LICENSE` and `NOTICE`. Root license and notice files are the source of truth, and CI checks that packaged copies match them. The generated Rust inventory records runtime and build dependencies and includes their license texts; it excludes dev and test dependencies, which `cargo-deny` still checks.

MPL-2.0 permits commercial distribution of larger proprietary works, but requires preserving its notices and making MPL-covered source available to recipients. If an MPL-covered file is modified, that file and its modifications must remain available under MPL-2.0. Unrelated product source can remain proprietary; MPL-2.0 does not relicense surrounding code.

The allowlist and artifact inventory serve separate purposes: the allowlist accepts license terms, while the inventory preserves attribution and license text for included code. A permitted license can still require notices, attribution, or covered-file source disclosure.

## Python dependencies

The direct metadata check discovers every repository `pyproject.toml` and checks runtime requirements, optional extras, build-system requirements, and development groups. It reads PyPI SPDX license expressions without downloading wheels. `AND` requires every term to be approved; `OR` requires at least one approved alternative. Unknown, invalid, or disallowed expressions fail CI. For exact releases whose PyPI metadata lacks an SPDX expression, `python-license-clarifications.toml` records manually reviewed license evidence with source URLs and SHA-256 fingerprints; CI verifies that evidence.

Installed-environment scans check resolved package closures used by CI. The root development group and locked wheel-build group are scanned separately. The framework matrix runs for each enabled plugin and uses vLLM {{ vllm_version }}'s `empty` profile or SGLang {{ sglang_version }}'s `srt_empty` profile; it derives CPython minor versions from each plugin's declared `requires-python` range. For every version it installs CPU PyTorch, the corresponding built plugin wheel, and the plugin's `test,diffusion` extras. This union covers the declared plugin extras, including vLLM Omni and suffix dependencies, and includes XGrammar from SGLang's default dependencies. The scanner checks each installed package's exact version and license expression or exact source-reviewed clarification against `deny.toml`; unresolved licenses fail closed. It verifies every upstream `License-File` metadata entry remains in that distribution's `.dist-info` directory, lists packages without that metadata, and fails for those packages when a license requiring retained text has no installed license or notice file. Unknown obligations with no such file require manual release review and fail closed.

Each enabled framework/Python matrix entry uploads a JSON dependency/license report and a ZIP containing the non-empty contents of each installed `License-File` entry and discovered license/notice files from that exact CI environment. CI validates both artifacts and retains them for 90 days as audit evidence; they are not customer release bundles. Framework versions are pinned and plugin extras are specified for the scan, but the resolved transitive package versions are not locked in `uv.lock`; a release that resolves different packages must repeat the audit and retain its own report and notices. The framework matrix installs and audits every supported CPython minor version; behavioral tests continue to run on the standard CI Python version.

The Python installer retains wheel `License-File` contents under package `.dist-info` directories, and the closure scan verifies files declared by installed package metadata. The check does not synthesize a combined Python notice file or recover notices omitted by an upstream distribution. An on-premises product bundle must preserve installed `.dist-info` license files; if it strips package metadata, its release process must assemble equivalent notices from the resolved package artifacts.

The framework matrix runs on Linux x86_64 and covers every Python version declared by the plugin manifests. Frameworks are installed separately from plugin wheels, so those wheels do not request stock CUDA framework distributions. Isolated build environments used to build external framework source distributions are not part of the installed-environment scan.

## Go dependencies

When Go modules are present, CI discovers every `go.mod`, requires its adjacent non-empty `go.sum`, and runs `go-licenses` against each module's `./...` package graph with test imports included. The read-only scan derives its accepted SPDX names from `deny.toml` and fails on unknown or unapproved licenses. It audits dependencies referenced by repository Go code and tests; test-only dependencies are not thereby considered shipped. A distributed Go artifact needs its own release inventory and any required notices or source offers.

## What these checks do not cover

The checks do not establish copyright ownership, confirm contributor authority or agreements, or audit model checkpoint terms, vendor SDK/runtime/firmware/driver terms, or trademark rights. Resolve those separately for the exact release contents and deployment.

Model checkpoints are downloaded separately and are not included in this repository or its wheels. A checkpoint's model card and license govern its use. The supported model list does not grant rights to redistribute or commercially use checkpoint weights; MiniMax H3 weights, for example, have separate terms.

The NPU compiler, SDK, runtime, firmware, and driver have separate vendor terms. Apache-2.0 also does not grant rights to FuriosaAI trademarks or logos. The tracked media inventory consists of the documentation favicon, logo, and stack diagrams; no model checkpoint weights are tracked in this repository.
