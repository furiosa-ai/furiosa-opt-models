# License checks and distribution scope

The repository's original source code is licensed under Apache-2.0, which permits proprietary modifications and commercial redistribution subject to its license, attribution, and patent terms. The license checks verify declared code and dependency metadata; they do not clear every part of a deployed product for commercial distribution.

## Rust dependency policy

CI runs `cargo-deny` over the Cargo workspace's non-development dependency graph with all features enabled. It rejects unknown license expressions and unapproved sources. `deny.toml` is the single SPDX policy source for both Rust and Python checks. It allows Apache-2.0 and commonly used permissive licenses such as MIT, ISC, BSD, Boost Software License 1.0, CC0, and Zlib, which permit proprietary commercial products subject to their license-specific conditions. It also allows MPL-2.0 under its file-level source obligations. Cargo-about's temporary report configuration is generated from this policy; third-party license texts are retained in the wheel inventory.

The engine wheel includes `LICENSE`, `NOTICE`, and a generated `THIRD-PARTY-LICENSES.md`; the vLLM and SGLang plugin wheels include `LICENSE` and `NOTICE`. Apache-2.0 does not require a project to create a `NOTICE` file, but this repository has one with its copyright and attribution, so each wheel preserves it. The root files are the source of truth; package copies are synchronized and CI checks the wheel contents against them. The engine inventory excludes test-only dependencies and comes from its locked Rust runtime/build dependency graph, includes license texts, and records each crate's version and source reference.

After changing the Rust dependency graph or an accepted license clarification, regenerate the checked-in package notices with `scripts/update-third-party-licenses.sh` using cargo-about 0.9.3.

MPL-2.0 is a file-level copyleft license that permits commercial redistribution and proprietary larger works. Distributors must preserve the MPL notice and make the covered source available to recipients. If an MPL-covered file is modified, that file and its modifications must remain available under MPL-2.0; unrelated product source may remain proprietary. This file-level obligation applies only to MPL-covered files and does not relicense surrounding product code.

Boost Software License 1.0 permits commercial use, proprietary modifications, and distribution. Preserve its complete license notice when redistributing the covered component.

The dependency inventory distinguishes runtime/build dependencies from development-only dependencies. Licenses used only by tests or development tools are not presented as bundled runtime terms.

## Go dependency audit

When the repository contains Go modules, CI discovers every `go.mod`, requires a non-empty adjacent `go.sum`, and runs `go-licenses` over each module's `./...` package graph with test imports included. The scanner runs in read-only module mode and derives its allowed SPDX license names from `deny.toml`. This covers Go dependencies imported by module code and tests; it does not imply that test-only dependencies are shipped. If a Go binary or library is distributed, its release process must separately include the notices and source offers required by the exact dependency licenses.

## Python dependency audit boundary

CI queries PyPI's SPDX `License-Expression` metadata for direct Python requirements declared in the repository's `pyproject.toml` files, including optional extras and build/development tools. It checks expressions against the SPDX allowlist in `deny.toml` using license-choice semantics: every `AND` term must be approved and at least one `OR` alternative must be approved. Unknown, invalid, or disallowed expressions fail the CI gate. For exact releases with missing PyPI SPDX metadata, `python-license-clarifications.toml` records manually checked source license files, URLs, and SHA-256 fingerprints; CI verifies those fingerprints. These clarifications apply only to the named package version; later versions fail closed until metadata or a new source review is available. The query does not download wheels.

For a version range, this metadata check evaluates the newest non-yanked release matching each declared constraint; it does not claim that every version in the range has been reviewed or that the result is the exact version in a released product. A release audit must use its resolved package lock or bill of materials.

This check covers direct declarations only, not transitive Python dependencies. Supported installation profiles are listed in [Installation](../getting-started/installation.md#prerequisites): Linux x86_64, with each plugin's Python range declared in its `pyproject.toml`. The CI license step checks metadata candidates for declared requirements; runtime suites currently exercise CPython 3.11 on Linux x86_64. The repository `uv.lock` covers development tools and does not lock serving runtime profiles. The serving frameworks are installed separately using their device-agnostic `empty` and `srt_empty` profiles, so the plugin wheels do not ask a resolver to select a CUDA framework distribution. A release audit still needs a release-specific lock or BOM for each supported framework, Python, and platform profile, then a license scan of every resolved package. The current gate does not claim transitive closure coverage for those unpinned profiles.

## What is outside these checks

The checks do not establish copyright ownership, verify that every contributor had authority to license their contributions, or verify a contributor agreement. They also do not audit model checkpoint terms, vendor SDK/runtime/firmware/driver terms, or trademark rights. Resolve those separately for the exact release contents and deployment.

## Separate distribution terms

Model checkpoints are downloaded separately and are not included in this repository or its wheels. A checkpoint's own model card and license govern its use. The supported model list is not a grant to redistribute or commercially use checkpoint weights; for example, MiniMax H3 weights are subject to MiniMax's separate terms.

The NPU compiler, SDK, runtime, firmware, and driver have separate vendor terms. The Apache-2.0 license also does not grant rights to FuriosaAI trademarks or logos.

The tracked media inventory consists of the documentation favicon, logo, and stack diagrams; no model checkpoint weights are tracked in this repository.
