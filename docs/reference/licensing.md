# License checks and distribution scope

The repository's original source code is licensed under Apache-2.0, which permits proprietary modifications and commercial redistribution subject to its license, attribution, and patent terms. The license checks verify declared code and dependency metadata; they do not clear every part of a deployed product for commercial distribution.

## Rust dependency policy

CI runs `cargo-deny` over the Cargo workspace's non-development dependency graph with all features enabled. It rejects unknown license expressions and unapproved sources. `deny.toml` globally allows Apache-2.0 and commonly used commercial-compatible permissive licenses such as MIT, ISC, BSD, CC0, and Zlib. These licenses permit proprietary commercial products when their license-specific conditions are followed; they do not change this repository's Apache-2.0 license, and their texts are retained in the wheel inventory. Crate-scoped exceptions do not extend to Python dependencies.

The engine wheel includes `LICENSE`, `NOTICE`, and a generated `THIRD-PARTY-LICENSES.md`; the vLLM and SGLang plugin wheels include `LICENSE` and `NOTICE`. Apache-2.0 does not require a project to create a `NOTICE` file, but this repository has one with its copyright and attribution, so each wheel preserves it. The root files are the source of truth; package copies are synchronized and CI checks the wheel contents against them. The engine inventory excludes test-only dependencies and comes from its locked Rust runtime/build dependency graph, includes license texts, and records each crate's version and source reference.

After changing the Rust dependency graph or an accepted license clarification, regenerate the checked-in package notices with `scripts/update-third-party-licenses.sh` using cargo-about 0.9.3.

The only non-permissive exception is scoped to `generational-arena 0.2.9` under MPL-2.0. It is transitive through `abi_stable 0.11.3` in the pinned Furiosa compiler/runtime crates; `abi_stable` uses it internally and provides no feature to remove it. Removing this exception requires an upstream ABI-library change or replacement, outside this dependency-policy change. The engine statically includes the unmodified crate; its notice retains the MPL-2.0 text and exact source link. Downstream distributors must preserve that notice and source availability. If they modify an MPL-covered file, that file's source and modifications remain subject to MPL-2.0; unrelated product files may remain proprietary.

`CDLA-Permissive-2.0` is used only by `webpki-roots` through the Rust test-only `ureq` dependency. It is excluded from the engine wheel's dependency inventory and from the runtime/build license allowlist.

## Python dependency audit boundary

CI queries PyPI's SPDX `License-Expression` metadata for direct Python requirements declared in the repository's `pyproject.toml` files, including optional extras and build/development tools. It checks expressions that PyPI provides against the Rust global allowlist of permissive licenses and writes the results to the workflow summary; the Rust crate-specific MPL exception does not apply. The query does not download wheels.

Some projects publish only legacy free-text license metadata, which this check does not interpret. Those entries are reported as unresolved. The Python plugins do not lock their full runtime dependency graphs here, so this check does not certify transitive Python dependencies or resolve every platform-specific installation. Review unresolved direct packages and the installed dependency graph for the target product before distribution.

## What is outside these checks

The checks do not establish copyright ownership, verify that every contributor had authority to license their contributions, or verify a contributor agreement. They also do not audit model checkpoint terms, vendor SDK/runtime/firmware/driver terms, or trademark rights. Resolve those separately for the exact release contents and deployment.

## Separate distribution terms

Model checkpoints are downloaded separately and are not included in this repository or its wheels. A checkpoint's own model card and license govern its use. The supported model list is not a grant to redistribute or commercially use checkpoint weights; for example, MiniMax H3 weights are subject to MiniMax's separate terms.

The NPU compiler, SDK, runtime, firmware, and driver have separate vendor terms. The Apache-2.0 license also does not grant rights to FuriosaAI trademarks or logos.

The tracked media inventory consists of the documentation favicon, logo, and stack diagrams; no model checkpoint weights are tracked in this repository.
