# License checks and distribution scope

The repository's original source code is licensed under Apache-2.0. The license checks verify declared code and dependency metadata; they do not clear every part of a deployed product for commercial distribution.

## Rust dependency policy

CI runs `cargo-deny` over the complete Cargo workspace with all features enabled. It rejects unknown license expressions and unapproved sources. `deny.toml` is the policy source; `about.toml` is checked against its SPDX allowlist so the dependency inventory and gate use the same approved licenses.

The engine wheel includes `LICENSE`, `NOTICE`, and a generated `THIRD-PARTY-LICENSES.md`; the vLLM and SGLang plugin wheels include `LICENSE` and `NOTICE`. CI opens all three wheel archives and verifies those files match their checked-in source copies. The engine inventory comes from its locked Rust dependency graph, includes license texts, and records each crate's version and source reference.

After changing the Rust dependency graph or an accepted license clarification, regenerate the checked-in package notices with `scripts/update-third-party-licenses.sh` using cargo-about 0.9.3.

The allowlist accepts MPL-2.0 because it permits commercial distribution and proprietary code in separate files. The engine statically includes unmodified `generational-arena 0.2.9`; its notice retains the MPL-2.0 text and points to the exact crate source. Downstream distributors must preserve that notice and source availability. If they modify an MPL-covered file, that file's source and modifications remain subject to MPL-2.0; unrelated product files may remain proprietary. This is a file-level limitation, not an Apache relicensing of the dependency.

## Python dependency audit boundary

CI queries PyPI's SPDX `License-Expression` metadata for direct Python requirements declared in the repository's `pyproject.toml` files, including optional extras and build/development tools. It checks expressions that PyPI provides against the approved SPDX set and writes the results to the workflow summary. The query does not download wheels.

Some projects publish only legacy free-text license metadata, which this check does not interpret. Those entries are reported as unresolved. The Python plugins do not lock their full runtime dependency graphs here, so this check does not certify transitive Python dependencies or resolve every platform-specific installation. Review unresolved direct packages and the installed dependency graph for the target product before distribution.

## What is outside these checks

The checks do not establish copyright ownership, verify that every contributor had authority to license their contributions, or verify a contributor agreement. They also do not audit model checkpoint terms, vendor SDK/runtime/firmware/driver terms, or trademark rights. Resolve those separately for the exact release contents and deployment.

## Separate distribution terms

Model checkpoints are downloaded separately and are not included in this repository or its wheels. A checkpoint's own model card and license govern its use. The supported model list is not a grant to redistribute or commercially use checkpoint weights; for example, MiniMax H3 weights are subject to MiniMax's separate terms.

The NPU compiler, SDK, runtime, firmware, and driver have separate vendor terms. The Apache-2.0 license also does not grant rights to FuriosaAI trademarks or logos.

The tracked media inventory consists of the documentation favicon, logo, and stack diagrams; no model checkpoint weights are tracked in this repository.
