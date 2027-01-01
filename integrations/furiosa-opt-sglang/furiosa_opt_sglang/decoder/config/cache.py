"""What a decoder serves of the options of SGLang's hierarchical cache and recurrent state."""

from __future__ import annotations

from typing import Final

from furiosa_opt_sglang.config import Contract

# The hierarchical cache's options: a host tier of the engine cache's pages, which the engine
# moves. SGLang resolves the memory fraction to none for an explicit size; its auto-sizing reads
# only the device pools it builds itself.
HOST_TIER: Final = (
    Contract.off(
        "hicache_storage_backend",
        "keeps the hierarchical cache in host memory; omit --hicache-storage-backend",
    ),
    Contract(
        "hicache_host_memory_mode",
        Contract.one_of("cache"),
        "keeps host pages as a cache tier; omit --hicache-host-memory-mode",
    ),
    Contract(
        "hicache_io_backend",
        Contract.one_of("kernel"),
        "moves host pages through the engine; omit --hicache-io-backend",
    ),
    Contract(
        "hicache_mem_layout",
        Contract.one_of("page_first"),
        "keeps host pages in the engine's layout; omit --hicache-mem-layout",
    ),
    Contract.absent(
        "hicache_host_memory_fraction",
        "sizes the hierarchical cache by --hicache-ratio or --hicache-size",
    ),
)

HIERARCHICAL: Final = (
    *HOST_TIER,
    # The memory saver resumes into new storage, while the host tier copies the storage it was
    # built over.
    Contract.off(
        "enable_memory_saver",
        "releases no memory under a hierarchical cache yet; omit --enable-memory-saver",
    ),
)

# A model that keeps recurrent state in SGLang's pools or the plugin's.
STATEFUL: Final = (
    Contract.off(
        "enable_hierarchical_cache", "keeps attention pages in host memory, not recurrent state"
    ),
    Contract.off("enable_int8_mamba_checkpoint"),
    Contract.off("enable_linear_replayssm"),
    Contract.off("enable_linear_replayssm_spec"),
    Contract(
        "mamba_radix_cache_strategy",
        Contract.one_of("auto", "no_buffer"),
        "requires mamba_radix_cache_strategy in ('auto', 'no_buffer')",
    ),
)
RECURRENT: Final = (
    *STATEFUL,
    Contract(
        "mamba_ssm_dtype",
        Contract.one_of(None, "float32"),
        "requires mamba_ssm_dtype in (None, 'float32')",
    ),
)
GATED_DELTA: Final = (
    *STATEFUL,
    Contract(
        "mamba_ssm_dtype",
        Contract.one_of(None, "bfloat16"),
        "requires mamba_ssm_dtype in (None, 'bfloat16')",
    ),
    Contract(
        "disable_radix_cache",
        Contract.one_of(True),
        "requires --disable-radix-cache: cached pages restore no recurrent state",
    ),
)
