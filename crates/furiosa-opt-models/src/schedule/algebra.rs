//! Closed schedule algebra: hardware mappings, execution methods, boundary transfers, and schema
//! export.

use serde::{Deserialize, Serialize};
use std::marker::ConstParamTy;

/// Memory tier where a tensor resides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum MemoryLevel {
    Hbm,
    Dm,
    Trf,
    Vrf,
}

impl MemoryLevel {
    /// Every variant in canonical schema order.
    pub const ALL: [Self; 4] = [Self::Hbm, Self::Dm, Self::Trf, Self::Vrf];

    /// Canonical variant name matching serialized JSON.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hbm => "Hbm",
            Self::Dm => "Dm",
            Self::Trf => "Trf",
            Self::Vrf => "Vrf",
        }
    }

    /// Const-evaluable equality for compile-time mapping checks.
    pub const fn is_same(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Hbm, Self::Hbm)
                | (Self::Dm, Self::Dm)
                | (Self::Trf, Self::Trf)
                | (Self::Vrf, Self::Vrf)
        )
    }
}

/// Hardware execution engine for a scheduled leaf operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum Engine {
    Main,
    Sub,
    Tdma,
    Pdma,
}

impl Engine {
    /// Every variant in canonical schema order.
    pub const ALL: [Self; 4] = [Self::Main, Self::Sub, Self::Tdma, Self::Pdma];

    /// Canonical variant name matching serialized JSON.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Main => "Main",
            Self::Sub => "Sub",
            Self::Tdma => "Tdma",
            Self::Pdma => "Pdma",
        }
    }
}

/// Numerical format used by a scheduled operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum Quantization {
    Bf16,
    Fp8,
    Nvfp4,
}

impl Quantization {
    /// Every variant in canonical schema order.
    pub const ALL: [Self; 3] = [Self::Bf16, Self::Fp8, Self::Nvfp4];

    /// Canonical variant name matching serialized JSON.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "Bf16",
            Self::Fp8 => "Fp8",
            Self::Nvfp4 => "Nvfp4",
        }
    }
}

/// Boundary conversion path between differing producer and consumer mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum Transfer {
    Noop,
    Switch,
    Tdma,
    Pdma,
    Hbm,
}

impl Transfer {
    /// Every variant in canonical schema order.
    pub const ALL: [Self; 5] = [Self::Noop, Self::Switch, Self::Tdma, Self::Pdma, Self::Hbm];

    /// Canonical variant name matching serialized JSON.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Noop => "Noop",
            Self::Switch => "Switch",
            Self::Tdma => "Tdma",
            Self::Pdma => "Pdma",
            Self::Hbm => "Hbm",
        }
    }

    pub(crate) const fn engine(self) -> Engine {
        match self {
            Self::Noop => Engine::Main,
            Self::Switch => Engine::Sub,
            Self::Tdma => Engine::Tdma,
            Self::Pdma | Self::Hbm => Engine::Pdma,
        }
    }
}

/// Loop tiling and pipeline depth carried as part of a tensor's mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub struct SequenceMapping {
    pub tile_rows: u16,
    pub depth: u8,
}

impl SequenceMapping {
    /// Maximum supported pipeline buffering depth.
    pub const MAX_DEPTH: u8 = 3;

    /// Canonical serialized field names in declaration order.
    pub const FIELDS: &'static [&'static str] = &["tile_rows", "depth"];

    /// Returns whether `tile_rows` and `depth` satisfy hardware loop bounds.
    pub const fn is_legal(&self) -> bool {
        self.tile_rows > 0 && self.depth >= 1 && self.depth <= Self::MAX_DEPTH
    }

    /// Const-evaluable equality for compile-time mapping checks.
    pub const fn is_same(&self, other: &Self) -> bool {
        self.tile_rows == other.tile_rows && self.depth == other.depth
    }
}

/// Complete placement of a tensor across memory tiers, hardware slices, and loop tiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub struct Mapping {
    pub memory: MemoryLevel,
    pub chip: u8,
    pub cluster: u8,
    pub pe: u8,
    pub slice_factor: u8,
    pub sequence: SequenceMapping,
    pub sram_pages: u8,
}

impl Mapping {
    /// Maximum clusters per chip.
    pub const MAX_CLUSTER: u8 = 2;
    /// Maximum PEs per cluster.
    pub const MAX_PE: u8 = 4;
    /// Maximum slices per PE.
    pub const MAX_SLICE_FACTOR: u8 = 64;
    /// Maximum total slices per chip (`cluster * pe * slice_factor`).
    pub const MAX_SLICES: u16 = 512;
    /// Maximum 32 KiB SRAM pages per slice.
    pub const MAX_SRAM_PAGES: u8 = 16;

    /// Canonical serialized field names in declaration order.
    pub const FIELDS: &'static [&'static str] = &[
        "memory",
        "chip",
        "cluster",
        "pe",
        "slice_factor",
        "sequence",
        "sram_pages",
    ];

    /// Returns whether every hardware hierarchy, slice, SRAM page, and sequence bound holds.
    pub const fn is_legal(&self) -> bool {
        let slices = (self.cluster as u32) * (self.pe as u32) * (self.slice_factor as u32);
        self.chip >= 1
            && self.cluster >= 1
            && self.cluster <= Self::MAX_CLUSTER
            && self.pe >= 1
            && self.pe <= Self::MAX_PE
            && self.slice_factor >= 1
            && self.slice_factor <= Self::MAX_SLICE_FACTOR
            && slices <= Self::MAX_SLICES as u32
            && self.sram_pages <= Self::MAX_SRAM_PAGES
            && self.sequence.is_legal()
    }

    /// Const-evaluable equality for compile-time boundary checks.
    pub const fn is_same(&self, other: &Self) -> bool {
        self.memory.is_same(other.memory)
            && self.chip == other.chip
            && self.cluster == other.cluster
            && self.pe == other.pe
            && self.slice_factor == other.slice_factor
            && self.sequence.is_same(&other.sequence)
            && self.sram_pages == other.sram_pages
    }
}

/// Execution engine and numerical precision of a leaf operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub struct Method {
    pub engine: Engine,
    pub quantization: Quantization,
}

impl Method {
    /// Canonical serialized field names in declaration order.
    pub const FIELDS: &'static [&'static str] = &["engine", "quantization"];
}

#[derive(Serialize)]
struct EnumSchema {
    #[serde(rename = "MemoryLevel")]
    memory_level: [&'static str; 4],
    #[serde(rename = "Engine")]
    engine: [&'static str; 4],
    #[serde(rename = "Quantization")]
    quantization: [&'static str; 3],
    #[serde(rename = "Transfer")]
    transfer: [&'static str; 5],
}

#[derive(Serialize)]
struct StructSchema {
    #[serde(rename = "SequenceMapping")]
    sequence_mapping: &'static [&'static str],
    #[serde(rename = "Mapping")]
    mapping: &'static [&'static str],
    #[serde(rename = "Method")]
    method: &'static [&'static str],
}

#[derive(Serialize)]
struct Schema {
    enums: EnumSchema,
    structs: StructSchema,
}

/// Returns whether converting from `from` to `to` over `transfer` is legal.
pub const fn is_legal_convert(from: Mapping, to: Mapping, transfer: Transfer) -> bool {
    from.is_legal() && to.is_legal() && (from.is_same(&to) || !matches!(transfer, Transfer::Noop))
}

/// Deterministic JSON schema describing all closed enum variants and struct field names.
pub fn schema_json() -> String {
    let schema = Schema {
        enums: EnumSchema {
            memory_level: MemoryLevel::ALL.map(MemoryLevel::name),
            engine: Engine::ALL.map(Engine::name),
            quantization: Quantization::ALL.map(Quantization::name),
            transfer: Transfer::ALL.map(Transfer::name),
        },
        structs: StructSchema {
            sequence_mapping: SequenceMapping::FIELDS,
            mapping: Mapping::FIELDS,
            method: Method::FIELDS,
        },
    };
    match serde_json::to_string_pretty(&schema) {
        Ok(json) => json,
        Err(_) => unreachable!("static schedule schema always serializes to JSON"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const LEGAL_DM: Mapping = Mapping {
        memory: MemoryLevel::Dm,
        chip: 1,
        cluster: 2,
        pe: 4,
        slice_factor: 64,
        sequence: SequenceMapping {
            tile_rows: 64,
            depth: 2,
        },
        sram_pages: 16,
    };

    const LEGAL_HBM: Mapping = Mapping {
        memory: MemoryLevel::Hbm,
        chip: 1,
        cluster: 1,
        pe: 4,
        slice_factor: 32,
        sequence: SequenceMapping {
            tile_rows: 32,
            depth: 1,
        },
        sram_pages: 0,
    };

    /// Legal hardware mappings pass and boundary violations are rejected at const time.
    #[test]
    fn mapping_legality_checks_hardware_bounds() {
        assert!(LEGAL_DM.is_legal());
        assert!(LEGAL_HBM.is_legal());

        let too_many_pages = Mapping {
            sram_pages: 17,
            ..LEGAL_DM
        };
        assert!(!too_many_pages.is_legal());

        let too_many_slices = Mapping {
            slice_factor: 65,
            ..LEGAL_DM
        };
        assert!(!too_many_slices.is_legal());

        let cluster_overflow = Mapping {
            cluster: 3,
            ..LEGAL_DM
        };
        assert!(!cluster_overflow.is_legal());

        let zero_tile_rows = Mapping {
            sequence: SequenceMapping {
                tile_rows: 0,
                depth: 1,
            },
            ..LEGAL_DM
        };
        assert!(!zero_tile_rows.is_legal());

        let depth_too_deep = Mapping {
            sequence: SequenceMapping {
                tile_rows: 64,
                depth: 4,
            },
            ..LEGAL_DM
        };
        assert!(!depth_too_deep.is_legal());

        let zero_depth = Mapping {
            sequence: SequenceMapping {
                tile_rows: 64,
                depth: 0,
            },
            ..LEGAL_DM
        };
        assert!(!zero_depth.is_legal());

        let zero_chip = Mapping {
            chip: 0,
            ..LEGAL_DM
        };
        assert!(!zero_chip.is_legal());
    }

    /// Boundary conversion rejects `Noop` across differing mappings and accepts explicit transfers.
    #[test]
    fn convert_legality_requires_transfer_on_mapping_change() {
        assert!(is_legal_convert(LEGAL_DM, LEGAL_DM, Transfer::Noop));
        assert!(!is_legal_convert(LEGAL_HBM, LEGAL_DM, Transfer::Noop));

        for transfer in [
            Transfer::Switch,
            Transfer::Tdma,
            Transfer::Pdma,
            Transfer::Hbm,
        ] {
            assert!(is_legal_convert(LEGAL_HBM, LEGAL_DM, transfer));
        }

        let illegal = Mapping {
            sram_pages: 17,
            ..LEGAL_DM
        };
        assert!(!is_legal_convert(LEGAL_HBM, illegal, Transfer::Tdma));
        assert!(!is_legal_convert(illegal, LEGAL_DM, Transfer::Tdma));
    }

    /// Schema JSON is deterministic, valid, and matches every closed enum variant and struct field.
    #[test]
    fn schema_json_exports_exact_closed_vocabulary() {
        let first = schema_json();
        let second = schema_json();
        assert_eq!(first, second);

        let parsed: Value = serde_json::from_str(&first).expect("valid schema JSON");
        assert_eq!(
            parsed["enums"]["MemoryLevel"],
            serde_json::json!(["Hbm", "Dm", "Trf", "Vrf"])
        );
        assert_eq!(
            parsed["enums"]["Engine"],
            serde_json::json!(["Main", "Sub", "Tdma", "Pdma"])
        );
        assert_eq!(
            parsed["enums"]["Quantization"],
            serde_json::json!(["Bf16", "Fp8", "Nvfp4"])
        );
        assert_eq!(
            parsed["enums"]["Transfer"],
            serde_json::json!(["Noop", "Switch", "Tdma", "Pdma", "Hbm"])
        );
        assert_eq!(
            parsed["structs"]["SequenceMapping"],
            serde_json::json!(["tile_rows", "depth"])
        );
        assert_eq!(
            parsed["structs"]["Mapping"],
            serde_json::json!([
                "memory",
                "chip",
                "cluster",
                "pe",
                "slice_factor",
                "sequence",
                "sram_pages"
            ])
        );
        assert_eq!(
            parsed["structs"]["Method"],
            serde_json::json!(["engine", "quantization"])
        );

        for (value, fields) in [
            (
                serde_json::to_value(LEGAL_DM.sequence).expect("serialize SequenceMapping"),
                SequenceMapping::FIELDS,
            ),
            (
                serde_json::to_value(LEGAL_DM).expect("serialize Mapping"),
                Mapping::FIELDS,
            ),
            (
                serde_json::to_value(Method {
                    engine: Engine::Main,
                    quantization: Quantization::Bf16,
                })
                .expect("serialize Method"),
                Method::FIELDS,
            ),
        ] {
            let actual: Vec<&str> = value
                .as_object()
                .expect("struct JSON object")
                .keys()
                .map(String::as_str)
                .collect();
            for field in fields {
                assert!(actual.contains(field), "missing field {field}");
            }
            assert_eq!(actual.len(), fields.len());
        }

        for level in MemoryLevel::ALL {
            assert_eq!(serde_json::to_value(level).unwrap(), level.name());
        }
        for engine in Engine::ALL {
            assert_eq!(serde_json::to_value(engine).unwrap(), engine.name());
        }
        for quant in Quantization::ALL {
            assert_eq!(serde_json::to_value(quant).unwrap(), quant.name());
        }
        for transfer in Transfer::ALL {
            assert_eq!(serde_json::to_value(transfer).unwrap(), transfer.name());
        }
    }

    const _: () = {
        assert!(LEGAL_DM.is_legal());
        assert!(is_legal_convert(LEGAL_HBM, LEGAL_DM, Transfer::Tdma));
        assert!(!is_legal_convert(LEGAL_HBM, LEGAL_DM, Transfer::Noop));
    };
}
