//! Host-runnable CLI exporting the Rust schedule schema and traced ASTs for cross-language proofs.

use furiosa_opt_models::schedule::algebra::schema_json;
use furiosa_opt_models::schedule::bridge::trace_catalog_bridge;
use furiosa_opt_models::schedule::generated::{FAMILIES, trace_family};
use std::env::args;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage: schedule_probe [--schema | --list | --trace <family> | --trace-bridge]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let argv: Vec<String> = args().skip(1).collect();
    match argv.as_slice() {
        [flag] if flag == "--schema" => {
            println!("{}", schema_json());
            ExitCode::SUCCESS
        }
        [flag] if flag == "--list" => {
            for family in FAMILIES {
                println!("{family}");
            }
            ExitCode::SUCCESS
        }
        [flag] if flag == "--trace-bridge" => {
            println!("{}", trace_catalog_bridge().to_json());
            ExitCode::SUCCESS
        }
        [flag, family] if flag == "--trace" => match trace_family(family) {
            Some(trace) => {
                println!("{}", trace.to_json());
                ExitCode::SUCCESS
            }
            None => {
                eprintln!(
                    "unknown family `{family}`; expected one of: {}",
                    FAMILIES.join(", ")
                );
                ExitCode::from(2)
            }
        },
        _ => usage(),
    }
}
