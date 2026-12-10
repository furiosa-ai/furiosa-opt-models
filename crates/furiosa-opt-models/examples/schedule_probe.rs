//! Host-runnable CLI exporting the minimal Rust schedule schema and catalog family list.

use furiosa_opt_models::schedule::algebra::schema_json;
use furiosa_opt_models::schedule::generated::CATALOG_FAMILIES;
use std::env::args;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage: schedule_probe [--schema | --list-catalog]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let argv: Vec<String> = args().skip(1).collect();
    match argv.as_slice() {
        [flag] if flag == "--schema" => {
            println!("{}", schema_json());
            ExitCode::SUCCESS
        }
        [flag] if flag == "--list-catalog" => {
            for family in CATALOG_FAMILIES {
                println!("{family}");
            }
            ExitCode::SUCCESS
        }
        _ => usage(),
    }
}
