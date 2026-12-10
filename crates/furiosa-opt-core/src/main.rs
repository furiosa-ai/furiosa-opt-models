//! CLI emitting plain ANF Rust schedules or the closed schedule vocabulary schema from JSON.

use furiosa_opt_core::{emit::ScheduleSpec, schema_json};
use std::env::args;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

fn read_input(path: Option<&str>) -> io::Result<String> {
    match path {
        None | Some("-") => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Ok(buf)
        }
        Some(file) => fs::read_to_string(file),
    }
}

fn emit_from(path: Option<&str>) -> ExitCode {
    let raw = match read_input(path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("error reading schedule JSON: {err}");
            return ExitCode::FAILURE;
        }
    };
    match ScheduleSpec::from_json(&raw).and_then(|spec| spec.emit_rust()) {
        Ok(rust) => {
            print!("{rust}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = args().skip(1).collect();
    match argv.as_slice() {
        [] => emit_from(None),
        [flag] if flag == "--schema" => {
            println!("{}", schema_json());
            ExitCode::SUCCESS
        }
        [cmd] if cmd == "schedule-rust" => emit_from(None),
        [cmd, path] if cmd == "schedule-rust" => emit_from(Some(path)),
        [path] if !path.starts_with("--") => emit_from(Some(path)),
        _ => {
            eprintln!("usage: furiosa-opt-core [--schema | [schedule-rust] [<schedule.json> | -]]");
            ExitCode::from(2)
        }
    }
}
