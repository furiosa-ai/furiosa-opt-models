//! Zero-dep `tracing::Subscriber` collecting `span::npu` timings and writing trace TSVs.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Arc, Mutex};

use tracing::field::{Field, Visit};

pub const CYCLES_PER_US: f64 = 2000.0;

pub type SpanFields = BTreeMap<&'static str, String>;

#[derive(Clone, Default)]
pub struct SpanCollector(Arc<Mutex<Vec<SpanFields>>>);

impl SpanCollector {
    pub fn clear(&self) {
        if let Ok(mut guard) = self.0.lock() {
            guard.clear();
        }
    }

    pub fn take(&self) -> Vec<SpanFields> {
        self.0
            .lock()
            .map(|mut guard| std::mem::take(&mut *guard))
            .unwrap_or_default()
    }
}

struct FieldRecorder<'a>(&'a mut SpanFields);

impl Visit for FieldRecorder<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name(), value.to_owned());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name(), value.to_string());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name(), value.to_string());
    }
}

impl tracing::Subscriber for SpanCollector {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "span::npu"
    }

    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        if attrs.metadata().target() == "span::npu" {
            let mut fields = SpanFields::new();
            attrs.record(&mut FieldRecorder(&mut fields));
            if let Ok(mut guard) = self.0.lock() {
                guard.push(fields);
            }
        }
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Computes `max_{(pid, tid)} (max_end - min_begin)` across all clusters, plus max Task span.
pub fn device_wall_us(spans: &[SpanFields]) -> (Option<f64>, Option<f64>) {
    let mut bounds: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
    let mut max_task: Option<f64> = None;

    for span in spans {
        let Some(b) = span.get("begin_cycle").and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        let Some(e) = span.get("end_cycle").and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        if e < b {
            continue;
        }
        let pid = span.get("pid").cloned().unwrap_or_default();
        let tid = span
            .get("tid")
            .or_else(|| span.get("cluster"))
            .cloned()
            .unwrap_or_default();
        bounds
            .entry((pid, tid))
            .and_modify(|(lo, hi)| {
                *lo = (*lo).min(b);
                *hi = (*hi).max(e);
            })
            .or_insert((b, e));

        let is_task = span.get("name").is_some_and(|n| n == "Task")
            || span.get("kind").is_some_and(|k| k == "task");
        if is_task {
            let us = (e - b) as f64 / CYCLES_PER_US;
            max_task = Some(max_task.map_or(us, |prev| prev.max(us)));
        }
    }

    let wall = bounds
        .values()
        .map(|(lo, hi)| (hi - lo) as f64 / CYCLES_PER_US)
        .reduce(f64::max);
    (wall, max_task)
}

pub fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

pub fn write_tsv(path: &str, spans: &[SpanFields]) -> std::io::Result<()> {
    let file = File::create(path)?;
    let mut out = BufWriter::new(file);
    writeln!(
        out,
        "name\tkind\tpid\ttid\tcluster\tbegin_cycle\tend_cycle\tissue_cycle\tdur_us\tinstruction\tscope"
    )?;
    for s in spans {
        let get = |k: &str| s.get(k).map(String::as_str).unwrap_or("");
        let b = get("begin_cycle").parse::<u64>().ok();
        let e = get("end_cycle").parse::<u64>().ok();
        let dur_us = match (b, e) {
            (Some(b), Some(e)) if e >= b => format!("{:.3}", (e - b) as f64 / CYCLES_PER_US),
            _ => String::new(),
        };
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            get("name"),
            get("kind"),
            get("pid"),
            get("tid"),
            get("cluster"),
            get("begin_cycle"),
            get("end_cycle"),
            get("issue_cycle"),
            dur_us,
            get("instruction_index"),
            get("scope"),
        )?;
    }
    out.flush()
}
