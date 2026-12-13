//! Lightweight tracing subscriber for `FURIOSA_OPT_PROFILE=info|debug|trace` task timing capture.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use tracing::field::{Field, Visit};

#[derive(Default, Clone)]
pub struct NpuSpan {
    pub name: String,
    pub kind: String,
    pub idx: String,
    pub cluster: u64,
    pub begin: u64,
    pub end: u64,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "name" if self.name.is_empty() => self.name = format!("{value:?}"),
            "kind" if self.kind.is_empty() => self.kind = format!("{value:?}"),
            "instruction_index" if self.idx.is_empty() => self.idx = format!("{value:?}"),
            _ => {}
        }
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "name" => self.name = value.to_owned(),
            "kind" => self.kind = value.to_owned(),
            "instruction_index" => self.idx = value.to_owned(),
            _ => {}
        }
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "begin_cycle" => self.begin = value,
            "end_cycle" => self.end = value,
            "cluster" => self.cluster = value,
            _ => {}
        }
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.record_u64(field, value as u64);
    }
}

pub fn task_ms(spans: &[NpuSpan]) -> f64 {
    let mut best = 0.0_f64;
    for s in spans {
        if s.name == "Task" && s.end > s.begin {
            best = best.max((s.end - s.begin) as f64 / 2_000_000.0);
        }
    }
    best
}

pub fn summarize_trace(label: &str, spans: &[NpuSpan]) {
    let mut by_kind: std::collections::BTreeMap<String, (usize, f64)> =
        std::collections::BTreeMap::new();
    for s in spans {
        if s.cluster == 0 && s.end >= s.begin {
            let k = format!("{}:{}", s.kind, s.name);
            let e = by_kind.entry(k).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += (s.end - s.begin) as f64 / 2000.0;
        }
    }
    if by_kind.len() <= 2 {
        return;
    }
    let mut items: Vec<(String, usize, f64)> =
        by_kind.into_iter().map(|(k, (c, u))| (k, c, u)).collect();
    items.sort_by(|a, b| b.2.total_cmp(&a.2));
    let top: Vec<String> = items
        .into_iter()
        .take(8)
        .map(|(k, c, u)| format!("{k}({c})={u:.1}us"))
        .collect();
    println!("TRACE_TOP {label}: {}", top.join(" | "));
    let Some(t0) = spans
        .iter()
        .filter(|s| s.cluster == 0 && s.name == "Task")
        .map(|s| s.begin)
        .min()
    else {
        return;
    };
    let mut pcie: Vec<(f64, f64, &str)> = spans
        .iter()
        .filter(|s| s.cluster == 0 && s.kind == "pcie" && s.end > s.begin)
        .map(|s| {
            (
                (s.begin.saturating_sub(t0)) as f64 / 2000.0,
                (s.end - s.begin) as f64 / 2000.0,
                s.idx.as_str(),
            )
        })
        .collect();
    pcie.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pcie_sum: f64 = pcie.iter().map(|x| x.1).sum();
    println!(
        "TRACE_PCIE {label}: count={} total_ms={:.3} first14={:?} last8={:?}",
        pcie.len(),
        pcie_sum / 1000.0,
        pcie.iter()
            .take(14)
            .map(|(r, d, i)| format!("{r:.0}+{d:.0}@{i}"))
            .collect::<Vec<_>>(),
        pcie.iter()
            .rev()
            .take(8)
            .rev()
            .map(|(r, d, i)| format!("{r:.0}+{d:.0}@{i}"))
            .collect::<Vec<_>>(),
    );
    let mut by_idx: std::collections::BTreeMap<String, (usize, f64, f64, f64)> =
        std::collections::BTreeMap::new();
    for s in spans {
        if s.cluster == 0 && s.end > s.begin && s.kind != "task" && s.kind != "trip" {
            let st = (s.begin.saturating_sub(t0)) as f64 / 2000.0;
            let dur = (s.end - s.begin) as f64 / 2000.0;
            let key = format!("{}:{}:{}", s.idx, s.kind, s.name);
            let e = by_idx.entry(key).or_insert((0, 0.0, st, 0.0));
            e.0 += 1;
            e.1 += dur;
            if dur > e.3 {
                e.3 = dur;
            }
        }
    }
    if by_idx.len() > 20 {
        let mut v: Vec<(String, usize, f64, f64, f64)> = by_idx
            .into_iter()
            .map(|(k, (c, sum, first, max))| (k, c, sum, first, max))
            .collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (rank, (k, c, sum, first, max)) in v.into_iter().take(25).enumerate() {
            println!(
                "TRACE_HOT #{rank:02}: sum={sum:7.1}us cnt={c:4} max={max:6.1}us first={first:8.1}us {k}"
            );
        }
    }
}

pub struct NpuSubscriber {
    pub spans: Arc<Mutex<Vec<NpuSpan>>>,
    pub next_id: AtomicU64,
}

impl tracing::Subscriber for NpuSubscriber {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "span::npu"
    }
    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        if attrs.metadata().target() == "span::npu" {
            let mut span = NpuSpan::default();
            attrs.record(&mut span);
            self.spans.lock().unwrap().push(span);
        }
        tracing::span::Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}
