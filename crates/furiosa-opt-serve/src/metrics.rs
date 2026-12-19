//! Task observations shared by service orchestration and worker adapters.

pub(crate) fn record_task_input_tokens(task: &'static str, prompt_tokens: usize) {
    metrics::counter!("opt_serve_task_input_tokens_total", "task" => task)
        .increment(prompt_tokens as u64);
}
