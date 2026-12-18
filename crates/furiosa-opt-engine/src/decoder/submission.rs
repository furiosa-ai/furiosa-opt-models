//! Shared output selection and tracked row-wave submission for decoder calls.

use crate::{Completion, Submission};
use std::io;

/// Map each call row to its output slot, placing unselected rows after the returned rows.
pub(super) fn output_rows(kept: &[usize], rows: usize, model: &str) -> io::Result<Vec<usize>> {
    let mut output_rows = vec![usize::MAX; rows];
    for (output, row) in kept.iter().copied().enumerate() {
        let Some(output_row) = output_rows.get_mut(row) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{model} output selection includes a missing call row"),
            ));
        };
        if *output_row != usize::MAX {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{model} output selection repeats a call row"),
            ));
        }
        *output_row = output;
    }

    let mut scratch = kept.len();
    for output_row in &mut output_rows {
        if *output_row == usize::MAX {
            *output_row = scratch;
            scratch += 1;
        }
    }
    Ok(output_rows)
}

/// Submit decoder rows in dependency waves and retain their operands through the final completion.
pub(super) async fn submit_waves<O, R>(
    waves: Vec<Vec<usize>>,
    output: O,
    retained: R,
    mut submit_row: impl FnMut(&R, usize) -> io::Result<Completion> + Send,
) -> io::Result<Submission<O>>
where
    O: Send,
    R: Send + 'static,
{
    let wave_count = waves.len();
    let mut final_wave = None;
    let mut accepted = false;
    for (index, wave) in waves.into_iter().enumerate() {
        let mut completions = Vec::with_capacity(wave.len());
        for row in wave {
            match submit_row(&retained, row) {
                Ok(completion) => {
                    accepted = true;
                    completions.push(completion);
                }
                Err(error) if !accepted => return Err(error),
                Err(error) => {
                    completions.push(Completion::failed(error));
                    let completion = Completion::join(completions).retain(retained);
                    return Ok(Submission::new(output, completion));
                }
            }
        }
        let completion = Completion::join(completions);
        if index + 1 == wave_count {
            final_wave = Some(completion);
        } else if let Err(error) = completion.ended().await {
            let completion = Completion::failed(error).retain(retained);
            return Ok(Submission::new(output, completion));
        }
    }

    let completion = final_wave
        .unwrap_or_else(|| unreachable!("a checked decoder plan has at least one wave"))
        .retain(retained);
    Ok(Submission::new(output, completion))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    struct Lease(Arc<AtomicBool>);

    impl Drop for Lease {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn rejected_row_after_acceptance_retains_inputs_and_drains_accepted_work() {
        futures_executor::block_on(async {
            let retired = Arc::new(AtomicBool::new(false));
            let completed = Arc::new(AtomicBool::new(false));
            let submission =
                submit_waves(vec![vec![0, 1]], (), Lease(retired.clone()), |_, row| {
                    if row == 1 {
                        return Err(io::Error::other("row rejected after acceptance"));
                    }
                    let completed = completed.clone();
                    Ok(Completion::new(async move {
                        completed.store(true, Ordering::SeqCst);
                        Ok(())
                    }))
                })
                .await
                .unwrap();
            assert!(!retired.load(Ordering::SeqCst));
            assert!(!completed.load(Ordering::SeqCst));
            let error = submission.completion.ended().await.unwrap_err();
            assert!(error.to_string().contains("row rejected after acceptance"));
            assert!(completed.load(Ordering::SeqCst));
            assert!(retired.load(Ordering::SeqCst));
        });
    }

    #[test]
    fn failed_accepted_wave_retains_inputs_and_prevents_later_launches() {
        futures_executor::block_on(async {
            let retired = Arc::new(AtomicBool::new(false));
            let launched = Mutex::new(Vec::new());
            let submission = submit_waves(
                vec![vec![0], vec![1]],
                (),
                Lease(retired.clone()),
                |_, row| {
                    launched.lock().unwrap().push(row);
                    Ok(Completion::failed(io::Error::other("accepted wave failed")))
                },
            )
            .await
            .unwrap();
            assert_eq!(*launched.lock().unwrap(), [0]);
            assert!(!retired.load(Ordering::SeqCst));
            let error = submission.completion.ended().await.unwrap_err();
            assert!(error.to_string().contains("accepted wave failed"));
            assert!(retired.load(Ordering::SeqCst));
        });
    }
}
