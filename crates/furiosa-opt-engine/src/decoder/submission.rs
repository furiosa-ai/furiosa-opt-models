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
