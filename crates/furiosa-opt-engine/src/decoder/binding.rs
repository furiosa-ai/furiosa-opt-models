//! Per-call LoRA adapter selection and its row masks.
//!
//! `Batch::new` validates each request slot and creates a `Binding` that retains the adapters
//! used by the call, the slots named by rows, and the row-to-slot mapping. `selected` stages one
//! slot's row mask per used slot and aliases the unused slots to an existing selection.

use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_std::prelude::*;
use std::io;

/// Adapter slots current serving integrations permit; the shared binding can use any const count.
pub const SLOTS: usize = 2;

type SlotSelection<R, K, Chips> = HbmTensor<bf16, Chips, m![R, K]>;

/// The adapters of a call that `Batch::new` checked, bound to the call: the adapter of each slot,
/// whether any row uses each slot, and each call row's slot. An empty slot holds the first adapter.
pub struct Binding<'a, A, const N: usize = SLOTS> {
    held: [&'a A; N],
    used: [bool; N],
    rows: Vec<Option<usize>>,
}

impl<'a, A, const N: usize> Binding<'a, A, N> {
    /// Check that `request_slot` names an adapter this call can bind.
    pub(super) fn validate(
        adapters: &[Option<&'a A>],
        request_slot: Option<usize>,
    ) -> io::Result<()> {
        if let Some(slot) = request_slot.filter(|&slot| slot >= N) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("request names adapter slot {slot}, but decoder supports {N} slots"),
            ));
        }
        if adapters.len() > N {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "call holds more adapters than decoder supports",
            ));
        }
        if request_slot.is_some_and(|slot| adapters.get(slot).is_none_or(Option::is_none)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "request names a slot that holds no adapter",
            ));
        }
        Ok(())
    }

    /// The caller's list `adapters` bound to `rows`, the slot of each call row's adapter; none
    /// when the list holds no adapter or no row runs with one.
    pub(super) fn new(adapters: &[Option<&'a A>], rows: Vec<Option<usize>>) -> Option<Self> {
        let first = adapters.iter().flatten().next().copied()?;
        let held =
            std::array::from_fn(|slot| adapters.get(slot).copied().flatten().unwrap_or(first));
        let mut used = [false; N];
        for slot in rows.iter().flatten() {
            used[*slot] = true;
        }
        used.iter()
            .any(|&is_used| is_used)
            .then_some(Self { held, used, rows })
    }

    /// The adapter of each slot.
    pub fn held(&self) -> [&'a A; N] {
        self.held
    }

    /// Whether any row in this call uses each slot.
    pub fn used(&self) -> [bool; N] {
        self.used
    }

    /// Each slot's selection of the call's rows as `[R, K]` BF16 values in I32 words: a row's `K`
    /// values are one when it runs with the slot's adapter and zero otherwise, and the rows past
    /// the call's are zero.
    pub fn selections<R: AxisName, K: AxisName>(&self) -> [Vec<i32>; N] {
        std::array::from_fn(|slot| self.selection::<R, K>(slot))
    }

    /// Kernel order moves used request slots first while preserving their relative slot order.
    pub(super) fn kernel_order(&self) -> [usize; N] {
        let mut order = [0; N];
        let mut next = 0;
        for used in [true, false] {
            for slot in 0..N {
                if self.used[slot] != used {
                    continue;
                }
                order[next] = slot;
                next += 1;
            }
        }
        order
    }

    /// Selections for used slots in `kernel_order` order.
    pub(super) fn used_selections<R: AxisName, K: AxisName>(
        &self,
        kernel_order: [usize; N],
    ) -> impl Iterator<Item = Vec<i32>> + '_ {
        kernel_order
            .into_iter()
            .filter(|&slot| self.used[slot])
            .map(|slot| self.selection::<R, K>(slot))
    }

    fn selection<R: AxisName, K: AxisName>(&self, slot: usize) -> Vec<i32> {
        const { assert!((R::SIZE * K::SIZE).is_multiple_of(2)) };
        let one = bf16::from_f32(1.0).to_bits();
        let mut words = Vec::with_capacity(R::SIZE * K::SIZE / 2);
        let mut low = None;
        for row in 0..R::SIZE {
            let selected = self.rows.get(row).copied().flatten() == Some(slot);
            let bits = if selected { one } else { 0 };
            let mut columns = K::SIZE;
            // With `K::SIZE = 3`, if row 0 selects this slot and row 1 does not, row 0's
            // third `1.0` pairs with row 1's first `0.0` as `0x0000_3f80`.
            if let Some(previous) = low.take() {
                words.push(i32::from(previous) | (i32::from(bits) << 16));
                columns -= 1;
            }
            for _ in 0..columns / 2 {
                words.push(i32::from(bits) | (i32::from(bits) << 16));
            }
            if columns % 2 == 1 {
                low = Some(bits);
            }
        }
        debug_assert!(low.is_none(), "the BF16 selection has an even size");
        words
    }
}

/// The `next` closure supplies one staged selection per used slot, in slot order, as a slot's view
/// of `K` rank columns on `Chips`. Unused entries alias the first used selection; `Adapters.used`
/// skips their terms.
///
/// Qwen3 currently supplies `m![1]`; another model can supply its matching chip axis.
pub(super) fn selected<R: AxisName, K: AxisName, Chips: M, const N: usize>(
    used: [bool; N],
    mut next: impl FnMut() -> io::Result<HbmBuffer>,
) -> io::Result<[SlotSelection<R, K, Chips>; N]> {
    let mut buffers: [Option<HbmBuffer>; N] = std::array::from_fn(|_| None);
    for (used, buffer) in used.into_iter().zip(&mut buffers) {
        if used {
            *buffer = Some(next()?);
        }
    }
    let fallback = buffers.iter().flatten().next().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "call has no used adapter slot")
    })?;
    let mut views: [Option<SlotSelection<R, K, Chips>>; N] = std::array::from_fn(|_| None);
    for (slot, view) in views.iter_mut().enumerate() {
        *view = Some(alias(buffers[slot].as_ref().unwrap_or(fallback), ..)?);
    }
    Ok(views.map(|view| view.expect("every adapter slot has a selection")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::Ident;

    #[derive(Clone, Debug)]
    struct Axis<const N: usize>;

    impl<const N: usize> AxisName for Axis<N> {
        const NAME: Ident = Ident::new("TestAxis");
        const SIZE: usize = N;
    }

    const ROWS: [Option<usize>; 4] = [Some(0), Some(1), None, Some(0)];

    #[test]
    fn validates_request_slots_without_device_state() {
        let first = ();
        let second = ();
        let adapters = [Some(&first), Some(&second)];

        Binding::<_, SLOTS>::validate(&adapters, Some(1)).unwrap();
        Binding::<_, SLOTS>::validate(&adapters, None).unwrap();
        for slot in [SLOTS, SLOTS + 3] {
            assert_eq!(
                Binding::<_, SLOTS>::validate(&adapters, Some(slot))
                    .unwrap_err()
                    .to_string(),
                format!("request names adapter slot {slot}, but decoder supports {SLOTS} slots")
            );
        }
        assert_eq!(
            Binding::<_, SLOTS>::validate(&[Some(&first), None], Some(1))
                .unwrap_err()
                .to_string(),
            "request names a slot that holds no adapter"
        );
        assert_eq!(
            Binding::<_, SLOTS>::validate(&[Some(&first); SLOTS + 1], None)
                .unwrap_err()
                .to_string(),
            "call holds more adapters than decoder supports"
        );
    }

    #[test]
    fn marks_only_slots_named_by_rows_as_used() {
        let first = ();
        let second = ();
        let adapters = [Some(&first), Some(&second)];

        let only_first = Binding::<_, SLOTS>::new(&adapters, vec![Some(0), None, Some(0)]).unwrap();
        assert_eq!(only_first.used(), [true, false]);
        let all = only_first.selections::<Axis<4>, Axis<2>>();
        let used: Vec<_> = only_first
            .used_selections::<Axis<4>, Axis<2>>(only_first.kernel_order())
            .collect();
        assert_eq!(used, vec![all[0].clone()]);

        let only_second = Binding::<_, SLOTS>::new(&adapters, vec![Some(1); 4]).unwrap();
        assert_eq!(only_second.used(), [false, true]);
        let all = only_second.selections::<Axis<4>, Axis<2>>();
        let order = only_second.kernel_order();
        assert_eq!(order, [1, 0]);
        assert_eq!(order.map(|slot| only_second.used()[slot]), [true, false]);
        assert_eq!(
            order.map(|slot| only_second.held()[slot]),
            [&second, &first]
        );
        let used: Vec<_> = only_second
            .used_selections::<Axis<4>, Axis<2>>(order)
            .collect();
        let one = bf16::from_f32(1.0).to_bits();
        let all_one = i32::from(one) | (i32::from(one) << 16);
        assert_eq!(used, vec![vec![all_one; 4]]);
        assert_eq!(used[0], all[1]);

        assert_eq!(
            Binding::<_, SLOTS>::new(&adapters, vec![Some(0), Some(1)])
                .unwrap()
                .used(),
            [true, true]
        );
    }

    fn assert_matches_oracle<K: AxisName>(rows: &[Option<usize>]) {
        let first = 0;
        let second = 1;
        let binding =
            Binding::<_, SLOTS>::new(&[Some(&first), Some(&second)], rows.to_vec()).unwrap();
        let actual = binding.selections::<Axis<4>, K>();
        let one = bf16::from_f32(1.0).to_bits();
        let expected = std::array::from_fn(|slot| {
            let bits: Vec<u16> = (0..Axis::<4>::SIZE)
                .flat_map(|row| {
                    let selected = rows.get(row).copied().flatten() == Some(slot);
                    std::iter::repeat_n(if selected { one } else { 0 }, K::SIZE)
                })
                .collect();
            let words: Vec<i32> = bits
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[low, high]| i32::from(*low) | (i32::from(*high) << 16))
                .collect();
            words
        });
        assert_eq!(actual, expected);
    }

    fn assert_slot_count<const N: usize>() {
        assert!(N > 0);
        let first = 0;
        let second = 1;
        let adapters: [Option<&usize>; N] =
            std::array::from_fn(|slot| Some(if slot % 2 == 0 { &first } else { &second }));
        let rows = vec![Some(0), Some(N - 1), None, Some(0)];
        let binding = Binding::<_, N>::new(&adapters, rows.clone()).unwrap();
        assert_eq!(binding.held().len(), N);
        assert_eq!(
            binding.used(),
            std::array::from_fn(|slot| slot == 0 || slot == N - 1)
        );
        let expected_order: Vec<_> = (0..N)
            .filter(|&slot| binding.used()[slot])
            .chain((0..N).filter(|&slot| !binding.used()[slot]))
            .collect();
        assert_eq!(binding.kernel_order().to_vec(), expected_order);

        let actual = binding.selections::<Axis<4>, Axis<2>>();
        let one = bf16::from_f32(1.0).to_bits();
        let expected = std::array::from_fn(|slot| {
            let bits: Vec<u16> = (0..4)
                .flat_map(|row| {
                    let selected = rows[row] == Some(slot);
                    std::iter::repeat_n(if selected { one } else { 0 }, 2)
                })
                .collect();
            let words: Vec<i32> = bits
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[low, high]| i32::from(*low) | (i32::from(*high) << 16))
                .collect();
            words
        });
        assert_eq!(actual, expected);

        assert!(Binding::<_, N>::validate(&adapters, Some(N - 1)).is_ok());
        assert_eq!(
            Binding::<_, N>::validate(&adapters, Some(N))
                .unwrap_err()
                .to_string(),
            format!("request names adapter slot {N}, but decoder supports {N} slots")
        );
        let overfull = adapters
            .iter()
            .copied()
            .chain(std::iter::once(Some(&first)))
            .collect::<Vec<_>>();
        assert_eq!(
            Binding::<_, N>::validate(&overfull, None)
                .unwrap_err()
                .to_string(),
            "call holds more adapters than decoder supports"
        );
    }

    #[test]
    fn packs_even_and_odd_rank_widths_as_row_masks() {
        for rows in [&ROWS[..], &ROWS[..2]] {
            assert_matches_oracle::<Axis<3>>(rows);
            assert_matches_oracle::<Axis<4>>(rows);
        }
    }

    #[test]
    fn binding_and_selection_support_multiple_slot_counts() {
        assert_slot_count::<1>();
        assert_slot_count::<2>();
        assert_slot_count::<3>();
    }
}
