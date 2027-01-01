//! What the safe functions over tensors refuse: another reading of cells that no program may read,
//! and a second owner of memory that one tensor holds.

use core::marker::PhantomData;
use std::collections::BTreeMap;

use furiosa_opt_kernels::tensor::layout::Cells;
use furiosa_opt_kernels::tensor::memory::Depth;
use furiosa_opt_kernels::tensor::parameter::Parameter;
use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_kernels::tensor::view::{Alias, Rename, flattens, has_head, has_tile, unflattens};
use furiosa_opt_std::prelude::*;

axes![
    A = 3,
    B = 2,
    F = 4,
    Full = 64,
    Half = 32,
    Odd = 3,
    Other = 64,
    Seven = 7,
    T = 12,
    Three = 3,
    Two = 2,
    Width = 16,
];

type One = m![1];
type Read<E, X = One> = HbmTensorView<'static, bf16, X, E>;
type Write<E, X = One> = HbmTensorViewMut<'static, bf16, X, E>;
type Owned<E, X = One> = HbmTensor<bf16, X, E>;

/// Whether a tensor of `From` is read, and written, as one of `To`.
const fn renames<From: Cells, To: Cells>() -> (bool, bool) {
    (
        <Read<From> as Rename<Read<To>>>::RELABELS,
        <Write<From> as Rename<Write<To>>>::RELABELS,
    )
}

const KEPT: (bool, bool) = (true, true);
const REFUSED: (bool, bool) = (false, false);

/// Cells that are no product of digits take no name of their size alone: another type may hold other
/// elements, another order or padding that none may read.
#[test]
fn uneven_cells_take_no_other_name() {
    assert_eq!(renames::<m![Three #{!} 8], m![Seven # 8]>(), REFUSED);
    assert_eq!(renames::<m![Seven # 8], m![Three #{!} 8]>(), REFUSED);
    assert_eq!(renames::<m![[A, B] = 4], m![[B, A] = 4]>(), REFUSED);
    assert_eq!(renames::<m![12], m![Odd # 4, Odd]>(), REFUSED);
    assert_eq!(renames::<m![Odd # 4, 3], m![Odd # 4, Odd]>(), REFUSED);
    // The elements move from one part to the other.
    assert_eq!(
        renames::<m![Odd # 4, Seven # 8], m![Three # 4, Odd # 8]>(),
        REFUSED
    );
    // A name moves out of the elements that the padding takes.
    assert_eq!(
        renames::<m![8, Full % 8], m![Full % 8, Seven # 8]>(),
        REFUSED
    );
    // The cells of a type may be of the axis that lies beside them.
    assert_eq!(renames::<m![[A, B] = 4, 3], m![[A, B] = 4, A]>(), REFUSED);
}

/// Uneven padding stays over as many elements, which take new names, and cells of one type stay.
#[test]
fn uneven_cells_keep_what_they_hold() {
    /// Half of `T`, under its name.
    struct Part;

    impl AxisName for Part {
        const NAME: Ident = T::NAME;
        const SIZE: usize = 6;
    }

    assert_eq!(
        renames::<m![T / 4 # 4, T % 4], m![{ Symbol<Part> } / 2 # 4, B, Two]>(),
        KEPT
    );
    assert_eq!(renames::<m![Odd # 4], m![Three # 4]>(), KEPT);
    assert_eq!(renames::<m![Full = 5 #{!} 8], m![Other = 5 #{!} 8]>(), KEPT);
    assert_eq!(renames::<m![Odd # 4], m![Three #{!} 4]>(), KEPT);
    assert_eq!(renames::<m![Odd #{0} 4], m![Three # 4]>(), (true, false));
    assert_eq!(renames::<m![Odd #{!} 4], m![Three # 4]>(), REFUSED);
    assert_eq!(renames::<m![Odd # 4], m![Three #{0} 4]>(), REFUSED);
    assert_eq!(renames::<m![8], m![Seven # 8]>(), (true, false));
    assert_eq!(
        renames::<m![Odd # 4, Full], m![Odd # 4, Full / 8, Other % 8]>(),
        KEPT
    );
    assert_eq!(
        renames::<m![[A, B] = 4, Full], m![[A, B] = 4, Full / 8, Full % 8]>(),
        KEPT
    );
}

/// A read takes padding for no more than it holds: what none may read stays so, and only zeros are
/// zeros.
#[test]
fn padding_promises_no_more_than_it_holds() {
    assert!(!renames::<m![Half #{!} 64], m![Half # 64]>().0);
    assert!(!renames::<m![Half #{!} 64], m![Half #{0} 64]>().0);
    assert!(!renames::<m![Half # 64], m![Half #{0} 64]>().0);
    assert!(!renames::<m![Full], m![Half #{0} 64]>().0);
    assert!(!renames::<m![64], m![Half #{0} 64]>().0);
    assert!(renames::<m![Half #{0} 64], m![Half # 64]>().0);
    assert!(renames::<m![Half #{0} 64], m![Half #{!} 64]>().0);
    assert!(renames::<m![Half # 64], m![Half #{!} 64]>().0);
}

/// Padding that ends inside a digit would put elements where there are none.
#[test]
fn padding_stays_between_digits() {
    assert_eq!(renames::<m![A, 1 #{!} 2], m![B, 1 #{!} 3]>(), REFUSED);
    assert_eq!(renames::<m![A, 1 # 2], m![B, 1 # 3]>(), REFUSED);
}

/// The coordinate of each axis, by its name, of one cell; the kind of the padding it is.
fn cells<E: M>() -> Vec<Result<BTreeMap<String, usize>, PaddingKind>> {
    let coordinates = |cell| match cell {
        Cell::Index(index) => {
            let mut found = BTreeMap::new();
            for (term, value) in index.0 {
                *found.entry(format!("{:?}", term.inner)).or_default() += value * term.stride;
            }
            Ok(found)
        }
        Cell::Padding(kind) => Err(kind),
        Cell::OutOfBounds => panic!("a cell past the mapping"),
    };
    (0..E::SIZE).map(|at| coordinates(E::map(at))).collect()
}

/// What a renaming would break, cell by cell; `None` where it is sound.
fn breaks<From: Cells, To: Cells>(writes: bool) -> Option<&'static str> {
    use PaddingKind::{Bottom, Top, Zero};
    let (from, to) = (cells::<From>(), cells::<To>());
    for (held, named) in from.iter().zip(&to) {
        let kept = matches!(
            (held, named, writes),
            (_, Err(Bottom), _)
                | (Ok(_), Ok(_), _)
                | (Err(Zero), Err(Zero), _)
                | (Err(Top), Err(Top), _)
                | (Err(Top), Ok(_) | Err(Zero), true)
                | (Ok(_) | Err(Zero), Err(Top), false)
        );
        if !kept {
            return Some("padding");
        }
    }
    for (i, (held, named)) in from.iter().zip(&to).enumerate() {
        let Ok(held) = held else { continue };
        if let Ok(named) = named
            && (held.iter()).any(|(axis, at)| named.get(axis).is_some_and(|to| to != at))
        {
            return Some("an element moves");
        }
        for (other, renamed) in from.iter().zip(&to).skip(i + 1) {
            let Ok(other) = other else { continue };
            match (named, renamed) {
                (Ok(named), Ok(renamed)) if named == renamed && held != other && !writes => {
                    return Some("two values are copies");
                }
                (Ok(named), Ok(renamed)) if named != renamed && held == other && writes => {
                    return Some("copies are written apart");
                }
                (Ok(_), Err(_)) | (Err(_), Ok(_)) if held == other && writes => {
                    return Some("a copy is left behind");
                }
                _ => {}
            }
        }
    }
    None
}

/// Every renaming that is taken is sound by the cells of both mappings, for each pair of these.
#[test]
fn renames_agree_with_the_cells() {
    macro_rules! pairs {
        ($($from:ty),* $(,)?) => { pairs!(@ [$($from),*] $([$from])*) };
        (@ $to:tt $([$from:ty])*) => { [$(pairs!(@@ $from, $to)),*].concat() };
        (@@ $from:ty, [$($to:ty),*]) => {
            vec![$((
                stringify!($from as $to),
                renames::<$from, $to>(),
                (breaks::<$from, $to>(false), breaks::<$from, $to>(true)),
            )),*]
        };
    }
    let pairs = pairs![
        m![12],
        m![T],
        m![T % 4, T / 4],
        m![A, F],
        m![F, A],
        m![A, 4],
        m![3, F],
        m![A, 2, B],
        m![A, 1 # 4],
        m![A, 1 #{!} 4],
        m![A, 1 #{0} 4],
        m![1 # 3, F],
        m![1 # 3, 1 #{!} 4],
        m![1 #{0} 3, F],
        m![A, B # 4],
        m![A, B #{!} 4],
        m![A # 6, B],
        m![B, A # 6],
        m![A # 12],
        m![A # 4, 3],
        m![A # 4, Odd],
        m![Odd # 4, A],
        m![A #{!} 4, 3],
        m![3, A #{0} 4],
        m![A, Odd #{!} 4],
        m![Odd, A # 4],
        m![T = 5 #{!} 12],
        m![T = 7 # 12],
        m![[A, F] = 5 # 12],
    ];
    let unsound: Vec<_> = (pairs.iter())
        .filter(|(_, (read, written), (reads, writes))| {
            *read && reads.is_some() || *written && writes.is_some()
        })
        .collect();
    assert!(unsound.is_empty(), "{unsound:#?}");
    let taken = |(_, (read, _), _): &&(_, (bool, bool), _)| *read;
    assert!(pairs.iter().filter(taken).count() > pairs.len() / 10);
}

/// One axis over the cells of a slice reads every one of them, and padding that none may read gives
/// it no element.
#[test]
fn flat_cells_are_all_read() {
    assert!(flattens::<m![A, F]>());
    assert!(flattens::<m![A, 8]>());
    assert!(flattens::<m![A, 1 # 8]>());
    assert!(flattens::<m![A, 1 #{0} 8]>());
    assert!(flattens::<m![Odd # 4, F]>());

    assert!(!flattens::<m![Half #{!} 64]>());
    assert!(!flattens::<m![A, 1 #{!} 8]>());
    assert!(!flattens::<m![Odd #{!} 4, F]>());
    assert!(!flattens::<m![1 #{!} 2 # 8]>());
}

/// The values of one axis may all differ: they are elements or padding of any value, and neither
/// copies nor zeros.
#[test]
fn flat_values_are_no_copies_or_zeros() {
    assert!(unflattens::<m![A, F]>());
    assert!(unflattens::<m![F, A]>());
    assert!(unflattens::<m![A, 1 # 8]>());
    assert!(unflattens::<m![A, 1 #{!} 8]>());
    assert!(unflattens::<m![Odd # 4, F]>());

    assert!(!unflattens::<m![8]>());
    assert!(!unflattens::<m![A, 2]>());
    assert!(!unflattens::<m![2, A]>());
    assert!(!unflattens::<m![Half #{0} 64]>());
    assert!(!unflattens::<m![Odd #{0} 4, F]>());
}

/// The first rows of a tensor are what its rows hold, in their order, under names of their own.
#[test]
fn a_head_names_rows_the_tensor_holds() {
    type Rows = m![Full, Width];
    assert!(has_head::<One, Rows, m![Full = 32], m![Width]>());
    assert!(has_head::<One, Rows, m![Half], m![Width]>());
    assert!(has_head::<One, m![Half #{!} 64, Width], m![Half], m![Width]>());

    assert!(!has_head::<One, m![Half #{!} 64, Width], m![Full], m![Width]>());
    assert!(!has_head::<One, Rows, m![Full % 8, Full / 8], m![Width]>());
    assert!(!has_head::<One, Rows, m![8], m![Width]>());
    assert!(!has_head::<One, Rows, m![Width], m![Width]>());
    assert!(!has_head::<m![Two], Rows, m![Two], m![Width]>());
    assert!(!has_head::<One, Rows, m![Full = 0], m![Width]>());
}

/// A part of a table starts anywhere, so every row is one that the table holds, and its names are
/// apart from those of the chips.
#[test]
fn a_tile_starts_at_any_row() {
    type Rows = m![Full, Width];
    type Part = m![Two, Width];
    assert!(has_tile::<One, Rows, m![Full], 2, m![Width], Part>());

    type Padded = m![Half #{!} 64];
    assert!(!has_tile::<
        One,
        m![{ Padded }, Width],
        Padded,
        2,
        m![Width],
        Part,
    >());
    assert!(!has_tile::<
        One,
        m![Half # 64, Width],
        m![Half # 64],
        2,
        m![Width],
        Part,
    >());
    assert!(!has_tile::<
        One,
        m![Odd # 4, Width],
        m![Odd # 4],
        4,
        m![Width],
        m![4, Width],
    >());
    assert!(!has_tile::<m![Two], Rows, m![Full], 2, m![Width], Part>());
}

/// Whether what a stack gives of its layer keeps the stack borrowed.
trait Held {
    const BORROWS: bool;
}

impl<E: M> Held for Owned<E> {
    const BORROWS: bool = false;
}

impl<T> Held for Alias<'_, T> {
    const BORROWS: bool = true;
}

type Stack = Owned<m![{ Symbol<Depth<2>> }, Width]>;

/// A layer of a stack borrows it, so that nothing writes the one through the other.
#[test]
fn a_layer_borrows_its_stack() {
    const fn borrows<'a, T: Held>(_: &impl Fn(&'a Stack, usize) -> T) -> bool {
        T::BORROWS
    }
    assert!(borrows(&Depth::<2>::layer::<bf16, One, m![Width]>));
}

/// Reads `CLONES` of itself where `T` is `Clone`, and of [`Single`] elsewhere.
struct Copies<T>(PhantomData<T>);

impl<T: Clone> Copies<T> {
    const CLONES: bool = true;
}

trait Single {
    const CLONES: bool = false;
}

impl<T> Single for Copies<T> {}

/// A parameter that owns its memory is its only owner; one that borrows it copies the borrow.
#[test]
fn a_parameter_owns_its_memory_alone() {
    type Weight = Owned<m![Width]>;
    type Codes<T> = Scaled<T, T, { Quantization::Fp8Tensor }>;
    let owned = [
        Copies::<Parameter<m![Width]>>::CLONES,
        Copies::<Codes<Weight>>::CLONES,
    ];
    let borrowed = Copies::<Parameter<m![Width], One, &Weight>>::CLONES;
    assert_eq!((owned, borrowed), ([false, false], true));
}
