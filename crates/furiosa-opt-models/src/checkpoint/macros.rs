//! Declarative [`Load`](super::Load) and [`Transfer`](super::Transfer) implementations.
//!
//! - A tree lists its children in visit order, each with its type; `; field: value` rebuilds the
//!   fields that hold no weight.
//! - `Tree<A, B> { .. }` is a tree whose parameters are all children. `[A, B; N: Bound] Tree<..>;
//!   In<Space> = ..;` names the children first, then the other generics and the tree in memory `X`.
//! - A path before the braces, `Tree::new { .. }`, builds the tree through that constructor.
//! - `Marker => value` is a weightless node.

/// Implements `Transfer`, visiting each child under its field name or its `as` segment.
macro_rules! leaves {
    ($(
        $([$($generics:tt)*])? $($Marker:ident)::+ $(<$($Arg:ident),+>)? => $value:expr
    ),+ $(,)?) => {$(
        impl $(<$($generics)*>)? $crate::checkpoint::Transfer
            for $($Marker)::+ $(<$($Arg),+>)?
        {
            type In<Space: $crate::checkpoint::Memory> = Self;

            fn map<
                'a,
                From: $crate::checkpoint::Memory,
                To: $crate::checkpoint::Memory,
                Visitor: $crate::checkpoint::LeafOp<'a, From, To>,
            >(
                _: &'a Self,
                _: &mut Visitor,
                _: &mut $crate::checkpoint::Path,
            ) -> Result<Self, $crate::Error> {
                Ok($value)
            }

            fn patch<
                'a,
                Target: $crate::checkpoint::Memory,
                Patch: $crate::checkpoint::Memory,
                Visitor: $crate::checkpoint::PatchOp<'a, Target, Patch>,
            >(
                _: &mut Self,
                _: &'a Self,
                _: &mut Visitor,
                _: &mut $crate::checkpoint::Path,
            ) -> Result<(), $crate::Error> {
                Ok(())
            }
        }
    )+};
    ($($Tree:ident)::+ <$($Child:ident),+> $($body:tt)+) => {
        leaves! {
            [$($Child),+] $($Tree)::+ <$($Child),+>;
            In<Space> = $($Tree)::+ <$($Child::In<Space>),+>;
            $($body)+
        }
    };
    (
        [$($Child:ident),* $(; $($generics:tt)+)?]
        $Tree:ty $(where [$($bounds:tt)+])?;
        In<$X:ident> = $In:ty;
        $($new:ident)::* {
            $($field:tt $(as $segment:literal)? : $Leaf:ty),+ $(,)?
            $(; $($rest:tt: $value:expr),+ $(,)?)?
        }
    ) => {
        impl<$($Child: $crate::checkpoint::Transfer,)* $($($generics)+)?>
            $crate::checkpoint::Transfer for $Tree
        $(where $($bounds)+)?
        {
            type In<$X: $crate::checkpoint::Memory> = $In;

            fn map<
                'a,
                From: $crate::checkpoint::Memory,
                To: $crate::checkpoint::Memory,
                Visitor: $crate::checkpoint::LeafOp<'a, From, To>,
            >(
                from: &'a Self::In<From>,
                op: &mut Visitor,
                path: &mut $crate::checkpoint::Path,
            ) -> Result<Self::In<To>, $crate::Error> {
                Ok(leaves!(@build [$($new)::*] [Self::In::<To>] {
                    $($field: path.push(leaves!(@segment $field $($segment)?), |path| {
                        <$Leaf as $crate::checkpoint::Transfer>::map::<From, To, Visitor>(
                            &from.$field,
                            op,
                            path,
                        )
                    })?,)+
                    $($($rest: $value,)+)?
                }))
            }

            fn patch<
                'a,
                Target: $crate::checkpoint::Memory,
                Patch: $crate::checkpoint::Memory,
                Visitor: $crate::checkpoint::PatchOp<'a, Target, Patch>,
            >(
                target: &mut Self::In<Target>,
                patch: &'a Self::In<Patch>,
                op: &mut Visitor,
                path: &mut $crate::checkpoint::Path,
            ) -> Result<(), $crate::Error> {
                $(path.push(leaves!(@segment $field $($segment)?), |path| {
                    <$Leaf as $crate::checkpoint::Transfer>::patch::<Target, Patch, Visitor>(
                        &mut target.$field,
                        &patch.$field,
                        op,
                        path,
                    )
                })?;)+
                Ok(())
            }
        }
    };
    (@segment $field:tt) => { stringify!($field) };
    (@segment $field:tt $segment:literal) => { $segment };
    (@build [] [$($Tree:tt)+] $fields:tt) => { $($Tree)+ $fields };
    (@build [$($new:tt)+] [$($Tree:tt)+] { $($field:tt: $value:expr,)+ }) => {
        $($new)+($($value),+)
    };
}

/// Implements `Load` and, through [`leaves!`], `Transfer` for a tree whose children each load
/// themselves under one checkpoint prefix.
///
/// The prefix is the field name, or `= "prefix"` when it differs.
macro_rules! parameters {
    ($(
        $([$($generics:tt)*])? $($Marker:ident)::+ $(<$($Arg:ident),+>)? => $value:expr
    ),+ $(,)?) => {
        $(
            impl $(<$($generics)*>)? $crate::checkpoint::Load
                for $($Marker)::+ $(<$($Arg),+>)?
            {
                fn load(
                    loader: &mut $crate::checkpoint::Loader<'_>,
                ) -> Result<Self, $crate::Error> {
                    loader.strict(|_| Ok($value))
                }
            }
        )+
        leaves! { $($([$($generics)*])? $($Marker)::+ $(<$($Arg),+>)? => $value),+ }
    };
    ($($Tree:ident)::+ <$($Child:ident),+> $($body:tt)+) => {
        parameters! {
            [$($Child),+] $($Tree)::+ <$($Child),+>;
            In<Space> = $($Tree)::+ <$($Child::In<Space>),+>;
            $($body)+
        }
    };
    (
        [$($Child:ident),* $(; $($generics:tt)+)?]
        $Tree:ty;
        In<$X:ident> = $In:ty;
        $($new:ident)::* {
            $($field:tt $(as $segment:literal)? : $Leaf:ty $(= $prefix:literal)?),+ $(,)?
            $(; $($rest:tt: $value:expr),+ $(,)?)?
        }
    ) => {
        impl<$($Child: $crate::checkpoint::Load,)* $($($generics)+)?>
            $crate::checkpoint::Load for $Tree
        {
            fn load(loader: &mut $crate::checkpoint::Loader<'_>) -> Result<Self, $crate::Error> {
                loader.strict(|loader| {
                    let mut children = $crate::checkpoint::Children::default();
                    parameters!(@read loader children [$($new)::*] {} {
                        $($field: $Leaf = leaves!(@segment $field $($prefix)?),)+
                    } { $($($rest: $value,)+)? })
                })
            }
        }
        leaves! {
            [$($Child),* $(; $($generics)+)?] $Tree;
            In<$X> = $In;
            $($new)::* {
                $($field $(as $segment)? : $Leaf),+
                $(; $($rest: $value),+)?
            }
        }
    };
    (
        @read $loader:ident $children:ident $new:tt
        { $($done:tt)* }
        { $field:tt: $Leaf:ty = $prefix:expr, $($later:tt)* }
        $rest:tt
    ) => {{
        let child = $children.ask($loader.field(
            stringify!($field),
            $prefix,
            <$Leaf as $crate::checkpoint::Load>::load,
        ))?;
        parameters!(@read $loader $children $new { $($done)* $field: child, } { $($later)* } $rest)
    }};
    (
        @read $loader:ident $children:ident $new:tt
        { $($field:tt: $child:ident,)+ }
        {}
        { $($rest:tt)* }
    ) => {{
        let node = match ($($child,)+) {
            ($(Some($child),)+) => Some(leaves!(@build $new [Self] {
                $($field: $child,)+
                $($rest)*
            })),
            _ => None,
        };
        $children.node(node)
    }};
}
