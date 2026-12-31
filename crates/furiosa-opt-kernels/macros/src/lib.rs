//! `#[derive(Transfer)]` of `furiosa-opt-kernels`: the traversal of a weight tree's children.

#![deny(rustdoc::broken_intra_doc_links)]
#![warn(unreachable_pub)]

use proc_macro2::{Ident, Span, TokenStream, TokenTree};
use quote::{ToTokens, format_ident, quote};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Data, DeriveInput, Error, Expr, Field, GenericParam, Generics, Index, Member,
    Result, Token, Type, TypeParam, TypeParamBound, WherePredicate, parse_macro_input, parse_quote,
};

/// Derives `Transfer` for a weight tree, and `AutoLoad`, whose `build` makes the tree from its
/// children as a `Build` visitor reads them.
///
/// - A type parameter without bounds that a field holds is a child of the tree. One bound by
///   `Memory` is the memory of the tree's leaves: `Dram`, or `(Depth<N>, Dram)` for a stack.
/// - `build` asks for a child under its field's name. `#[transfer(flatten)]` on a field, or on the
///   struct for all of them, asks for it under its parent's; so are the fields of a tuple struct.
///   `#[transfer(name = NAME)]` asks for it under the string constant `NAME`.
/// - A struct marked `#[transfer(manual)]` has `build` as its own function and no `AutoLoad`, so a
///   loader can read it in another way.
/// - A `PhantomData` holds nothing, nor does a field marked `#[transfer(skip)]`, which is rebuilt
///   by `Default`.
#[proc_macro_derive(Transfer, attributes(transfer))]
pub fn transfer(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    Tree::parse(&input)
        .map(|tree| tree.expand())
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// What `#[transfer(..)]` says of a field or of a struct.
#[derive(Default)]
struct Options {
    flatten: bool,
    manual: bool,
    name: Option<Expr>,
    skip: bool,
}

impl Options {
    fn parse(attributes: &[Attribute]) -> Result<Self> {
        let mut options = Self::default();
        for attribute in attributes.iter().filter(|a| a.path().is_ident("transfer")) {
            attribute.parse_nested_meta(|meta| {
                if meta.path.is_ident("flatten") {
                    options.flatten = true;
                } else if meta.path.is_ident("manual") {
                    options.manual = true;
                } else if meta.path.is_ident("name") {
                    options.name = Some(meta.value()?.parse()?);
                } else if meta.path.is_ident("skip") {
                    options.skip = true;
                } else {
                    return Err(meta.error("expected `flatten`, `manual`, `name` or `skip`"));
                }
                Ok(())
            })?;
        }
        Ok(options)
    }
}

/// A field that holds part of the tree.
struct Child<'a> {
    member: Member,
    ty: &'a Type,
    /// The segment it is visited under, empty for its parent's.
    name: TokenStream,
}

struct Tree<'a> {
    name: &'a Ident,
    generics: &'a Generics,
    children: Vec<Child<'a>>,
    /// The fields that hold nothing, each with the value that rebuilds it.
    empty: Vec<(Member, TokenStream)>,
    /// The type parameters that are children themselves.
    owned: Vec<&'a Ident>,
    /// The type parameter that is the memory of the leaves.
    memory: Option<&'a Ident>,
    /// Whether a loader reads the tree in its own way.
    manual: bool,
}

impl<'a> Tree<'a> {
    fn parse(input: &'a DeriveInput) -> Result<Self> {
        let Data::Struct(data) = &input.data else {
            let reason = "Transfer can only be derived for structs";
            return Err(Error::new(input.ident.span(), reason));
        };
        let all = Options::parse(&input.attrs)?;
        let (mut children, mut empty) = (Vec::new(), Vec::new());
        for (index, field) in data.fields.iter().enumerate() {
            let options = Options::parse(&field.attrs)?;
            let (member, name) = match &field.ident {
                Some(name) => (Member::Named(name.clone()), name.to_string()),
                None => (Member::Unnamed(Index::from(index)), String::new()),
            };
            if is_phantom(field) {
                empty.push((member, quote!(::core::marker::PhantomData)));
                continue;
            }
            if options.skip {
                empty.push((member, quote!(::core::default::Default::default())));
                continue;
            }
            children.push(Child {
                member,
                ty: &field.ty,
                name: match (all.flatten || options.flatten, options.name) {
                    (true, _) => quote!(""),
                    (false, Some(name)) => name.to_token_stream(),
                    (false, None) => name.to_token_stream(),
                },
            });
        }
        let parameters = || input.generics.type_params();
        let memory = parameters().find(|p| bounds(p, &input.generics).any(is_memory));
        let memory = memory.map(|parameter| &parameter.ident);
        let owned = parameters()
            .filter(|p| bounds(p, &input.generics).next().is_none())
            .map(|parameter| &parameter.ident)
            .filter(|name| {
                children
                    .iter()
                    .any(|child| names(child.ty.to_token_stream(), name))
            })
            .collect();
        Ok(Self {
            name: &input.ident,
            generics: &input.generics,
            children,
            empty,
            owned,
            memory,
            manual: all.manual,
        })
    }

    fn expand(&self) -> TokenStream {
        let memory = quote!(::furiosa_opt_kernels::tensor::memory);
        let build = self.build();
        let single = self.transfer(&quote!(#memory::Dram), &quote!(__X), None);
        let stack = self.memory.map(|_| {
            let depth = quote!(#memory::Depth<__DEPTH>);
            self.transfer(
                &quote!((#depth, #memory::Dram)),
                &quote!((#depth, __X)),
                Some(parse_quote!(const __DEPTH: usize)),
            )
        });
        quote!(#single #stack #build)
    }

    /// The tree's type whose children are each `child` of its own and whose memory is `memory`.
    fn ty(&self, child: impl Fn(&Ident) -> TokenStream, memory: &TokenStream) -> TokenStream {
        let name = self.name;
        let arguments = self
            .generics
            .params
            .iter()
            .map(|parameter| match parameter {
                GenericParam::Lifetime(lifetime) => lifetime.lifetime.to_token_stream(),
                GenericParam::Const(constant) => constant.ident.to_token_stream(),
                GenericParam::Type(ty) if self.memory == Some(&ty.ident) => memory.clone(),
                GenericParam::Type(ty) if self.owned.contains(&&ty.ident) => child(&ty.ident),
                GenericParam::Type(ty) => ty.ident.to_token_stream(),
            });
        quote!(#name<#(#arguments),*>)
    }

    /// `Transfer` of the tree whose leaves lie in `own`, and in `held` when it is in memory `__X`.
    fn transfer(
        &self,
        own: &TokenStream,
        held: &TokenStream,
        depth: Option<GenericParam>,
    ) -> TokenStream {
        let memory = quote!(::furiosa_opt_kernels::tensor::memory);
        let mut generics = self.generics.clone();
        generics.params = generics
            .params
            .into_iter()
            .filter(|parameter| match parameter {
                GenericParam::Type(ty) => self.memory != Some(&ty.ident),
                _ => true,
            })
            .chain(depth)
            .collect();
        for parameter in generics.type_params_mut() {
            if self.owned.contains(&&parameter.ident) {
                parameter.bounds.push(parse_quote!(#memory::Transfer));
            }
        }
        let (parameters, _, bounds) = generics.split_for_impl();
        let canonical = self.ty(ToTokens::to_token_stream, own);
        let held = self.ty(|child| quote!(#child::In<__X>), held);
        let name = self.name;
        let members: Vec<_> = self.children.iter().map(|child| &child.member).collect();
        let types: Vec<_> = self
            .children
            .iter()
            .map(|child| match self.memory {
                Some(parameter) => replace(child.ty.to_token_stream(), parameter, own, &memory),
                None => child.ty.to_token_stream(),
            })
            .collect();
        let (empty, values): (Vec<_>, Vec<_>) = self.empty.iter().cloned().unzip();
        quote! {
            #[automatically_derived]
            impl #parameters #memory::Transfer for #canonical #bounds {
                type In<__X: #memory::Memory> = #held;

                #[allow(unused_variables)]
                fn map<
                    '__a,
                    __Old: #memory::Memory,
                    __New: #memory::Memory,
                    __V: #memory::Visit<'__a, __Old, __New>,
                >(
                    from: &'__a Self::In<__Old>,
                    visitor: &mut __V,
                ) -> ::core::result::Result<Self::In<__New>, __V::Error> {
                    ::core::result::Result::Ok(#name {
                        #(#members: <#types as #memory::Transfer>::map::<__Old, __New, __V>(
                            &from.#members,
                            visitor,
                        )?,)*
                        #(#empty: #values,)*
                    })
                }

                #[allow(unused_variables)]
                fn patch<
                    '__a,
                    __Old: #memory::Memory,
                    __New: #memory::Memory,
                    __V: #memory::Patch<'__a, __Old, __New>,
                >(
                    target: &mut Self::In<__Old>,
                    update: &'__a Self::In<__New>,
                    visitor: &mut __V,
                ) -> ::core::result::Result<(), __V::Error> {
                    #(
                        <#types as #memory::Transfer>::patch::<__Old, __New, __V>(
                            &mut target.#members,
                            &update.#members,
                            visitor,
                        )?;
                    )*
                    ::core::result::Result::Ok(())
                }
            }
        }
    }

    /// `build` as the tree's `AutoLoad`, or as a function of its own when it is `manual`.
    fn build(&self) -> TokenStream {
        let memory = quote!(::furiosa_opt_kernels::tensor::memory);
        let build = quote!(#memory::Build);
        let name = self.name;
        let (members, types): (Vec<_>, Vec<_>) = self
            .children
            .iter()
            .map(|child| (&child.member, child.ty))
            .unzip();
        let segments = self.children.iter().map(|child| &child.name);
        let locals: Vec<_> = (0..members.len())
            .map(|index| format_ident!("child{index}", span = Span::mixed_site()))
            .collect();
        let (empty, values): (Vec<_>, Vec<_>) = self.empty.iter().cloned().unzip();
        let body = quote! {
            #(let #locals = #build::<#types>::child(visitor, #segments);)*
            ::core::option::Option::Some(Self {
                #(#members: #locals?,)*
                #(#empty: #values,)*
            })
        };
        let (_, arguments, _) = self.generics.split_for_impl();
        if self.manual {
            let (parameters, _, bounds) = self.generics.split_for_impl();
            return quote! {
                #[automatically_derived]
                impl #parameters #name #arguments #bounds {
                    /// The tree of its children as `visitor` reads them, each of which it asks for;
                    /// `None` when it lacks one.
                    #[allow(dead_code, unused_variables)]
                    pub fn build<__V>(visitor: &mut __V) -> ::core::option::Option<Self>
                    where
                        #(__V: #build<#types>,)*
                    {
                        #body
                    }
                }
            };
        }
        let mut generics = self.generics.clone();
        generics.params.push(parse_quote!(__V));
        let predicates = &mut generics.make_where_clause().predicates;
        for ty in &types {
            predicates.push(parse_quote!(__V: #build<#ty>));
        }
        let (parameters, _, bounds) = generics.split_for_impl();
        quote! {
            #[automatically_derived]
            impl #parameters #memory::AutoLoad<__V> for #name #arguments #bounds {
                #[allow(unused_variables)]
                fn build(visitor: &mut __V) -> ::core::option::Option<Self> {
                    #body
                }
            }
        }
    }
}

/// The bounds `generics` gives `parameter`, where it is declared or after `where`.
fn bounds<'a>(
    parameter: &'a TypeParam,
    generics: &'a Generics,
) -> impl Iterator<Item = &'a TypeParamBound> {
    let after = generics
        .where_clause
        .iter()
        .flat_map(|clause| &clause.predicates);
    let after = after.filter_map(|predicate| match predicate {
        WherePredicate::Type(ty) => match &ty.bounded_ty {
            Type::Path(path) if path.path.is_ident(&parameter.ident) => Some(&ty.bounds),
            _ => None,
        },
        _ => None,
    });
    let every: Vec<&Punctuated<TypeParamBound, Token![+]>> =
        [&parameter.bounds].into_iter().chain(after).collect();
    every.into_iter().flatten()
}

fn is_memory(bound: &TypeParamBound) -> bool {
    match bound {
        TypeParamBound::Trait(bound) => {
            let last = bound.path.segments.last();
            last.is_some_and(|segment| segment.ident == "Memory")
        }
        _ => false,
    }
}

fn is_phantom(field: &Field) -> bool {
    match &field.ty {
        Type::Path(path) => {
            let last = path.path.segments.last();
            last.is_some_and(|segment| segment.ident == "PhantomData")
        }
        _ => false,
    }
}

/// Whether `tokens` name `parameter`.
fn names(tokens: TokenStream, parameter: &Ident) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Ident(ident) => ident == *parameter,
        TokenTree::Group(group) => names(group.stream(), parameter),
        _ => false,
    })
}

/// `tokens`, a type, with `by` for `parameter`; its associated types are of the `Memory` trait in
/// module `memory`.
fn replace(
    tokens: TokenStream,
    parameter: &Ident,
    by: &TokenStream,
    memory: &TokenStream,
) -> TokenStream {
    let tokens: Vec<_> = tokens.into_iter().collect();
    let is_colon =
        |at: usize| matches!(tokens.get(at), Some(TokenTree::Punct(p)) if p.as_char() == ':');
    let mut replaced = TokenStream::new();
    for (at, token) in tokens.iter().enumerate() {
        match token {
            TokenTree::Ident(ident) if ident == parameter => {
                replaced.extend(match is_colon(at + 1) && is_colon(at + 2) {
                    true => quote!(<#by as #memory::Memory>),
                    false => by.clone(),
                })
            }
            TokenTree::Group(group) => {
                let stream = replace(group.stream(), parameter, by, memory);
                let mut inner = proc_macro2::Group::new(group.delimiter(), stream);
                inner.set_span(group.span());
                replaced.extend([TokenTree::Group(inner)]);
            }
            other => replaced.extend([other.clone()]),
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::{Tree, parse_quote};

    /// A field is visited under its name or the one it is given, a flattened one under its parent's, and a marker not at
    /// all; only an unbounded parameter that a field holds is a child.
    #[test]
    fn visits_the_fields_that_hold_weights() {
        let input = parse_quote! {
            struct Layer<Norm, Add, Shape, Width: AxisName, X: Memory, const NAME: &'static str> {
                #[transfer(name = NAME)]
                norm: Norm,
                #[transfer(flatten)]
                add: Add,
                weight: X::Tensor<f32, Width>,
                shape: PhantomData<Shape>,
            }
        };
        let tree = Tree::parse(&input).unwrap();
        let names: Vec<_> = tree
            .children
            .iter()
            .map(|child| child.name.to_string())
            .collect();
        assert_eq!(names, ["NAME", "\"\"", "\"weight\""]);
        assert_eq!(tree.owned, ["Norm", "Add"]);
        assert!(tree.memory.is_some_and(|memory| memory == "X"));
    }

    #[test]
    fn refuses_an_enum() {
        assert!(
            Tree::parse(&parse_quote!(
                enum Either {
                    Left,
                    Right,
                }
            ))
            .is_err()
        );
    }
}
