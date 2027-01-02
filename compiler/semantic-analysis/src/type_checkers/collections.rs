//! The standard collections `Vec<T>`, `HashMap<K, V>`, `BTreeMap<K, V>`, and the
//! growable text buffer `StringBuilder`.
//!
//! They are specified as library types, but the language exposes no allocator and no
//! raw pointers, so nothing in `.nr` source could implement them: the compiler knows
//! them all by name and lowers their operations directly. Everything user-visible is
//! still ordinary type checking: a collection type is a nominal type with type
//! arguments, its operations are builtin methods, and it obeys move-by-default.
//!
//! `StringBuilder` joins the family because it is the same machine: one growable heap buffer
//! behind an owning header. Its element type is fixed (UTF-8 bytes) rather than a type
//! argument, so it is the one nullary kind.

use ast_types::{Expr, GenericArg};
use shared_types::Span;

use super::TypeChecker;
use super::derivable::{COMPARABLE_TRAIT, HASHABLE_TRAIT, PARTIAL_EQ_TRAIT};
use crate::errors::TypeError;
use crate::types::{CollectionKind, Type};

/// The `Option<T>` returned by the fallible readers (`Vec::pop`, `Map::get`). It comes
/// from the prelude rather than the compiler, so a program compiled without one gets a
/// plain "unknown type" diagnostic instead of a silently wrong result type.
pub(crate) const OPTION_ENUM: &str = "Option";

impl TypeChecker {
    /// Resolve a `Vec<T>` / `HashMap<K, V>` / `BTreeMap<K, V>` / `StringBuilder` annotation,
    /// validating the argument count and each element/key type. Returns `None` after
    /// recording a diagnostic when the application is ill-formed.
    pub(crate) fn resolve_collection(
        &mut self,
        kind: CollectionKind,
        args: Vec<Type>,
        span: Span,
    ) -> Option<Type> {
        if args.len() != kind.arity() {
            self.record_error(TypeError::GenericArgCountMismatch {
                name: kind.name().to_string(),
                expected: kind.arity(),
                found: args.len(),
                span,
            });
            return None;
        }

        let keyed = matches!(kind, CollectionKind::HashMap | CollectionKind::BTreeMap);
        if keyed {
            self.check_key_type(kind, &args[0], span)?;
        }
        for value_ty in args.iter().skip(usize::from(keyed)) {
            self.check_storable(kind, value_ty, span)?;
        }

        Some(Type::Collection { kind, args })
    }

    /// Whether a value of `ty` can live inside a collection's buffer.
    ///
    /// A slot owns what it holds, so any sized value qualifies: a scalar, a `string`, a
    /// struct, a tensor, another collection, a reference or a function value. A collection
    /// holding a reference is a holder: the binding behind it holds each borrow inserted
    /// into it (`hold_inserted_borrows`), as a struct with a reference field does. A type
    /// parameter answers for its instances, which are checked where they are written.
    fn check_storable(&mut self, kind: CollectionKind, ty: &Type, span: Span) -> Option<()> {
        let storable = !matches!(
            ty,
            Type::ConstValue(_)
                | Type::Extent(_)
                | Type::Shape(_)
                | Type::Void
                | Type::DynObject(..)
                | Type::Unknown
        );
        if storable {
            return Some(());
        }
        self.record_error(TypeError::InvalidCollectionElement {
            collection: kind.name().to_string(),
            ty: ty.clone(),
            span,
        });
        None
    }

    /// Validate a map key type. Keys need equality plus, per map, a hash or a total
    /// order; the compiler supplies both for the builtin scalar and `string` keys, and
    /// a user type supplies them through the corresponding trait impls.
    fn check_key_type(&mut self, kind: CollectionKind, ty: &Type, span: Span) -> Option<()> {
        let reject = |checker: &mut Self, reason: String| -> Option<()> {
            checker.record_error(TypeError::InvalidCollectionKey {
                collection: kind.name().to_string(),
                ty: ty.clone(),
                reason,
                span,
            });
            None
        };

        if ty.is_float() || ty.is_half_float() {
            return reject(
                self,
                "floating-point values have no total order (NaN compares false against \
                 everything); wrap the key in the standard `OrderedF32` / `OrderedF64` \
                 struct, which rejects NaN"
                    .to_string(),
            );
        }
        if ty.is_integer() || matches!(ty, Type::Bool | Type::Char | Type::String) {
            return Some(());
        }
        // The prelude's map views name a map they only borrow, never build or search, and
        // a key bound there would keep a `BTreeMap<string, V>` view from being an
        // `Iterator`, since `string` meets no `Comparable` bound yet. Each instance's key
        // was checked where its map's type was written.
        if self.in_prelude() && matches!(ty, Type::Generic(_)) {
            return Some(());
        }
        // A struct key routes equality, hashing and ordering through the traits it
        // implements, derived or written by hand, so each one the map needs must be there.
        // A type parameter supplies them through its bounds, and each instance's key is
        // one of the kinds above.
        let (Type::Struct(name) | Type::Generic(name)) = ty else {
            return reject(
                self,
                "only integer, `bool`, `char`, `string`, struct and type-parameter keys are \
                 supported"
                    .to_string(),
            );
        };
        let name = name.clone();
        let mut required = vec![PARTIAL_EQ_TRAIT];
        match kind {
            CollectionKind::HashMap => required.push(HASHABLE_TRAIT),
            CollectionKind::BTreeMap => required.push(COMPARABLE_TRAIT),
            CollectionKind::Vec | CollectionKind::StringBuilder => {}
        }
        for trait_name in required {
            if !self.satisfies_bound(ty, trait_name) {
                return reject(
                    self,
                    format!("map keys require `{}` on {}", trait_name, name),
                );
            }
        }
        Some(())
    }

    /// Type-check `Vec::new()` / `HashMap::new()` / `BTreeMap::new()` / `StringBuilder::new()`,
    /// and `Vec::with_capacity(n)`, which takes the capacity as its one integer argument.
    ///
    /// The element types come from a turbofish on the function (`Vec::new::<T>()`), else
    /// from the expected type: an empty collection carries no value to infer from, so
    /// one of the two must name them. A nullary kind has nothing to infer, so it needs
    /// neither.
    pub(crate) fn check_collection_new(
        &mut self,
        kind: CollectionKind,
        with_capacity: bool,
        type_args: &[GenericArg],
        args: &[Expr],
        expected: Option<&Type>,
        span: Span,
    ) -> Type {
        let arity = usize::from(with_capacity);
        if args.len() != arity {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: arity,
                found: args.len(),
                span,
            });
        }
        for arg in args.iter().take(arity) {
            if let Some(arg_ty) = self.check_expr(arg, Some(&Type::U64))
                && !matches!(arg_ty, Type::Unknown)
                && !arg_ty.is_integer()
            {
                self.record_error(TypeError::Mismatch {
                    expected: Type::U64,
                    found: arg_ty,
                    span: arg.span(),
                });
            }
        }
        if !type_args.is_empty() {
            let mut resolved = Vec::with_capacity(type_args.len());
            for arg in type_args {
                let GenericArg::Type(ty) = arg else {
                    self.record_error(TypeError::TurbofishKindMismatch {
                        param: kind.name().to_string(),
                        expected: "type".to_string(),
                        span,
                    });
                    return Type::Unknown;
                };
                let Some(ty) = self.resolve_type(ty) else {
                    return Type::Unknown;
                };
                resolved.push(ty);
            }
            return self
                .resolve_collection(kind, resolved, span)
                .unwrap_or(Type::Unknown);
        }
        if kind.arity() == 0 {
            return Type::Collection {
                kind,
                args: Vec::new(),
            };
        }
        match expected {
            Some(Type::Collection {
                kind: expected_kind,
                args,
            }) if *expected_kind == kind => Type::Collection {
                kind,
                args: args.clone(),
            },
            _ => {
                self.record_error(TypeError::CollectionTypeNotInferable {
                    name: kind.name().to_string(),
                    span,
                });
                Type::Unknown
            }
        }
    }

    /// Whether a collection method's result borrows its receiver: only a lookup's
    /// `Option<&V>` does, while `pop` and `remove` move their element out. `None` when
    /// `object` is not a collection or `method` is none of its table's.
    pub(crate) fn collection_result_borrows_receiver(
        &self,
        object: &Expr,
        method: &str,
    ) -> Option<bool> {
        let Type::Collection { kind, .. } = self.projection_type(object)?.referent().clone() else {
            return None;
        };
        let spec = collection_method(kind, method)?;
        Some(matches!(spec.result, ResultShape::OptionBorrow { .. }))
    }

    /// Resolve a method call on a collection receiver, returning its result type, or
    /// `None` when the method is not part of the collection's surface (the caller then
    /// reports `MethodNotFound`).
    pub(crate) fn resolve_collection_method(
        &mut self,
        recv: &Type,
        object: &Expr,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<Type> {
        let Type::Collection { kind, args: params } = recv.referent().clone() else {
            return None;
        };
        if let Some(ret) = self.check_map_intrinsic(kind, &params, method, args, span) {
            return Some(ret);
        }
        let spec = collection_method(kind, method)?;

        if spec.mutating {
            self.check_mut_self_receiver(object, recv, span);
        }

        let expected_args: Vec<Type> = spec
            .params
            .iter()
            .map(|slot| slot.resolve(&params))
            .collect();
        if args.len() != expected_args.len() {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: expected_args.len(),
                found: args.len(),
                span,
            });
        }
        for (arg, expected_ty) in args.iter().zip(expected_args.iter()) {
            // An index argument accepts any integer width, matching `arr[i]`; every
            // other argument is the collection's own key or element type.
            if let Some(arg_ty) = self.check_expr(arg, Some(expected_ty)) {
                let ok = match spec.params.first() {
                    Some(ParamSlot::Index) => {
                        matches!(arg_ty, Type::Unknown) || arg_ty.is_integer()
                    }
                    // Appended text is read, never stored, so an immutable borrow is as
                    // good as an owned `string`, the same latitude `+` gives its operands.
                    Some(ParamSlot::Text) => {
                        matches!(&arg_ty, Type::String | Type::Unknown)
                            || matches!(
                                &arg_ty,
                                Type::Reference { inner, mutable: false } if matches!(**inner, Type::String)
                            )
                    }
                    _ => self.assignable(&arg_ty, expected_ty),
                };
                if !ok {
                    self.record_error(TypeError::Mismatch {
                        expected: expected_ty.clone(),
                        found: arg_ty,
                        span: arg.span(),
                    });
                }
            }
        }

        // `push` and `insert` keep what they are handed, so an outliving receiver is a
        // channel out of a `pool` the way a `&mut self` method is, and the argument is
        // moved into the slot like one passed by value.
        if spec.params.contains(&ParamSlot::Value) {
            self.check_pool_collection_store(object, method, args, &expected_args, span);
            for ((arg, slot), ty) in args.iter().zip(spec.params).zip(&expected_args) {
                if matches!(slot, ParamSlot::Key | ParamSlot::Value) {
                    self.record_move(arg);
                    self.hold_inserted_borrows(object, arg, ty, span);
                }
            }
        }

        // A borrowing reader holds the collection for the statement, as `&mut self`
        // receivers already do, so a mutation in the same statement (an arm of the
        // `match` it is the scrutinee of) cannot reallocate the slot it lent.
        if matches!(spec.result, ResultShape::OptionBorrow { mutable: false })
            && let Some(root) = Self::place_root_name(object)
        {
            self.symbols
                .add_transient_borrow_at(&root, &Self::borrow_path(object), false);
        }

        Some(spec.result.resolve_result(self, &params, span))
    }

    /// Whether `object.method(..)` is a collection reader that lends a slot mutably
    /// (`get_mut`), which holds the receiver exclusively for as long as its result lives.
    pub(crate) fn collection_lends_mutably(&self, object: &Expr, method: &str) -> bool {
        let Some(Type::Collection { kind, .. }) =
            self.projection_type(object).map(|ty| ty.referent().clone())
        else {
            return false;
        };
        collection_method(kind, method)
            .is_some_and(|spec| matches!(spec.result, ResultShape::OptionBorrow { mutable: true }))
    }

    /// The element type produced by `v[i]` and by `for x in v`, or `None` when the
    /// collection is not indexable/iterable (the maps are neither).
    pub(crate) fn collection_element(&self, ty: &Type) -> Option<Type> {
        match ty.referent() {
            Type::Collection {
                kind: CollectionKind::Vec,
                args,
            } => args.first().cloned(),
            _ => None,
        }
    }

    /// Instantiate `Option<T>` for a fallible reader's result. The prelude declares it;
    /// a program without one gets `UnknownTypeName` rather than a wrong type.
    pub(crate) fn option_of(&mut self, inner: Type, span: Span) -> Type {
        if !self.is_generic_enum(OPTION_ENUM) {
            self.record_error(TypeError::UnknownTypeName {
                name: OPTION_ENUM.to_string(),
                span,
            });
            return Type::Unknown;
        }
        self.instantiate_generic(OPTION_ENUM, &[inner], span)
    }
}

/// Which of a collection's type arguments a method parameter takes.
#[derive(Clone, Copy, PartialEq)]
enum ParamSlot {
    /// A `u64`-shaped position index (`Vec::get`).
    Index,
    /// The collection's key type: argument 0 of a map.
    Key,
    /// The collection's element/value type: the last type argument.
    Value,
    /// Borrowed UTF-8 text: a `string` or an immutable `&string` (`StringBuilder::push_str`).
    Text,
}

impl ParamSlot {
    fn resolve(self, params: &[Type]) -> Type {
        match self {
            ParamSlot::Index => Type::U64,
            ParamSlot::Key => params.first().cloned().unwrap_or(Type::Unknown),
            ParamSlot::Value => params.last().cloned().unwrap_or(Type::Unknown),
            ParamSlot::Text => Type::String,
        }
    }
}

/// The shape of a collection method's result.
#[derive(Clone, Copy)]
enum ResultShape {
    Unit,
    Bool,
    Len,
    /// `Option<T>` over the element/value type, which the call moves out of its slot.
    OptionValue,
    /// `Option<&T>` / `Option<&mut T>` over the element/value type, borrowing the slot.
    OptionBorrow {
        mutable: bool,
    },
    /// The element type itself, moved out of its slot (`Vec::remove`).
    Value,
    /// A freshly allocated owned immutable `string` (`StringBuilder::to_string`).
    OwnedString,
}

impl ResultShape {
    fn resolve_result(self, checker: &mut TypeChecker, params: &[Type], span: Span) -> Type {
        match self {
            ResultShape::Unit => Type::Void,
            ResultShape::Bool => Type::Bool,
            ResultShape::Len => Type::U64,
            ResultShape::OptionValue => {
                let inner = ParamSlot::Value.resolve(params);
                checker.option_of(inner, span)
            }
            ResultShape::OptionBorrow { mutable } => {
                let inner = Type::Reference {
                    inner: Box::new(ParamSlot::Value.resolve(params)),
                    mutable,
                };
                checker.option_of(inner, span)
            }
            ResultShape::Value => ParamSlot::Value.resolve(params),
            ResultShape::OwnedString => Type::String,
        }
    }
}

/// The one parameter `method` of a `kind` collection over `args` takes, or `None` when it
/// is no method of that collection or takes another number of arguments.
pub(crate) fn collection_method_param(
    kind: CollectionKind,
    args: &[Type],
    method: &str,
) -> Option<Type> {
    match collection_method(kind, method)?.params {
        [slot] => Some(slot.resolve(args)),
        _ => None,
    }
}

/// One entry of the compiler-known collection method surface.
struct MethodSpec {
    params: &'static [ParamSlot],
    result: ResultShape,
    /// Whether the call needs an exclusive borrow of the receiver.
    mutating: bool,
}

/// Look up `method` in the surface of `kind`, or `None` if it has no such method.
fn collection_method(kind: CollectionKind, method: &str) -> Option<MethodSpec> {
    let spec = match (kind, method) {
        (_, "len") => MethodSpec {
            params: &[],
            result: ResultShape::Len,
            mutating: false,
        },
        (_, "clear") => MethodSpec {
            params: &[],
            result: ResultShape::Unit,
            mutating: true,
        },
        (CollectionKind::Vec, "push") => MethodSpec {
            params: &[ParamSlot::Value],
            result: ResultShape::Unit,
            mutating: true,
        },
        (CollectionKind::Vec, "pop") => MethodSpec {
            params: &[],
            result: ResultShape::OptionValue,
            mutating: true,
        },
        (CollectionKind::Vec, "get") => MethodSpec {
            params: &[ParamSlot::Index],
            result: ResultShape::OptionBorrow { mutable: false },
            mutating: false,
        },
        (CollectionKind::Vec, "remove" | "swap_remove") => MethodSpec {
            params: &[ParamSlot::Index],
            result: ResultShape::Value,
            mutating: true,
        },
        (CollectionKind::HashMap | CollectionKind::BTreeMap, "insert") => MethodSpec {
            params: &[ParamSlot::Key, ParamSlot::Value],
            result: ResultShape::OptionValue,
            mutating: true,
        },
        (CollectionKind::HashMap | CollectionKind::BTreeMap, "get") => MethodSpec {
            params: &[ParamSlot::Key],
            result: ResultShape::OptionBorrow { mutable: false },
            mutating: false,
        },
        (CollectionKind::HashMap | CollectionKind::BTreeMap, "get_mut") => MethodSpec {
            params: &[ParamSlot::Key],
            result: ResultShape::OptionBorrow { mutable: true },
            mutating: true,
        },
        (CollectionKind::HashMap | CollectionKind::BTreeMap, "contains_key") => MethodSpec {
            params: &[ParamSlot::Key],
            result: ResultShape::Bool,
            mutating: false,
        },
        (CollectionKind::HashMap | CollectionKind::BTreeMap, "remove") => MethodSpec {
            params: &[ParamSlot::Key],
            result: ResultShape::OptionValue,
            mutating: true,
        },
        (CollectionKind::StringBuilder, "push_str") => MethodSpec {
            params: &[ParamSlot::Text],
            result: ResultShape::Unit,
            mutating: true,
        },
        (CollectionKind::StringBuilder, "to_string") => MethodSpec {
            params: &[],
            result: ResultShape::OwnedString,
            mutating: false,
        },
        _ => return None,
    };
    Some(spec)
}

#[cfg(test)]
mod tests;
