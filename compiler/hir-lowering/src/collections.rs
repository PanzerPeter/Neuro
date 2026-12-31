//! Lowering for the standard collections `Vec<T>`, `HashMap<K, V>`, `BTreeMap<K, V>`,
//! and the growable text buffer `StringBuilder`.
//!
//! The type checker has already validated element/key types and method arity, so this
//! only re-derives the resolved types the HIR must carry. The method table is
//! duplicated from the checker's rather than shared: the two slices stay independent,
//! and a divergence surfaces as a lowering error instead of a silent miscompile.

use ast_types::Expr;
use neuro_hir::{HirCollectionKind, HirExpr, HirExprKind, HirType};

use crate::{Lowerer, LoweringError, MonoArg};

/// The prelude enum the fallible readers (`Vec::pop`, `Map::get`, `int.checked_*`) return.
pub(crate) const OPTION_ENUM: &str = "Option";

pub(crate) const COLLECTION_CTOR: &str = "new";

/// The `Vec` constructor that allocates room for a given number of elements up front.
const VEC_WITH_CAPACITY: &str = "with_capacity";

/// Whether `type_name::member` is a standard collection's constructor.
pub(crate) fn is_collection_ctor(type_name: &str, member: &str) -> bool {
    match collection_kind(type_name) {
        Some(HirCollectionKind::Vec) => member == COLLECTION_CTOR || member == VEC_WITH_CAPACITY,
        Some(_) => member == COLLECTION_CTOR,
        None => false,
    }
}

/// The collection named by `name`, or `None` when it is not a standard collection.
pub(crate) fn collection_kind(name: &str) -> Option<HirCollectionKind> {
    match name {
        "Vec" => Some(HirCollectionKind::Vec),
        "HashMap" => Some(HirCollectionKind::HashMap),
        "BTreeMap" => Some(HirCollectionKind::BTreeMap),
        "StringBuilder" => Some(HirCollectionKind::StringBuilder),
        _ => None,
    }
}

/// The collection named by `name` when it takes no type arguments, so its bare name is
/// already a complete type annotation.
pub(crate) fn nullary_collection(name: &str) -> Option<HirCollectionKind> {
    match collection_kind(name) {
        Some(HirCollectionKind::StringBuilder) => Some(HirCollectionKind::StringBuilder),
        _ => None,
    }
}

impl Lowerer {
    /// Lower `Vec::new()` / `HashMap::new()` / `BTreeMap::new()` / `StringBuilder::new()`. The
    /// collection's element types come from the annotated target, which the checker
    /// required; a nullary kind has none to carry, so it builds its own type.
    pub(crate) fn lower_collection_new(
        &mut self,
        kind: HirCollectionKind,
        capacity: Option<Box<HirExpr>>,
        expected: Option<&HirType>,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        if kind.arity() == 0 {
            let ty = HirType::Collection {
                kind,
                args: Vec::new(),
            };
            return Ok(HirExpr::new(
                HirExprKind::CollectionNew { capacity },
                ty,
                span,
            ));
        }
        match expected {
            Some(ty @ HirType::Collection { kind: k, .. }) if *k == kind => Ok(HirExpr::new(
                HirExprKind::CollectionNew { capacity },
                ty.clone(),
                span,
            )),
            _ => Err(LoweringError::Malformed {
                detail: format!("`{}::new()` reached lowering without a target type", {
                    kind.name()
                }),
            }),
        }
    }

    /// Lower a method call on a collection receiver, returning the lowered arguments
    /// and the call's result type.
    pub(crate) fn lower_collection_method(
        &mut self,
        recv: &HirType,
        method: &str,
        args: &[Expr],
    ) -> Result<(Vec<HirExpr>, HirType), LoweringError> {
        let (param_tys, result) = self.collection_method_signature(recv, method)?;
        Ok((self.lower_args(args, &param_tys)?, result))
    }

    /// The parameter types and result of `method` on the collection `recv`.
    pub(crate) fn collection_method_signature(
        &mut self,
        recv: &HirType,
        method: &str,
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        let HirType::Collection { kind, args: params } = recv.referent().clone() else {
            return Err(LoweringError::UnresolvedCall {
                target: format!("{}.{}", recv, method),
            });
        };
        let key = params.first().cloned().unwrap_or(HirType::Void);
        let value = params.last().cloned().unwrap_or(HirType::Void);

        let signature: (Vec<HirType>, HirType) = match (kind, method) {
            (_, "len") => (vec![], HirType::U64),
            (_, "clear") => (vec![], HirType::Void),
            (HirCollectionKind::Vec, "push") => (vec![value], HirType::Void),
            (HirCollectionKind::Vec, "pop") => (vec![], self.option_of(value)?),
            (HirCollectionKind::Vec, "get") => {
                (vec![HirType::U64], self.option_of(borrow_of(value, false))?)
            }
            (HirCollectionKind::Vec, "remove" | "swap_remove") => (vec![HirType::U64], value),
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "insert") => {
                (vec![key, value.clone()], self.option_of(value)?)
            }
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "get") => {
                (vec![key], self.option_of(borrow_of(value, false))?)
            }
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "get_mut") => {
                (vec![key], self.option_of(borrow_of(value, true))?)
            }
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "contains_key") => {
                (vec![key], HirType::Bool)
            }
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "remove") => {
                (vec![key], self.option_of(value)?)
            }
            (HirCollectionKind::StringBuilder, "push_str") => {
                (vec![HirType::String], HirType::Void)
            }
            (HirCollectionKind::StringBuilder, "to_string") => (vec![], HirType::String),
            // The prelude-private steps of a map view's walk.
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "__slot_count") => {
                (vec![], HirType::U64)
            }
            (HirCollectionKind::HashMap, "__slot_live") => (vec![HirType::U64], HirType::Bool),
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "__key_at") => {
                (vec![HirType::U64], borrow_of(key, false))
            }
            (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap, "__value_at") => {
                (vec![HirType::U64], borrow_of(value, false))
            }
            _ => {
                return Err(LoweringError::UnresolvedCall {
                    target: format!("{}.{}", recv, method),
                });
            }
        };
        Ok(signature)
    }

    /// The element type yielded by `v[i]` and `for x in v`, or `None` for a receiver
    /// that is not an indexable collection.
    pub(crate) fn collection_element(ty: &HirType) -> Option<HirType> {
        match ty.referent() {
            HirType::Collection {
                kind: HirCollectionKind::Vec,
                args,
            } => args.first().cloned(),
            _ => None,
        }
    }

    /// Monomorphize `Option<T>` for a fallible reader's result, materializing the
    /// instance so the backend sees an ordinary enum item.
    pub(crate) fn option_of(&mut self, inner: HirType) -> Result<HirType, LoweringError> {
        let mangled = self.instantiate_generic_enum(OPTION_ENUM, &[MonoArg::Type(inner)])?;
        Ok(HirType::Enum(mangled))
    }
}

/// The `&T` / `&mut T` a borrowing reader lends out of a slot.
fn borrow_of(inner: HirType, mutable: bool) -> HirType {
    HirType::Reference {
        inner: Box::new(inner),
        mutable,
    }
}
