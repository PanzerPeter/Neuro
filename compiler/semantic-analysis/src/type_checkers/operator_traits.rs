//! Compiler-known operator traits.
//!
//! Operators on user types are sugar for trait method calls. The operator traits are
//! lang-items recognized by name, so a user writes only `impl Add for T`, never a
//! `trait Add` declaration. This table maps each trait to the operator(s) it provides and
//! the method that backs each.

use std::collections::HashMap;

use ast_types::{BinaryOp, UnaryOp};

use super::{OperatorMethod, TypeChecker};
use crate::types::Type;

/// The shape an operator trait's methods take, which is also how the operator reaches
/// them.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum OperatorForm {
    /// `add(self, rhs: Rhs) -> Self::Output`: both operands are handed over.
    Value,
    /// `eq(&self, rhs: &Rhs) -> bool`: both operands are only read.
    Compare,
    /// `add_assign(&mut self, rhs: Rhs)`: reached by `OP=`, never by `OP`.
    InPlace,
}

/// The static description of one operator trait: which operators it provides, the form
/// of its methods, and any required supertrait (`Comparable: PartialEq`).
pub(crate) struct OpTraitSpec {
    /// Binary operators provided by this trait: `(method name, operator)`.
    pub binary: &'static [(&'static str, BinaryOp)],
    /// Unary operators provided by this trait: `(method name, operator)`.
    pub unary: &'static [(&'static str, UnaryOp)],
    pub form: OperatorForm,
    /// A supertrait whose impl is required on the same type, if any.
    pub supertrait: Option<&'static str>,
}

/// Return the lang-item description of an operator trait, or `None` if `name` is not an
/// operator trait.
pub(crate) fn operator_trait_spec(name: &str) -> Option<OpTraitSpec> {
    let spec = match name {
        "Add" => OpTraitSpec {
            binary: &[("add", BinaryOp::Add)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "Sub" => OpTraitSpec {
            binary: &[("sub", BinaryOp::Subtract)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "Mul" => OpTraitSpec {
            binary: &[("mul", BinaryOp::Multiply)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "Div" => OpTraitSpec {
            binary: &[("div", BinaryOp::Divide)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "Rem" => OpTraitSpec {
            binary: &[("rem", BinaryOp::Modulo)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "BitAnd" => OpTraitSpec {
            binary: &[("bitand", BinaryOp::BitAnd)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "BitOr" => OpTraitSpec {
            binary: &[("bitor", BinaryOp::BitOr)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "BitXor" => OpTraitSpec {
            binary: &[("bitxor", BinaryOp::BitXor)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "Shl" => OpTraitSpec {
            binary: &[("shl", BinaryOp::Shl)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "MatMul" => OpTraitSpec {
            binary: &[("matmul", BinaryOp::MatMul)],
            unary: &[],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "Neg" => OpTraitSpec {
            binary: &[],
            unary: &[("neg", UnaryOp::Negate)],
            form: OperatorForm::Value,
            supertrait: None,
        },
        // The boolean `!a` has no trait: only the bitwise complement `~a` overloads.
        "BitNot" => OpTraitSpec {
            binary: &[],
            unary: &[("bitnot", UnaryOp::BitNot)],
            form: OperatorForm::Value,
            supertrait: None,
        },
        "PartialEq" => OpTraitSpec {
            binary: &[("eq", BinaryOp::Equal), ("ne", BinaryOp::NotEqual)],
            unary: &[],
            form: OperatorForm::Compare,
            supertrait: None,
        },
        "Comparable" => OpTraitSpec {
            binary: &[
                ("lt", BinaryOp::Less),
                ("le", BinaryOp::LessEqual),
                ("gt", BinaryOp::Greater),
                ("ge", BinaryOp::GreaterEqual),
            ],
            unary: &[],
            form: OperatorForm::Compare,
            supertrait: Some("PartialEq"),
        },
        "AddAssign" => OpTraitSpec {
            binary: &[("add_assign", BinaryOp::Add)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "SubAssign" => OpTraitSpec {
            binary: &[("sub_assign", BinaryOp::Subtract)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "MulAssign" => OpTraitSpec {
            binary: &[("mul_assign", BinaryOp::Multiply)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "DivAssign" => OpTraitSpec {
            binary: &[("div_assign", BinaryOp::Divide)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "RemAssign" => OpTraitSpec {
            binary: &[("rem_assign", BinaryOp::Modulo)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "BitAndAssign" => OpTraitSpec {
            binary: &[("bitand_assign", BinaryOp::BitAnd)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "BitOrAssign" => OpTraitSpec {
            binary: &[("bitor_assign", BinaryOp::BitOr)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "BitXorAssign" => OpTraitSpec {
            binary: &[("bitxor_assign", BinaryOp::BitXor)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        "ShlAssign" => OpTraitSpec {
            binary: &[("shl_assign", BinaryOp::Shl)],
            unary: &[],
            form: OperatorForm::InPlace,
            supertrait: None,
        },
        _ => return None,
    };
    Some(spec)
}

/// The comparison methods a trait supplies from its required one, so an impl may omit
/// them. The parser writes them into the impl; this names them for the rule that every
/// other method must be written.
pub(crate) fn is_provided_method(method: &str) -> bool {
    matches!(method, "ne" | "le" | "gt" | "ge")
}

/// The trait a comparison method belongs to, for a receiver whose comparison is built in
/// rather than written as an impl.
pub(crate) fn comparison_method(method: &str) -> Option<(&'static str, BinaryOp)> {
    ["PartialEq", "Comparable"]
        .into_iter()
        .find_map(|trait_name| {
            let spec = operator_trait_spec(trait_name)?;
            let (_, op) = spec.binary.iter().find(|(name, _)| *name == method)?;
            Some((trait_name, *op))
        })
}

/// The trait method a possibly renamed impl method implements: module resolution writes
/// the second impl of one trait on one type as `add#2`.
pub(crate) fn operator_method_base(method: &str) -> &str {
    method.split_once('#').map_or(method, |(base, _)| base)
}

/// Whether `name` is a compiler-known operator trait.
pub(crate) fn is_operator_trait(name: &str) -> bool {
    operator_trait_spec(name).is_some()
}

/// The operator traits a bound can name for an arithmetic, bitwise or in-place operator.
/// The comparisons are left out: `PartialEq` and `Comparable` reach a type parameter
/// through their own paths.
const BOUND_OPERATOR_TRAITS: [&str; 21] = [
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Rem",
    "BitAnd",
    "BitOr",
    "BitXor",
    "Shl",
    "MatMul",
    "Neg",
    "BitNot",
    "AddAssign",
    "SubAssign",
    "MulAssign",
    "DivAssign",
    "RemAssign",
    "BitAndAssign",
    "BitOrAssign",
    "BitXorAssign",
    "ShlAssign",
];

/// The trait of `form` providing the binary operator `op`, if one does.
pub(crate) fn binary_operator_trait(op: BinaryOp, form: OperatorForm) -> Option<&'static str> {
    BOUND_OPERATOR_TRAITS.into_iter().find(|name| {
        operator_trait_spec(name)
            .is_some_and(|spec| spec.form == form && spec.binary.iter().any(|(_, o)| *o == op))
    })
}

/// The trait providing the unary operator `op`, if one does.
pub(crate) fn unary_operator_trait(op: UnaryOp) -> Option<&'static str> {
    BOUND_OPERATOR_TRAITS.into_iter().find(|name| {
        operator_trait_spec(name).is_some_and(|spec| spec.unary.iter().any(|(_, o)| *o == op))
    })
}

/// Whether the builtin scalar `ty` implements the operator trait `trait_name`: every
/// number implements the arithmetic traits and their `*Assign` forms, and every integer the
/// bitwise ones, each with `Rhs` and `Output` the type itself. `%` is defined on floats
/// too; `@` on no scalar.
pub(crate) fn scalar_implements_operator(ty: &Type, trait_name: &str) -> bool {
    let number = ty.is_numeric() || ty.is_half_float();
    match trait_name {
        "Add" | "Sub" | "Mul" | "Div" | "Rem" | "AddAssign" | "SubAssign" | "MulAssign"
        | "DivAssign" | "RemAssign" => number,
        "Neg" => number,
        "BitAnd" | "BitOr" | "BitXor" | "Shl" | "BitNot" | "BitAndAssign" | "BitOrAssign"
        | "BitXorAssign" | "ShlAssign" => ty.is_integer(),
        _ => false,
    }
}

/// The associated type every arithmetic and bitwise operator trait declares.
pub(crate) const OUTPUT_ASSOC: &str = "Output";

impl TypeChecker {
    /// What `concrete` binds the operator trait `trait_name`'s `Output` to, with `Rhs` left
    /// at its default of `Self`: the type itself for a scalar, the result of the impl
    /// taking `Self` for a user type. `None` when no such impl exists.
    pub(crate) fn operator_output(&self, trait_name: &str, concrete: &Type) -> Option<Type> {
        if scalar_implements_operator(concrete, trait_name) {
            return Some(concrete.clone());
        }
        let spec = operator_trait_spec(trait_name)?;
        if let Some((_, op)) = spec.unary.first() {
            return self.unary_operator_method(concrete, *op).map(|m| m.result);
        }
        let (_, op) = spec.binary.first()?;
        self.binary_operator_methods(concrete, *op)
            .into_iter()
            .find(|m| {
                m.rhs
                    .as_ref()
                    .is_some_and(|rhs| rhs.is_compatible_with(concrete))
            })
            .map(|m| m.result)
    }

    /// The result of an operator reached through the type parameter `receiver`'s bound
    /// naming `trait_name`: the bound's `Output`, or `T::Output` when it leaves that open,
    /// a type nothing is known about but what it is. `None` when no bound names the trait.
    pub(crate) fn bound_operator_result(
        &mut self,
        receiver: &Type,
        trait_name: &str,
        span: shared_types::Span,
    ) -> Option<Type> {
        let Type::Generic(param) = receiver else {
            return None;
        };
        let param = param.clone();
        let bound = self
            .param_bounds(&param, span)
            .into_iter()
            .find(|bound| bound.trait_name == trait_name)?;
        Some(
            bound
                .assoc
                .into_iter()
                .find(|(name, _)| name == OUTPUT_ASSOC)
                .map(|(_, ty)| ty)
                .unwrap_or_else(|| Type::Generic(format!("{param}::{OUTPUT_ASSOC}"))),
        )
    }

    /// The methods `receiver OP rhs` may call, one per impl of the operator's trait, read
    /// through a borrow of the receiver as a method call's receiver is.
    pub(crate) fn binary_operator_methods(
        &self,
        receiver: &Type,
        op: BinaryOp,
    ) -> Vec<OperatorMethod> {
        let Some(name) = nominal_type_name(receiver.referent()) else {
            return Vec::new();
        };
        self.operator_methods(&self.operator_binary_impls, name, op)
    }

    /// The method `OP receiver` calls.
    pub(crate) fn unary_operator_method(
        &self,
        receiver: &Type,
        op: UnaryOp,
    ) -> Option<OperatorMethod> {
        let name = nominal_type_name(receiver.referent())?;
        let method = self.operator_unary_impls.get(&(name.to_string(), op))?;
        self.operator_method(name, method)
    }

    /// The `*Assign` methods `place OP= rhs` may call. The place is taken as it stands: a
    /// `&mut T` binding is not a `T`, and its referent is the place `*r`.
    pub(crate) fn assign_operator_methods(
        &self,
        place: &Type,
        op: BinaryOp,
    ) -> Vec<OperatorMethod> {
        let Some(name) = nominal_type_name(place) else {
            return Vec::new();
        };
        self.operator_methods(&self.operator_assign_impls, name, op)
    }

    /// The methods `type_name.method(arg)` may call when the type implements one trait
    /// once per argument list (`add`, `add#2`, ...), in impl order; `None` with one impl.
    pub(crate) fn trait_arg_overloads(
        &self,
        type_name: &str,
        method: &str,
    ) -> Option<Vec<OperatorMethod>> {
        let own = self.impl_methods.get(type_name)?;
        if !own.contains_key(&format!("{method}#2")) {
            return None;
        }
        let names = std::iter::once(method.to_string())
            .chain((2..).map(|n| format!("{method}#{n}")))
            .map_while(|name| own.get(&name));
        Some(
            names
                .filter_map(|mangled| match self.functions.get(mangled) {
                    Some(Type::Function { params, ret, .. }) => Some(OperatorMethod {
                        rhs: params.get(1).cloned(),
                        result: (**ret).clone(),
                        mangled: mangled.clone(),
                    }),
                    _ => None,
                })
                .collect(),
        )
    }

    fn operator_methods(
        &self,
        table: &HashMap<(String, BinaryOp), Vec<String>>,
        type_name: &str,
        op: BinaryOp,
    ) -> Vec<OperatorMethod> {
        table
            .get(&(type_name.to_string(), op))
            .into_iter()
            .flatten()
            .filter_map(|method| self.operator_method(type_name, method))
            .collect()
    }

    fn operator_method(&self, type_name: &str, method: &str) -> Option<OperatorMethod> {
        let mangled = format!("{type_name}__{method}");
        let Some(Type::Function { params, ret, .. }) = self.functions.get(&mangled) else {
            return None;
        };
        Some(OperatorMethod {
            rhs: params.get(1).cloned(),
            result: (**ret).clone(),
            mangled,
        })
    }
}

fn nominal_type_name(ty: &Type) -> Option<&str> {
    match ty {
        Type::Struct(name) | Type::Enum(name) | Type::Newtype(name) => Some(name),
        _ => None,
    }
}
