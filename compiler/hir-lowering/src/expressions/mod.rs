//! Expression lowering with resolved-type re-derivation: the `lower_expr`
//! dispatch and the block-value tail rule it shares with every block-shaped
//! node. Each expression category lives in a sibling module here; all of them
//! add methods to the same `impl Lowerer` block.

mod calls;
mod coalesce;
pub(crate) mod coercion;
mod enums;
mod grid;
mod interpolation;
mod matches;
mod sequences;
mod structs;
mod try_op;

use ast_types::{Expr, TensorIndexArg, UnaryOp};
use neuro_hir::{HirExpr, HirExprKind, HirStmt, HirType};
use shared_types::Literal;

use coercion::{apply_unsizing_coercion, binary_result_type, literal_scalar, literal_type};

use crate::{LoopCtx, Lowerer, LoweringError, is_integer, is_numeric};

/// The divergent panic-family builtins. Each aborts and never returns, so a
/// call takes on whatever type its context demands.
const PANIC_BUILTINS: &[&str] = &["panic", "assert", "unreachable"];

/// The standard-output builtins. Each takes one `string` and returns unit, so
/// (unlike the panic family) the call's type is fixed rather than taken from context.
const IO_BUILTINS: &[&str] = &["print", "println"];

/// The deep-copy method shared by `string` and `Clone`-deriving structs.
const CLONE_METHOD: &str = "clone";

/// The consuming device transfer `tensor.to(device)`, and the prelude enum naming the
/// device it moves the buffer to.
const TENSOR_TO_METHOD: &str = "to";
const DEVICE_TYPE_NAME: &str = "Device";

/// The borrowing sub-range method on every contiguous container.
const SLICE_METHOD: &str = "slice";

/// The codepoint iterator `string.chars()` yields, declared in the prelude, and the
/// byte cursor the lowering fills in beside the borrowed text.
pub(crate) const CHARS_STRUCT: &str = "Chars";
pub(crate) const CHARS_OFFSET_FIELD: &str = "offset";
/// The method that produces one.
pub(crate) const CHARS_METHOD: &str = "chars";
/// The prelude-private decode step `Chars::next` is written against.
const CHAR_AT_METHOD: &str = "__char_at";

/// An enum variant's ordered payload fields: each `(optional field name, type)`.
/// `Some` name marks a struct-variant field; `None` a tuple-variant element.
type PayloadFields = Vec<(Option<String>, HirType)>;

/// Whether `value` is `&place` with `place` holding a `string` of its own.
fn borrows_string_place(value: &HirExpr) -> bool {
    let HirExprKind::Reference { operand, .. } = &value.kind else {
        return false;
    };
    let mut place = operand.as_ref();
    while let HirExprKind::FieldAccess { object, .. } | HirExprKind::TupleIndex { object, .. } =
        &place.kind
    {
        place = object;
    }
    matches!(operand.ty, HirType::String) && matches!(place.kind, HirExprKind::Variable(_))
}

impl Lowerer {
    /// Lower an expression to a typed [`HirExpr`], deriving its resolved type from
    /// the surrounding `expected` type where the language's contextual inference
    /// rules require it (literals, array elements, …).
    pub(crate) fn lower_expr(
        &mut self,
        expr: &Expr,
        expected: Option<&HirType>,
    ) -> Result<HirExpr, LoweringError> {
        let lowered = self.lower_expr_uncoerced(expr, expected)?;
        // A value in ordinary code is a use of its type's deferred impls, as in the
        // checker. An instance's own bodies are left out: they build the next level of
        // the chain, so there only a call asks.
        if self.instance_stack.is_empty() {
            self.ensure_deferred_impls(&lowered.ty)?;
        }
        let coerced = apply_unsizing_coercion(lowered, expected);
        if let HirExprKind::DynCoerce { value } = &coerced.kind
            && let HirType::Reference { inner, .. } = &coerced.ty
            && let HirType::DynObject(trait_name, _) = inner.as_ref()
            // An upcast's tables were supplied when the subtrait object was made, since
            // the subtrait's closure holds every supertrait's.
            && !matches!(value.ty.referent(), HirType::DynObject(..))
        {
            // A `&string` is a fat pointer held by value, and a trait object's data pointer
            // is thin, so only the address of the place holding the `string` can serve.
            if matches!(value.ty.referent(), HirType::String) && !borrows_string_place(value) {
                return Err(LoweringError::StringTraitObject {
                    trait_name: trait_name.clone(),
                });
            }
            // A supertrait's slots sit in this table, so a derived one needs its methods too.
            for name in self.trait_closure(trait_name) {
                self.emit_supplied_vtable_impl(&name, value.ty.referent(), coerced.span);
            }
        }
        Ok(coerced)
    }

    /// Lower an expression without applying the unsizing coercions. Every contextual
    /// typing rule lives here; [`Lowerer::lower_expr`] wraps the result so the two
    /// unsizing sites, `&T` → `&dyn Trait` and `&[T; N]` / `&Vec<T>` → `&[T]`, are
    /// applied uniformly wherever an expected type is supplied: call arguments,
    /// returns, and annotated bindings.
    fn lower_expr_uncoerced(
        &mut self,
        expr: &Expr,
        expected: Option<&HirType>,
    ) -> Result<HirExpr, LoweringError> {
        match expr {
            // Grouping is encoded by tree structure in the HIR; drop the node.
            Expr::Paren(inner, _) => self.lower_expr(inner, expected),

            // `?` desugars to a `match` whose failure arm returns; the expected type
            // describes the unwrapped payload, not the fallible operand.
            Expr::Try { operand, span } => {
                let expected =
                    expected.filter(|_| crate::safetensors::reads_tensor_by_context(operand));
                self.lower_try(operand, expected, *span)
            }

            Expr::Literal(lit, span) => {
                let ty = literal_type(lit, expected);
                Ok(HirExpr::new(HirExprKind::Literal(lit.clone()), ty, *span))
            }

            Expr::InterpString { parts, span } => self.lower_interp_string(parts, *span),

            // A const generic parameter used as a value inside a monomorphized body
            // lowers to its concrete integer literal, typed by its declared int type.
            Expr::Identifier(ident) if self.const_subst.contains_key(&ident.name) => {
                let value = self.const_subst[&ident.name];
                let ty = self
                    .const_types
                    .get(&ident.name)
                    .cloned()
                    .unwrap_or(HirType::U64);
                Ok(HirExpr::new(
                    HirExprKind::Literal(Literal::Integer(value as i128, None)),
                    ty,
                    ident.span,
                ))
            }
            // A dynamic extent name read as a value is its hidden local, unless a local of
            // the same name shadows it.
            Expr::Identifier(ident)
                if self.lookup_local(&ident.name).is_none()
                    && self.extent_in_scope(&ident.name) =>
            {
                Ok(HirExpr::new(
                    HirExprKind::Variable(crate::extents::local_name(&ident.name)),
                    HirType::U64,
                    ident.span,
                ))
            }
            Expr::Identifier(ident) if self.grid_named(&ident.name).is_some() => {
                Ok(self.whole_grid_position(&ident.name, ident.span))
            }
            Expr::Identifier(ident) => match self.lookup(&ident.name) {
                Some(ty) => Ok(self.binding_value(&ident.name, ty, ident.span)),
                None => match self.functions.get(&ident.name) {
                    Some((params, _)) => {
                        let params = params.clone();
                        self.lower_function_value(expr, &[], params)
                    }
                    None => Err(LoweringError::UnresolvedBinding {
                        name: ident.name.clone(),
                    }),
                },
            },

            Expr::Binary {
                left,
                op,
                right,
                span,
            } => {
                // `??` is not an operand-symmetric operator: it desugars to a `match` on
                // the left side, which types the right side from the unwrapped payload.
                if matches!(op, ast_types::BinaryOp::NullCoalesce) {
                    return self.lower_null_coalesce(left, right, expected, *span);
                }
                // A tensor operand types the SCALAR on the other side by its element
                // (the tensor broadcast rule), in both directions. The right side is not lowered
                // yet here, so the tensor on that side is recognized from the binding.
                let left_expected = match right.as_ref() {
                    Expr::Identifier(name) => self
                        .lookup(&name.name)
                        .as_ref()
                        .and_then(coercion::tensor_element)
                        .cloned(),
                    _ => None,
                };
                // Mirrors the checker: arithmetic over literals alone takes the numeric
                // type its context expects, as a lone literal does.
                let left_expected = left_expected.or_else(|| {
                    expected
                        .filter(|ty| is_integer(ty) || crate::is_float(ty))
                        .filter(|_| keeps_operand_type(*op) && is_literal_arithmetic(left))
                        .cloned()
                });
                let left_src = left;
                // Mirrors the checker: a borrowed operand is read through.
                let left = coercion::auto_deref(self.lower_expr(left, left_expected.as_ref())?);
                // Operator-trait dispatch on a user type: desugar `a OP b` into the
                // impl method call `a.op(b)`. The checker validated the impl, so a lookup
                // hit means the call resolves.
                if let HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } =
                    left.ty.referent()
                    && let Some(dispatches) = self.operator_binary_impls.get(&(name.clone(), *op))
                {
                    let dispatches = dispatches.clone();
                    let (dispatch, typed) =
                        self.select_operator_dispatch(dispatches, right, op.is_comparison())?;
                    // Mirrors the checker: a comparison reads its right operand, bare or
                    // borrowed; every other operator takes it as the method's argument.
                    let right = if op.is_comparison() {
                        let expected = dispatch.rhs_param.referent().clone();
                        match typed {
                            Some(r) if r.ty.referent() == &expected => coercion::auto_deref(r),
                            _ => coercion::auto_deref(self.lower_expr(right, Some(&expected))?),
                        }
                    } else {
                        match typed {
                            Some(r) if r.ty == dispatch.rhs_param => r,
                            _ => self.lower_expr(right, Some(&dispatch.rhs_param))?,
                        }
                    };
                    return self.build_operator_call(left, right, dispatch, *span);
                }
                let right_expected = coercion::tensor_element(&left.ty)
                    .cloned()
                    .unwrap_or_else(|| left.ty.clone());
                let right_hir =
                    coercion::auto_deref(self.lower_expr(right, Some(&right_expected))?);
                // Mirrors the checker: a bare literal beside a tensor the lookahead could
                // not see is the scalar broadcast, and takes the element type now; beside
                // a scalar of its own kind it takes that scalar's type.
                let retyped = coercion::tensor_element(&right_hir.ty)
                    .cloned()
                    .or_else(|| {
                        literal_follows_right_operand(*op, &left.ty, &right_hir.ty)
                            .then(|| right_hir.ty.clone())
                    })
                    .filter(|_| left_expected.is_none() && is_bare_literal(left_src));
                let left = match retyped {
                    Some(target) => self.lower_expr(left_src, Some(&target))?,
                    None => left,
                };
                let right = right_hir;
                // `@derive(PartialEq)` equality: no method to dispatch to, so the node
                // stays a binary one and the backend expands it over the fields. Handled
                // before the shared result rule, which admits no aggregate operand.
                if matches!(
                    op,
                    ast_types::BinaryOp::Equal | ast_types::BinaryOp::NotEqual
                ) && let HirType::Struct(name) = left.ty.referent()
                    && self.partial_eq_structs.contains(name)
                {
                    return Ok(HirExpr::new(
                        HirExprKind::Binary {
                            op: *op,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        HirType::Bool,
                        *span,
                    ));
                }
                let ty = binary_result_type(*op, &left.ty, &right.ty)?;
                Ok(HirExpr::new(
                    HirExprKind::Binary {
                        op: *op,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                    ty,
                    *span,
                ))
            }

            Expr::Unary { op, operand, span } => {
                let operand_expected = match op {
                    // A minus on a float literal is part of the literal, an FP8 one's too.
                    UnaryOp::Negate => expected.filter(|t| {
                        is_numeric(t)
                            || crate::is_float(t)
                            || (matches!(t, HirType::F8E4M3 | HirType::F8E5M2)
                                && matches!(**operand, Expr::Literal(Literal::Float(..), _)))
                    }),
                    UnaryOp::Not => None,
                    UnaryOp::BitNot => expected.filter(|t| is_integer(t)),
                };
                let operand = coercion::auto_deref(self.lower_expr(operand, operand_expected)?);
                // Operator-trait dispatch: `-a` → `a.neg()`, `~a` → `a.not()`.
                if let HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } =
                    operand.ty.referent()
                    && let Some((method, result)) =
                        self.operator_unary_impls.get(&(name.clone(), *op))
                {
                    let (method, result) = (method.clone(), result.clone());
                    return Ok(self.build_unary_operator_call(operand, method, result, *span));
                }
                // `~` on a borrowed mask reads it into a fresh one.
                let ty = match op {
                    UnaryOp::Negate | UnaryOp::BitNot => match operand.ty.referent() {
                        tensor @ HirType::Tensor { .. } => tensor.clone(),
                        _ => operand.ty.clone(),
                    },
                    UnaryOp::Not => HirType::Bool,
                };
                Ok(HirExpr::new(
                    HirExprKind::Unary {
                        op: *op,
                        operand: Box::new(operand),
                    },
                    ty,
                    *span,
                ))
            }

            Expr::Cast {
                expr,
                target_type,
                span,
            } => {
                let value = self.lower_expr(expr, None)?;
                let ty = self.resolve_type(target_type)?;
                Ok(HirExpr::new(
                    HirExprKind::Cast {
                        value: Box::new(value),
                    },
                    ty,
                    *span,
                ))
            }

            Expr::Call {
                func,
                type_args,
                args,
                arg_labels,
                span,
            } => {
                // A function call's named arguments were bound before type checking, and a
                // method call's by the checker, which recorded the positional form it
                // checked. A label with no record means neither reached this call, which
                // would silently bind arguments in the order they were written; refusing
                // is the difference between a loud bug and a wrong program.
                if !arg_labels.is_empty() {
                    return match arg_labels.bound() {
                        Some(bound) => self.lower_expr(bound, expected),
                        None => Err(LoweringError::Malformed {
                            detail: "a named argument reached lowering unbound".to_string(),
                        }),
                    };
                }
                if let Some(bound) = self.kernel_call_binding_temporaries(func, args, *span) {
                    return self.lower_expr(&bound, expected);
                }
                self.lower_call(func, type_args, args, expected, *span)
            }

            Expr::Closure {
                params,
                ret,
                body,
                capture,
                span,
            } => self.lower_closure(
                params,
                ret.as_ref(),
                body,
                capture,
                &crate::closures::ClosureHint::of(expected),
                *span,
            ),

            Expr::Instance {
                callee,
                type_args,
                span,
            } => {
                let params = match callee.as_ref() {
                    Expr::Identifier(ident) => {
                        self.generic_instance_signature(&ident.name, type_args)?.0
                    }
                    Expr::Path {
                        type_name, member, ..
                    } => {
                        self.assoc_instance_params(&type_name.name, &member.name, type_args, *span)?
                    }
                    _ => {
                        return Err(LoweringError::Malformed {
                            detail: "an instantiated method as a value".to_string(),
                        });
                    }
                };
                self.lower_function_value(callee, type_args, params)
            }

            // A bare path is a unit-variant enum construction `E::V` when the
            // type names an enum, else an associated-function reference.
            Expr::Path {
                type_name,
                member,
                span,
            } if self.enums.contains_key(&type_name.name)
                || self.is_generic_enum(&type_name.name) =>
            {
                match self.variant_constructor_signature(&type_name.name, &member.name) {
                    Some((params, _)) => self.lower_function_value(expr, &[], params),
                    // A generic enum's tuple variant as a value: the checker settled its
                    // instance from the function type expected of it, whose parameters
                    // the constructor takes.
                    None if self.is_generic_tuple_variant(&type_name.name, &member.name) => {
                        let Some(HirType::Function { params, .. }) = expected else {
                            return Err(LoweringError::UnresolvedType {
                                name: format!("{}::{}", type_name.name, member.name),
                            });
                        };
                        self.lower_function_value(expr, &[], params.clone())
                    }
                    None => {
                        self.lower_enum_construct(&type_name.name, &member.name, expected, *span)
                    }
                }
            }

            Expr::Path {
                type_name, member, ..
            } => {
                let (params, _) = self.assoc_signature(&type_name.name, &member.name)?;
                self.lower_function_value(expr, &[], params)
            }

            Expr::StructLiteral {
                name,
                fields,
                base,
                span,
            } => self.lower_struct_literal(name, fields, base, expected, *span),

            Expr::EnumStructLiteral {
                enum_name,
                variant,
                fields,
                span,
            } => self.lower_enum_struct_literal(
                &enum_name.name,
                &variant.name,
                fields,
                expected,
                *span,
            ),

            Expr::FieldAccess {
                object,
                field,
                span,
            } => {
                if let Some(position) = self.grid_position(object, &field.name) {
                    return Ok(HirExpr::new(position, HirType::U64, *span));
                }
                // Peeled to one `&` like a method receiver, so `rr.x` on a `& &P` is the
                // checker's read of `P`'s field.
                let object = coercion::auto_deref(self.lower_expr(object, None)?);
                if let Some(axis) = self.grid_axis(&object.ty, &field.name) {
                    let kind = HirExprKind::TupleIndex {
                        object: Box::new(object),
                        index: axis,
                    };
                    return Ok(HirExpr::new(kind, HirType::U64, *span));
                }
                let HirType::Struct(struct_name) = object.ty.referent().clone() else {
                    return Err(LoweringError::Malformed {
                        detail: format!("field access on non-struct type '{}'", object.ty),
                    });
                };
                let ty = self.struct_field_type(&struct_name, &field.name)?;
                Ok(HirExpr::new(
                    HirExprKind::FieldAccess {
                        object: Box::new(object),
                        field: field.name.clone(),
                    },
                    ty,
                    *span,
                ))
            }

            Expr::Reference {
                operand,
                mutable,
                span,
            } => {
                if let Some(reference) = self.borrow_of_capture(operand, *mutable, *span) {
                    return Ok(reference);
                }
                // A borrowed temporary takes its type from the reference it fills, as the
                // checker typed it: `g(&5)` against `&i64` is an `i64` slot, never the
                // literal's `i32` default the callee would read eight bytes through.
                let inner_expected = match expected {
                    Some(HirType::Reference { inner, .. }) => Some(&**inner),
                    _ => None,
                };
                let operand = self.lower_expr(operand, inner_expected)?;
                let ty = HirType::Reference {
                    inner: Box::new(operand.ty.clone()),
                    mutable: *mutable,
                };
                Ok(HirExpr::new(
                    HirExprKind::Reference {
                        operand: Box::new(operand),
                        mutable: *mutable,
                    },
                    ty,
                    *span,
                ))
            }

            Expr::Deref { operand, span } => {
                let operand = self.lower_expr(operand, None)?;
                let HirType::Reference { inner, .. } = &operand.ty else {
                    return Err(LoweringError::Malformed {
                        detail: format!("dereference of non-reference type '{}'", operand.ty),
                    });
                };
                let ty = (**inner).clone();
                Ok(HirExpr::new(
                    HirExprKind::Deref {
                        operand: Box::new(operand),
                    },
                    ty,
                    *span,
                ))
            }

            Expr::Range {
                start,
                end,
                inclusive,
                span,
            } => self.lower_range_value(start, end, *inclusive, expected, *span),

            Expr::ArrayLiteral { elements, span } => match expected {
                Some(HirType::Tensor { element, shape, .. }) => {
                    let element = (**element).clone();
                    let shape = crate::static_extents(shape)?;
                    self.lower_tensor_literal(elements, &element, &shape, *span)
                }
                _ => self.lower_array_literal(elements, expected, *span),
            },

            Expr::TupleLiteral { elements, span } => {
                self.lower_tuple_literal(elements, expected, *span)
            }

            Expr::TupleIndex {
                object,
                index,
                span,
            } => {
                let object = self.lower_expr(object, None)?;
                match object.ty.referent().clone() {
                    HirType::Tuple(element_tys) => {
                        let element_ty = element_tys.get(*index).cloned().ok_or_else(|| {
                            LoweringError::Malformed {
                                detail: format!(
                                    "tuple index {} out of range for arity {}",
                                    index,
                                    element_tys.len()
                                ),
                            }
                        })?;
                        Ok(HirExpr::new(
                            HirExprKind::TupleIndex {
                                object: Box::new(object),
                                index: *index,
                            },
                            element_ty,
                            *span,
                        ))
                    }
                    // `.0` on a newtype reads its transparent inner value. The
                    // checker guarantees the index is 0.
                    HirType::Newtype { inner, .. } => Ok(HirExpr::new(
                        HirExprKind::NewtypeAccess {
                            object: Box::new(object),
                        },
                        *inner,
                        *span,
                    )),
                    other => Err(LoweringError::Malformed {
                        detail: format!("tuple index into non-tuple type '{}'", other),
                    }),
                }
            }

            Expr::TensorIndex {
                object,
                indices,
                span,
            } => {
                let object = self.lower_expr(object, None)?;
                self.lower_tensor_index(object, indices, *span)
            }

            Expr::Index {
                object,
                index,
                span,
            } => {
                let object = self.lower_expr(object, None)?;
                // A rank-1 tensor takes the ordinary one-argument index form, and its
                // single argument is a position along its one axis.
                if matches!(object.ty.referent(), HirType::Tensor { .. }) {
                    let axes = [TensorIndexArg::Position((**index).clone())];
                    return self.lower_tensor_index(object, &axes, *span);
                }
                let index = self.lower_expr(index, None)?;
                let element = match Self::collection_element(&object.ty) {
                    Some(element) => element,
                    None => match object.ty.referent().clone() {
                        HirType::Array { element, .. } | HirType::Slice(element) => *element,
                        other => {
                            return Err(LoweringError::Malformed {
                                detail: format!("index into non-indexable type '{}'", other),
                            });
                        }
                    },
                };
                Ok(HirExpr::new(
                    HirExprKind::Index {
                        object: Box::new(object),
                        index: Box::new(index),
                    },
                    element,
                    *span,
                ))
            }

            Expr::ArrayRest {
                array,
                start,
                exact,
                span,
            } => {
                let array = self.lower_expr(array, None)?;
                let HirType::Array { element, size } = array.ty.referent().clone() else {
                    return Err(LoweringError::Malformed {
                        detail: format!("array rest pattern on non-array type '{}'", array.ty),
                    });
                };
                // Arity is validated in semantic analysis; re-check here so a
                // malformed input surfaces as an error rather than a subtraction
                // underflow on `size - start`.
                if (*exact && size != *start) || (!*exact && *start > size) {
                    return Err(LoweringError::Malformed {
                        detail: format!(
                            "array destructuring binds {} element(s) but the array has {}",
                            start, size
                        ),
                    });
                }
                Ok(HirExpr::new(
                    HirExprKind::ArrayRest {
                        array: Box::new(array),
                        start: *start,
                    },
                    HirType::Array {
                        element,
                        size: size - *start,
                    },
                    *span,
                ))
            }

            Expr::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                span,
            } => self.lower_if_expr(
                condition,
                then_block,
                else_if_blocks,
                else_block,
                expected,
                *span,
            ),

            Expr::Block { stmts, span } => {
                let (stmts, ty) = self.lower_block_value(stmts, expected)?;
                Ok(HirExpr::new(HirExprKind::Block { stmts }, ty, *span))
            }

            Expr::Unsafe { stmts, span } => {
                let (stmts, ty) = self.lower_block_value(stmts, expected)?;
                Ok(HirExpr::new(HirExprKind::Unsafe { stmts }, ty, *span))
            }

            // A `pool` yields unit whatever its body ends with, so the body is
            // lowered against no expected type and the block's own type is Void.
            Expr::Pool { label, stmts, span } => {
                self.pool_moves.push(Vec::new());
                let lowered = self.lower_block_value(stmts, None);
                let mut routed = self.pool_moves.pop().unwrap_or_default();
                let (stmts, _) = lowered?;
                routed.sort_unstable();
                routed.dedup();
                let label = label.as_ref().map(|id| id.name.clone());
                Ok(HirExpr::new(
                    HirExprKind::Pool {
                        label,
                        stmts,
                        routed,
                    },
                    HirType::Void,
                    *span,
                ))
            }

            Expr::Loop { label, body, span } => {
                let label_name = label.as_ref().map(|l| l.name.clone());
                self.loop_stack.push(LoopCtx {
                    label: label_name.clone(),
                    is_value: true,
                    value_ty: None,
                    expected: expected.cloned(),
                    has_break: false,
                });
                self.push_scope();
                let body = self.lower_stmt_list(body);
                self.pop_scope();
                let ctx = self.loop_stack.pop();
                let body = body?;
                // A `loop` no `break` targets never reaches its exit block, so it
                // yields no value; it takes the expected type so the exit block's
                // (dead) result slot is still typed for the position it sits in.
                let ty = match ctx {
                    Some(LoopCtx {
                        value_ty: Some(ty), ..
                    }) => ty,
                    Some(LoopCtx {
                        has_break: false, ..
                    }) => expected.cloned().unwrap_or(HirType::Void),
                    _ => HirType::Void,
                };
                Ok(HirExpr::new(
                    HirExprKind::Loop {
                        label: label_name,
                        body,
                    },
                    ty,
                    *span,
                ))
            }

            Expr::Match {
                scrutinee,
                arms,
                span,
            } => self.lower_match(scrutinee, arms, expected, *span),
        }
    }

    /// Lower an `if` in value position, from either `Expr::If` or a block's trailing
    /// `Stmt::If`. An `if` is a value only with an `else`; otherwise it yields unit.
    pub(crate) fn lower_if_expr(
        &mut self,
        condition: &ast_types::Expr,
        then_block: &[ast_types::Stmt],
        else_if_blocks: &[(ast_types::Expr, Vec<ast_types::Stmt>)],
        else_block: &Option<Vec<ast_types::Stmt>>,
        expected: Option<&HirType>,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let condition = self.lower_expr(condition, Some(&HirType::Bool))?;

        // Arm-type hint, mirroring `lower_match`: the expected type if any, else the
        // first arm's type, so a later arm carrying no type of its own resolves against
        // its siblings rather than against nothing.
        let mut hint: Option<HirType> = expected.cloned();
        let (then_stmts, then_ty) = self.lower_block_value(then_block, hint.as_ref())?;
        if hint.is_none() {
            hint = Some(then_ty.clone());
        }
        // The first arm that carries a type decides the `if`'s, mirroring the checker.
        // A divergent arm (a `panic` or an `unreachable` with no context type) lowers
        // to `void` and describes nothing, so taking the `then` arm unconditionally made
        // the whole `if` void purely because of the order the arms were written in.
        let mut ty = then_ty;
        let mut elifs = Vec::with_capacity(else_if_blocks.len());
        for (cond, block) in else_if_blocks {
            let cond = self.lower_expr(cond, Some(&HirType::Bool))?;
            let (block, block_ty) = self.lower_block_value(block, hint.as_ref())?;
            if matches!(ty, HirType::Void) {
                ty = block_ty;
            }
            elifs.push((cond, block));
        }
        let else_block = match else_block {
            Some(block) => {
                let (block, block_ty) = self.lower_block_value(block, hint.as_ref())?;
                if matches!(ty, HirType::Void) {
                    ty = block_ty;
                }
                Some(block)
            }
            None => {
                ty = HirType::Void;
                None
            }
        };
        Ok(HirExpr::new(
            HirExprKind::If {
                condition: Box::new(condition),
                then_block: then_stmts,
                else_if_blocks: elifs,
                else_block,
            },
            ty,
            span,
        ))
    }

    /// Lower a block in value position (a bare/`unsafe` block or an `if` arm),
    /// returning the lowered statements and the block's value type, the type of the
    /// trailing expression, or `void`. The tail is typed under `expected`, matching the
    /// checker's `check_block_expr_type`.
    pub(super) fn lower_block_value(
        &mut self,
        stmts: &[ast_types::Stmt],
        expected: Option<&HirType>,
    ) -> Result<(Vec<HirStmt>, HirType), LoweringError> {
        self.push_scope();
        let result = self.lower_block_value_inner(stmts, expected);
        self.pop_scope();
        result
    }

    pub(super) fn lower_block_value_inner(
        &mut self,
        stmts: &[ast_types::Stmt],
        expected: Option<&HirType>,
    ) -> Result<(Vec<HirStmt>, HirType), LoweringError> {
        let mut out = Vec::with_capacity(stmts.len());
        let last = stmts.len().saturating_sub(1);
        for (i, stmt) in stmts.iter().enumerate() {
            // A trailing `.backward()` is a statement, not the block's value.
            if i == last && self.backward_statement(stmt).is_none() {
                // An `if` written in statement position parses to `Stmt::If`, never
                // `Stmt::Expr(Expr::If)`, so a trailing `if/else` has to be recognized
                // here to carry the block's value.
                let mut tail_ty = None;
                self.in_extent_statement(&mut out, |lo, out| {
                    let tail = match stmt {
                        ast_types::Stmt::Expr(expr) => Some(lo.lower_expr(expr, expected)?),
                        ast_types::Stmt::If {
                            condition,
                            then_block,
                            else_if_blocks,
                            else_block,
                            span,
                        } if else_block.is_some() => Some(lo.lower_if_expr(
                            condition,
                            then_block,
                            else_if_blocks,
                            else_block,
                            expected,
                            *span,
                        )?),
                        _ => None,
                    };
                    if let Some(tail) = tail {
                        tail_ty = Some(tail.ty.clone());
                        out.push(HirStmt::Expr(tail));
                    }
                    Ok(())
                })?;
                if let Some(ty) = tail_ty {
                    return Ok((out, ty));
                }
            }
            self.lower_stmt_into(stmt, &mut out)?;
        }
        Ok((out, HirType::Void))
    }

    /// The `(parameter types, return type)` of an associated function `Type::member`.
    pub(super) fn assoc_signature(
        &self,
        type_name: &str,
        member: &str,
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        let mangled = format!("{}__{}", type_name, member);
        self.functions
            .get(&mangled)
            .cloned()
            .or_else(|| self.variant_constructor_signature(type_name, member))
            .ok_or(LoweringError::UnresolvedCall { target: mangled })
    }

    /// Whether `member` is a tuple variant of the generic enum `type_name`.
    pub(crate) fn is_generic_tuple_variant(&self, type_name: &str, member: &str) -> bool {
        self.generic_enums.get(type_name).is_some_and(|template| {
            template.variants.iter().any(|variant| {
                variant.name.name == member
                    && matches!(variant.payload, ast_types::VariantPayload::Tuple(_))
            })
        })
    }

    /// The signature of a tuple variant named as a function value, `Error::Io`: its
    /// payload types in, the enum out. `None` for a unit variant, which is a value
    /// itself, and for a generic enum's variant, which the checker refuses as a value.
    fn variant_constructor_signature(
        &self,
        type_name: &str,
        member: &str,
    ) -> Option<(Vec<HirType>, HirType)> {
        if self.is_generic_enum(type_name) {
            return None;
        }
        let (_, fields) = self.enum_variant(type_name, member).ok()?;
        if fields.is_empty() {
            return None;
        }
        let params = fields.into_iter().map(|(_, ty)| ty).collect();
        Some((params, HirType::Enum(type_name.to_string())))
    }
}

/// Whether `op`'s result has its operands' type, so a type expected of the result is
/// the type expected of each operand.
fn keeps_operand_type(op: ast_types::BinaryOp) -> bool {
    use ast_types::BinaryOp;
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
    )
}

/// Mirrors the checker: whether an unsuffixed literal on the left of `op`, lowered at its
/// default `left`, takes the scalar type `right` beside it. Two integers or two floats
/// only, and never across `<<`, whose result is the left operand's type.
fn literal_follows_right_operand(op: ast_types::BinaryOp, left: &HirType, right: &HirType) -> bool {
    let same_kind = (is_integer(left) && is_integer(right))
        || (crate::is_float(left) && crate::is_float(right));
    let symmetric =
        (keeps_operand_type(op) && op != ast_types::BinaryOp::Shl) || op.is_comparison();
    same_kind && symmetric && left != right
}

/// Whether `expr` is arithmetic over numeric literals alone (`200 + 50`, `-(1 << 3)`):
/// the operand shape whose type only its context can decide.
fn is_literal_arithmetic(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(Literal::Integer(..) | Literal::Float(..), _) => true,
        Expr::Paren(inner, _) => is_literal_arithmetic(inner),
        Expr::Unary {
            op: UnaryOp::Negate | UnaryOp::BitNot,
            operand,
            ..
        } => is_literal_arithmetic(operand),
        Expr::Binary {
            left, op, right, ..
        } => keeps_operand_type(*op) && is_literal_arithmetic(left) && is_literal_arithmetic(right),
        _ => false,
    }
}

/// An unsuffixed numeric literal, possibly negated or parenthesised, as the checker's
/// operator rule recognizes it: lowering it again has no effect beyond its type.
pub(crate) fn is_bare_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(Literal::Integer(_, None) | Literal::Float(_, None), _) => true,
        Expr::Paren(inner, _) => is_bare_literal(inner),
        Expr::Unary {
            op: UnaryOp::Negate,
            operand,
            ..
        } => is_bare_literal(operand),
        _ => false,
    }
}
