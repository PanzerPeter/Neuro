// Expression type checking: the `check_expr` dispatch, plus the arms small enough
// to need no support code. Every other category lives in a sibling module here;
// each adds methods to the same `impl TypeChecker` block.

mod blocks;
mod builtins;
mod calls;
mod compose;
pub(crate) mod const_predicates;
mod enum_exprs;
mod interpolation;
mod lending;
mod operators;
mod places;
mod safetensors;
mod sequences;
mod struct_exprs;
mod try_expr;

use super::{TypeChecker, VariantForm, declarations};
use crate::errors::TypeError;
use crate::types::Type;
use ast_types::Expr;
use shared_types::Literal;

pub(crate) use const_predicates::eval_const_predicate;
pub(crate) use operators::is_bare_literal;

/// The builtin deep-copy method name shared by `string` and Clone-deriving structs.
pub(crate) const CLONE_METHOD: &str = "clone";

/// The associated function that builds an empty standard collection.
pub(crate) const COLLECTION_CTOR: &str = "new";
/// The `Vec` constructor that allocates room for a given number of elements up front.
pub(crate) const VEC_WITH_CAPACITY: &str = "with_capacity";

impl TypeChecker {
    /// Check an expression and return its type.
    /// Returns None if there was an error (which has been recorded).
    /// Use this for better error recovery - checking can continue with Unknown type.
    ///
    /// # Parameters
    /// - `expr`: The expression to type check
    /// - `expected`: Optional expected type for contextual type inference
    pub(crate) fn check_expr(&mut self, expr: &Expr, expected: Option<&Type>) -> Option<Type> {
        let ty = self.check_expr_in_chain(expr, expected);
        // A value of an instance with deferred impls is a use of them.
        if let Some(ty) = &ty {
            self.ensure_deferred_impls(ty);
        }
        ty
    }

    fn check_expr_in_chain(&mut self, expr: &Expr, expected: Option<&Type>) -> Option<Type> {
        match expr {
            // A name or a grouping is the same read as whatever encloses it, so it
            // inherits the chain state rather than opening or closing one.
            Expr::Identifier(_) => self.check_expr_kind(expr, expected),
            Expr::Paren(_, _) => {
                let ty = self.check_expr_kind(expr, expected);
                self.propagate_temporary_view(expr, ty.as_ref());
                ty
            }
            Expr::FieldAccess { .. } | Expr::Index { .. } | Expr::TupleIndex { .. } => {
                let outermost = !self.in_sub_place;
                self.in_sub_place = true;
                let ty = self.check_expr_kind(expr, expected);
                self.in_sub_place = !outermost;
                if outermost {
                    self.report_place_move(expr);
                    self.check_chain_read(expr);
                }
                ty
            }
            // The chain ends here: anything nested below is read on its own terms.
            _ => {
                let outer = std::mem::replace(&mut self.in_sub_place, false);
                let ty = self.check_expr_kind(expr, expected);
                self.in_sub_place = outer;
                self.propagate_temporary_view(expr, ty.as_ref());
                ty
            }
        }
    }

    /// Run `f` with the place-chain flag set, so a read inside it is judged against
    /// the sub-place it names rather than against the binding as a whole.
    pub(crate) fn with_sub_place_read<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.in_sub_place, true);
        let value = f(self);
        self.in_sub_place = outer;
        value
    }

    /// Judge the read of `place`, a chain of fields and elements, against the borrows of
    /// its root binding that overlap it. Its root, read as the chain's base, skipped the
    /// check, since only the whole chain knows which part is read. A chain on anything
    /// but a binding (`(*r).a`, a call) reads its base on its own terms.
    pub(crate) fn check_chain_read(&mut self, place: &Expr) {
        let mut base = place;
        loop {
            match base {
                Expr::Paren(inner, _) => base = inner,
                Expr::FieldAccess { object, .. }
                | Expr::TupleIndex { object, .. }
                | Expr::Index { object, .. } => base = object,
                _ => break,
            }
        }
        if let Expr::Identifier(root) = base {
            self.check_borrowee_read(&root.name, &Self::borrow_path(place), root.span);
        }
    }

    /// Report reading a place whose storage an earlier move gave away, naming the
    /// binding it is rooted in. A bare identifier is reported in its own arm, which
    /// has the symbol in hand already.
    fn report_place_move(&mut self, expr: &Expr) {
        let Some(root) = Self::place_root_name(expr) else {
            return;
        };
        // The root name, read at the base of this chain, has already reported a move of
        // the whole binding; this link reports only what moved beneath it.
        if self
            .symbols
            .lookup(&root)
            .is_some_and(|info| info.moves.whole.is_some())
        {
            return;
        }
        let path = Self::place_path(expr).unwrap_or_default();
        let Some(moved_at) = self.symbols.place_moved_at(&root, &path) else {
            return;
        };
        self.record_error(TypeError::UseOfMovedValue {
            name: root,
            span: expr.span(),
            moved_at,
        });
    }

    /// Carry a borrow of a temporary out of `expr`'s parts: a value built around one holds
    /// it, and a call's result may. A value that provably holds no reference ends it.
    fn propagate_temporary_view(&mut self, expr: &Expr, ty: Option<&Type>) {
        if self.temporary_views.is_empty() || !ty.is_some_and(|t| self.type_holds_reference(t)) {
            return;
        }
        let parts: Vec<&Expr> = match expr.resolved() {
            Expr::Paren(inner, _) => vec![inner.as_ref()],
            Expr::Call { args, .. } => args.iter().collect(),
            Expr::StructLiteral { fields, .. } | Expr::EnumStructLiteral { fields, .. } => {
                fields.iter().map(|field| field.value.as_ref()).collect()
            }
            Expr::TupleLiteral { elements, .. } | Expr::ArrayLiteral { elements, .. } => {
                elements.iter().collect()
            }
            _ => Vec::new(),
        };
        let carried = parts
            .iter()
            .any(|part| self.temporary_views.contains(&part.span()));
        if carried {
            let _ = self.temporary_views.insert(expr.span());
        }
    }

    fn check_expr_kind(&mut self, expr: &Expr, expected: Option<&Type>) -> Option<Type> {
        match expr {
            Expr::Literal(lit, span) => match lit {
                Literal::Integer(value, suffix_opt) => {
                    if let Some(suffix) = suffix_opt {
                        Some(self.infer_suffixed_integer_type(*value, suffix, *span))
                    } else {
                        Some(self.infer_integer_type(*value, expected, *span))
                    }
                }
                Literal::Float(value, suffix_opt) => {
                    let ty = match suffix_opt {
                        Some(suffix) => super::literals::float_suffix_to_type(suffix),
                        None => self.infer_float_type(expected),
                    };
                    self.check_float_range(*value, &ty, *span);
                    Some(ty)
                }
                Literal::Boolean(_) => Some(Type::Bool),
                Literal::Char(_) => Some(Type::Char),
                // A literal is a view of read-only data, so where `&string` is expected it
                // is that view directly, as a numeric literal takes its expected type.
                Literal::String(_) => match expected {
                    Some(ty) if ty.is_string_view() => Some(ty.clone()),
                    _ => Some(Type::String),
                },
            },

            Expr::InterpString { parts, .. } => self.check_interp_string(parts),

            Expr::Identifier(ident) => {
                // Variables take priority; constants are a fallback so locals can shadow consts.
                if let Some(symbol_info) = self.symbols.lookup(&ident.name) {
                    let ty = symbol_info.ty.clone();
                    let scope_bound = symbol_info.scope_bound;
                    // As the base of a longer place, the name is not read as a whole:
                    // the outermost link checks its own path instead.
                    let moved_at = if self.in_sub_place {
                        symbol_info.moves.whole
                    } else {
                        symbol_info.moves.conflict_with_whole()
                    };
                    if let Some(moved_at) = moved_at {
                        self.record_error(TypeError::UseOfMovedValue {
                            name: ident.name.clone(),
                            span: ident.span,
                            moved_at,
                        });
                    }
                    if scope_bound && self.function_value_slot != Some(ident.span) {
                        self.record_error(TypeError::ScopeBoundClosureStored { span: ident.span });
                    }
                    if !self.in_sub_place {
                        self.check_borrowee_read(&ident.name, "", ident.span);
                    }
                    if self.in_kernel {
                        self.check_kernel_out_read(ident);
                    }
                    if matches!(ty, Type::GridPosition) {
                        self.refuse_whole_grid_name(ident);
                        return None;
                    }
                    Some(ty)
                } else if self.dynamic_name_in_scope(&ident.name) {
                    // A dynamic name is also the run-time extent it stands for, a `u64`.
                    Some(Type::U64)
                } else if let Some(const_ty) = self.constants.get(&ident.name).cloned() {
                    Some(const_ty)
                } else if let Some(const_param_ty) = self.const_scope.get(&ident.name).cloned() {
                    // A const generic parameter used as a value in a generic body
                    // has its declared integer type. A shape parameter is read only
                    // through its two methods, which `check_shape_param_method` takes
                    // before the receiver gets here.
                    if matches!(const_param_ty, Type::Shape(_)) {
                        self.record_error(TypeError::ShapeParamAsValue {
                            name: ident.name.clone(),
                            span: ident.span,
                        });
                        return None;
                    }
                    Some(const_param_ty)
                } else if let Some(function_ty) = self.functions.get(&ident.name).cloned() {
                    // A function named as a value is an ordinary value of its function
                    // type; lowering wraps it in a closure that captures nothing.
                    if self.kernel_params.contains_key(&ident.name) {
                        self.refuse_kernel_value(ident);
                    }
                    if self.track_caller_fns.contains(&ident.name) {
                        self.refuse_track_caller_value(ident);
                    }
                    Some(function_ty)
                } else if self.generic_funcs.contains_key(&ident.name) {
                    // A generic function has no one type to be a value of until its type
                    // arguments are named, and a bare name names none.
                    self.record_error(TypeError::FunctionUsedAsValue {
                        name: ident.name.clone(),
                        span: ident.span,
                    });
                    None
                } else if self.is_grid_name(&ident.name) {
                    self.refuse_whole_grid_name(ident);
                    None
                } else {
                    self.record_error(TypeError::UndefinedVariable {
                        name: ident.name.clone(),
                        span: ident.span,
                    });
                    None
                }
            }

            Expr::Binary {
                left,
                op,
                right,
                span,
            } => {
                // As for a call: an operator's borrowed operands end with it unless its
                // result can carry one out, so `&y * 2.0 + (1.0 - y)` moves `y` after
                // the product no longer needs it.
                let borrows_before = self.symbols.transient_borrows();
                let ty = self.check_binary_expr(left, op, right, span, expected);
                if ty.as_ref().is_some_and(|ty| self.carries_no_borrow(ty)) {
                    self.symbols.set_transient_borrows(&borrows_before);
                }
                ty
            }

            Expr::Unary { op, operand, span } => self.check_unary_expr(op, operand, span, expected),

            Expr::Cast {
                expr,
                target_type,
                span,
            } => self.check_cast_expr(expr, target_type, span),

            // A function call's labels are gone by now: the argument-binding pass bound
            // them. A method call's are bound here, once its receiver's type picks the
            // method, and the positional form recorded for it is what is checked.
            Expr::Call {
                func,
                type_args,
                args,
                arg_labels,
                span,
            } => {
                match self.bind_method_call(func, type_args, args, arg_labels, *span) {
                    super::named_methods::MethodBinding::AsWritten => {}
                    super::named_methods::MethodBinding::Bound(bound) => {
                        return self.check_expr(bound, expected);
                    }
                    super::named_methods::MethodBinding::Refused => return Some(Type::Unknown),
                }
                if let Some(bound) = self.kernel_call_binding_temporaries(func, args, *span) {
                    return self.check_expr(&bound, expected);
                }
                let lent = self.call_temporary_borrows.len();
                let borrows_before = self.symbols.transient_borrows();
                let ty = self.check_call_expr(func, type_args, args, span, expected);
                self.refuse_escaping_temporary_borrows(lent, ty.as_ref());
                // A call inside a pool hands the block a value it now owns, so the
                // `Drop`-only rejection applies here and names the callee.
                if let Some(ty) = &ty {
                    self.check_pool_construction(ty, callee_name(func).as_deref(), *span);
                }
                // The reverse direction: what the block hands the callee, which the
                // callee may store somewhere that outlives the pool.
                self.check_pool_retention(func, args, *span);
                // The borrows the arguments took end when the call returns, unless its
                // result can carry one out: `take(len_of(&key), key)` moves `key` after
                // `len_of` has returned a `u64`.
                let borrow_free = ty.as_ref().is_some_and(|ty| self.carries_no_borrow(ty));
                if borrow_free {
                    self.symbols.set_transient_borrows(&borrows_before);
                    self.borrow_free_calls.insert(*span);
                } else {
                    self.borrow_free_calls.remove(span);
                }
                ty
            }

            // A unit variant (`E::B`) builds a value the way a call or a literal does.
            Expr::Path {
                type_name,
                member,
                span,
            } => {
                let ty = self.check_path_expr(type_name, member, span, expected);
                if let Some(ty @ Type::Enum(_)) = &ty {
                    self.check_pool_construction(ty, None, *span);
                }
                ty
            }

            Expr::Paren(inner, _) => {
                // Propagate expected type through parentheses
                self.check_expr(inner, expected)
            }

            Expr::StructLiteral {
                name,
                fields,
                base,
                span,
            } => {
                let ty = self.check_struct_literal_expr(name, fields, base, expected, span);
                if let Some(ty) = &ty {
                    self.check_pool_construction(ty, None, *span);
                }
                ty
            }

            Expr::EnumStructLiteral {
                enum_name,
                variant,
                fields,
                span,
            } => {
                let ty =
                    self.check_enum_struct_literal(enum_name, variant, fields, *span, expected);
                self.check_pool_construction(&ty, None, *span);
                Some(ty)
            }

            Expr::FieldAccess {
                object,
                field,
                span,
            } => self.check_field_access_expr(object, field, span),

            Expr::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                span,
            } => self.check_if_expr(
                condition,
                then_block,
                else_if_blocks,
                else_block,
                span,
                expected,
            ),

            Expr::Block { stmts, .. } => self.check_bare_block_expr(stmts, expected),

            // A `loop` evaluates to the value carried by its value-producing
            // `break`s (which must all agree on type); with only plain `break`s it
            // yields unit. `while`/`for` have no expression form.
            //
            // A `loop` that no `break` targets has no exit edge at all: it either
            // runs forever or leaves via `return`. It therefore produces no value
            // and must satisfy whatever type its context demands, the same
            // divergent contract the panic-family builtins carry.
            Expr::Loop { label, body, span } => self.check_loop_expr(label, body, *span, expected),

            // `unsafe` checks like a bare block. Its one meaning so far: inside it, a
            // kernel may index a `KernelOut` element.
            Expr::Unsafe { stmts, .. } => {
                self.unsafe_depth += 1;
                let ty = self.check_bare_block_expr(stmts, expected);
                self.unsafe_depth -= 1;
                ty
            }

            Expr::Pool { label, stmts, .. } => {
                let label = label.as_ref().map(|id| id.name.clone());
                self.check_pool_block_expr(label.as_deref(), stmts)
            }

            // Borrow `&place` / `&mut place`. The result type is `&T`
            // (or `&mut T`). Checking the operand reads its type without consuming it:
            // a borrow never moves the borrowed value, which is the whole point of a
            // reference.
            Expr::Reference {
                operand,
                mutable,
                span,
            } => self.check_reference_expr(operand, *mutable, span, expected),

            // Reading through either `&T` or `&mut T` is permitted; anything else is an error.
            Expr::Deref { operand, span } => self.check_deref_expr(operand, span),

            // A slice argument is read by the slice intrinsics and a `for` head carries
            // its bounds on the loop, so a range reaching here is a `Range` value.
            Expr::Range {
                start, end, span, ..
            } => self.check_range_value(start, end, *span, expected),

            // Array literal `[e0, ...]`: all elements share one type, fixed by
            // the first and required of the rest. An empty literal needs a `[T; N]`
            // annotation to know its element type.
            Expr::ArrayLiteral { elements, span } => {
                self.check_array_literal_expr(elements, span, expected)
            }

            Expr::Index {
                object,
                index,
                span,
            } => self.check_index_expr(object, index, span),

            // Tensor indexing `object[a0, a1, ...]`: one argument per axis,
            // each a position, a sub-range, or the whole axis. Positions drop their
            // axis, so an index naming every axis reads one element.
            Expr::TensorIndex {
                object,
                indices,
                span,
            } => self.check_tensor_index_expr(object, indices, *span),

            // Array rest pattern remainder `..rest`: the compiler-internal node
            // a `val [a, b, ..rest] = arr` desugar produces. The source must be an
            // array; the result is the `[T; N - start]` tail. `exact` (no rest binding
            // in the pattern) requires the lengths to match precisely.
            Expr::ArrayRest {
                array,
                start,
                exact,
                span,
            } => self.check_array_rest_expr(array, *start, *exact, span),

            Expr::TupleLiteral { elements, .. } => {
                self.check_tuple_literal_expr(elements, expected)
            }

            Expr::TupleIndex {
                object,
                index,
                span,
            } => self.check_tuple_index_expr(object, *index, span),

            Expr::Match {
                scrutinee,
                arms,
                span,
            } => Some(self.check_match(scrutinee, arms, *span, expected)),

            Expr::Try { operand, span } => self.check_try_expr(operand, expected, *span),

            Expr::Closure {
                params,
                ret,
                body,
                capture,
                span,
            } => Some(self.check_closure(
                params,
                ret.as_ref(),
                body,
                capture,
                expected.filter(|ty| matches!(ty, Type::Function { .. })),
                *span,
            )),

            Expr::Instance {
                callee,
                type_args,
                span,
            } => self.check_instance(callee, type_args, *span),
        }
    }
}

/// The name a call expression's callee reads as, for a diagnostic that has to say which
/// function produced a value. `None` where the callee is computed rather than named.
fn callee_name(func: &Expr) -> Option<String> {
    match func {
        Expr::Identifier(ident) => Some(ident.name.clone()),
        Expr::FieldAccess { field, .. } => Some(field.name.clone()),
        Expr::Path {
            type_name, member, ..
        } => Some(format!("{}::{}", type_name.name, member.name)),
        _ => None,
    }
}
