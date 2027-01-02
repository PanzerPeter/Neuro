//! Returning a reference: the rule that a returned borrow must reach something that
//! outlives the function, not one of its own locals.

use ast_types::{BinaryOp, Expr, Stmt};
use shared_types::Span;

use crate::errors::TypeError;
use crate::symbol_table::{frame_slot_binding, is_frame_slot};
use crate::type_checkers::TypeChecker;
use crate::type_checkers::closures::closure_reads;
use crate::type_checkers::lifetime_flow::RECEIVER;
use crate::types::Type;

use super::borrow_target_of;
use super::borrow_targets::sliced_reference;

/// The trailing value expression of a block: the last statement when it is a
/// bare expression. Used to follow a returned reference into the tail of an
/// `if`/`else` arm or a bare block.
pub(crate) fn tail_expr(stmts: &[Stmt]) -> Option<&Expr> {
    match stmts.last() {
        Some(Stmt::Expr(expr)) => Some(expr),
        _ => None,
    }
}

impl TypeChecker {
    /// Whether `name` is a binding local to the current function: present in the
    /// symbol table but not in the set of places that outlive the call.
    /// Function locals and by-value parameters are local; reference parameters and
    /// `self` outlive. A name absent from the table (a constant, an out-of-scope
    /// place) is conservatively treated as non-local so a valid program is never
    /// rejected.
    pub(crate) fn is_local_to_function(&self, name: &str) -> bool {
        is_frame_slot(name)
            || (self.symbols.lookup(name).is_some() && !self.current_fn_outliving.contains(name))
    }

    /// Whether `func` names a tuple variant of an enum, so a call of it builds a value
    /// holding its arguments rather than running a function.
    fn is_variant_constructor(&self, func: &Expr) -> bool {
        let Expr::Path {
            type_name, member, ..
        } = func
        else {
            return false;
        };
        (self.enum_defs.contains_key(&type_name.name) || self.is_generic_enum(&type_name.name))
            && !self
                .functions
                .contains_key(&format!("{}__{}", type_name.name, member.name))
    }

    /// Whether a value of `ty` can hold a reference: a reference itself, or a tuple,
    /// array, collection, struct, enum or newtype with one somewhere inside. Such a value
    /// holds the borrows it was built around, and the returned-reference check walks them.
    pub(crate) fn type_holds_reference(&self, ty: &Type) -> bool {
        self.holds_reference_within(ty, &mut Vec::new())
    }

    /// Whether a value of `ty` can carry a borrow: it can hold a reference, or a function
    /// value, whose captures may be one.
    pub(crate) fn may_hold_borrow(&self, ty: &Type) -> bool {
        self.type_holds_reference(ty) || self.holds_function_value(ty)
    }

    /// Whether `ty` is a borrow of a value that holds no borrow itself (`&i32`, not `&&i32`).
    pub(crate) fn borrows_a_plain_value(&self, ty: &Type) -> bool {
        matches!(ty, Type::Reference { inner, .. } if self.carries_no_borrow(inner))
    }

    /// Whether a value of `ty` provably holds no borrow, so a call returning one ends the
    /// borrows its arguments took. A function value, a type parameter or an unresolved
    /// type may hold one, so each answers `false`, and so does a struct, enum or newtype
    /// with a function value in it: `Option::Some(|| s.len())` keeps the closure's borrow.
    pub(crate) fn carries_no_borrow(&self, ty: &Type) -> bool {
        match ty {
            Type::Function { .. } | Type::Generic(_) | Type::Unknown | Type::DynObject(..) => false,
            Type::Collection { args: elements, .. } | Type::Tuple(elements) => {
                elements.iter().all(|e| self.carries_no_borrow(e))
            }
            Type::Array { element, .. } => self.carries_no_borrow(element),
            _ => !self.may_hold_borrow(ty),
        }
    }

    fn holds_reference_within(&self, ty: &Type, seen: &mut Vec<String>) -> bool {
        match ty {
            Type::Reference { .. } => true,
            // A written `Vec<&T>` is refused, but a generic call builds one from `Vec<T>`.
            Type::Collection { args: elements, .. } | Type::Tuple(elements) => elements
                .iter()
                .any(|e| self.holds_reference_within(e, seen)),
            Type::Array { element, .. } => self.holds_reference_within(element, seen),
            Type::Newtype(name) => self
                .newtype_defs
                .get(name)
                .cloned()
                .is_some_and(|inner| self.holds_reference_within(&inner, seen)),
            Type::Struct(name) | Type::Enum(name) => {
                // A recursive type reaches itself only through an indirection, so a name
                // already on this walk's path is not entered again.
                if seen.contains(name) {
                    return false;
                }
                seen.push(name.clone());
                let field_types: Vec<Type> = match self.struct_defs.get(name) {
                    Some(fields) => fields.iter().map(|(_, t)| t.clone()).collect(),
                    None => self
                        .enum_defs
                        .get(name)
                        .map(|variants| {
                            variants
                                .iter()
                                .flat_map(|v| v.fields.iter().map(|(_, t)| t.clone()))
                                .collect()
                        })
                        .unwrap_or_default(),
                };
                field_types
                    .iter()
                    .any(|t| self.holds_reference_within(t, seen))
            }
            _ => false,
        }
    }

    /// How many lifetime positions `ty` has: one per reference, plus what each named type
    /// it mentions declares.
    pub(crate) fn lifetime_positions(&self, ty: &ast_types::Type) -> usize {
        let declared = |name: &str| self.declared_lifetimes.get(name).copied().unwrap_or(0);
        match ty {
            ast_types::Type::Reference { inner, .. } => 1 + self.lifetime_positions(inner),
            ast_types::Type::Named(name) => declared(&name.name),
            ast_types::Type::Generic { name, args, .. } => {
                let inner: usize = args
                    .iter()
                    .map(|arg| match arg {
                        ast_types::GenericArg::Type(ty) => self.lifetime_positions(ty),
                        ast_types::GenericArg::Const { .. }
                        | ast_types::GenericArg::Shape { .. } => 0,
                    })
                    .sum();
                declared(&name.name) + inner
            }
            ast_types::Type::Tuple { elements, .. } => {
                elements.iter().map(|e| self.lifetime_positions(e)).sum()
            }
            ast_types::Type::Array { element, .. } => self.lifetime_positions(element),
            _ => 0,
        }
    }

    /// Whether calling `method` on an owned receiver of type `receiver` yields a value
    /// that points into that receiver.
    pub(crate) fn result_borrows_owned_receiver(&self, receiver: &Type, method: &str) -> bool {
        if crate::type_checkers::container_iterators::views_builtin_receiver(receiver, method) {
            return true;
        }
        let (Type::Struct(name) | Type::Enum(name) | Type::Newtype(name)) = receiver else {
            return false;
        };
        self.self_borrowing_methods
            .contains(&format!("{name}__{method}"))
    }

    /// Verify a returned reference does not borrow a function-local place.
    ///
    /// Called when the current function's declared return type holds a reference.
    /// A `&place` return dangles when `place` is local; returning an existing binding
    /// dangles when anything it borrows is local, whether it is a reference or a value
    /// built around one. The walk follows `if`/`else` arms, bare blocks and `match` arms
    /// so each tail that produces the returned value is checked. Returning a reference
    /// parameter (or one derived from `self`) is sound and passes.
    pub(crate) fn check_returned_reference(&mut self, expr: &Expr) {
        self.check_escaping_borrows(expr, Escape::Return);
    }

    /// Verify a value stored through a reference (`*r = v`, `p.field = v` with `p` a
    /// `&mut` parameter or `self`) holds no borrow of a function-local place: the
    /// reference's target outlives the call, and the local does not. `target` is the
    /// parameter whose referent takes the value, when the store is into one: the
    /// signature's lifetimes then say which parameters' borrows it may take.
    pub(crate) fn check_stored_through_reference(&mut self, expr: &Expr, target: Option<&str>) {
        self.check_escaping_borrows(expr, Escape::Store(target));
    }

    fn report_escape(&mut self, name: String, span: Span, escape: Escape<'_>) {
        let name = frame_slot_binding(&name).map_or(name.clone(), str::to_string);
        self.record_error(match escape {
            Escape::Return => TypeError::ReturnsReferenceToLocal { name, span },
            Escape::Store(_) => TypeError::StoresReferenceToLocal { name, span },
        });
    }

    /// Report `place`, a borrow a leaving value carries, when it may not leave this way:
    /// a function-local place, or a parameter's borrows the signature's lifetimes do not let
    /// the result, or the referent the value is stored into, keep. Whether it reported.
    fn report_if_escapes(&mut self, place: &str, span: Span, escape: Escape<'_>) -> bool {
        if self.is_local_to_function(place) {
            self.report_escape(place.to_string(), span, escape);
            return true;
        }
        let Some(param) = self.origin_param(place) else {
            return false;
        };
        let flow = self.current_flow.as_ref();
        let name = param.to_string();
        let error = match escape {
            Escape::Return
                if self.flow_governs_returns && flow.is_some_and(|f| !f.result_takes(param)) =>
            {
                TypeError::ReturnsBorrowOfUnnamedLifetime { name, span }
            }
            Escape::Store(Some(target))
                if param != target
                    && !match flow.and_then(|f| f.stores_into(target)) {
                        Some(kept) => kept.contains(param),
                        None => self.store_keeps_conservatively(target, param),
                    } =>
            {
                TypeError::StoresBorrowOfUnnamedLifetime {
                    name,
                    target: target.to_string(),
                    span,
                }
            }
            _ => return false,
        };
        self.record_error(error);
        true
    }

    /// Whether a call keeps the parameter `param` for what the `&mut` parameter (or `self`)
    /// `target` points at, when no lifetime says: always when the referent can hold a
    /// reference, and when it holds only function values, only for a function-valued
    /// `param` (`hold_argument_stores`, which the body mirrors).
    fn store_keeps_conservatively(&self, target: &str, param: &str) -> bool {
        let Some(referent) = self
            .symbols
            .lookup(target)
            .map(|info| info.ty.referent().clone())
        else {
            return true;
        };
        if self.type_holds_reference(&referent) || !self.holds_function_value(&referent) {
            return true;
        }
        self.symbols
            .lookup(param)
            .is_some_and(|info| self.holds_function_value(&info.ty))
    }

    fn check_escaping_binding(&mut self, name: &str, span: Span, escape: Escape<'_>) {
        for place in self.symbols.borrowed_places(name) {
            if self.report_if_escapes(&place, span, escape) {
                return;
            }
        }
    }

    fn check_escaping_borrows(&mut self, expr: &Expr, escape: Escape<'_>) {
        let expr = expr.resolved();
        if let Some(reference) = sliced_reference(self, expr) {
            self.check_escaping_borrows(reference, escape);
            return;
        }
        // A `.slice` view borrows its receiver exactly as `&receiver` does.
        if matches!(expr, Expr::Call { .. })
            && let Some((place, _)) = borrow_target_of(expr)
        {
            if let Some(base) = self.reborrowed_base(TypeChecker::slice_borrow_base(expr)) {
                self.check_escaping_borrows(base, escape);
                return;
            }
            self.report_if_escapes(&place, expr.span(), escape);
            return;
        }
        match expr {
            Expr::Paren(inner, _) => self.check_escaping_borrows(inner, escape),
            Expr::Reference { operand, span, .. } => {
                // `&r.field` points where `r` points, so it leaves as `r` itself may.
                if let Some(base) = self.reborrowed_base(operand) {
                    self.check_escaping_borrows(base, escape);
                } else if let Some(name) = TypeChecker::place_root_name(operand) {
                    self.report_if_escapes(&name, *span, escape);
                }
            }
            Expr::Identifier(ident) => self.check_escaping_binding(&ident.name, ident.span, escape),
            // A capture borrowed lives in this frame, whatever the binding holds: the
            // environment points at its slot, and a `&mut` parameter's slot dies here too.
            // What it copied in leaves with it, holding what that binding held.
            Expr::Closure {
                params, body, span, ..
            } => {
                if let Some((place, _)) = self
                    .borrowing_closures
                    .get(span)
                    .and_then(|borrows| borrows.first())
                {
                    self.report_escape(place.clone(), *span, escape);
                    return;
                }
                for name in closure_reads(params, body) {
                    self.check_escaping_binding(&name, *span, escape);
                }
            }
            Expr::Deref { operand, .. } => self.check_escaping_borrows(operand, escape),
            // A part of a value holds that value's borrows: `h.r` dangles when `h` was
            // built around a borrow of a local.
            Expr::FieldAccess { object, .. }
            | Expr::TupleIndex { object, .. }
            | Expr::Index { object, .. } => self.check_escaping_borrows(object, escape),
            Expr::Try { operand, .. } => self.check_escaping_borrows(operand, escape),
            Expr::Binary {
                left,
                op: BinaryOp::NullCoalesce,
                right,
                ..
            } => {
                self.check_escaping_borrows(left, escape);
                self.check_escaping_borrows(right, escape);
            }
            Expr::If {
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => {
                if let Some(tail) = tail_expr(then_block) {
                    self.check_escaping_borrows(tail, escape);
                }
                for (_, block) in else_if_blocks {
                    if let Some(tail) = tail_expr(block) {
                        self.check_escaping_borrows(tail, escape);
                    }
                }
                if let Some(block) = else_block
                    && let Some(tail) = tail_expr(block)
                {
                    self.check_escaping_borrows(tail, escape);
                }
            }
            Expr::Block { stmts, .. } | Expr::Unsafe { stmts, .. } => {
                if let Some(tail) = tail_expr(stmts) {
                    self.check_escaping_borrows(tail, escape);
                }
            }
            // Each arm body can produce the value, and an arm may yield a part of the
            // scrutinee its pattern bound, so a scrutinee borrowing a local dangles too.
            Expr::Match {
                scrutinee, arms, ..
            } => {
                self.check_escaping_borrows(scrutinee, escape);
                for arm in arms {
                    self.check_escaping_borrows(&arm.body, escape);
                }
            }
            // A value built around a borrow carries it out just the same: `H { r: &s }`,
            // `E::A(&s)` and `(&s, 1)` dangle exactly as `&s` does.
            Expr::StructLiteral { fields, base, .. } => {
                for field in fields {
                    self.check_escaping_borrows(&field.value, escape);
                }
                if let Some(base) = base {
                    self.check_escaping_borrows(base, escape);
                }
            }
            Expr::EnumStructLiteral { fields, .. } => {
                for field in fields {
                    self.check_escaping_borrows(&field.value, escape);
                }
            }
            Expr::TupleLiteral { elements, .. } | Expr::ArrayLiteral { elements, .. } => {
                for element in elements {
                    self.check_escaping_borrows(element, escape);
                }
            }
            // A call's result may hold any borrow its arguments hand it (lifetime
            // elision), and a method's whatever its receiver holds.
            Expr::Call {
                func, args, span, ..
            } => {
                if self.temporary_views.contains(span) {
                    self.record_error(TypeError::TemporaryBorrowEscapes { span: *span });
                }
                // What a function value returns may hold what its captures hold.
                if let Expr::Identifier(callee) = func.as_ref() {
                    let plain = matches!(escape, Escape::Return)
                        && self
                            .current_function_return_type
                            .as_ref()
                            .is_some_and(|ty| self.borrows_a_plain_value(ty));
                    for place in self.symbols.call_result_places(&callee.name, plain, 0) {
                        if self.report_if_escapes(&place, *span, escape) {
                            break;
                        }
                    }
                }
                // A callee whose lifetimes name what its result keeps carries out only that.
                let flow = self.callee_flow(func).cloned();
                for (index, arg) in args.iter().enumerate() {
                    if flow.as_ref().is_none_or(|f| f.result_takes_argument(index)) {
                        self.check_escaping_borrows(arg, escape);
                    }
                }
                if !self.is_variant_constructor(func)
                    && flow.as_ref().is_none_or(|f| f.result_takes(RECEIVER))
                    && let Expr::FieldAccess { object, field, .. } = func.as_ref()
                {
                    self.check_escaping_borrows(object, escape);
                    // A result that borrows the receiver points into an owned local.
                    if let Some(root) = TypeChecker::place_root_name(object)
                        && self.is_local_to_function(&root)
                        && self
                            .projection_type(object)
                            .is_some_and(|ty| self.result_borrows_owned_receiver(&ty, &field.name))
                    {
                        self.report_escape(root, *span, escape);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Where a value holding a borrow is going when it leaves the function's frame.
#[derive(Clone, Copy)]
enum Escape<'a> {
    /// Returned to the caller.
    Return,
    /// Written through a reference into storage the caller owns: the referent of the
    /// named parameter, when the store is into one.
    Store(Option<&'a str>),
}
