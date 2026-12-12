// The places a value borrows from: borrow targets of expressions, what a value carries
// through calls and blocks, and what a block's tail hands out.

use crate::type_checkers::TypeChecker;
use crate::type_checkers::lifetime_flow::RECEIVER;
use crate::types::Type;
use ast_types::{BinaryOp, Expr, Stmt};

pub(crate) fn peel_parens(expr: &Expr) -> &Expr {
    match expr {
        Expr::Paren(inner, _) => peel_parens(inner),
        other => other,
    }
}

/// The span a scope-bound function value may occupy when `value` is checked whole: its
/// own, if it is a closure literal or a binding, through any parentheses. Those are the
/// two shapes that hand the value on intact rather than storing it inside another.
pub(crate) fn function_value_position(value: &Expr) -> Option<shared_types::Span> {
    match peel_parens(value) {
        inner @ (Expr::Closure { .. } | Expr::Identifier(_)) => Some(inner.span()),
        _ => None,
    }
}

/// The span of the borrow a call argument is, when it is one: the position a borrow of a
/// temporary may take.
pub(crate) fn temporary_borrow_position(arg: &Expr) -> Option<shared_types::Span> {
    match peel_parens(arg) {
        borrow @ Expr::Reference { .. } => Some(borrow.span()),
        _ => None,
    }
}

/// If `expr` is a direct borrow of a named place (`&x` / `&mut x`, a borrow of a field or
/// an element rooted in `x`, or a `x.slice(range)` view into `x`), return the root
/// binding's name and whether the borrow is exclusive. A borrow of a part of `x` borrows
/// `x`, as moving out of a part of it moves it. A borrow wrapped in any other expression
/// (a block, an `if`, a call result) is not tracked as persistent: only a direct
/// initializer creates a held borrow, which keeps the analysis free of false positives
/// at the cost of missing some borrows that escape through compound expressions.
pub(crate) fn borrow_target_of(expr: &Expr) -> Option<(String, bool)> {
    let mut outer = expr;
    while let Expr::Paren(inner, _) = outer {
        outer = inner;
    }
    if let Some(place) = slice_receiver_of(outer) {
        // A `.slice` view is always a shared borrow: there is no `&mut` slicing form.
        return Some((place, false));
    }
    let Expr::Reference {
        operand, mutable, ..
    } = outer
    else {
        return None;
    };
    let mut place = operand.as_ref();
    while let Expr::Paren(inner, _) = place {
        place = inner;
    }
    match place {
        Expr::Identifier(ident) => Some((ident.name.clone(), *mutable)),
        Expr::FieldAccess { .. } | Expr::Index { .. } | Expr::TupleIndex { .. } => {
            TypeChecker::place_root_name(place).map(|root| (root, *mutable))
        }
        _ => None,
    }
}

/// The sub-place of its root a direct `&place` / `&mut place` borrows (`"a"` for
/// `&mut p.a`, `"s"` for `p.s.slice(r)`), empty for a whole binding.
pub(crate) fn borrow_target_path(expr: &Expr) -> String {
    match peel_parens(expr) {
        Expr::Reference { operand, .. } => TypeChecker::borrow_path(operand),
        view if slice_receiver_of(view).is_some() => {
            TypeChecker::borrow_path(TypeChecker::slice_borrow_base(view))
        }
        _ => String::new(),
    }
}

/// What the walk of a value finds it carrying.
#[derive(Default)]
pub(super) struct Carried {
    /// Each place borrowed in the value, and whether exclusively.
    pub(super) places: Vec<(String, bool)>,
    /// Each live binding the value copies or is a part of: it holds what they hold.
    pub(super) live: Vec<String>,
    /// Each closure literal in the value, with whatever borrows the checker gave it.
    pub(super) closures: Vec<shared_types::Span>,
    /// Each value `loop` in the value, with whatever borrows its `break`s carry out.
    pub(super) loops: Vec<shared_types::Span>,
    /// Each method call's receiver root, with the callee. The result holds what the
    /// receiver holds (`live`), and a borrow of the receiver itself when the method's
    /// signature says so, which only a reader with the signatures can tell.
    pub(super) receivers: Vec<(String, Expr)>,
    /// Each `&mut` binding handed bare to a call whose result may keep it, and whether
    /// the parameter took it as `&mut`: the result reborrows what the binding points at.
    pub(super) reborrows: Vec<(String, bool)>,
}

impl Carried {
    /// Count every method result as borrowing its receiver, the reading that needs no
    /// signature.
    pub(super) fn receivers_as_places(mut self) -> Self {
        let receivers = std::mem::take(&mut self.receivers);
        self.places
            .extend(receivers.into_iter().map(|(root, _)| (root, false)));
        self
    }
}

/// What `value`, of type `ty`, carries into a binding that holds it. A call returning a
/// reference carries its arguments' borrows only: `hold_returned_borrows` takes the
/// receiver's, by how the method takes it.
pub(super) fn carried_by(checker: &TypeChecker, value: &Expr, ty: &Type) -> Carried {
    let mut carried = Carried::default();
    match peel_parens(value).resolved() {
        Expr::Call { func, args, .. } if matches!(ty, Type::Reference { .. }) => {
            let flow = checker.callee_flow(func);
            for (index, arg) in args.iter().enumerate() {
                if flow.is_none_or(|flow| flow.result_takes_argument(index)) {
                    tail_borrow_targets(
                        checker,
                        arg,
                        &mut Vec::new(),
                        &mut Vec::new(),
                        &mut carried,
                    );
                }
            }
            call_reborrows(checker, func, args, &mut carried);
        }
        value => tail_borrow_targets(
            checker,
            value,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut carried,
        ),
    }
    carried
}

/// The borrows a block, `if` or `match` initializer may yield, found through each tail
/// that produces its value. A tail naming a binding the block declared is followed to that
/// binding's initializer. Without this the borrow ended with the block that took it, while
/// the value carrying it lived on in the binding, and its borrowee could be freed under it.
///
/// A name the walk cannot follow to a declaration, and every name a closure tail reads,
/// lands in `live`: the value copies whatever that binding holds, a reference or a closure
/// over one, so its borrows are the caller's to inherit.
pub(super) fn tail_borrow_targets<'a>(
    checker: &TypeChecker,
    expr: &'a Expr,
    blocks: &mut Vec<&'a [Stmt]>,
    followed: &mut Vec<&'a str>,
    carried: &mut Carried,
) {
    // A bound method call is read in the positional form its arguments were bound into,
    // where an argument's index is its parameter's.
    let mut expr = expr.resolved();
    while let Expr::Paren(inner, _) = expr {
        expr = inner.resolved();
    }
    if let Some(reference) = sliced_reference(checker, expr) {
        tail_borrow_targets(checker, reference, blocks, followed, carried);
        return;
    }
    if let Some(target) = borrow_target_of(expr) {
        carried.places.push(target);
        return;
    }
    match expr {
        Expr::Block { stmts, .. } | Expr::Unsafe { stmts, .. } => {
            block_tail_borrow_targets(checker, stmts, blocks, followed, carried)
        }
        Expr::If {
            then_block,
            else_if_blocks,
            else_block,
            ..
        } => {
            let branches = std::iter::once(then_block)
                .chain(else_if_blocks.iter().map(|(_, block)| block))
                .chain(else_block.iter());
            for block in branches {
                block_tail_borrow_targets(checker, block, blocks, followed, carried);
            }
        }
        // An arm may yield what its pattern bound, a part of the scrutinee.
        Expr::Match {
            scrutinee, arms, ..
        } => {
            tail_borrow_targets(checker, scrutinee, blocks, followed, carried);
            for arm in arms {
                tail_borrow_targets(checker, &arm.body, blocks, followed, carried);
            }
        }
        // A part of a value carries that value's borrows: a destructuring `val (a, b) = e`
        // reaches its parts through a generated binding and `.0` / `.1`.
        Expr::TupleIndex { object, .. }
        | Expr::FieldAccess { object, .. }
        | Expr::Index { object, .. } => {
            tail_borrow_targets(checker, object, blocks, followed, carried);
        }
        Expr::Try { operand, .. } => {
            tail_borrow_targets(checker, operand, blocks, followed, carried)
        }
        Expr::Binary {
            left,
            op: BinaryOp::NullCoalesce,
            right,
            ..
        } => {
            tail_borrow_targets(checker, left, blocks, followed, carried);
            tail_borrow_targets(checker, right, blocks, followed, carried);
        }
        // A value built around a borrow holds it: `H { r: &s }`, `(&s, 1)`, `[&s]`.
        Expr::TupleLiteral { elements, .. } | Expr::ArrayLiteral { elements, .. } => {
            for element in elements {
                tail_borrow_targets(checker, element, blocks, followed, carried);
            }
        }
        Expr::StructLiteral { fields, base, .. } => {
            for field in fields {
                tail_borrow_targets(checker, &field.value, blocks, followed, carried);
            }
            if let Some(base) = base {
                tail_borrow_targets(checker, base, blocks, followed, carried);
            }
        }
        Expr::EnumStructLiteral { fields, .. } => {
            for field in fields {
                tail_borrow_targets(checker, &field.value, blocks, followed, carried);
            }
        }
        // A call's result may hold any borrow its arguments hand it (lifetime elision),
        // `Some(&s)` and `wrap(&s)` alike, and a method's may hold its receiver's: both a
        // borrow of the receiver and whatever the receiver itself holds.
        // A result no borrow fits in hands nothing on, whatever its arguments borrowed.
        Expr::Call { span, .. } if checker.borrow_free_calls.contains(span) => {}
        Expr::Call { func, args, .. } => {
            // A callee whose lifetimes name what its result keeps hands out only that.
            let flow = checker.callee_flow(func);
            for (index, arg) in args.iter().enumerate() {
                if flow.is_none_or(|flow| flow.result_takes_argument(index)) {
                    tail_borrow_targets(checker, arg, blocks, followed, carried);
                }
            }
            call_reborrows(checker, func, args, carried);
            if flow.is_some_and(|flow| !flow.result_takes(RECEIVER)) {
                return;
            }
            let callee = peel_parens(func);
            // What a function value returns may hold what its captures hold.
            if let Expr::Identifier(id) = callee {
                carried.live.push(id.name.clone());
            }
            if let Expr::FieldAccess { object, .. } = callee
                && let Some(root) = TypeChecker::place_root_name(object)
            {
                carried.receivers.push((root.clone(), callee.clone()));
                carried.live.push(root);
            }
        }
        Expr::Identifier(id) => match checker.self_reborrows.get(&id.span) {
            Some(exclusive) => carried.places.push((id.name.clone(), *exclusive)),
            None => follow_binding(checker, &id.name, blocks, followed, carried),
        },
        // A loop yields what its `break`s carry, which were resolved as each was checked.
        Expr::Loop { span, .. } => carried.loops.push(*span),
        // A value read out of a borrow holds what the borrowee holds.
        Expr::Deref { operand, .. } => {
            tail_borrow_targets(checker, operand, blocks, followed, carried)
        }
        // A closure carries the borrows it took and those of what it copied in.
        Expr::Closure {
            params, body, span, ..
        } => {
            carried.closures.push(*span);
            for name in super::super::closures::closure_reads(params, body) {
                follow_binding(checker, &name, blocks, followed, carried);
            }
        }
        _ => {}
    }
}

/// Record each `&mut` binding passed bare to the call `func(args)` whose result may keep
/// it (`view(v)`, `V::first(v)`). The binding's own borrows reach the result through
/// `live`; what it points at is reborrowed, exclusively when the parameter is `&mut` or
/// the callee declares no parameter types to say otherwise.
pub(super) fn call_reborrows(
    checker: &TypeChecker,
    func: &Expr,
    args: &[Expr],
    carried: &mut Carried,
) {
    let flow = checker.callee_flow(func);
    let params = checker.declared_params(func);
    for (index, arg) in args.iter().enumerate() {
        if flow.is_some_and(|flow| !flow.result_takes_argument(index)) {
            continue;
        }
        let Expr::Identifier(id) = peel_parens(arg) else {
            continue;
        };
        let is_mut_reference = checker
            .symbols
            .lookup(&id.name)
            .is_some_and(|info| matches!(info.ty, Type::Reference { mutable: true, .. }));
        if !is_mut_reference {
            continue;
        }
        let exclusive = params
            .and_then(|params| params.get(index))
            .is_none_or(|param| matches!(param, Type::Reference { mutable: true, .. }));
        carried.reborrows.push((id.name.clone(), exclusive));
    }
}

/// Follow a name a tail yields to the block declaration that bound it, or hand it to
/// `live` when no walked block declares it.
pub(super) fn follow_binding<'a>(
    checker: &TypeChecker,
    name: &str,
    blocks: &mut Vec<&'a [Stmt]>,
    followed: &mut Vec<&'a str>,
    carried: &mut Carried,
) {
    if followed.contains(&name) {
        return;
    }
    let decl = blocks.iter().rev().copied().find_map(|stmts: &'a [Stmt]| {
        stmts.iter().rev().find_map(|stmt| match stmt {
            Stmt::VarDecl {
                name: declared,
                init: Some(init),
                ..
            } if declared.name == name => Some((declared.name.as_str(), init)),
            _ => None,
        })
    });
    match decl {
        Some((declared, init)) => {
            followed.push(declared);
            tail_borrow_targets(checker, init, blocks, followed, carried);
        }
        None => carried.live.push(name.to_string()),
    }
}

pub(super) fn block_tail_borrow_targets<'a>(
    checker: &TypeChecker,
    stmts: &'a [Stmt],
    blocks: &mut Vec<&'a [Stmt]>,
    followed: &mut Vec<&'a str>,
    carried: &mut Carried,
) {
    blocks.push(stmts);
    if let Some(Stmt::Expr(tail)) = stmts.last() {
        tail_borrow_targets(checker, tail, blocks, followed, carried);
    }
    blocks.pop();
}

/// The binding a `.slice(range)` / `.char_slice(range)` call borrows from, when the
/// receiver roots at one. The intrinsics hand back a view into the receiver's storage,
/// so the checker treats the call exactly like an `&receiver` for provenance and
/// aliasing; `register_slice_borrow` records the matching transient borrow, which this
/// promotes to a persistent one when the call initializes a binding.
/// The reference a `.slice` view is cut from, when its receiver is one (`xs.slice(r)` with
/// `xs: &[T]`, or a field holding one). Such a view borrows the referent, not the place
/// holding the reference, so it carries whatever that reference holds.
pub(super) fn sliced_reference<'a>(checker: &TypeChecker, expr: &'a Expr) -> Option<&'a Expr> {
    if !matches!(expr, Expr::Call { .. }) {
        return None;
    }
    let base = TypeChecker::slice_borrow_base(expr);
    let is_reference = matches!(checker.projection_type(base), Some(Type::Reference { .. }));
    (!std::ptr::eq(base, expr) && is_reference).then_some(base)
}

pub(super) fn slice_receiver_of(expr: &Expr) -> Option<String> {
    if !matches!(expr, Expr::Call { .. }) {
        return None;
    }
    TypeChecker::slice_borrow_root(expr)
}
