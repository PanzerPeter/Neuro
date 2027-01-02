// Borrows a call's arguments hold: forwarded and stored function values, temporaries, and
// reborrows of `&mut` bindings.

use crate::errors::TypeError;
use crate::symbol_table::param_origin;
use crate::type_checkers::dynamic_names::{DynamicBindings, bind_dynamic_names};
use crate::type_checkers::expressions::TypeChecker;
use crate::type_checkers::statements::{borrow_target_of, peel_parens, temporary_borrow_position};
use crate::types::Type;
use ast_types::Expr;
use shared_types::Span;
use std::borrow::Cow;

impl TypeChecker {
    /// An argument holding a closure that may store a function value it is called with
    /// ([`Self::function_sinks_of`]) can be called by the callee with any function value the
    /// call hands it, so each such store target holds what the other arguments carry.
    pub(super) fn hold_forwarded_arguments(&mut self, args: &[Expr], params: &[Type], span: Span) {
        for (at, arg) in args.iter().enumerate() {
            let sinks = self.function_sinks_of(arg);
            self.hold_stored_function_args(&sinks, args, params, Some(at), span);
        }
    }

    /// The bindings a call through `callee`, a function value, may store a function-valued
    /// argument in: what it holds by `&mut` that some closure body stores a function-valued
    /// parameter in, and the binding holding `callee` itself when the closure keeps the
    /// argument in a capture it took by value. Read off the borrows, so a copy of the
    /// closure, or a container or struct holding it, answers the same.
    pub(crate) fn function_sinks_of(&self, callee: &Expr) -> Vec<String> {
        let (held, own) = match callee {
            Expr::Paren(inner, _) => return self.function_sinks_of(inner),
            // A literal holding the value itself dies with the statement.
            Expr::Closure { span, .. } => {
                let held = self
                    .borrowing_closures
                    .get(span)
                    .into_iter()
                    .flatten()
                    .filter(|(_, exclusive)| *exclusive)
                    .filter_map(|(place, _)| {
                        let depth = self.symbols.defining_depth(place)?;
                        Some((place.clone(), depth))
                    })
                    .collect();
                (held, None)
            }
            other => {
                let Some(root) = Self::place_root_name(other) else {
                    return Vec::new();
                };
                let own = self.symbols.is_self_sink(&root).then(|| root.clone());
                (self.symbols.exclusive_borrows(&root), own)
            }
        };
        held.into_iter()
            .filter(|sink| self.function_sinks.contains(sink))
            .map(|(place, _)| place)
            .chain(own)
            .collect()
    }

    /// Make each of `sinks` hold what every function-valued argument but the one at `skip`
    /// borrows, refusing a borrow of a place that dies before the sink does.
    pub(crate) fn hold_stored_function_args(
        &mut self,
        sinks: &[String],
        args: &[Expr],
        params: &[Type],
        skip: Option<usize>,
        span: Span,
    ) {
        for sink in sinks {
            let before = self.symbols.borrow_count(sink);
            for (index, (arg, param)) in args.iter().zip(params).enumerate() {
                if Some(index) != skip && self.holds_function_value(param) {
                    self.hold_carried_borrows(sink, arg, param);
                }
            }
            self.refuse_outliving_borrows(sink, before, span);
        }
    }

    /// `args` with each bare `self` a reference parameter takes borrowed as that parameter
    /// borrows: in a `&mut self` method the parser reads `self` as `&mut self`, and a `&T`
    /// parameter needs only a shared reborrow. Lowering writes the same borrow.
    pub(super) fn borrow_self_args<'a>(
        &mut self,
        args: &'a [ast_types::Expr],
        params: &[Type],
    ) -> Cow<'a, [ast_types::Expr]> {
        let mut args = Cow::Borrowed(args);
        for (i, param) in params.iter().enumerate().take(args.len()) {
            if let Type::Reference { mutable, .. } = param
                && let Expr::Reference {
                    operand,
                    mutable: written,
                    span,
                } = peel_parens(&args[i])
                && *span == operand.span()
                && written != mutable
            {
                self.self_reborrows.insert(*span, *mutable);
                args.to_mut()[i] = Expr::Reference {
                    operand: operand.clone(),
                    mutable: *mutable,
                    span: *span,
                };
            }
        }
        args
    }

    /// The result of a call to a callee whose parameters may name dynamic extents: each
    /// name takes the extent its first argument gives it, and a name no argument gives
    /// becomes an anonymous `?` (see `dynamic_names`).
    pub(crate) fn dynamic_call_result(
        &mut self,
        params: &[Type],
        found: &[Type],
        ret: &Type,
        span: Span,
    ) -> Type {
        let mut bound = DynamicBindings::new();
        for (param, arg) in params.iter().zip(found) {
            bind_dynamic_names(param, arg, &mut bound);
        }
        self.substitute_dynamic(ret, &bound, span)
    }

    /// Refuse every borrow of a temporary among `args`: the call may store it into a
    /// `&mut` argument, which outlives the statement the temporary dies with.
    pub(super) fn refuse_stored_temporary_borrows(&mut self, args: &[ast_types::Expr]) {
        for span in args.iter().filter_map(temporary_borrow_position) {
            if let Some(at) = self.call_temporary_borrows.iter().position(|s| *s == span) {
                self.call_temporary_borrows.remove(at);
                self.record_error(TypeError::TemporaryBorrowEscapes { span });
            }
        }
    }

    /// Refuse the borrows of temporaries a call's arguments took from index `before` on
    /// when its result of type `result` may hold one: binding the result would keep the
    /// borrow past the statement its temporary dies with.
    pub(crate) fn refuse_escaping_temporary_borrows(
        &mut self,
        before: usize,
        result: Option<&Type>,
    ) {
        let lent = self.call_temporary_borrows.split_off(before);
        let keeps = result.is_some_and(|ty| self.may_hold_borrow(ty));
        if !keeps {
            return;
        }
        for span in lent {
            self.record_error(TypeError::TemporaryBorrowEscapes { span });
        }
    }

    /// A callee may store any borrow it is handed into a `&mut` argument whose referent
    /// can hold one (`func set(h: &mut H, s: &string) { h.r = s }`), and unless its
    /// lifetimes say which, the binding behind each such argument holds every borrow the
    /// call's other inputs carry: a borrowed argument, what an argument value holds, and a
    /// borrow of the receiver with whatever it holds. A signature naming every lifetime of
    /// the referent narrows that to the inputs whose types name one of them. A referent that
    /// holds function values and no reference takes only what is function-valued: no closure
    /// over a reference parameter leaves its call, so `opt.step(&batch)` keeps nothing of
    /// `batch`. A referent that is the caller's storage (reached through a parameter or
    /// `self`) takes nothing of this function's frame, as a direct store into it does not.
    pub(super) fn hold_argument_stores(
        &mut self,
        receiver: Option<(&ast_types::Expr, bool)>,
        args: &[ast_types::Expr],
        params: &[Type],
        span: Span,
    ) {
        // Each holder with the argument it came in as (`None` is the receiver), and
        // whether it can hold a reference.
        let mut holders: Vec<(Option<usize>, bool, Vec<String>)> = Vec::new();
        for (index, (arg, param)) in args.iter().zip(params).enumerate() {
            if let Type::Reference {
                inner,
                mutable: true,
            } = param
                && self.may_hold_borrow(inner)
            {
                let references = self.type_holds_reference(inner);
                holders.push((Some(index), references, self.store_target_bindings(arg)));
            }
        }
        let receiver_root = receiver.and_then(|(expr, _)| Self::place_root_name(expr));
        let receiver_ty = receiver.and_then(|(expr, _)| self.projection_type(expr));
        if let Some((expr, true)) = receiver
            && let Some(ty) = &receiver_ty
            && self.may_hold_borrow(ty.referent())
        {
            let references = self.type_holds_reference(ty.referent());
            holders.push((None, references, self.store_target_bindings(expr)));
        }
        if holders.iter().any(|(_, references, _)| *references) {
            self.refuse_stored_temporary_borrows(args);
        }
        // Only this call's own summary: arguments checked outside a call expression (an
        // operator's, inside a closure argument) must not read an enclosing call's.
        let flow = self
            .call_flows
            .last()
            .filter(|(call, _)| *call == span)
            .and_then(|(_, flow)| flow.clone());
        let takes = |target: Option<usize>, source: Option<usize>| {
            flow.as_ref()
                .is_none_or(|flow| flow.store_takes_argument(target, source))
        };
        for (own, references, targets) in holders {
            let receiver_carries = references
                || receiver_ty
                    .as_ref()
                    .is_some_and(|ty| self.holds_function_value(ty.referent()));
            let sources: Vec<usize> = args
                .iter()
                .zip(params)
                .enumerate()
                .filter(|(index, (_, param))| {
                    Some(*index) != own
                        && (references || self.holds_function_value(param))
                        && takes(own, Some(*index))
                })
                .map(|(index, _)| index)
                .collect();
            let takes_receiver = own.is_some() && receiver_carries && takes(own, None);
            for holder in targets {
                // The caller's storage: what is stored there is judged as a store through
                // the parameter it came in as.
                let caller_param = param_origin(&holder).map(str::to_string).or_else(|| {
                    self.current_fn_outliving
                        .contains(&holder)
                        .then(|| holder.clone())
                });
                if let Some(param) = caller_param {
                    for index in &sources {
                        self.check_stored_through_reference(&args[*index], Some(&param));
                    }
                    if takes_receiver && let Some((expr, _)) = receiver {
                        self.check_stored_through_reference(expr, Some(&param));
                    }
                    continue;
                }
                let before = self.symbols.borrow_count(&holder);
                for index in &sources {
                    self.hold_carried_borrows(&holder, &args[*index], &params[*index]);
                }
                if takes_receiver
                    && let Some(root) = &receiver_root
                    && *root != holder
                {
                    self.symbols.attach_borrow(&holder, root, false);
                    self.symbols.inherit_borrows(&holder, root);
                }
                self.refuse_outliving_borrows(&holder, before, span);
            }
        }
    }

    /// The bindings a store through `arg`, handed to a `&mut` parameter, writes into:
    /// the place `&mut place` names, or what a `&mut` binding passed on borrows. A
    /// parameter or `self` reached that way is the caller's storage, so it is not one.
    pub(super) fn store_target_bindings(&self, arg: &ast_types::Expr) -> Vec<String> {
        if let Some((place, _)) = borrow_target_of(arg) {
            return vec![place];
        }
        // `&mut *r` writes where `r` points, as `r` itself does.
        let place = match arg {
            ast_types::Expr::Reference { operand, .. } => operand.as_ref(),
            other => other,
        };
        let Some(root) = Self::place_root_name(place) else {
            return Vec::new();
        };
        match self.symbols.lookup(&root).map(|info| &info.ty) {
            Some(Type::Reference { .. }) => self.symbols.borrowed_places(&root),
            Some(_) => vec![root],
            None => Vec::new(),
        }
    }

    /// The `&mut` binding `arg` names bare. A call reborrows such a binding rather than
    /// moving it, so it is not a borrow expression the transient counts see.
    pub(super) fn reborrowed_binding(&self, arg: &ast_types::Expr) -> Option<String> {
        let mut place = arg;
        while let ast_types::Expr::Paren(inner, _) = place {
            place = inner;
        }
        let ast_types::Expr::Identifier(ident) = place else {
            return None;
        };
        match self.symbols.lookup(&ident.name).map(|info| &info.ty) {
            Some(Type::Reference { mutable: true, .. }) => Some(ident.name.clone()),
            _ => None,
        }
    }

    /// Reject one `&mut` binding reborrowed twice by a single call where either
    /// reborrow is exclusive. Both live until the call returns, so the callee would hold
    /// two paths to one place and write through one while reading through the other:
    /// the one-`&mut`-at-a-time rule, which `g(&mut x, &mut x)` already meets at the
    /// borrow site. Separate calls do not overlap, so this is per call, not per statement.
    ///
    /// An exclusive reborrow is also refused while a binding holds a shared borrow of
    /// what the reference points at (`val r = &v.items[0]` or `val r = v.first()`, then
    /// `touch(v)`): the callee could free what that borrow reads. A `&mut self` receiver
    /// is checked the same way by `check_mut_self_receiver`.
    pub(super) fn check_reborrow_exclusivity(
        &mut self,
        receiver: Option<(&ast_types::Expr, bool)>,
        args: &[ast_types::Expr],
        params: &[Type],
    ) {
        // Each reference lent, whether exclusively, and whether whole: `p` beside `&mut p.a`.
        // Two parts meet at the borrow site, which knows whether they overlap.
        let mut seen: Vec<(String, bool, bool)> = receiver
            .and_then(|(expr, exclusive)| {
                self.reborrowed_binding(expr)
                    .map(|name| (name, exclusive, true))
            })
            .into_iter()
            .collect();
        for (arg, param) in args.iter().zip(params) {
            let exclusive = matches!(param, Type::Reference { mutable: true, .. });
            let (name, whole) = match self.reborrowed_binding(arg) {
                Some(name) => (name, true),
                None => match borrow_target_of(arg) {
                    Some((name, _)) => (name, false),
                    None => continue,
                },
            };
            if exclusive && whole {
                self.refuse_frozen_reborrow(&name, "", arg.span());
            }
            if seen.iter().any(|(prior, prior_exclusive, prior_whole)| {
                *prior == name && (*prior_exclusive || exclusive) && (*prior_whole || whole)
            }) {
                self.record_error(TypeError::CannotMutablyBorrowWhileBorrowed {
                    name: name.clone(),
                    span: arg.span(),
                });
            }
            seen.push((name, exclusive, whole));
        }
    }

    /// Refuse an exclusive reborrow of the sub-place `path` of the `&mut` binding `name`
    /// while a live binding holds a shared borrow through it. A held exclusive one is
    /// refused where `name` is read.
    pub(crate) fn refuse_frozen_reborrow(&mut self, name: &str, path: &str, span: Span) {
        if self
            .symbols
            .persistent_borrow_counts_at(name, path)
            .is_some_and(|(shared, _)| shared > 0)
        {
            self.record_error(TypeError::CannotMutablyBorrowWhileBorrowed {
                name: name.to_string(),
                span,
            });
        }
    }
}
