// Binding a method call's named arguments once its receiver's type picks the method.
//
// A free or associated function is named by its call, so `argument-binding` binds those
// before type checking. A method is picked by its receiver's type, so two types may
// declare one method name with different parameter names, and only the body check knows
// which one a call reaches. The checker binds it here and records the positional form on
// the call (`CallLabels::record`); the body check and lowering both read that form.
//
// The positional form keeps the order the program wrote: the receiver is evaluated
// first, then the arguments left to right. A permutation that would move two arguments
// with effects past each other becomes a block that binds them to temporaries in source
// order instead, and a receiver whose evaluation can be observed (a call, an index's
// bounds check) is evaluated ahead of them.

use std::collections::{HashMap, HashSet};

use ast_types::{CallLabels, Expr, GenericArg, Item, Parameter, Stmt};
use shared_types::{Identifier, Literal, Span};

use super::TypeChecker;
use crate::errors::TypeError;
use crate::types::Type;

/// The temporary a hoisted argument is bound to. `__` is reserved for compiler-generated
/// names, so a program cannot collide with one by accident.
const ARG_PREFIX: &str = "__narg";

/// The temporary an index a receiver place computes is bound to.
const INDEX_PREFIX: &str = "__nrecv";

/// The binding a computed receiver is evaluated into ahead of its arguments.
const RECEIVER: &str = "__nself";

/// The label the tensor reductions and selections take their axis under.
const AXIS_LABEL: &str = "axis";

/// One parameter as a call site sees it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LabelParam {
    /// The name a caller may write, or `None` when the `_` label suppresses it.
    name: Option<String>,
    /// The parameter's own name, kept for a `_`-labelled parameter: it is the one a
    /// caller is most likely to try to name, and saying so beats "no parameter named that".
    internal: String,
    /// Whether omitting the name is an error (the `external internal:` form).
    required: bool,
    /// The expression bound when a call leaves the parameter out. Only the tensor
    /// builtins have one: the language has no default-argument syntax.
    default: Option<Expr>,
}

type Labels = Vec<LabelParam>;

fn labels_of(params: &[Parameter]) -> Labels {
    params
        .iter()
        .map(|p| LabelParam {
            name: p.label.call_site_name(&p.name).map(str::to_string),
            internal: p.name.name.clone(),
            required: p.label.is_required(),
            default: None,
        })
        .collect()
}

/// What a method name means when its receiver's type cannot say.
#[derive(Debug, Clone, PartialEq)]
enum ByName {
    /// Every declaration of the name agrees on its parameter names.
    Agreed(Labels),
    Conflicting,
}

/// The parameter names every method declaration imposes, by the key the checker resolves
/// a call to and by name alone.
#[derive(Debug, Default)]
pub(crate) struct MethodLabels {
    /// An `impl` method's labels, under its mangled key in `impl_methods`.
    by_key: HashMap<String, Labels>,
    by_name: HashMap<String, ByName>,
    /// Method names some declaration requires a label on, so an all-positional call to
    /// one is bound too.
    required: HashSet<String>,
    /// The tensor builtins spelled with labels in the specification.
    tensor: HashMap<&'static str, Labels>,
}

impl MethodLabels {
    /// Collect every instance method's parameter names, the prelude's and the tensor
    /// builtins' included: a name two of them declare differently is one only the
    /// receiver's type can resolve.
    pub(crate) fn collect(items: &[Item]) -> Self {
        let mut table = Self {
            tensor: tensor_builtins(),
            ..Self::default()
        };
        for item in items {
            match item {
                Item::Impl(def) => {
                    for method in def.methods.iter().filter(|m| m.self_param.is_some()) {
                        table.record_name(&method.name.name, labels_of(&method.params));
                    }
                }
                Item::Trait(def) => {
                    for method in def.methods.iter().filter(|m| m.self_param.is_some()) {
                        table.record_name(&method.name.name, labels_of(&method.params));
                    }
                }
                _ => {}
            }
        }
        let builtins: Vec<(&str, Labels)> = table
            .tensor
            .iter()
            .map(|(name, labels)| (*name, labels.clone()))
            .collect();
        for (name, labels) in builtins {
            table.record_name(name, labels);
        }
        table
    }

    fn record_name(&mut self, name: &str, labels: Labels) {
        if labels.iter().any(|p| p.required) {
            self.required.insert(name.to_string());
        }
        // A default is a property of the tensor builtin alone, so two declarations agree
        // when their call-site names do.
        let names = |l: &Labels| -> Vec<(Option<String>, bool)> {
            l.iter().map(|p| (p.name.clone(), p.required)).collect()
        };
        let entry = match self.by_name.get(name) {
            None => ByName::Agreed(labels),
            Some(ByName::Agreed(existing)) if names(existing) == names(&labels) => return,
            Some(_) => ByName::Conflicting,
        };
        self.by_name.insert(name.to_string(), entry);
    }

    /// Record the labels of the `impl` method registered under `key`.
    pub(crate) fn record_key(&mut self, key: &str, params: &[Parameter]) {
        self.by_key.insert(key.to_string(), labels_of(params));
    }
}

/// One optionally-named tensor builtin parameter.
fn optional(label: &str, default: Option<Expr>) -> LabelParam {
    LabelParam {
        name: Some(label.to_string()),
        internal: label.to_string(),
        required: false,
        default,
    }
}

fn literal(value: Literal) -> Expr {
    Expr::Literal(value, Span::new(0, 0))
}

/// `-1`, the last axis: how the specification spells "along the row".
fn last_axis() -> Expr {
    let span = Span::new(0, 0);
    Expr::Unary {
        op: ast_types::UnaryOp::Negate,
        operand: Box::new(literal(Literal::Integer(1, None))),
        span,
    }
}

/// The tensor methods the specification spells with labels. They are compiler-known, so
/// no declaration carries their names. `keep:` and `descending:` default to `false`, a
/// selection's `axis:` to the last axis and `.gather`'s to the leading one; a reduction's
/// `axis:` has no default, so a `keep:` written alone is reported as the missing `axis:`.
fn tensor_builtins() -> HashMap<&'static str, Labels> {
    let positional = |internal: &str| LabelParam {
        name: None,
        internal: internal.to_string(),
        required: false,
        default: None,
    };
    let no = || Some(literal(Literal::Boolean(false)));
    let mut table = HashMap::new();
    table.insert("flatten", vec![optional("dims", None)]);
    for reduction in ["sum", "mean", "max", "min"] {
        table.insert(
            reduction,
            vec![optional(AXIS_LABEL, None), optional("keep", no())],
        );
    }
    for position in ["argmax", "argmin"] {
        table.insert(position, vec![optional(AXIS_LABEL, None)]);
    }
    table.insert(
        "gather",
        vec![
            positional("ids"),
            optional(AXIS_LABEL, Some(literal(Literal::Integer(0, None)))),
        ],
    );
    table.insert(
        "split_at",
        vec![optional(AXIS_LABEL, None), optional("at", None)],
    );
    for selection in ["sort", "argsort"] {
        table.insert(
            selection,
            vec![
                optional(AXIS_LABEL, Some(last_axis())),
                optional("descending", no()),
            ],
        );
    }
    table.insert(
        "topk",
        vec![
            LabelParam {
                name: Some("k".to_string()),
                internal: "k".to_string(),
                required: true,
                default: None,
            },
            optional(AXIS_LABEL, Some(last_axis())),
        ],
    );
    table
}

/// What the receiver's type says about a method's parameter names.
enum ByType {
    Found(Labels),
    /// The type is known and declares no parameter names under the method: a builtin.
    Unlabelled,
    /// The type cannot say: an opaque `impl Trait`, an unresolved type.
    Unknown,
}

/// How a method call is checked and lowered.
pub(crate) enum MethodBinding<'e> {
    /// Nothing to bind: the call is checked as written.
    AsWritten,
    /// The positional form recorded on the call.
    Bound(&'e Expr),
    /// The labels do not bind; the error is recorded.
    Refused,
}

/// A call's arguments matched to the callee's parameters: `order[slot] = source index`,
/// and the default bound for each slot the call left out.
struct Matched {
    order: Vec<usize>,
    defaults: Vec<(usize, Expr)>,
}

impl TypeChecker {
    /// Bind the named arguments of the method call `func(args)`, when it has any or its
    /// method name requires one, recording the positional form on `labels`.
    pub(crate) fn bind_method_call<'e>(
        &mut self,
        func: &Expr,
        type_args: &[GenericArg],
        args: &[Expr],
        labels: &'e CallLabels,
        span: Span,
    ) -> MethodBinding<'e> {
        let Expr::FieldAccess { object, field, .. } = func else {
            return MethodBinding::AsWritten;
        };
        if labels.is_positional()
            || (labels.is_empty() && !self.method_labels.required.contains(&field.name))
        {
            return MethodBinding::AsWritten;
        }
        if labels.bound().is_none() {
            let call = Call {
                func,
                type_args,
                args,
                labels,
                span,
            };
            match self.method_binding(&call, object, &field.name) {
                Ok(Some(bound)) => labels.record(bound),
                Ok(None) => return MethodBinding::AsWritten,
                Err(problem) => {
                    self.record_error(TypeError::NamedArgument { problem, span });
                    return MethodBinding::Refused;
                }
            }
        }
        match labels.bound() {
            Some(bound) => MethodBinding::Bound(bound),
            None => MethodBinding::AsWritten,
        }
    }

    /// The positional form of a method call, or `None` when an all-positional call needs
    /// none.
    fn method_binding(
        &mut self,
        call: &Call,
        object: &Expr,
        method: &str,
    ) -> Result<Option<Expr>, String> {
        let (args, labels) = (call.args, call.labels);
        // An all-positional call is only checked for a label its method requires, and is
        // never rewritten. Its receiver's type is read only off a place, whose check has
        // no effect; any other receiver is judged by the method's name alone.
        if labels.is_empty() && !is_pure_place(object) {
            if let Some(ByName::Agreed(found)) = self.method_labels.by_name.get(method) {
                match_arguments(&found.clone(), args, labels, method)?;
            }
            return Ok(None);
        }
        // A receiver place that computes an index evaluates it first, so the index is
        // bound ahead of everything and the call goes on with a place that computes
        // nothing.
        if is_place(object) && !is_pure_place(object) {
            let mut receiver = object.clone();
            let mut stmts = Vec::new();
            hoist_indices(&mut receiver, &mut stmts);
            stmts.push(Stmt::Expr(call.relabelled(receiver)));
            return Ok(Some(Expr::Block {
                stmts,
                span: call.span,
            }));
        }
        if !is_place(object) {
            return self.computed_receiver_binding(call, object, method);
        }

        let receiver = self.receiver_type(object);
        let found = match self.labels_by_type(&receiver, method) {
            ByType::Found(found) => found,
            ByType::Unlabelled | ByType::Unknown if labels.is_empty() => return Ok(None),
            ByType::Unlabelled => return Err(labels_unsupported(method)),
            ByType::Unknown => match self.method_labels.by_name.get(method) {
                Some(ByName::Agreed(found)) => found.clone(),
                Some(ByName::Conflicting) => return Err(ambiguous(method, labels)),
                None => return Err(labels_unsupported(method)),
            },
        };
        let Some(matched) = match_arguments(&found, args, labels, method)? else {
            return Ok(None);
        };
        if matched.defaults.is_empty() && reorders_effects(&matched.order, args) {
            return Ok(Some(call.hoisted(object, &matched)));
        }
        Ok(Some(call.permuted(matched)))
    }

    /// A receiver computed by an expression is evaluated before the arguments. When the
    /// method's name says how to bind them without the receiver's type and the order they
    /// run in is unchanged, the arguments are permuted in place and the receiver stays a
    /// temporary of its statement. Otherwise the receiver is bound first, and the call on
    /// the binding is bound by its type.
    fn computed_receiver_binding(
        &mut self,
        call: &Call,
        object: &Expr,
        method: &str,
    ) -> Result<Option<Expr>, String> {
        let (args, labels) = (call.args, call.labels);
        let agreed = match self.method_labels.by_name.get(method) {
            Some(ByName::Agreed(found)) => Some(found.clone()),
            Some(ByName::Conflicting) => None,
            None => return Err(labels_unsupported(method)),
        };
        if let Some(found) = agreed
            && let Some(matched) = match_arguments(&found, args, labels, method)?
            && (!matched.defaults.is_empty() || !reorders_effects(&matched.order, args))
        {
            return Ok(Some(call.permuted(matched)));
        }
        let name = Identifier {
            name: RECEIVER.to_string(),
            span: object.span(),
        };
        let bind = Stmt::VarDecl {
            name: name.clone(),
            ty: None,
            init: Some(object.clone()),
            mutable: true,
            span: object.span(),
        };
        Ok(Some(Expr::Block {
            stmts: vec![bind, Stmt::Expr(call.relabelled(Expr::Identifier(name)))],
            span: call.span,
        }))
    }

    /// A place receiver's type. Reading a place has no effect, so it is checked once here
    /// for its type and again where the bound call reads it, with this check's
    /// diagnostics dropped.
    fn receiver_type(&mut self, object: &Expr) -> Type {
        let reported = self.errors.len();
        let moves = self.symbols.snapshot_moves();
        let ty = self.check_expr(object, None).unwrap_or(Type::Unknown);
        self.symbols.restore_moves(&moves);
        self.errors.truncate(reported);
        ty
    }

    /// The labels of the method `receiver`'s type selects: an `impl` method by the key a
    /// call resolves to, a trait's declaration through a bound or a trait object, a
    /// tensor builtin.
    fn labels_by_type(&self, receiver: &Type, method: &str) -> ByType {
        let found = match receiver.auto_deref().referent() {
            Type::Struct(name) | Type::Enum(name) | Type::Newtype(name) => self
                .impl_methods
                .get(name)
                .and_then(|methods| methods.get(method))
                .and_then(|key| self.method_labels.by_key.get(key))
                .cloned(),
            Type::Generic(param) => self.generic_bounds.get(param).and_then(|bounds| {
                bounds
                    .iter()
                    .find_map(|bound| self.trait_member(&bound.trait_name, method))
                    .map(|sig| labels_of(&sig.decl.params))
            }),
            Type::DynObject(trait_name, _) => self
                .trait_member(trait_name, method)
                .map(|sig| labels_of(&sig.decl.params)),
            Type::Tensor { .. } => {
                return match self.method_labels.tensor.get(method) {
                    Some(found) => ByType::Found(found.clone()),
                    None => ByType::Unlabelled,
                };
            }
            Type::Unknown => None,
            _ => return ByType::Unlabelled,
        };
        match found {
            Some(found) => ByType::Found(found),
            None => ByType::Unknown,
        }
    }
}

/// Match `args` against `params` by the labels the call wrote. `None` for an
/// all-positional call none of whose parameters requires a name: it is checked as
/// written, so arity and types stay the type checker's to report.
fn match_arguments(
    params: &Labels,
    args: &[Expr],
    labels: &CallLabels,
    callee: &str,
) -> Result<Option<Matched>, String> {
    let labels = &labels.names;
    let named_from = labels.iter().position(Option::is_some);
    if named_from.is_none() && !params.iter().any(|p| p.required) {
        return Ok(None);
    }
    if let Some(first_named) = named_from
        && labels[first_named..].iter().any(Option::is_none)
    {
        let label = labels[first_named]
            .as_ref()
            .map(|l| l.name.clone())
            .unwrap_or_default();
        return Err(format!(
            "in the call to '{callee}': a positional argument cannot follow a named one; move it before `{label}:`"
        ));
    }
    let count_mismatch = || {
        format!(
            "'{callee}' takes {} argument(s), but {} given",
            params.len(),
            args.len()
        )
    };
    let defaulted = params.iter().any(|p| p.default.is_some());
    if args.len() > params.len() || (args.len() != params.len() && !defaulted) {
        return Err(count_mismatch());
    }

    let positional = named_from.unwrap_or(args.len());
    let mut slots: Vec<Option<usize>> = vec![None; params.len()];
    for (index, param) in params.iter().enumerate().take(positional) {
        if param.required {
            return Err(missing_label(callee, param));
        }
        slots[index] = Some(index);
    }
    for (source, label) in labels.iter().enumerate().skip(positional) {
        let Some(label) = label else {
            continue;
        };
        let Some(target) = params
            .iter()
            .position(|p| p.name.as_deref() == Some(label.name.as_str()))
        else {
            if params
                .iter()
                .any(|p| p.name.is_none() && p.internal == label.name)
            {
                return Err(format!(
                    "the '{}' parameter of '{callee}' is declared `_ {}:`, which means it is passed positionally and its name is not written at the call site",
                    label.name, label.name
                ));
            }
            return Err(format!(
                "'{callee}' has no parameter named '{}'",
                label.name
            ));
        };
        if slots[target].is_some() {
            return Err(format!(
                "argument '{}' is given twice in the call to '{callee}'",
                label.name
            ));
        }
        slots[target] = Some(source);
    }

    let mut order = Vec::with_capacity(slots.len());
    let mut defaults = Vec::new();
    for (index, slot) in slots.iter().enumerate() {
        match (slot, &params[index]) {
            (Some(from), _) => order.push(*from),
            (
                None,
                LabelParam {
                    default: Some(default),
                    ..
                },
            ) => {
                defaults.push((index, default.clone()));
            }
            // A positional-only parameter has no label to ask for: the call is short.
            (None, LabelParam { name: None, .. }) => return Err(count_mismatch()),
            (None, param) => return Err(missing_label(callee, param)),
        }
    }
    Ok(Some(Matched { order, defaults }))
}

fn missing_label(callee: &str, param: &LabelParam) -> String {
    let label = param.name.clone().unwrap_or_default();
    format!("the '{label}' argument of '{callee}' must be named: write `{label}: <value>`")
}

fn labels_unsupported(callee: &str) -> String {
    format!("named arguments are not available here: '{callee}' has no declared parameter names")
}

fn ambiguous(callee: &str, labels: &CallLabels) -> String {
    let label = labels
        .names
        .iter()
        .flatten()
        .next()
        .map(|l| l.name.clone())
        .unwrap_or_default();
    format!(
        "named arguments cannot be used with '{callee}' here: more than one type declares a method of that name with different parameter names, and the receiver's type does not say which, so `{label}:` does not identify one parameter"
    )
}

/// The method call being bound, as the checker found it.
struct Call<'c> {
    func: &'c Expr,
    type_args: &'c [GenericArg],
    args: &'c [Expr],
    labels: &'c CallLabels,
    span: Span,
}

impl Call<'_> {
    /// This call with `args` and no labels: what a positional caller writes.
    fn positional(&self, func: Expr, args: Vec<Expr>) -> Expr {
        Expr::Call {
            func: Box::new(func),
            type_args: self.type_args.to_vec(),
            args,
            arg_labels: CallLabels::positional(),
            span: self.span,
        }
    }

    /// This call with `receiver` in place of its receiver, labels as written: the call a
    /// block makes after evaluating what its receiver computes, which the checker binds
    /// in turn when it reaches it. Its record is its own.
    fn relabelled(&self, receiver: Expr) -> Expr {
        let Expr::FieldAccess {
            field,
            span: field_span,
            ..
        } = self.func
        else {
            return self.func.clone();
        };
        Expr::Call {
            func: Box::new(Expr::FieldAccess {
                object: Box::new(receiver),
                field: field.clone(),
                span: *field_span,
            }),
            type_args: self.type_args.to_vec(),
            args: self.args.to_vec(),
            arg_labels: CallLabels::new(self.labels.names.clone()),
            span: self.span,
        }
    }

    /// The arguments in declaration order with every omitted default filled in.
    fn permuted(&self, matched: Matched) -> Expr {
        let mut ordered: Vec<Expr> = matched
            .order
            .iter()
            .map(|&i| self.args[i].clone())
            .collect();
        // The written slots were collected in declaration order, so a default goes at its
        // own declaration index once they are in place.
        for (index, default) in matched.defaults {
            if index <= ordered.len() {
                ordered.insert(index, default);
            }
        }
        self.positional(self.func.clone(), ordered)
    }

    /// `{ &place; val __narg0 = <first written>; …; place.m(<in declaration order>) }`.
    ///
    /// The receiver place is borrowed first when it indexes, which runs its bounds checks
    /// ahead of the arguments as the positional call does; the borrow ends with its
    /// statement. A place that only names fields resolves to an address, so when it is
    /// read is not observable. Inert arguments stay in the call.
    fn hoisted(&self, object: &Expr, matched: &Matched) -> Expr {
        let mut stmts = Vec::with_capacity(self.args.len() + 2);
        if indexes(object) {
            stmts.push(Stmt::Expr(Expr::Reference {
                operand: Box::new(object.clone()),
                mutable: false,
                span: object.span(),
            }));
        }
        let mut bound: Vec<Expr> = Vec::with_capacity(self.args.len());
        for (source, arg) in self.args.iter().enumerate() {
            if is_inert(arg) {
                bound.push(arg.clone());
                continue;
            }
            let name = Identifier {
                name: format!("{ARG_PREFIX}{source}"),
                span: arg.span(),
            };
            stmts.push(Stmt::VarDecl {
                name: name.clone(),
                ty: None,
                init: Some(arg.clone()),
                mutable: false,
                span: arg.span(),
            });
            bound.push(Expr::Identifier(name));
        }
        let ordered = matched.order.iter().map(|&i| bound[i].clone()).collect();
        stmts.push(Stmt::Expr(self.positional(self.func.clone(), ordered)));
        Expr::Block {
            stmts,
            span: self.span,
        }
    }
}

/// Whether binding `args` in `order` would evaluate two effect-carrying arguments in an
/// order the program can tell apart from the one it wrote: reading the source indices in
/// declaration order and finding a descent means two arguments swapped places.
fn reorders_effects(order: &[usize], args: &[Expr]) -> bool {
    let observable: Vec<usize> = order
        .iter()
        .copied()
        .filter(|&i| args.get(i).is_some_and(|arg| !is_inert(arg)))
        .collect();
    observable.windows(2).any(|pair| pair[0] > pair[1])
}

/// Whether an argument can neither cause an effect nor observe one. A literal and a path
/// are self-contained; a plain variable read is not, since another argument's `&mut`
/// borrow can change it.
fn is_inert(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(_, _) | Expr::Path { .. } => true,
        Expr::Paren(inner, _) => is_inert(inner),
        Expr::Cast { expr, .. } => is_inert(expr),
        _ => false,
    }
}

/// Whether an expression denotes a place (a variable, or a projection out of one) rather
/// than a computed value.
fn is_place(expr: &Expr) -> bool {
    match expr {
        Expr::Identifier(_) => true,
        Expr::Paren(inner, _) => is_place(inner),
        Expr::FieldAccess { object, .. }
        | Expr::TupleIndex { object, .. }
        | Expr::Index { object, .. } => is_place(object),
        Expr::Deref { operand, .. } => is_place(operand),
        _ => false,
    }
}

/// A place whose every index is a literal or a variable read: evaluating it computes
/// nothing but its bounds checks.
fn is_pure_place(expr: &Expr) -> bool {
    match expr {
        Expr::Identifier(_) => true,
        Expr::Paren(inner, _) => is_pure_place(inner),
        Expr::FieldAccess { object, .. } | Expr::TupleIndex { object, .. } => is_pure_place(object),
        Expr::Index { object, index, .. } => {
            is_pure_place(object)
                && (is_inert(index) || matches!(index.as_ref(), Expr::Identifier(_)))
        }
        Expr::Deref { operand, .. } => is_pure_place(operand),
        _ => false,
    }
}

/// Whether a place indexes, and so carries a bounds check.
fn indexes(expr: &Expr) -> bool {
    match expr {
        Expr::Index { .. } => true,
        Expr::Paren(inner, _) => indexes(inner),
        Expr::FieldAccess { object, .. } | Expr::TupleIndex { object, .. } => indexes(object),
        Expr::Deref { operand, .. } => indexes(operand),
        _ => false,
    }
}

/// Bind each index a receiver place computes to a temporary, in the order the place
/// evaluates them, and index through the temporary instead.
fn hoist_indices(place: &mut Expr, stmts: &mut Vec<Stmt>) {
    match place {
        Expr::Paren(inner, _) => hoist_indices(inner, stmts),
        Expr::FieldAccess { object, .. } | Expr::TupleIndex { object, .. } => {
            hoist_indices(object, stmts);
        }
        Expr::Deref { operand, .. } => hoist_indices(operand, stmts),
        Expr::Index { object, index, .. } => {
            hoist_indices(object, stmts);
            if is_inert(index) || matches!(index.as_ref(), Expr::Identifier(_)) {
                return;
            }
            let span = index.span();
            let name = Identifier {
                name: format!("{INDEX_PREFIX}{}", stmts.len()),
                span,
            };
            let init = std::mem::replace(index.as_mut(), Expr::Identifier(name.clone()));
            stmts.push(Stmt::VarDecl {
                ty: None,
                init: Some(init),
                mutable: false,
                span,
                name,
            });
        }
        _ => {}
    }
}
