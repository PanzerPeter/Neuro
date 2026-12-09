// The call-site naming rules every declaration in the program imposes.

use std::collections::HashMap;

use ast_types::{
    Expr, GenericArg, GenericParam, ImplDef, Item, PRELUDE_MODULE, Parameter, TraitDef, Type,
};
use shared_types::{Literal, Span};

/// The label `.sum` / `.mean` / `.max` / `.min` take their reduction axis under, and
/// `.sort` / `.argsort` / `.topk` their sorted axis.
const AXIS_LABEL: &str = "axis";

/// The run-time extents of a tensor constructor's open axes: `zeros(dims: [n])`.
const DIMS_LABEL: &str = "dims";

/// The label `.sort` / `.argsort` take their direction under.
const DESCENDING_LABEL: &str = "descending";

/// The label a reduction along an axis keeps that axis at extent 1 under.
const KEEP_LABEL: &str = "keep";

/// The label `.split_at` takes the position it splits at under.
const AT_LABEL: &str = "at";

/// The label `.topk` takes its selection width under.
const K_LABEL: &str = "k";

/// One optionally-named builtin parameter, with the expression bound when a call leaves
/// it out.
fn optional(label: &str, default: Option<Expr>) -> ParamBinding {
    ParamBinding {
        name: Some(label.to_string()),
        internal: label.to_string(),
        required: false,
        ty: None,
        default,
    }
}

/// The default `axis:` of the order-based selections: `-1`, the last axis, which is how
/// the specification spells "along the row".
fn last_axis() -> Expr {
    let span = Span::new(0, 0);
    Expr::Unary {
        op: ast_types::UnaryOp::Negate,
        operand: Box::new(Expr::Literal(Literal::Integer(1, None), span)),
        span,
    }
}

/// The default `false` of `.sort` / `.argsort`'s `descending:` (ascending order) and of a
/// reduction's `keep:` (the reduced axis is dropped).
fn literal_false() -> Expr {
    Expr::Literal(Literal::Boolean(false), Span::new(0, 0))
}

/// What one parameter accepts at a call site.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParamBinding {
    /// The name a caller may write, or `None` when the `_` label suppresses it.
    pub(crate) name: Option<String>,
    /// The parameter's own name, kept even when no caller may write it: a `_`-labelled
    /// parameter is exactly the one a caller is most likely to try to name, and saying
    /// so beats "no parameter named that".
    pub(crate) internal: String,
    /// Whether omitting that name is an error (the `external internal:` form).
    pub(crate) required: bool,
    /// The parameter's declared type, when restating it at a call site is meaningful:
    /// see [`annotatable_type`]. It annotates a temporary the hoisting rewrite binds an
    /// argument to, so the argument is still typed by its parameter rather than by
    /// itself. `None` leaves the temporary to inference, which is always sound.
    pub(crate) ty: Option<Type>,
    /// The expression bound when a call omits this parameter, for the compiler-known
    /// methods whose specification gives one. A declared function has none: the language
    /// has no default-argument syntax, so only the builtins seeded below carry these.
    pub(crate) default: Option<Expr>,
}

/// A callee's parameters in declaration order: the order arguments are bound into.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Signature {
    pub(crate) params: Vec<ParamBinding>,
}

impl Signature {
    fn from_params(params: &[Parameter], generics: &[GenericParam]) -> Self {
        Signature {
            params: params
                .iter()
                .map(|p| ParamBinding {
                    name: p.label.call_site_name(&p.name).map(str::to_string),
                    internal: p.name.name.clone(),
                    required: p.label.is_required(),
                    ty: annotatable_type(&p.ty, generics),
                    default: None,
                })
                .collect(),
        }
    }

    /// The same signature with every parameter type dropped.
    ///
    /// A method is matched by name across every `impl` and `trait` declaring it, and two
    /// declarations that agree on their parameter *names* need not agree on their types.
    /// Keeping the types would either make such a pair disagree (rejecting a named
    /// argument that binds correctly today) or annotate a temporary with the wrong
    /// type, so a method signature carries none.
    fn without_types(mut self) -> Self {
        for param in &mut self.params {
            param.ty = None;
        }
        self
    }

    /// Whether any parameter must be named, which is what forces an all-positional
    /// call to be checked rather than passed through untouched.
    pub(crate) fn has_required_label(&self) -> bool {
        self.params.iter().any(|p| p.required)
    }

    /// The declaration index of the parameter a caller names `label`.
    pub(crate) fn position_of(&self, label: &str) -> Option<usize> {
        self.params
            .iter()
            .position(|p| p.name.as_deref() == Some(label))
    }

    /// Whether any parameter can be left out of a labelled call and filled in from its
    /// specified default, which is what lets a builtin be called with one of its two
    /// labels rather than both.
    pub(crate) fn has_defaults(&self) -> bool {
        self.params.iter().any(|p| p.default.is_some()) || self.omittable(self.params.len())
    }

    /// Whether the parameter at `index` may be left out with no value in its place: a
    /// constructor's trailing `dims:`, which a shape with no open axis takes nothing for.
    /// `index` past the end asks about the last parameter.
    pub(crate) fn omittable(&self, index: usize) -> bool {
        let last = self.params.len().saturating_sub(1);
        index.min(last) == last
            && self
                .params
                .last()
                .is_some_and(|p| p.name.as_deref() == Some(DIMS_LABEL))
    }

    /// Whether `label` names a parameter whose `_` label makes it positional-only.
    pub(crate) fn is_suppressed(&self, label: &str) -> bool {
        self.params
            .iter()
            .any(|p| p.name.is_none() && p.internal == label)
    }
}

/// What is known about an instance method reached by name alone.
///
/// A receiver's type is not available before type checking, so a method call is matched
/// on the method name across every `impl` and `trait` in the program. That is exact
/// while one set of parameter names answers to the name, and deliberately gives up
/// otherwise rather than guessing at a receiver.
#[derive(Debug, Clone, PartialEq)]
enum MethodEntry {
    Agreed(Signature),
    Conflicting,
    /// The program's methods agree on the name and a prelude method disagrees with them. A
    /// labelled call binds against the program's names, which displace the prelude's as a
    /// program declaration does; a positional call is left alone, since it may be the
    /// prelude method's.
    OverPrelude(Signature),
}

/// Every call-site naming rule the program declares, indexed the three ways a call can
/// name its callee.
#[derive(Debug, Default)]
pub(crate) struct SignatureTable {
    functions: HashMap<String, Signature>,
    assoc: HashMap<(String, String), Signature>,
    methods: HashMap<String, MethodEntry>,
    /// The prelude's instance methods, recorded after the program's own: the prelude
    /// declares `step` on its ranges, and a program's `step(add:, times:)` keeps its labels.
    prelude_methods: Vec<(String, Signature)>,
}

/// What a lookup found for a call site.
pub(crate) enum Lookup<'a> {
    /// The callee's parameters are known.
    Known(&'a Signature),
    /// Nothing in the program declares parameter names under this callee: a closure,
    /// a builtin, an enum variant, a newtype constructor.
    Unknown,
    /// Several methods answer to the name with different parameter names.
    Ambiguous,
    /// The program's own parameter names, binding a labelled call only.
    LabelsOnly(&'a Signature),
}

impl SignatureTable {
    pub(crate) fn build(items: &[Item]) -> Self {
        let mut table = SignatureTable::default();
        table.seed_builtins();
        // A program's own declarations are collected second so one that declares its
        // own `Tensor` overwrites the builtin entry rather than fighting it.
        table.collect(items);
        let taken: Vec<String> = table.methods.keys().cloned().collect();
        for (name, sig) in std::mem::take(&mut table.prelude_methods) {
            if !taken.contains(&name) {
                table.record_method(&name, sig);
            } else if let Some(MethodEntry::Agreed(own)) = table.methods.get(&name)
                && *own != sig
            {
                let own = own.clone();
                table.methods.insert(name, MethodEntry::OverPrelude(own));
            }
        }
        table
    }

    /// Record the parameter names of the builtin associated functions a caller may name.
    ///
    /// `Tensor::random_normal(rng, mean:, std:)` and `random_uniform(rng, low:, high:)` are
    /// spelled with their labels in the specification, and the constructors are
    /// compiler-known rather than declared in the prelude, so there is no `Item` for
    /// `collect` to read them off. The generator comes first and takes no label.
    fn seed_builtins(&mut self) {
        for (constructor, labels) in [
            ("random_normal", ["mean", "std"]),
            ("random_uniform", ["low", "high"]),
        ] {
            let params = std::iter::once(ParamBinding {
                name: None,
                internal: "rng".to_string(),
                required: false,
                ty: None,
                default: None,
            })
            .chain(labels.into_iter().map(|name| ParamBinding {
                name: Some(name.to_string()),
                internal: name.to_string(),
                required: false,
                ty: None,
                default: None,
            }))
            .chain(std::iter::once(optional(DIMS_LABEL, None)))
            .collect();
            self.assoc.insert(
                ("Tensor".to_string(), constructor.to_string()),
                Signature { params },
            );
        }
        // A constructor whose shape leaves axes open takes their run-time extents under
        // `dims:`, and a static one takes nothing, so the label is optional.
        for constructor in ["zeros", "ones", "identity"] {
            self.assoc.insert(
                ("Tensor".to_string(), constructor.to_string()),
                Signature {
                    params: vec![optional(DIMS_LABEL, None)],
                },
            );
        }
        // `Tensor::concat([a, b], axis: 0)` and `Tensor::stack(...)` take their parts
        // positionally and the axis under its label.
        for join in ["concat", "stack"] {
            self.assoc.insert(
                ("Tensor".to_string(), join.to_string()),
                Signature {
                    params: vec![
                        ParamBinding {
                            name: None,
                            internal: "parts".to_string(),
                            required: false,
                            ty: None,
                            default: None,
                        },
                        optional(AXIS_LABEL, None),
                    ],
                },
            );
        }
        // `tensor.flatten(dims: [...])` is compiler-known too, and is the one builtin
        // *method* spelled with a label. It goes through `record_method` rather than a
        // direct insert so a program declaring its own `flatten` with different
        // parameter names is reported as the ambiguity it is, instead of silently
        // binding against this entry.
        self.record_method(
            "flatten",
            Signature {
                params: vec![ParamBinding {
                    name: Some("dims".to_string()),
                    internal: "dims".to_string(),
                    required: false,
                    ty: None,
                    default: None,
                }],
            },
        );
        // The four tensor reductions take their axis under a label in the
        // specification (`matrix.sum(axis: 1)`), and are compiler-known for the same
        // reason `flatten` is. `keep:` defaults to `false`; `axis:` has no default, so a
        // `keep:` written without it is reported as the missing `axis:` it is.
        for reduction in ["sum", "mean", "max", "min"] {
            self.record_method(
                reduction,
                Signature {
                    params: vec![
                        optional(AXIS_LABEL, None),
                        optional(KEEP_LABEL, Some(literal_false())),
                    ],
                },
            );
        }
        // `.argmax` / `.argmin` take only an axis, which the type checker requires.
        for position in ["argmax", "argmin"] {
            self.record_method(
                position,
                Signature {
                    params: vec![optional(AXIS_LABEL, None)],
                },
            );
        }
        // `.gather(ids, axis: 0)`: the index tensor positionally, the axis under its label,
        // along the leading axis when the call names none.
        self.record_method(
            "gather",
            Signature {
                params: vec![
                    ParamBinding {
                        name: None,
                        internal: "ids".to_string(),
                        required: false,
                        ty: None,
                        default: None,
                    },
                    optional(
                        AXIS_LABEL,
                        Some(Expr::Literal(Literal::Integer(0, None), Span::new(0, 0))),
                    ),
                ],
            },
        );
        // `.split_at(axis:, at:)`: both are constants the type checker requires.
        self.record_method(
            "split_at",
            Signature {
                params: vec![optional(AXIS_LABEL, None), optional(AT_LABEL, None)],
            },
        );
        // The order-based selections take two labels each, and the specification spells
        // calls that give only one of them (`.argsort(axis: -1)`, `.topk(k: 5)`). The
        // omitted one is filled from the default recorded here, so the type checker only
        // ever sees the complete argument list in declaration order and never has to
        // rediscover which label was written.
        for selection in ["sort", "argsort"] {
            self.record_method(
                selection,
                Signature {
                    params: vec![
                        optional(AXIS_LABEL, Some(last_axis())),
                        optional(DESCENDING_LABEL, Some(literal_false())),
                    ],
                },
            );
        }
        self.record_method(
            "topk",
            Signature {
                params: vec![
                    ParamBinding {
                        name: Some(K_LABEL.to_string()),
                        internal: K_LABEL.to_string(),
                        required: true,
                        ty: None,
                        default: None,
                    },
                    optional(AXIS_LABEL, Some(last_axis())),
                ],
            },
        );
    }

    fn collect(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Function(def) => {
                    self.functions.insert(
                        def.name.name.clone(),
                        Signature::from_params(&def.params, &def.generics),
                    );
                }
                Item::Impl(def) => self.collect_impl(def),
                Item::Trait(def) => self.collect_trait(def),
                // Inline blocks are lifted into the flat item list before this pass runs;
                // descending anyway keeps the table correct for any caller that has not.
                Item::Module(def) => self.collect(&def.items),
                _ => {}
            }
        }
    }

    fn collect_impl(&mut self, def: &ImplDef) {
        for method in &def.methods {
            let sig = Signature::from_params(&method.params, &def.generics);
            match method.self_param {
                None => {
                    self.assoc
                        .insert((def.type_name.name.clone(), method.name.name.clone()), sig);
                }
                Some(_) if def.module == PRELUDE_MODULE => self
                    .prelude_methods
                    .push((method.name.name.clone(), sig.without_types())),
                Some(_) => self.record_method(&method.name.name, sig.without_types()),
            }
        }
    }

    fn collect_trait(&mut self, def: &TraitDef) {
        for method in &def.methods {
            if method.self_param.is_some() {
                self.record_method(
                    &method.name.name,
                    Signature::from_params(&method.params, &[]).without_types(),
                );
            }
        }
    }

    fn record_method(&mut self, name: &str, sig: Signature) {
        match self.methods.get(name) {
            None => {
                self.methods
                    .insert(name.to_string(), MethodEntry::Agreed(sig));
            }
            Some(MethodEntry::Agreed(existing)) if *existing == sig => {}
            Some(_) => {
                self.methods
                    .insert(name.to_string(), MethodEntry::Conflicting);
            }
        }
    }

    pub(crate) fn function(&self, name: &str) -> Lookup<'_> {
        match self.functions.get(name) {
            Some(sig) => Lookup::Known(sig),
            None => Lookup::Unknown,
        }
    }

    pub(crate) fn assoc_function(&self, type_name: &str, member: &str) -> Lookup<'_> {
        match self.assoc.get(&(type_name.to_string(), member.to_string())) {
            Some(sig) => Lookup::Known(sig),
            None => Lookup::Unknown,
        }
    }

    pub(crate) fn method(&self, name: &str) -> Lookup<'_> {
        match self.methods.get(name) {
            Some(MethodEntry::Agreed(sig)) => Lookup::Known(sig),
            Some(MethodEntry::Conflicting) => Lookup::Ambiguous,
            Some(MethodEntry::OverPrelude(sig)) => Lookup::LabelsOnly(sig),
            None => Lookup::Unknown,
        }
    }
}

/// A parameter's declared type, or `None` when restating it at a call site would not mean
/// the same thing there.
///
/// A type parameter of the callee (`T`), `Self`, and an `impl Trait` bound all name
/// something that exists only inside the declaration. A `dyn Trait` and a function type
/// are dropped too: an argument reaches them through a coercion the argument position
/// applies and a binding does not.
fn annotatable_type(ty: &Type, generics: &[GenericParam]) -> Option<Type> {
    is_annotatable(ty, generics).then(|| ty.clone())
}

fn is_annotatable(ty: &Type, generics: &[GenericParam]) -> bool {
    match ty {
        Type::Named(name) => names_a_concrete_type(&name.name, generics),
        Type::Reference { inner, .. } => is_annotatable(inner, generics),
        Type::Array { element, size, .. } => {
            is_annotatable(element, generics)
                && match size {
                    ast_types::ArraySize::Literal(_) => true,
                    ast_types::ArraySize::Const(name) => {
                        names_a_concrete_type(&name.name, generics)
                    }
                }
        }
        // `&[T]` is reachable at a call site only through the unsizing coercion an
        // argument position applies, which a `val` annotation does not: the same reason
        // `dyn Trait` is dropped below.
        Type::Slice { .. } => false,
        Type::Tuple { elements, .. } => elements.iter().all(|e| is_annotatable(e, generics)),
        Type::Generic { name, args, .. } => {
            names_a_concrete_type(&name.name, generics)
                && args.iter().all(|arg| match arg {
                    GenericArg::Type(ty) => is_annotatable(ty, generics),
                    GenericArg::Const { .. } => true,
                    GenericArg::Shape { dims, .. } => dims
                        .iter()
                        .all(|dim| matches!(dim.extent, ast_types::TensorExtent::Literal(_))),
                })
        }
        // A statically shaped tensor is fully nameable at a call site: its extents are
        // literals, so restating the annotation there means the same type. A shape
        // parameter's extent is not: it names one of the callee's own parameters, so it
        // is dropped for the same reason a `T` is.
        Type::Tensor {
            element_type,
            shape,
            ..
        } => {
            is_annotatable(element_type, generics)
                && shape
                    .iter()
                    .all(|dim| matches!(dim.extent, ast_types::TensorExtent::Literal(_)))
        }
        Type::ImplTrait { .. } | Type::DynTrait { .. } | Type::Function { .. } => false,
    }
}

/// Whether `name` denotes a type the call site can name too, rather than one of the
/// callee's own type parameters or its `Self`.
fn names_a_concrete_type(name: &str, generics: &[GenericParam]) -> bool {
    name != "Self" && !generics.iter().any(|g| g.name.name == name)
}
