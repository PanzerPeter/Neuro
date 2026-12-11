// The call-site naming rules every declaration in the program imposes.

use std::collections::HashMap;

use ast_types::{GenericArg, GenericParam, ImplDef, Item, Parameter, Type};

/// The label `Tensor::concat` / `Tensor::stack` take their axis under.
const AXIS_LABEL: &str = "axis";

/// The run-time extents of a tensor constructor's open axes: `zeros(dims: [n])`.
const DIMS_LABEL: &str = "dims";

/// One optionally-named builtin parameter.
fn optional(label: &str) -> ParamBinding {
    ParamBinding {
        name: Some(label.to_string()),
        internal: label.to_string(),
        required: false,
        ty: None,
    }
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
                })
                .collect(),
        }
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

/// Every call-site naming rule the program declares for a callee a call names: a free
/// function, or an associated function by its type's path.
#[derive(Debug, Default)]
pub(crate) struct SignatureTable {
    functions: HashMap<String, Signature>,
    assoc: HashMap<(String, String), Signature>,
}

impl SignatureTable {
    pub(crate) fn build(items: &[Item]) -> Self {
        let mut table = SignatureTable::default();
        table.seed_builtins();
        // A program's own declarations are collected second so one that declares its
        // own `Tensor` overwrites the builtin entry rather than fighting it.
        table.collect(items);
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
            })
            .chain(labels.into_iter().map(optional))
            .chain(std::iter::once(optional(DIMS_LABEL)))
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
                    params: vec![optional(DIMS_LABEL)],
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
                        },
                        optional(AXIS_LABEL),
                    ],
                },
            );
        }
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
                // Inline blocks are lifted into the flat item list before this pass runs;
                // descending anyway keeps the table correct for any caller that has not.
                Item::Module(def) => self.collect(&def.items),
                _ => {}
            }
        }
    }

    fn collect_impl(&mut self, def: &ImplDef) {
        for method in &def.methods {
            if method.self_param.is_none() {
                let sig = Signature::from_params(&method.params, &def.generics);
                self.assoc
                    .insert((def.type_name.name.clone(), method.name.name.clone()), sig);
            }
        }
    }

    pub(crate) fn function(&self, name: &str) -> Option<&Signature> {
        self.functions.get(name)
    }

    pub(crate) fn assoc_function(&self, type_name: &str, member: &str) -> Option<&Signature> {
        self.assoc.get(&(type_name.to_string(), member.to_string()))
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
