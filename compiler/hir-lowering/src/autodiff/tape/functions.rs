//! The functions, types and impls a tape reaches, by name, and what a call to one lands on.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use neuro_hir::{
    HirCapture, HirClosure, HirEnum, HirExprKind, HirFunction, HirImpl, HirItem, HirMethod,
    HirParam, HirSelfParam, HirStmt, HirStruct, HirType,
};

use crate::autodiff::callee::Calls;
use crate::autodiff::regions::Regions;
use crate::autodiff::{METHOD_SEPARATOR, Marks, RECEIVER};

use super::DROP_TRAIT;
use super::positions::is_scalar;

/// Every lowered function, method and lifted closure of the program by name: what a call
/// reaches.
pub(in crate::autodiff) struct Functions<'f> {
    named: HashMap<&'f str, &'f HirFunction>,
    closures: HashMap<&'f str, &'f HirClosure>,
    /// Each method and associated function by its `Type__name` key, with its parameters as
    /// a call passes them: the receiver first, as a parameter named `self`.
    methods: HashMap<String, (Vec<HirParam>, &'f HirMethod)>,
    /// Every struct by name, which a by-value copy walks.
    pub(in crate::autodiff) structs: HashMap<&'f str, &'f HirStruct>,
    /// Every enum by name, which a by-value copy and a pattern read.
    pub(super) enums: HashMap<&'f str, &'f HirEnum>,
    /// The types with a `Drop` impl, which no copy the derivative makes may duplicate.
    pub(in crate::autodiff) dropped: HashSet<&'f str>,
    /// The `@no_grad` functions, which a call runs as written, and the `@checkpoint` ones,
    /// whose body the reverse pass runs again.
    pub(in crate::autodiff) marks: &'f Marks,
    /// Whether some `@no_grad` function returns a borrow.
    pub(in crate::autodiff) lends: bool,
    /// The callee derivatives the tapes asked for, generated once each.
    pub(in crate::autodiff) calls: RefCell<Calls>,
}

impl<'f> Functions<'f> {
    pub(in crate::autodiff) fn of(items: &'f [HirItem], marks: &'f Marks, calls: Calls) -> Self {
        let mut functions = Functions {
            named: HashMap::new(),
            closures: HashMap::new(),
            methods: HashMap::new(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            dropped: HashSet::new(),
            marks,
            lends: false,
            calls: RefCell::new(calls),
        };
        for item in items {
            match item {
                HirItem::Function(function) => {
                    let _ = functions.named.insert(function.name.as_str(), function);
                }
                HirItem::Closure(closure) => {
                    let _ = functions.closures.insert(closure.name.as_str(), closure);
                }
                HirItem::Struct(declared) => {
                    let _ = functions.structs.insert(declared.name.as_str(), declared);
                }
                HirItem::Enum(declared) => {
                    let _ = functions.enums.insert(declared.name.as_str(), declared);
                }
                HirItem::Impl(block) => functions.add_impl(block),
                _ => {}
            }
        }
        functions.lends = marks.no_grad.iter().any(|name| {
            let function = functions.named.get(name.as_str()).map(|f| &f.return_type);
            let method = functions.methods.get(name).map(|(_, m)| &m.return_type);
            matches!(function.or(method), Some(HirType::Reference { .. }))
        });
        functions
    }

    fn add_impl(&mut self, block: &'f HirImpl) {
        if block.trait_name.as_deref() == Some(DROP_TRAIT) {
            let _ = self.dropped.insert(block.type_name.as_str());
        }
        for method in &block.methods {
            let mut params = Vec::with_capacity(method.params.len() + 1);
            let receiver = match method.self_param {
                Some(HirSelfParam::Ref) => Some(reference(&block.self_type, false)),
                Some(HirSelfParam::RefMut) => Some(reference(&block.self_type, true)),
                Some(HirSelfParam::Owned) => Some(block.self_type.clone()),
                None => None,
            };
            if let Some(ty) = receiver {
                params.push(HirParam {
                    name: RECEIVER.to_string(),
                    ty,
                    span: method.span,
                });
            }
            params.extend(method.params.iter().cloned());
            let key = format!("{}{METHOD_SEPARATOR}{}", block.type_name, method.name);
            let _ = self.methods.insert(key, (params, method));
        }
    }

    /// Whether a value of `ty` owns something, so reading it out of a place moves it.
    pub(super) fn owns(&self, ty: &HirType) -> bool {
        match ty {
            HirType::Struct(name) => {
                self.dropped.contains(name.as_str())
                    || self
                        .structs
                        .get(name.as_str())
                        .is_none_or(|declared| declared.fields.iter().any(|f| self.owns(&f.ty)))
            }
            HirType::Enum(name) => {
                self.dropped.contains(name.as_str())
                    || self.enums.get(name.as_str()).is_none_or(|declared| {
                        let mut fields = declared.variants.iter().flat_map(|v| &v.fields);
                        fields.any(|field| self.owns(&field.ty))
                    })
            }
            HirType::Tuple(elements) => elements.iter().any(|element| self.owns(element)),
            HirType::Array { element, .. } => self.owns(element),
            HirType::Newtype { inner, .. } => self.owns(inner),
            HirType::Reference { mutable, .. } => *mutable,
            _ => !is_scalar(ty),
        }
    }

    /// The generated functions adding into a part of a tensor.
    pub(in crate::autodiff) fn regions(&self) -> Regions {
        self.calls.borrow().regions.clone()
    }

    pub(in crate::autodiff) fn function(&self, name: &str) -> Option<&'f HirFunction> {
        self.named.get(name).copied()
    }

    /// The function a capture-free closure only forwards its parameters to, as a function
    /// named as a value lowers (`apply(square, x)`), so every site passing it shares the
    /// function's own derivative instead of one per lifted closure.
    pub(in crate::autodiff) fn forwarded(&self, name: &str) -> Option<String> {
        let closure = self.closures.get(name)?;
        let [HirStmt::Expr(body)] = closure.body.as_slice() else {
            return None;
        };
        let HirExprKind::Call { callee, args } = &body.kind else {
            return None;
        };
        let HirExprKind::Variable(target) = &callee.kind else {
            return None;
        };
        let forwards = closure.captures.is_empty()
            && args.len() == closure.params.len()
            && args.iter().zip(&closure.params).all(|(arg, param)| {
                arg.ty == param.ty
                    && matches!(&arg.kind, HirExprKind::Variable(read) if *read == param.name)
            });
        (forwards && self.function(target).is_some()).then(|| target.clone())
    }

    pub(in crate::autodiff) fn callee(&'f self, name: &str) -> Option<Callee<'f>> {
        if let Some((key, (params, method))) = self.methods.get_key_value(name) {
            return Some(Callee {
                name: key,
                captures: &[],
                params,
                return_type: &method.return_type,
                body: &method.body,
            });
        }
        if let Some(function) = self.function(name) {
            return Some(Callee {
                name: &function.name,
                captures: &[],
                params: visible_params(function),
                return_type: &function.return_type,
                body: &function.body,
            });
        }
        let closure = self.closures.get(name)?;
        Some(Callee {
            name: &closure.name,
            captures: &closure.captures,
            params: &closure.params,
            return_type: &closure.return_type,
            body: &closure.body,
        })
    }
}

fn reference(ty: &HirType, mutable: bool) -> HirType {
    HirType::Reference {
        inner: Box::new(ty.clone()),
        mutable,
    }
}

/// `function`'s parameters a call writes: a `@track_caller` function's hidden location is
/// left out, so an inlined body's panics name the line they are written on.
pub(in crate::autodiff) fn visible_params(function: &HirFunction) -> &[neuro_hir::HirParam] {
    match function.params.split_last() {
        Some((last, visible)) if last.name == neuro_hir::CALLER_LOCATION_PARAM => visible,
        _ => &function.params,
    }
}

/// What a call reads of a function or a closure: a closure's captures are parameters
/// bound where the closure was written rather than where it is called.
pub(in crate::autodiff) struct Callee<'f> {
    pub(in crate::autodiff) name: &'f str,
    pub(in crate::autodiff) captures: &'f [HirCapture],
    pub(in crate::autodiff) params: &'f [HirParam],
    pub(in crate::autodiff) return_type: &'f HirType,
    pub(in crate::autodiff) body: &'f [HirStmt],
}
