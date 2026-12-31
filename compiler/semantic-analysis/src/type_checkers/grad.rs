// `@grad` signature rules.
//
// A `@grad` function lowers to a pure derivative sibling, `__f__rev`, returning what
// `grad(f(args))` yields: the result and its gradient, one value per differentiated
// parameter. What that is follows from the signature alone (`grad_types.rs`), so the
// signature is what is checked here; which operations the body may use is the transform's
// own rule set, and the transform reports a construct it cannot differentiate itself.
//
// `order: 2` asks for second derivatives as well, `order: 1` is the default spelled out, and
// there is no other.
//
// `wrt: [...]` picks what is differentiated: a parameter by name, or a tensor reached from
// a method's receiver through exported fields and literal array positions, `self.encoder.w`
// or `self.heads[1]`. Without it every float scalar and float tensor parameter is
// differentiated and a method's receiver is a constant. The derivative reads its inputs
// after the forward computation, so nothing is taken `&mut`.

use ast_types::{
    Attribute, AttributeNamedArg, Expr, FunctionDef, ImplDef, Item, MethodDef, Parameter, SelfParam,
};
use shared_types::{Literal, Span};

use crate::errors::TypeError;
use crate::types::{ArrayLen, Type};

use super::TypeChecker;
use super::grad_types;

/// The attribute that asks for a derivative.
pub(super) const GRAD_ATTRIBUTE: &str = "grad";

/// The attribute declaring a function a constant to every derivative that calls it.
const NO_GRAD_ATTRIBUTE: &str = "no_grad";

/// The attribute trading a derivative's memory for one more run of the function's body.
const CHECKPOINT_ATTRIBUTE: &str = "checkpoint";

/// The attributes whose functions no derivative goes through.
const WITHOUT_DERIVATIVE: [&str; 4] = [NO_GRAD_ATTRIBUTE, "gpu", "kernel", "test"];

/// The argument selecting what is differentiated.
pub(super) const WRT_LABEL: &str = "wrt";

/// The argument selecting how many derivatives `grad` returns.
pub(super) const ORDER_LABEL: &str = "order";

/// The orders `grad` returns: the gradient alone, or the Hessian with it.
const FIRST_ORDER: i128 = 1;
pub(super) const SECOND_ORDER: i128 = 2;

/// The receiver's name, the root of every field path a method's `wrt:` may list.
pub(super) const RECEIVER: &str = "self";

/// What a `@grad` signature differentiates, by the name of each gradient.
type Gradients = Vec<String>;

/// The receiver a method's `wrt:` paths start from.
struct Receiver<'a> {
    type_name: &'a str,
}

pub(super) fn grad_attribute(attributes: &[Attribute]) -> Option<&Attribute> {
    attributes
        .iter()
        .find(|attr| attr.name.name == GRAD_ATTRIBUTE)
}

fn checkpoint_attribute(attributes: &[Attribute]) -> Option<&Attribute> {
    attributes
        .iter()
        .find(|attr| attr.name.name == CHECKPOINT_ATTRIBUTE)
}

/// Whether `ty` is the number a differentiated function returns: a float scalar or a rank-0
/// float tensor. The reverse pass seeds with `1.0` at that type, which is why no seed
/// parameter exists.
fn is_scalar_loss(ty: &Type) -> bool {
    match ty {
        Type::Tensor { element, shape } => element.is_float() && shape.is_empty(),
        ty => ty.is_float(),
    }
}

/// What a signature rule reports against: the name a diagnostic spells, where it points,
/// and the declared parameters, the receiver excluded.
struct SignatureSite<'a> {
    name: &'a str,
    name_span: Span,
    return_span: Option<Span>,
    params: &'a [Parameter],
    generic: bool,
}

/// Why a value of type `ty` cannot be differentiated, or `None` when it can.
///
/// A shape parameter is an extent every instance fixes, so a generic function's template
/// may name one; only a dynamic `?` axis has no static shape to give a gradient buffer.
fn differentiation_problem(ty: &Type, generic: bool) -> Option<&'static str> {
    let Type::Tensor { element, shape } = ty else {
        return (!ty.is_float())
            .then_some("; only an `f32` or `f64` scalar or tensor has a derivative");
    };
    if !element.is_float() {
        return Some(
            ", which has an element type other than `f32` or `f64`, the two that have a derivative",
        );
    }
    if shape.iter().any(|axis| match axis.extent {
        ArrayLen::Fixed(_) => false,
        ArrayLen::Param(_) | ArrayLen::Splice(_) => !generic,
        _ => true,
    }) {
        return Some(
            ", which has an extent that is not a literal; a gradient buffer is shaped like its parameter and needs a static shape",
        );
    }
    None
}

impl TypeChecker {
    /// Check every `@grad` annotation against the forms the derivative transform accepts.
    ///
    /// Runs after signature registration, so a function's parameter and return types are
    /// already resolved and every generated name can be tested against the whole program.
    pub(crate) fn check_grad_attributes(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Function(func) => {
                    self.check_no_grad(&func.attributes);
                    self.check_checkpoint(&func.attributes);
                    self.check_grad_function(func);
                }
                Item::Impl(def) => {
                    for method in &def.methods {
                        self.check_no_grad(&method.attributes);
                        self.check_checkpoint(&method.attributes);
                        self.check_grad_method(def, method);
                    }
                }
                Item::Struct(def) => {
                    if let Some(attr) = checkpoint_attribute(&def.attributes) {
                        self.checkpoint_error("marks a function, not a struct".to_string(), attr);
                    }
                }
                _ => {}
            }
        }
    }

    /// `@no_grad` is bare and annotates a function or a method, never one that is `@grad` too:
    /// it is either differentiated or a constant to every derivative that calls it.
    fn check_no_grad(&mut self, attributes: &[Attribute]) {
        let Some(attr) = attributes
            .iter()
            .find(|attr| attr.name.name == NO_GRAD_ATTRIBUTE)
        else {
            return;
        };
        let problem = if !attr.args.is_empty() || !attr.named.is_empty() {
            "takes no arguments"
        } else if grad_attribute(attributes).is_some() {
            "cannot share a function with `@grad`: a function is either differentiated or a constant to every derivative that calls it"
        } else {
            return;
        };
        self.record_error(TypeError::NoGradForm {
            problem: problem.to_string(),
            span: attr.span,
        });
    }

    /// `@checkpoint` is bare and annotates a function or a method that has a derivative.
    fn check_checkpoint(&mut self, attributes: &[Attribute]) {
        let Some(attr) = checkpoint_attribute(attributes) else {
            return;
        };
        if !attr.args.is_empty() || !attr.named.is_empty() {
            self.checkpoint_error("takes no arguments".to_string(), attr);
        }
        for other in attributes
            .iter()
            .filter(|other| WITHOUT_DERIVATIVE.contains(&other.name.name.as_str()))
        {
            let problem = format!(
                "cannot share a function with `@{}`, which no derivative goes through",
                other.name.name
            );
            self.checkpoint_error(problem, attr);
        }
    }

    fn checkpoint_error(&mut self, problem: String, attr: &Attribute) {
        self.record_error(TypeError::CheckpointForm {
            problem,
            span: attr.span,
        });
    }

    fn check_grad_function(&mut self, func: &FunctionDef) {
        let Some(attr) = grad_attribute(&func.attributes) else {
            return;
        };
        let Some(wrt) = self.grad_arguments(attr) else {
            return;
        };
        // A generic template is checked once, with its parameters abstract; the
        // derivative itself is derived per instance, where every extent is concrete.
        let generic = !func.generics.is_empty();
        // A signature that failed to register was already reported.
        let (params, ret) = if generic {
            let Some(sig) = self.generic_funcs.get(&func.name.name).cloned() else {
                return;
            };
            (sig.params, sig.ret)
        } else {
            let Some(Type::Function { params, ret, .. }) =
                self.functions.get(&func.name.name).cloned()
            else {
                return;
            };
            (params, *ret)
        };
        self.enter_generic_scope(&func.generics, &func.lifetimes);
        let result = self.written_grad_results.function(&func.name.name).cloned();
        let result = result.and_then(|ty| self.resolve_quietly(&ty));
        self.exit_generic_scope();
        let name = &func.name.name;
        let signature = SignatureSite {
            name,
            name_span: func.name.span,
            return_span: func.return_type.as_ref().map(|ty| ty.span()),
            params: &func.params,
            generic,
        };
        // Recorded even when the signature is refused: the call sites then check against
        // the intent, and the refusal is reported once, here.
        self.grad_results
            .insert(name.clone(), result.unwrap_or(Type::Unknown));
        let _ = self.check_grad_signature(&signature, &params, &ret, wrt, None);
    }

    /// [`TypeChecker::resolve_type`] of a type built from annotations already resolved once,
    /// whose errors were reported then.
    fn resolve_quietly(&mut self, ty: &ast_types::Type) -> Option<Type> {
        let reported = self.errors.len();
        let resolved = self.resolve_type(ty);
        self.errors.truncate(reported);
        resolved
    }

    /// A `@grad` method or associated function. Its signature rules are a free function's,
    /// applied to the parameters after `self`, and a method's `wrt:` may also list tensors
    /// reached through the receiver. Its generated names carry the `Type__method` key, whose
    /// `__` no declared name can contain, so they cannot clash with anything the program
    /// declares. A generic one is checked once, as a template.
    fn check_grad_method(&mut self, def: &ImplDef, method: &MethodDef) {
        let Some(attr) = grad_attribute(&method.attributes) else {
            return;
        };
        let Some(wrt) = self.grad_arguments(attr) else {
            return;
        };
        let owner = self.registered_owner(def);
        let key = format!("{owner}__{}", method.name.name);
        // A signature that failed to register was already reported.
        let Some(Type::Function { params, ret, .. }) = self.functions.get(&key).cloned() else {
            return;
        };
        let name = format!("{}.{}", def.type_name.name, method.name.name);
        self.enter_generic_scope(&def.generics, &def.lifetimes);
        let own = self.enter_method_generics(&method.generics, &method.lifetimes);
        let result = self.written_grad_results.method(def, &method.name.name);
        let result = result.cloned().and_then(|ty| self.resolve_quietly(&ty));

        // The derivative reads the receiver after the forward computation, so a method that
        // writes or consumes it has no one value to differentiate at.
        let taken = match method.self_param {
            Some(SelfParam::Owned) => Some("self"),
            Some(SelfParam::RefMut) => Some("&mut self"),
            _ => None,
        };
        if let Some(taken) = taken {
            self.record_error(TypeError::GradSignature {
                function: name.clone(),
                problem: format!(
                    "takes `{taken}`; a `@grad` method borrows its receiver shared, as `&self`"
                ),
                span: method.name.span,
            });
        }
        // The registered signature carries the receiver as its first parameter.
        let visible = params.get(usize::from(method.self_param.is_some())..);
        let signature = SignatureSite {
            name: &name,
            name_span: method.name.span,
            return_span: method.return_type.as_ref().map(|ty| ty.span()),
            params: &method.params,
            generic: !def.generics.is_empty() || !method.generics.is_empty(),
        };
        let receiver = method
            .self_param
            .as_ref()
            .map(|_| Receiver { type_name: &owner });
        let _ = self.check_grad_signature(
            &signature,
            visible.unwrap_or_default(),
            &ret,
            wrt,
            receiver.as_ref(),
        );
        self.exit_method_generics(own);
        self.exit_generic_scope();
        self.grad_results
            .insert(key, result.unwrap_or(Type::Unknown));
    }

    /// The type name the methods of `def` are registered under: an impl for some instances of
    /// a generic type (`impl Model<4>`) is registered for the instance it spells.
    fn registered_owner(&self, def: &ImplDef) -> String {
        let impls = self.generic_impls.get(&def.type_name.name);
        impls
            .into_iter()
            .flatten()
            .find(|registered| registered.span == def.span)
            .map_or(&def.type_name.name, |registered| &registered.type_name.name)
            .clone()
    }

    /// What `grad` of a call to the function or method `key` returns, over the parameters its
    /// signature is still generic over. An instance's method takes its template's, at the
    /// arguments of the instance.
    pub(super) fn grad_result(&mut self, key: &str, span: Span) -> Option<Type> {
        if let Some(result) = self.grad_results.get(key) {
            return Some(result.clone());
        }
        let (instance, method) = key.rsplit_once("__")?;
        let (base, args) = self.instance_parts(instance)?;
        for def in self.generic_impls.get(&base).cloned()? {
            let template = format!("{}__{method}", def.type_name.name);
            let Some(result) = self.grad_results.get(&template).cloned() else {
                continue;
            };
            if let Some(subst) = self.impl_subst_for(&def, &base, &args, span) {
                return Some(self.substitute_generic(&result, &subst, span));
            }
        }
        None
    }

    /// The `wrt:` argument of `attr`, if any, or `None` when it takes an argument `@grad` does
    /// not, or an `order:` there is none of, which is reported here.
    fn grad_arguments<'a>(&mut self, attr: &'a Attribute) -> Option<Option<&'a AttributeNamedArg>> {
        if let Some(arg) = attr.args.first() {
            self.record_error(TypeError::GradFormUnsupported {
                form: format!("with the bare argument '{}'", arg.name),
                span: arg.span,
            });
            return None;
        }
        let (mut wrt, mut order) = (None, None);
        for arg in &attr.named {
            let seen = match arg.label.name.as_str() {
                WRT_LABEL => &mut wrt,
                ORDER_LABEL => &mut order,
                other => {
                    self.record_error(TypeError::GradFormUnsupported {
                        form: format!("with `{other}:`"),
                        span: arg.label.span,
                    });
                    return None;
                }
            };
            if seen.is_some() {
                self.record_error(TypeError::GradFormUnsupported {
                    form: format!("with `{}:` given twice", arg.label.name),
                    span: arg.label.span,
                });
                return None;
            }
            *seen = Some(arg);
        }
        let Some(order) = order.map(|arg: &AttributeNamedArg| &arg.value) else {
            return Some(wrt);
        };
        let found = match order {
            Expr::Literal(Literal::Integer(FIRST_ORDER | SECOND_ORDER, _), _) => return Some(wrt),
            Expr::Literal(Literal::Integer(value, _), _) => format!("order {value}"),
            _ => "an order that is not an integer literal".to_string(),
        };
        self.record_error(TypeError::GradOrderUnsupported {
            found,
            span: order.span(),
        });
        None
    }

    /// The rules every `@grad` signature obeys, whatever declares it: the loss is one float,
    /// nothing is borrowed `&mut`, and everything differentiated has a derivative. Returns the
    /// name of each gradient.
    fn check_grad_signature(
        &mut self,
        signature: &SignatureSite<'_>,
        params: &[Type],
        ret: &Type,
        wrt: Option<&AttributeNamedArg>,
        receiver: Option<&Receiver<'_>>,
    ) -> Gradients {
        let name = signature.name;
        let report = |this: &mut Self, problem: String, span: Span| {
            this.record_error(TypeError::GradSignature {
                function: name.to_string(),
                problem,
                span,
            });
        };
        if !is_scalar_loss(ret) {
            report(
                self,
                format!(
                    "returns '{ret}'; a differentiated function returns its loss as an `f32` or `f64`, or a rank-0 tensor of one"
                ),
                signature.return_span.unwrap_or(signature.name_span),
            );
        }
        for (param, ty) in signature.params.iter().zip(params) {
            if matches!(ty, Type::Reference { mutable: true, .. }) {
                report(
                    self,
                    format!(
                        "takes '{}' as '{ty}'; the derivative reads its inputs after the forward computation, so a `@grad` function borrows them shared, `&`",
                        param.name.name
                    ),
                    param.name.span,
                );
            }
        }
        if let Some(wrt) = wrt {
            return self
                .wrt_selection(signature, params, wrt, receiver)
                .unwrap_or_default();
        }

        let mut gradients = Gradients::new();
        for (param, ty) in signature.params.iter().zip(params) {
            let value = ty.referent();
            // Whether a tensor of a type parameter's elements has a gradient is known only at
            // an instance, and what `grad` returns may not depend on that.
            let open = matches!(value, Type::Tensor { element, .. } if matches!(**element, Type::Generic(_)));
            if !open && !grad_types::is_float_value(&param.ty) {
                continue;
            }
            if let Some(problem) = differentiation_problem(value, signature.generic) {
                report(
                    self,
                    format!("takes '{}' as '{ty}'{problem}", param.name.name),
                    param.name.span,
                );
            }
            gradients.push(param.name.name.clone());
        }
        if gradients.is_empty() {
            report(
                self,
                "has no float scalar or float tensor parameter to differentiate with respect to"
                    .to_string(),
                signature.name_span,
            );
        }
        gradients
    }

    /// What a `wrt:` list selects, or `None` when it is not a list at all. Every entry it
    /// cannot select is reported with its own span.
    fn wrt_selection(
        &mut self,
        signature: &SignatureSite<'_>,
        params: &[Type],
        wrt: &AttributeNamedArg,
        receiver: Option<&Receiver<'_>>,
    ) -> Option<Gradients> {
        let name = signature.name;
        let report = |this: &mut Self, problem: String, span: Span| {
            this.record_error(TypeError::GradSignature {
                function: name.to_string(),
                problem,
                span,
            });
        };
        let Expr::ArrayLiteral { elements, .. } = &wrt.value else {
            report(
                self,
                "gives `wrt:` something other than a list; write `wrt: [w, self.field]`"
                    .to_string(),
                wrt.value.span(),
            );
            return None;
        };
        if elements.is_empty() {
            report(
                self,
                "lists nothing in `wrt:`, so there is nothing to differentiate".to_string(),
                wrt.value.span(),
            );
            return None;
        }

        let mut gradients = Gradients::new();
        let mut listed: Vec<String> = Vec::new();
        for entry in elements {
            let span = entry.span();
            let (path, name, problem) = match entry {
                Expr::Identifier(ident) if ident.name != RECEIVER => (
                    ident.name.clone(),
                    Some(ident.name.clone()),
                    param_problem(signature, params, &ident.name),
                ),
                _ => {
                    let Some(path) = field_path_text(entry) else {
                        report(self, "lists an entry in `wrt:` that is neither a parameter name nor a field path rooted at `self`".to_string(), span);
                        continue;
                    };
                    let problem = match receiver {
                        None => Some(format!(
                            "lists '{path}' in `wrt:`, but only a method's `wrt:` may name a field of `self`"
                        )),
                        Some(receiver) => {
                            self.field_problem(&path, entry, receiver, signature.generic)
                        }
                    };
                    (path, field_path_name(entry), problem)
                }
            };
            if let Some(problem) = problem {
                report(self, problem, span);
                continue;
            }
            if listed.contains(&path) {
                report(self, format!("lists '{path}' in `wrt:` twice"), span);
                continue;
            }
            listed.push(path.clone());
            let Some(name) = name else { continue };
            if gradients.contains(&name) {
                report(
                    self,
                    format!(
                        "lists '{path}' in `wrt:`, whose gradient would be named '{name}' like that of an earlier entry; a gradient is named after the last field of its path"
                    ),
                    span,
                );
                continue;
            }
            gradients.push(name);
        }
        Some(gradients)
    }

    /// Why the field path `entry` (rendered as `path`) cannot be differentiated through
    /// `receiver`, or `None` when it can.
    fn field_problem(
        &self,
        path: &str,
        entry: &Expr,
        receiver: &Receiver<'_>,
        generic: bool,
    ) -> Option<String> {
        let leaf = match self.field_path_type(entry, receiver.type_name) {
            Ok(leaf) => leaf,
            Err(problem) => return Some(format!("lists '{path}' in `wrt:`, which {problem}")),
        };
        if !matches!(leaf, Type::Tensor { .. }) {
            return Some(format!(
                "lists '{path}' in `wrt:`, which is a '{leaf}'; only a tensor field has a gradient"
            ));
        }
        differentiation_problem(&leaf, generic)
            .map(|problem| format!("lists '{path}' in `wrt:`{problem}"))
    }

    /// The type a `wrt:` field path reaches from a receiver of type `type_name`, or why it
    /// reaches nothing. A private field is refused wherever the path is written, because
    /// naming one would tie the annotation to a layout the type does not promise.
    fn field_path_type(&self, path: &Expr, type_name: &str) -> Result<Type, String> {
        match path {
            Expr::Identifier(ident) if ident.name == RECEIVER => {
                Ok(Type::Struct(type_name.to_string()))
            }
            Expr::FieldAccess { object, field, .. } => {
                let object = self.field_path_type(object, type_name)?;
                let Type::Struct(owner) = &object else {
                    return Err(format!(
                        "reads field '{}' of a '{object}', which has no fields",
                        field.name
                    ));
                };
                let Some((_, ty)) = self
                    .struct_defs
                    .get(owner)
                    .and_then(|fields| fields.iter().find(|(name, _)| *name == field.name))
                else {
                    return Err(format!(
                        "names a field '{}' that '{owner}' does not have",
                        field.name
                    ));
                };
                if self
                    .private_fields
                    .get(owner)
                    .is_some_and(|private| private.contains(&field.name))
                {
                    return Err(format!(
                        "reaches through the private field '{owner}.{}'; `wrt:` may name only exported fields",
                        field.name
                    ));
                }
                Ok(ty.clone())
            }
            Expr::Index { object, index, .. } => {
                let object = self.field_path_type(object, type_name)?;
                let Type::Array {
                    element,
                    size: ArrayLen::Fixed(len),
                } = &object
                else {
                    return Err(format!(
                        "indexes a '{object}', which is not a fixed-length array"
                    ));
                };
                match literal_position(index) {
                    Some(position) if position < *len => Ok((**element).clone()),
                    Some(position) => {
                        Err(format!("reads position {position} of an array of {len}"))
                    }
                    None => Err(
                        "indexes an array at a position that is not an integer literal".to_string(),
                    ),
                }
            }
            _ => Err("is not a field path rooted at `self`".to_string()),
        }
    }
}

/// Why the parameter `name` cannot be differentiated, or `None` when it can.
fn param_problem(signature: &SignatureSite<'_>, params: &[Type], name: &str) -> Option<String> {
    let Some(position) = signature.params.iter().position(|p| p.name.name == name) else {
        return Some(format!(
            "lists '{name}' in `wrt:`, which is not one of its parameters"
        ));
    };
    let ty = params.get(position)?;
    let problem = differentiation_problem(ty.referent(), signature.generic)?;
    Some(match ty.referent() {
        Type::Tensor { .. } => format!("lists '{name}' in `wrt:`{problem}"),
        _ => format!("lists '{name}' in `wrt:`, which is a '{ty}'{problem}"),
    })
}

/// What the gradient of the field path `entry` is named: the path's last field, followed by
/// the array positions read from it, `w` for `self.layer.w` and `heads_1` for
/// `self.heads[1]`.
pub(super) fn field_path_name(entry: &Expr) -> Option<String> {
    match entry {
        Expr::FieldAccess { object, field, .. } => {
            field_path_text(object).map(|_| field.name.clone())
        }
        Expr::Index { object, index, .. } => Some(format!(
            "{}_{}",
            field_path_name(object)?,
            literal_position(index)?
        )),
        _ => None,
    }
}

/// `entry` as a field path is written, `self.a.b[1]`, when it has that shape.
fn field_path_text(entry: &Expr) -> Option<String> {
    match entry {
        Expr::Identifier(ident) if ident.name == RECEIVER => Some(ident.name.clone()),
        Expr::FieldAccess { object, field, .. } => {
            Some(format!("{}.{}", field_path_text(object)?, field.name))
        }
        Expr::Index { object, index, .. } => Some(format!(
            "{}[{}]",
            field_path_text(object)?,
            literal_position(index)?
        )),
        _ => None,
    }
}

/// The value of an integer literal array position.
fn literal_position(index: &Expr) -> Option<usize> {
    match index {
        Expr::Literal(Literal::Integer(value, _), _) => usize::try_from(*value).ok(),
        _ => None,
    }
}
