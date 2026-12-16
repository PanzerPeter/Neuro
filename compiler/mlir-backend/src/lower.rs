use crate::{
    context::new_context,
    errors::MlirError,
    guards::{BASELINE_VECTOR_BYTES, Element, Guard, Overflow, Side, expand_checks},
    tensor_arithmetic, tensor_mma,
};

use melior::{
    Context,
    dialect::{func, llvm},
    ir::{
        BlockLike, Identifier, Location, Module, Operation, Region, RegionLike, Type, TypeLike,
        ValueLike,
        attribute::{StringAttribute, TypeAttribute},
        operation::OperationLike,
        r#type::{FunctionType, IntegerType, RankedTensorType},
    },
};
use neuro_hir::{HirFunction, HirItem, HirProgram, HirSelfParam, HirType};

/// Prepended to a linked body's symbol, so it never collides with the Neuro-ABI
/// function of the same name the LLVM backend defines around it.
pub(crate) const LINKED_SYMBOL_PREFIX: &str = "__neuro_mlir_";

/// [`LINKED_SYMBOL_PREFIX`] for a body that launches GPU kernels. A tensor operation has a
/// host body and a device body, linked into one module side by side.
pub(crate) const DEVICE_SYMBOL_PREFIX: &str = "__neuro_gpu_";

/// Bit widths for the fixed-size integer scalars, keyed off the HIR type.
const I8_BITS: u32 = 8;
const I16_BITS: u32 = 16;
const I32_BITS: u32 = 32;
const I64_BITS: u32 = 64;
/// `bool` lowers to MLIR's signless `i1`; `char` to a 32-bit Unicode scalar.
const BOOL_BITS: u32 = 1;
const CHAR_BITS: u32 = 32;

/// Lower a typed HIR program to an MLIR module and return its textual form.
///
/// Walks the typed HIR and emits one `func.func` per free function and per `impl`
/// method, mapping each HIR type to its MLIR counterpart. A function whose body is
/// element-wise tensor arithmetic becomes a *definition* built from the `linalg`
/// and `tensor` dialects; every other function stays an external *declaration*
/// (empty region), because scalar codegen belongs to the LLVM backend alone.
///
/// # Errors
///
/// Returns [`MlirError::UnsupportedType`] if a HIR type with no MLIR mapping
/// appears in value position, [`MlirError::AttributeSyntax`] if a generated
/// `linalg` attribute is rejected, or [`MlirError::ModuleVerificationFailed`] if
/// the constructed module fails MLIR's own verifier.
pub fn lower_program(program: &HirProgram) -> Result<String, MlirError> {
    let context = new_context();
    let module = build_module(&context, program)?;
    // Read as text, each check shows the status store it becomes.
    expand_checks(&context, &module.as_operation().region(0)?, false)?;

    Ok(module.as_operation().to_string())
}

/// Build the verified module in a caller-owned context.
///
/// Split out of [`lower_program`] so the translating path can keep working on the
/// live `Module` instead of re-parsing its printed form. Its integer bodies are the debug
/// tier's: a module read for its text shows every check a body can carry.
pub(crate) fn build_module<'c>(
    context: &'c Context,
    program: &HirProgram,
) -> Result<Module<'c>, MlirError> {
    let location = Location::unknown(context);
    let module = Module::new(location);

    for item in &program.items {
        match item {
            HirItem::Function(function) => {
                let params: Vec<HirType> = function.params.iter().map(|p| p.ty.clone()).collect();
                // A tensor-arithmetic body is the one kind this path defines rather
                // than declares; everything else stays external, which is what keeps
                // scalar codegen from existing twice.
                let op = match tensor_arithmetic::build_body(
                    context,
                    location,
                    function,
                    (Overflow::Checked, Side::Host(BASELINE_VECTOR_BYTES)),
                )? {
                    Some((region, ..)) => define_function(
                        context,
                        location,
                        &function.name,
                        &function.return_type,
                        region,
                    )?,
                    None => declare_function(
                        context,
                        location,
                        &function.name,
                        &params,
                        &function.return_type,
                    )?,
                };
                module.body().append_operation(op);
            }
            HirItem::Impl(impl_block) => {
                for method in &impl_block.methods {
                    let mut params: Vec<HirType> = Vec::new();
                    // The receiver is an opaque pointer to the struct, whichever of
                    // `&self`, `&mut self` or `self` it is.
                    if method.self_param.is_some() {
                        params.push(receiver_type(&impl_block.self_type, &method.self_param));
                    }
                    params.extend(method.params.iter().map(|p| p.ty.clone()));
                    let name = format!("{}_{}", impl_block.type_name, method.name);
                    let op =
                        declare_function(context, location, &name, &params, &method.return_type)?;
                    module.body().append_operation(op);
                }
            }
            HirItem::Closure(closure) => {
                // A lifted closure is an ordinary function whose implicit first
                // parameter is the captured-environment pointer, matching the
                // LLVM backend's calling convention for `__closure_N`.
                let mut params: Vec<HirType> = vec![environment_type(&closure.name)];
                params.extend(closure.params.iter().map(|p| p.ty.clone()));
                let op = declare_function(
                    context,
                    location,
                    &closure.name,
                    &params,
                    &closure.return_type,
                )?;
                module.body().append_operation(op);
            }
            // Structs, enums, constants, and traits carry no callable surface; a
            // trait item is only a vtable slot order, and its methods reach
            // the module through the implementors' `impl` blocks.
            HirItem::Struct(_) | HirItem::Enum(_) | HirItem::Const(_) | HirItem::Trait(_) => {}
        }
    }

    if !module.as_operation().verify() {
        return Err(MlirError::ModuleVerificationFailed);
    }

    Ok(module)
}

/// What [`build_linkable_module`] defines: the `(function, symbol)` pairs, and each guarded
/// symbol's checks.
pub(crate) type Linked = (Vec<(String, String)>, Vec<(String, Vec<Guard>)>);

/// Build a module holding only the bodies the LLVM backend links in, each under
/// [`LINKED_SYMBOL_PREFIX`] plus its function's name, and return it with the
/// `(function, symbol)` pairs it defines and the checks of each symbol that has any.
///
/// A function reaches it only when [`linkable_signature`] holds, `admit` accepts it
/// and its body lowers. Nothing is declared: the linked module is read for its
/// definitions, and a declaration here would name a Neuro-ABI function at an MLIR
/// signature.
pub(crate) fn build_linkable_module<'c>(
    context: &'c Context,
    program: &HirProgram,
    (overflow, side): (Overflow, Side),
    admit: &dyn Fn(&HirFunction) -> bool,
) -> Result<(Module<'c>, Linked), MlirError> {
    let location = Location::unknown(context);
    let module = Module::new(location);
    let mut linked = Vec::new();
    let mut guards = Vec::new();

    for item in &program.items {
        let HirItem::Function(function) = item else {
            continue;
        };
        if !linkable_signature(function) || !admit(function) {
            continue;
        }
        let Some((region, sites, helpers)) =
            tensor_arithmetic::build_body(context, location, function, (overflow, side))?
        else {
            continue;
        };
        for helper in &helpers {
            tensor_mma::declare(context, &module, helper)?;
        }
        let prefix = match side {
            Side::Host(_) => LINKED_SYMBOL_PREFIX,
            Side::Device(_) => DEVICE_SYMBOL_PREFIX,
        };
        let symbol = format!("{prefix}{}", function.name);
        module.body().append_operation(define_function(
            context,
            location,
            &symbol,
            &function.return_type,
            region,
        )?);
        if !sites.is_empty() {
            guards.push((symbol.clone(), sites));
        }
        linked.push((function.name.clone(), symbol));
    }

    if !module.as_operation().verify() {
        return Err(MlirError::ModuleVerificationFailed);
    }

    Ok((module, (linked, guards)))
}

/// Whether [`build_linkable_module`] would try to lower any of `program`'s functions under
/// `admit`. When none qualifies it defines nothing, so a caller can skip building a context.
pub(crate) fn admits_any(program: &HirProgram, admit: &dyn Fn(&HirFunction) -> bool) -> bool {
    program.items.iter().any(|item| {
        matches!(item, HirItem::Function(function)
            if linkable_signature(function) && admit(function))
    })
}

/// Whether this path computes a function exactly as the LLVM backend would, so the
/// two are interchangeable: a tensor result ([`linkable_result`]), and parameters that are
/// numeric scalars or tensors of them, owned or behind `&`.
///
/// An integer element is the LLVM backend's as much as a float one: its checks travel with
/// the body ([`Guard`]) and its caller raises the same panic. A `?` axis is read at run time
/// from the descriptor its caller passes, so a dynamic tensor links like a static one.
fn linkable_signature(function: &HirFunction) -> bool {
    linkable_result(&function.return_type)
        && function
            .params
            .iter()
            .all(|param| linkable_type(tensor_arithmetic::read_type(&param.ty)))
}

fn linkable_type(ty: &HirType) -> bool {
    match ty {
        HirType::Tensor { element, .. } => scalar(element).is_some(),
        // The target a compound assignment writes in place.
        HirType::Reference {
            inner,
            mutable: true,
        } => matches!(**inner, HirType::Tensor { .. }) && linkable_type(inner),
        // The function a traversal calls on each element.
        HirType::Function { params, ret } => {
            params.iter().all(|param| scalar(param).is_some()) && scalar(ret).is_some()
        }
        other => scalar(other).is_some(),
    }
}

/// An element or scalar a body handles as itself: a number, a `bool`, which only a
/// traversal passes to and from its function, or an FP8 byte pattern, which a body moves and
/// converts (`tensor_fp8.rs`) but computes nothing on.
fn scalar(ty: &HirType) -> Option<Element> {
    match ty {
        HirType::Bool => Some(Element::Unsigned(1)),
        HirType::F8E4M3 | HirType::F8E5M2 => Some(Element::Unsigned(8)),
        other => Element::computed(other),
    }
}

/// A tensor of numbers, or a tuple of them (`.topk`'s values and indices), or nothing at all
/// for a compound assignment, which writes its target in place.
fn linkable_result(ty: &HirType) -> bool {
    match ty {
        HirType::Tuple(parts) => !parts.is_empty() && parts.iter().all(linkable_result),
        HirType::Tensor { .. } => linkable_type(ty),
        HirType::Void => true,
        _ => false,
    }
}

/// The HIR type of a method receiver: a borrow of the impl's target (a struct or an
/// enum) for `&self` / `&mut self`, or the owned value for a consuming `self`. All three
/// lower to an opaque pointer in the scaffold, but keeping the distinction here documents
/// intent.
fn receiver_type(self_type: &HirType, self_param: &Option<HirSelfParam>) -> HirType {
    match self_param {
        Some(HirSelfParam::Ref) => HirType::Reference {
            inner: Box::new(self_type.clone()),
            mutable: false,
        },
        Some(HirSelfParam::RefMut) => HirType::Reference {
            inner: Box::new(self_type.clone()),
            mutable: true,
        },
        _ => self_type.clone(),
    }
}

/// The HIR type of a closure's implicit environment parameter: a borrow of the
/// per-closure capture record. Like the method receiver it lowers to an opaque
/// pointer in the scaffold; naming the struct keeps the intent readable.
fn environment_type(closure_name: &str) -> HirType {
    HirType::Reference {
        inner: Box::new(HirType::Struct(format!("{closure_name}_env"))),
        mutable: false,
    }
}

/// Build an external `func.func` declaration (empty region) for the given signature.
fn declare_function<'c>(
    context: &'c Context,
    location: Location<'c>,
    name: &str,
    param_types: &[HirType],
    return_type: &HirType,
) -> Result<Operation<'c>, MlirError> {
    let fn_type = signature(context, param_types, std::slice::from_ref(return_type))?;

    // An empty region makes this an external declaration; private visibility keeps
    // it unexported, matching its declaration-only role in the scaffold module.
    let visibility = (
        Identifier::new(context, "sym_visibility"),
        StringAttribute::new(context, "private").into(),
    );

    Ok(func::func(
        context,
        StringAttribute::new(context, name),
        TypeAttribute::new(fn_type.into()),
        Region::new(),
        &[visibility],
        location,
    ))
}

/// Build a `func.func` definition carrying an already-lowered body region, whose entry
/// block's parameters are the function's: one per HIR parameter as the body reads it, and
/// the status word after them when the body has checks.
///
/// The visibility attribute the declaration path sets is deliberately absent: a
/// definition is the module's exported surface, and marking it private would hide
/// the only function this path actually emits code for.
fn define_function<'c>(
    context: &'c Context,
    location: Location<'c>,
    name: &str,
    return_type: &HirType,
    body: Region<'c>,
) -> Result<Operation<'c>, MlirError> {
    // A tuple is one result per tensor, so bufferization gives each its own out-param.
    let results = match return_type {
        HirType::Tuple(parts) => parts.as_slice(),
        HirType::Void => &[],
        single => std::slice::from_ref(single),
    };
    let entry = body
        .first_block()
        .ok_or(MlirError::ModuleVerificationFailed)?;
    let inputs = (0..entry.argument_count())
        .map(|index| Ok(entry.argument(index)?.r#type()))
        .collect::<Result<Vec<_>, MlirError>>()?;
    let results = results
        .iter()
        .map(|ty| map_type(context, ty))
        .collect::<Result<Vec<_>, _>>()?;
    let fn_type = FunctionType::new(context, &inputs, &results);

    Ok(func::func(
        context,
        StringAttribute::new(context, name),
        TypeAttribute::new(fn_type.into()),
        body,
        &[],
        location,
    ))
}

/// Map a HIR signature to its MLIR function type. `void` is the empty result list
/// in return position, which is the one place it is not an unsupported type.
fn signature<'c>(
    context: &'c Context,
    param_types: &[HirType],
    return_types: &[HirType],
) -> Result<FunctionType<'c>, MlirError> {
    let inputs = param_types
        .iter()
        .map(|ty| map_type(context, ty))
        .collect::<Result<Vec<_>, _>>()?;

    let results = return_types
        .iter()
        .filter(|ty| **ty != HirType::Void)
        .map(|ty| map_type(context, ty))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(FunctionType::new(context, &inputs, &results))
}

/// MLIR's sentinel extent for a dynamically shaped `?` axis.
///
/// Read from the C API rather than written out as `i64::MIN` so the value tracks
/// the toolchain instead of this file.
pub(crate) fn dynamic_extent() -> u64 {
    // SAFETY: a pure accessor over a compile-time constant. It takes no arguments,
    // reads no context, and cannot fail.
    (unsafe { mlir_sys::mlirShapedTypeGetDynamicSize() }) as u64
}

/// Map a resolved HIR type to its MLIR type.
///
/// Scalars map to their natural MLIR types and a tensor to a ranked MLIR tensor;
/// every other aggregate or reference type maps to an opaque LLVM pointer.
pub(crate) fn map_type<'c>(context: &'c Context, ty: &HirType) -> Result<Type<'c>, MlirError> {
    let mapped = match ty {
        HirType::I8 | HirType::U8 => IntegerType::new(context, I8_BITS).into(),
        HirType::I16 | HirType::U16 => IntegerType::new(context, I16_BITS).into(),
        HirType::I32 | HirType::U32 => IntegerType::new(context, I32_BITS).into(),
        HirType::I64 | HirType::U64 => IntegerType::new(context, I64_BITS).into(),
        // An FP8 element is its byte pattern, converted by `tensor_fp8.rs`.
        HirType::F8E4M3 | HirType::F8E5M2 => IntegerType::new(context, I8_BITS).into(),
        HirType::Bool => IntegerType::new(context, BOOL_BITS).into(),
        HirType::Char => IntegerType::new(context, CHAR_BITS).into(),
        HirType::F16 => Type::float16(context),
        HirType::BF16 => Type::bfloat16(context),
        HirType::F32 => Type::float32(context),
        HirType::F64 => Type::float64(context),
        // A newtype is transparent: map it to its inner type.
        HirType::Newtype { inner, .. } => map_type(context, inner)?,
        HirType::String
        | HirType::Struct(_)
        | HirType::Enum(_)
        | HirType::Reference { .. }
        | HirType::Array { .. }
        | HirType::Tuple(_)
        // Address space 0; all LLVM pointers are opaque (`!llvm.ptr`) since LLVM 19.
        | HirType::Collection { .. } => llvm::r#type::pointer(context, 0),
        // A function value is the LLVM backend's pair: the function, then its environment.
        HirType::Function { .. } => {
            let pointer = llvm::r#type::pointer(context, 0);
            llvm::r#type::r#struct(context, &[pointer, pointer], false)
        }
        HirType::Void => {
            return Err(MlirError::UnsupportedType(
                "void cannot appear in value position".to_string(),
            ))
        }
        // `dyn Trait` is unsized: it is only ever the referent of a
        // reference, which the arm above already maps to a pointer.
        HirType::DynObject(name, _) => {
            return Err(MlirError::UnsupportedType(format!(
                "unsized `dyn {name}` cannot appear in value position"
            )))
        }
        // A slice is unsized for the same reason: only `&[T]` / `&mut [T]` are
        // values, and the reference arm above already maps those to a pointer.
        HirType::Slice(element) => {
            return Err(MlirError::UnsupportedType(format!(
                "unsized `[{element}]` cannot appear in value position"
            )))
        }
        HirType::Tensor { element, shape, .. } => {
            let element_type = map_type(context, element)?;
            // An aggregate element would have mapped to `!llvm.ptr`, which is not a
            // type `tensor<...>` accepts; checking the MLIR type keeps this arm from
            // drifting as the scalar arms above change.
            if !element_type.is_integer() && !element_type.is_float() {
                return Err(MlirError::UnsupportedType(format!(
                    "tensor element `{element}` is not an MLIR scalar"
                )));
            }
            let extents: Vec<u64> = shape
                .iter()
                .map(|extent| extent.map_or_else(dynamic_extent, |extent| extent as u64))
                .collect();
            RankedTensorType::new(&extents, element_type, None).into()
        }
    };
    Ok(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuro_hir::{HirCapture, HirClosure, HirFunction, HirImpl, HirMethod, HirParam};
    use shared_types::Span;

    fn span() -> Span {
        Span::new(0, 1)
    }

    fn param(name: &str, ty: HirType) -> HirParam {
        HirParam {
            name: name.to_string(),
            ty,
            span: span(),
        }
    }

    #[test]
    fn lowers_free_function_to_func_declaration() {
        let program = HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "add".to_string(),
                params: vec![param("a", HirType::I32), param("b", HirType::I32)],
                return_type: HirType::I32,
                body: vec![],
                target: neuro_hir::HirTarget::Host,
                span: span(),
            })],
        };

        let ir = lower_program(&program).expect("scaffold should produce a verifiable module");
        assert!(ir.contains("func.func"), "expected a func.func op:\n{ir}");
        assert!(ir.contains("@add"), "expected the function symbol:\n{ir}");
        assert!(
            ir.contains("(i32, i32) -> i32"),
            "expected the mapped signature:\n{ir}"
        );
    }

    #[test]
    fn lowers_method_with_receiver_and_void_return() {
        let program = HirProgram {
            items: vec![HirItem::Impl(HirImpl {
                type_name: "Point".to_string(),
                self_type: HirType::Struct("Point".to_string()),
                trait_name: None,
                methods: vec![HirMethod {
                    name: "reset".to_string(),
                    self_param: Some(HirSelfParam::RefMut),
                    params: vec![],
                    return_type: HirType::Void,
                    body: vec![],
                    span: span(),
                }],
                span: span(),
            })],
        };

        let ir = lower_program(&program).expect("scaffold should produce a verifiable module");
        assert!(
            ir.contains("@Point_reset"),
            "expected the mangled method symbol:\n{ir}"
        );
        // The &mut self receiver maps to an opaque pointer; a unit return has no result.
        assert!(
            ir.contains("!llvm.ptr"),
            "expected the receiver pointer type:\n{ir}"
        );
    }

    #[test]
    fn lowers_lifted_closure_with_environment_pointer() {
        let program = HirProgram {
            items: vec![HirItem::Closure(HirClosure {
                name: "__closure_0".to_string(),
                captures: vec![HirCapture {
                    name: "n".to_string(),
                    ty: HirType::I32,
                    borrowed: false,
                }],
                params: vec![param("x", HirType::I32)],
                return_type: HirType::I32,
                body: vec![],
                span: span(),
            })],
        };

        let ir = lower_program(&program).expect("scaffold should produce a verifiable module");
        assert!(
            ir.contains("@__closure_0"),
            "expected the lifted closure symbol:\n{ir}"
        );
        // The environment pointer is prepended to the user-facing parameters.
        assert!(
            ir.contains("(!llvm.ptr, i32) -> i32"),
            "expected the environment pointer as first parameter:\n{ir}"
        );
    }

    #[test]
    fn maps_scalar_types_to_mlir_equivalents() {
        let program = HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "scalars".to_string(),
                params: vec![
                    param("a", HirType::Bool),
                    param("b", HirType::Char),
                    param("c", HirType::F64),
                ],
                return_type: HirType::F32,
                body: vec![],
                target: neuro_hir::HirTarget::Host,
                span: span(),
            })],
        };

        let ir = lower_program(&program).expect("scaffold should produce a verifiable module");
        assert!(
            ir.contains("(i1, i32, f64) -> f32"),
            "expected scalar type mapping:\n{ir}"
        );
    }

    #[test]
    fn maps_aggregate_types_to_opaque_pointers() {
        // Every aggregate is a pointer in the scaffold. Collections are listed explicitly
        // because a new `HirType` variant must be routed here, not fall to a wildcard.
        let program = HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "aggregates".to_string(),
                params: vec![
                    param("a", HirType::String),
                    param(
                        "b",
                        HirType::Collection {
                            kind: neuro_hir::HirCollectionKind::Vec,
                            args: vec![HirType::I32],
                        },
                    ),
                ],
                return_type: HirType::Tuple(vec![HirType::I32, HirType::I32]),
                body: vec![],
                target: neuro_hir::HirTarget::Host,
                span: span(),
            })],
        };

        let ir = lower_program(&program).expect("scaffold should produce a verifiable module");
        assert!(
            ir.contains("(!llvm.ptr, !llvm.ptr) -> !llvm.ptr"),
            "expected aggregate types to map to opaque pointers:\n{ir}"
        );
    }
}
