//! The symbol names of monomorphized instances.

use std::collections::HashMap;

use neuro_hir::HirType;

use super::MonoArg;

/// An instance and the size arguments it was built with, for a diagnostic.
pub(super) fn describe_instance(name: &str, const_subst: &HashMap<String, u64>) -> String {
    let mut sizes: Vec<String> = const_subst
        .iter()
        .map(|(param, value)| format!("{param} = {value}"))
        .collect();
    if sizes.is_empty() {
        return format!("`{name}`");
    }
    sizes.sort();
    format!("`{name}` with {}", sizes.join(", "))
}

/// Separates a template's name from its type arguments in an instance's name. `$` is
/// not an identifier character, so no declared name can equal an instance's: without it,
/// a function named `size_g_i32` would share the symbol of `size<i32>`.
const INSTANCE_MARKER: &str = "$g";

/// The mangled symbol name of a monomorphized function instance: the template name, the
/// [`INSTANCE_MARKER`], and each type argument's mangled form in declaration order.
///
/// The marker deliberately avoids `__`, which is reserved workspace-wide as the
/// receiver/method separator; codegen recovers a method's receiver struct by splitting
/// its symbol on `__`, so an instance name containing one would be misread as a method
/// of a struct that does not exist. [`mangle_struct_instance`] uses the same marker.
pub(super) fn mangle_instance(
    name: &str,
    generics: &[ast_types::GenericParam],
    subst: &HashMap<String, HirType>,
    const_subst: &HashMap<String, u64>,
) -> String {
    let mut out = format!("{}{}", name, INSTANCE_MARKER);
    for gp in generics {
        let arg = match &gp.kind {
            ast_types::GenericParamKind::Const(_) | ast_types::GenericParamKind::Extent => {
                const_subst
                    .get(&gp.name.name)
                    .map(|v| format!("c{}", v))
                    .unwrap_or_else(|| "unresolved".to_string())
            }
            ast_types::GenericParamKind::Type | ast_types::GenericParamKind::Shape => subst
                .get(&gp.name.name)
                .map(mangle_type)
                .unwrap_or_else(|| "unresolved".to_string()),
        };
        out.push('_');
        out.push_str(&arg);
    }
    out
}

/// A symbol-safe token for a concrete type, used to build monomorphized instance names.
///
/// Two different types must never share a token, or two instances would share a symbol.
/// Every token is therefore self-delimiting: a built-in type starts with its own fixed
/// spelling, a name a program chose (a struct, enum, newtype or trait) is prefixed with
/// its length, which no built-in spelling starts with since a name cannot start with a
/// digit, and a function type spells its parameter count, parameters and result. So
/// `struct tup2_i32_i32` (`12tup2_i32_i32`) is not the tuple `(i32, i32)` (`tup2_i32_i32`),
/// and `Pair<A_B, C>` is not `Pair<A, B_C>`.
pub(super) fn mangle_type(ty: &HirType) -> String {
    match ty {
        HirType::I8 => "i8".to_string(),
        HirType::I16 => "i16".to_string(),
        HirType::I32 => "i32".to_string(),
        HirType::I64 => "i64".to_string(),
        HirType::U8 => "u8".to_string(),
        HirType::U16 => "u16".to_string(),
        HirType::U32 => "u32".to_string(),
        HirType::U64 => "u64".to_string(),
        HirType::F8E4M3 => "f8e4m3".to_string(),
        HirType::F8E5M2 => "f8e5m2".to_string(),
        HirType::F16 => "f16".to_string(),
        HirType::BF16 => "bf16".to_string(),
        HirType::F32 => "f32".to_string(),
        HirType::F64 => "f64".to_string(),
        HirType::Bool => "bool".to_string(),
        HirType::Char => "char".to_string(),
        HirType::String => "string".to_string(),
        HirType::Void => "void".to_string(),
        HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } => {
            format!("{}{}", name.len(), name)
        }
        HirType::Reference { inner, mutable } => {
            format!(
                "{}ref_{}",
                if *mutable { "mut" } else { "" },
                mangle_type(inner)
            )
        }
        HirType::Array { element, size } => format!("arr{}_{}", size, mangle_type(element)),
        HirType::Slice(element) => format!("slice_{}", mangle_type(element)),
        // No token may end in `_`: a method key appends `__<method>`, and a third `_`
        // makes codegen split the receiver off one character early.
        HirType::Tensor { element, shape, .. } if shape.is_empty() => {
            format!("tensor_{}_r0", mangle_type(element))
        }
        HirType::Tensor { element, shape, .. } => {
            let extents: Vec<String> = shape.iter().map(neuro_hir::extent_display).collect();
            format!("tensor_{}_{}", mangle_type(element), extents.join("x"))
        }
        HirType::Tuple(elements) => {
            let mut token = format!("tup{}", elements.len());
            for part in elements.iter().map(mangle_type) {
                token.push('_');
                token.push_str(&part);
            }
            token
        }
        HirType::DynObject(name, assoc) => {
            let mut token = format!("dyn{}{}", name.len(), name);
            for (assoc_name, ty) in assoc {
                token.push_str(&format!(
                    "_{}{}_{}",
                    assoc_name.len(),
                    assoc_name,
                    mangle_type(ty)
                ));
            }
            token
        }
        HirType::Function { params, ret } => {
            let parts: Vec<String> = params.iter().map(mangle_type).collect();
            let mut token = format!("fn{}", params.len());
            for part in parts.iter().chain(std::iter::once(&mangle_type(ret))) {
                token.push('_');
                token.push_str(part);
            }
            token
        }
        HirType::Collection { kind, args } if args.is_empty() => kind.mangle_tag().to_string(),
        HirType::Collection { kind, args } => {
            let parts: Vec<String> = args.iter().map(mangle_type).collect();
            format!("{}_{}", kind.mangle_tag(), parts.join("_"))
        }
    }
}

/// The mangled symbol name of a monomorphized generic-struct instance: the base
/// name, the [`INSTANCE_MARKER`], and each type argument's mangled form.
///
/// Like [`mangle_instance`], this never contains `__`: codegen recovers a method's
/// receiver struct by splitting the method symbol on `__`, so a struct name with `__`
/// in it would corrupt that recovery. A method of this instance is keyed
/// `<instance>__<method>`, with exactly one `__`, which only holds because neither half
/// can introduce another.
pub(super) fn mangle_struct_instance(base: &str, args: &[MonoArg]) -> String {
    let parts: Vec<String> = args
        .iter()
        .map(|a| match a {
            MonoArg::Type(t) => mangle_type(t),
            MonoArg::Const(v) => format!("c{}", v),
        })
        .collect();
    format!("{}{}_{}", base, INSTANCE_MARKER, parts.join("_"))
}
