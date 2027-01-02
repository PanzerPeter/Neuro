use super::{BuiltinMethod, resolve_builtin_method};
use crate::types::{CollectionKind, Type};

#[test]
fn string_intrinsics_resolve() {
    assert!(matches!(
        resolve_builtin_method(&Type::String, "len"),
        Some(BuiltinMethod::StringLen)
    ));
    assert!(matches!(
        resolve_builtin_method(&Type::String, "clone"),
        Some(BuiltinMethod::StringClone)
    ));
    assert!(matches!(
        resolve_builtin_method(&Type::String, "slice"),
        Some(BuiltinMethod::StringSlice)
    ));
    assert!(matches!(
        resolve_builtin_method(&Type::String, "char_slice"),
        Some(BuiltinMethod::StringCharSlice)
    ));
}

/// Every contiguous container answers `.slice` with the same intrinsic, and a `Vec`
/// receiver reaches it here rather than through the collection method surface.
#[test]
fn sequence_slice_resolves_on_every_contiguous_receiver() {
    let array = Type::Array {
        element: Box::new(Type::I32),
        size: 4,
    };
    let vector = Type::Collection {
        kind: CollectionKind::Vec,
        args: vec![Type::I32],
    };
    let slice = Type::Reference {
        inner: Box::new(Type::Slice(Box::new(Type::I32))),
        mutable: false,
    };
    for recv in [array, vector, slice.clone()] {
        assert!(matches!(
            resolve_builtin_method(&recv, "slice"),
            Some(BuiltinMethod::SequenceSlice)
        ));
    }
    assert!(matches!(
        resolve_builtin_method(&slice, "len"),
        Some(BuiltinMethod::SliceLen)
    ));
}

#[test]
fn slice_resolves_through_a_string_borrow() {
    // A `&string` receiver auto-derefs, so both slice spellings resolve on it too.
    let recv = Type::Reference {
        inner: Box::new(Type::String),
        mutable: false,
    };
    assert!(matches!(
        resolve_builtin_method(&recv, "slice"),
        Some(BuiltinMethod::StringSlice)
    ));
    assert!(matches!(
        resolve_builtin_method(&recv, "char_slice"),
        Some(BuiltinMethod::StringCharSlice)
    ));
}

/// `.clone()` reaches a tensor through a borrow, `.to()` deliberately does not: a
/// borrowed tensor cannot be consumed, and the backend has to reach the same verdict
/// the type checker did.
#[test]
fn tensor_ownership_methods_resolve() {
    let tensor = Type::Tensor {
        element: Box::new(Type::F32),
        shape: neuro_hir::static_shape(&[2, 2]),
    };
    let borrowed = Type::Reference {
        inner: Box::new(tensor.clone()),
        mutable: false,
    };
    assert!(matches!(
        resolve_builtin_method(&tensor, "clone"),
        Some(BuiltinMethod::TensorClone)
    ));
    assert!(matches!(
        resolve_builtin_method(&borrowed, "clone"),
        Some(BuiltinMethod::TensorClone)
    ));
    assert!(matches!(
        resolve_builtin_method(&tensor, "to"),
        Some(BuiltinMethod::TensorTo)
    ));
    assert!(resolve_builtin_method(&borrowed, "to").is_none());
}

#[test]
fn unknown_builtin_method_is_unresolved() {
    assert!(resolve_builtin_method(&Type::String, "capacity").is_none());
    assert!(resolve_builtin_method(&Type::I32, "len").is_none());
    // `.clone()` is a string-only builtin; integers take the assignment (Copy) path.
    assert!(resolve_builtin_method(&Type::I32, "clone").is_none());
}

#[test]
fn integer_intrinsics_resolve_on_any_integer_receiver() {
    assert!(matches!(
        resolve_builtin_method(&Type::U8, "wrapping_add"),
        Some(BuiltinMethod::WrappingAdd)
    ));
    assert!(matches!(
        resolve_builtin_method(&Type::I64, "saturating_mul"),
        Some(BuiltinMethod::SaturatingMul)
    ));
    assert!(matches!(
        resolve_builtin_method(&Type::I32, "shr"),
        Some(BuiltinMethod::Shr)
    ));
}

#[test]
fn checked_intrinsics_resolve_on_any_integer_receiver() {
    assert!(matches!(
        resolve_builtin_method(&Type::U8, "checked_add"),
        Some(BuiltinMethod::CheckedAdd)
    ));
    assert!(matches!(
        resolve_builtin_method(&Type::I32, "checked_sub"),
        Some(BuiltinMethod::CheckedSub)
    ));
    assert!(matches!(
        resolve_builtin_method(&Type::I64, "checked_mul"),
        Some(BuiltinMethod::CheckedMul)
    ));
}

#[test]
fn parse_resolves_on_a_string_through_a_borrow() {
    let borrowed = Type::Reference {
        inner: Box::new(Type::String),
        mutable: false,
    };
    for recv in [Type::String, borrowed] {
        assert!(matches!(
            resolve_builtin_method(&recv, "parse"),
            Some(BuiltinMethod::StringParse)
        ));
    }
    assert!(resolve_builtin_method(&Type::I32, "parse").is_none());
}

#[test]
fn to_checked_resolves_on_full_precision_float_values_only() {
    for recv in [Type::F16, Type::BF16, Type::F32, Type::F64] {
        assert!(matches!(
            resolve_builtin_method(&recv, "to_checked"),
            Some(BuiltinMethod::ToChecked)
        ));
    }
    assert!(resolve_builtin_method(&Type::I32, "to_checked").is_none());
}

#[test]
fn is_nan_resolves_on_floats_only() {
    for recv in [Type::F16, Type::BF16, Type::F32, Type::F64] {
        assert!(matches!(
            resolve_builtin_method(&recv, "is_nan"),
            Some(BuiltinMethod::IsNan)
        ));
    }
    assert!(resolve_builtin_method(&Type::I32, "is_nan").is_none());
    // A value receiver is required, as for the integer intrinsics.
    let borrowed = Type::Reference {
        inner: Box::new(Type::F64),
        mutable: false,
    };
    assert!(resolve_builtin_method(&borrowed, "is_nan").is_none());
}

#[test]
fn integer_intrinsics_reject_non_integer_receiver() {
    assert!(resolve_builtin_method(&Type::String, "wrapping_add").is_none());
    assert!(resolve_builtin_method(&Type::F64, "saturating_sub").is_none());
    assert!(resolve_builtin_method(&Type::I32, "wrapping_div").is_none());
    assert!(resolve_builtin_method(&Type::F64, "checked_add").is_none());
    assert!(resolve_builtin_method(&Type::I32, "checked_div").is_none());
}
