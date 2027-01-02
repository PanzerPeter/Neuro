use super::*;

#[test]
fn type_compatibility() {
    assert!(Type::I32.is_compatible_with(&Type::I32));
    assert!(Type::Bool.is_compatible_with(&Type::Bool));
    assert!(!Type::I32.is_compatible_with(&Type::Bool));
    assert!(!Type::F64.is_compatible_with(&Type::I32));
}

#[test]
fn type_predicates() {
    assert!(Type::I32.is_numeric());
    assert!(Type::F64.is_numeric());
    assert!(!Type::Bool.is_numeric());

    assert!(Type::I32.is_integer());
    assert!(!Type::F64.is_integer());

    assert!(Type::Bool.is_bool());
    assert!(!Type::I32.is_bool());
}

#[test]
fn extended_type_compatibility() {
    // Each integer width is compatible with itself
    assert!(Type::I8.is_compatible_with(&Type::I8));
    assert!(Type::I16.is_compatible_with(&Type::I16));
    assert!(Type::U8.is_compatible_with(&Type::U8));
    assert!(Type::U16.is_compatible_with(&Type::U16));
    assert!(Type::U32.is_compatible_with(&Type::U32));
    assert!(Type::U64.is_compatible_with(&Type::U64));

    // Signed and unsigned of same width should NOT be compatible
    assert!(!Type::I8.is_compatible_with(&Type::U8));
    assert!(!Type::I16.is_compatible_with(&Type::U16));
    assert!(!Type::I32.is_compatible_with(&Type::U32));
    assert!(!Type::I64.is_compatible_with(&Type::U64));

    // Different widths should NOT be compatible (even same signedness)
    assert!(!Type::I8.is_compatible_with(&Type::I16));
    assert!(!Type::I16.is_compatible_with(&Type::I32));
    assert!(!Type::I32.is_compatible_with(&Type::I64));
    assert!(!Type::U8.is_compatible_with(&Type::U16));
    assert!(!Type::U16.is_compatible_with(&Type::U32));
    assert!(!Type::U32.is_compatible_with(&Type::U64));

    // Integers should NOT be compatible with floats
    assert!(!Type::I8.is_compatible_with(&Type::F32));
    assert!(!Type::U32.is_compatible_with(&Type::F64));

    // Integers should NOT be compatible with bool
    assert!(!Type::I16.is_compatible_with(&Type::Bool));
    assert!(!Type::U64.is_compatible_with(&Type::Bool));
}

#[test]
fn extended_type_predicates() {
    // Test is_numeric for all integer types
    assert!(Type::I8.is_numeric());
    assert!(Type::I16.is_numeric());
    assert!(Type::I32.is_numeric());
    assert!(Type::I64.is_numeric());
    assert!(Type::U8.is_numeric());
    assert!(Type::U16.is_numeric());
    assert!(Type::U32.is_numeric());
    assert!(Type::U64.is_numeric());
    assert!(Type::F32.is_numeric());
    assert!(Type::F64.is_numeric());
    assert!(!Type::Bool.is_numeric());
    assert!(!Type::Void.is_numeric());

    // Test is_integer for all integer types
    assert!(Type::I8.is_integer());
    assert!(Type::I16.is_integer());
    assert!(Type::I32.is_integer());
    assert!(Type::I64.is_integer());
    assert!(Type::U8.is_integer());
    assert!(Type::U16.is_integer());
    assert!(Type::U32.is_integer());
    assert!(Type::U64.is_integer());
    assert!(!Type::F32.is_integer());
    assert!(!Type::F64.is_integer());
    assert!(!Type::Bool.is_integer());

    // Test is_signed_int
    assert!(Type::I8.is_signed_int());
    assert!(Type::I16.is_signed_int());
    assert!(Type::I32.is_signed_int());
    assert!(Type::I64.is_signed_int());
    assert!(!Type::U8.is_signed_int());
    assert!(!Type::U16.is_signed_int());
    assert!(!Type::U32.is_signed_int());
    assert!(!Type::U64.is_signed_int());
    assert!(!Type::F32.is_signed_int());
    assert!(!Type::Bool.is_signed_int());

    // Test is_unsigned_int
    assert!(!Type::I8.is_unsigned_int());
    assert!(!Type::I16.is_unsigned_int());
    assert!(!Type::I32.is_unsigned_int());
    assert!(!Type::I64.is_unsigned_int());
    assert!(Type::U8.is_unsigned_int());
    assert!(Type::U16.is_unsigned_int());
    assert!(Type::U32.is_unsigned_int());
    assert!(Type::U64.is_unsigned_int());
    assert!(!Type::F32.is_unsigned_int());
    assert!(!Type::Bool.is_unsigned_int());

    // Test is_float
    assert!(!Type::I32.is_float());
    assert!(!Type::U32.is_float());
    assert!(Type::F32.is_float());
    assert!(Type::F64.is_float());
    assert!(!Type::Bool.is_float());
}

#[test]
fn function_type_compatibility() {
    let func1 = Type::Function {
        params: vec![Type::I32, Type::Bool],
        ret: Box::new(Type::I32),
        mode: FunctionMode::Shared,
    };

    let func2 = Type::Function {
        params: vec![Type::I32, Type::Bool],
        ret: Box::new(Type::I32),
        mode: FunctionMode::Shared,
    };

    let func3 = Type::Function {
        params: vec![Type::I32],
        ret: Box::new(Type::I32),
        mode: FunctionMode::Shared,
    };

    assert!(func1.is_compatible_with(&func2));
    assert!(!func1.is_compatible_with(&func3));
}

#[test]
fn a_function_value_fits_a_mode_at_or_above_its_own() {
    let with_mode = |mode| Type::Function {
        params: vec![Type::I32],
        ret: Box::new(Type::I32),
        mode,
    };
    let (shared, mutable, once) = (
        with_mode(FunctionMode::Shared),
        with_mode(FunctionMode::Mut),
        with_mode(FunctionMode::Once),
    );
    assert!(shared.is_compatible_with(&mutable));
    assert!(shared.is_compatible_with(&once));
    assert!(mutable.is_compatible_with(&once));
    assert!(!mutable.is_compatible_with(&shared));
    assert!(!once.is_compatible_with(&mutable));
    assert_eq!(mutable.to_string(), "mut fn(i32) -> i32");
}

#[test]
fn string_type_compatibility() {
    // String type should only be compatible with itself
    assert!(Type::String.is_compatible_with(&Type::String));

    // String should NOT be compatible with other types
    assert!(!Type::String.is_compatible_with(&Type::I32));
    assert!(!Type::String.is_compatible_with(&Type::Bool));
    assert!(!Type::String.is_compatible_with(&Type::F64));
    assert!(!Type::String.is_compatible_with(&Type::Void));

    // Other types should NOT be compatible with String
    assert!(!Type::I32.is_compatible_with(&Type::String));
    assert!(!Type::Bool.is_compatible_with(&Type::String));
}

fn ref_to(inner: Type) -> Type {
    Type::Reference {
        inner: Box::new(inner),
        mutable: false,
    }
}

fn mut_ref_to(inner: Type) -> Type {
    Type::Reference {
        inner: Box::new(inner),
        mutable: true,
    }
}

#[test]
fn reference_type_compatibility_and_display() {
    let ref_str = ref_to(Type::String);
    let ref_str2 = ref_to(Type::String);
    let ref_i32 = ref_to(Type::I32);

    // References match iff their referents match.
    assert!(ref_str.is_compatible_with(&ref_str2));
    assert!(!ref_str.is_compatible_with(&ref_i32));
    // A reference is not compatible with the bare referent type.
    assert!(!ref_str.is_compatible_with(&Type::String));

    assert_eq!(ref_str.to_string(), "&string");
    assert_eq!(ref_i32.to_string(), "&i32");

    // `referent` peels exactly one layer; a non-reference is returned unchanged.
    assert_eq!(ref_str.referent(), &Type::String);
    assert_eq!(Type::I32.referent(), &Type::I32);
}

#[test]
fn mutable_and_immutable_references_are_distinct() {
    // `&mut T` and `&T` are distinct types: no implicit coercion.
    let mut_ref = mut_ref_to(Type::I32);
    let imm_ref = ref_to(Type::I32);
    assert!(!mut_ref.is_compatible_with(&imm_ref));
    assert!(!imm_ref.is_compatible_with(&mut_ref));
    assert!(mut_ref.is_compatible_with(&mut_ref_to(Type::I32)));
    assert_eq!(mut_ref.to_string(), "&mut i32");
}

#[test]
fn peel_string_ref_normalizes_string_slice_only() {
    // `&string` (a string slice) and owned `string` are equality-comparable.
    let ref_str = ref_to(Type::String);
    assert_eq!(ref_str.peel_string_ref(), Type::String);
    assert_eq!(Type::String.peel_string_ref(), Type::String);
    // After peeling, a slice and an owned string compare compatible either way.
    assert!(
        ref_str
            .peel_string_ref()
            .is_compatible_with(&Type::String.peel_string_ref())
    );

    // Non-string references are left intact; `auto_deref` is what reads a scalar.
    let ref_i32 = ref_to(Type::I32);
    assert_eq!(ref_i32.peel_string_ref(), ref_i32);
    assert!(
        !ref_i32
            .peel_string_ref()
            .is_compatible_with(&Type::I32.peel_string_ref())
    );
}

#[test]
fn auto_deref_reads_scalars_and_collapses_other_borrows() {
    assert_eq!(ref_to(Type::I32).auto_deref(), Type::I32);
    assert_eq!(mut_ref_to(ref_to(Type::Char)).auto_deref(), Type::Char);
    assert_eq!(Type::F64.auto_deref(), Type::F64);
    let point = Type::Struct("P".to_string());
    assert_eq!(ref_to(point.clone()).auto_deref(), ref_to(point.clone()));
    assert_eq!(
        mut_ref_to(mut_ref_to(point.clone())).auto_deref(),
        mut_ref_to(point.clone())
    );
    // A `&mut` behind a shared borrow is not writable through it.
    assert_eq!(
        ref_to(mut_ref_to(point.clone())).auto_deref(),
        ref_to(point)
    );
}

#[test]
fn char_type_compatibility_cast_and_display() {
    // `char` is its own type, Copy, ordered, and castable to/from integers only.
    assert!(Type::Char.is_compatible_with(&Type::Char));
    assert!(!Type::Char.is_compatible_with(&Type::I32));
    assert!(!Type::Char.is_compatible_with(&Type::String));
    assert!(Type::Char.is_char());
    assert!(!Type::I32.is_char());
    assert_eq!(Type::Char.to_string(), "char");

    // char is not numeric (no arithmetic) but is not an integer/float/bool either.
    assert!(!Type::Char.is_numeric());
    assert!(!Type::Char.is_integer());

    // Valid casts: char <-> integer, char -> char.
    assert!(Type::I32.is_valid_cast(&Type::Char)); // char as i32
    assert!(Type::U8.is_valid_cast(&Type::Char)); // char as u8
    assert!(Type::Char.is_valid_cast(&Type::I32)); // i32 as char
    assert!(Type::Char.is_valid_cast(&Type::U8)); // u8  as char
    assert!(Type::Char.is_valid_cast(&Type::Char));

    // Invalid casts: char <-> float / bool.
    assert!(!Type::F64.is_valid_cast(&Type::Char));
    assert!(!Type::Char.is_valid_cast(&Type::F64));
    assert!(!Type::Bool.is_valid_cast(&Type::Char));
    assert!(!Type::Char.is_valid_cast(&Type::Bool));
}

#[test]
fn half_float_type_compatibility_cast_and_display() {
    // `f16`/`bf16` are their own distinct types, Copy, with a narrow contract.
    assert!(Type::F16.is_compatible_with(&Type::F16));
    assert!(Type::BF16.is_compatible_with(&Type::BF16));
    // f16 and bf16 are distinct, and neither is compatible with f32/f64.
    assert!(!Type::F16.is_compatible_with(&Type::BF16));
    assert!(!Type::F16.is_compatible_with(&Type::F32));
    assert!(!Type::BF16.is_compatible_with(&Type::F64));

    assert_eq!(Type::F16.to_string(), "f16");
    assert_eq!(Type::BF16.to_string(), "bf16");

    // Half-precision is neither numeric (no arithmetic) nor full-precision float.
    assert!(Type::F16.is_half_float());
    assert!(Type::BF16.is_half_float());
    assert!(!Type::F16.is_numeric());
    assert!(!Type::F16.is_float());
    assert!(!Type::F32.is_half_float());

    // Valid casts: half <-> any numeric type, half <-> half, half -> self.
    assert!(Type::F32.is_valid_cast(&Type::F16)); // f16 as f32
    assert!(Type::F16.is_valid_cast(&Type::F32)); // f32 as f16
    assert!(Type::I32.is_valid_cast(&Type::F16)); // f16 as i32
    assert!(Type::F16.is_valid_cast(&Type::U8)); // u8  as f16
    assert!(Type::BF16.is_valid_cast(&Type::F16)); // f16 as bf16
    assert!(Type::F16.is_valid_cast(&Type::F16));

    // Invalid casts: half <-> bool / char / string.
    assert!(!Type::Bool.is_valid_cast(&Type::F16));
    assert!(!Type::F16.is_valid_cast(&Type::Bool));
    assert!(!Type::Char.is_valid_cast(&Type::F16));
    assert!(!Type::F16.is_valid_cast(&Type::Char));
}

#[test]
fn tuple_type_compatibility_and_display() {
    // Tuples match on equal arity with each element matching.
    let a = Type::Tuple(vec![Type::I32, Type::Bool]);
    let b = Type::Tuple(vec![Type::I32, Type::Bool]);
    let diff_elem = Type::Tuple(vec![Type::I32, Type::I32]);
    let diff_arity = Type::Tuple(vec![Type::I32, Type::Bool, Type::I32]);

    assert!(a.is_compatible_with(&b));
    assert!(!a.is_compatible_with(&diff_elem));
    assert!(!a.is_compatible_with(&diff_arity));
    // A tuple is not compatible with a bare element type.
    assert!(!a.is_compatible_with(&Type::I32));

    assert_eq!(a.to_string(), "(i32, bool)");
    assert_eq!(
        Type::Tuple(vec![Type::F64, Type::Char, Type::U8]).to_string(),
        "(f64, char, u8)"
    );
    // Nested tuple display.
    let nested = Type::Tuple(vec![Type::Tuple(vec![Type::I32, Type::I32]), Type::Bool]);
    assert_eq!(nested.to_string(), "((i32, i32), bool)");
}

#[test]
fn string_type_predicates() {
    // String is NOT numeric, integer, float, or bool
    assert!(!Type::String.is_numeric());
    assert!(!Type::String.is_integer());
    assert!(!Type::String.is_float());
    assert!(!Type::String.is_bool());
    assert!(!Type::String.is_signed_int());
    assert!(!Type::String.is_unsigned_int());
}

#[test]
fn an_anonymous_extent_accepts_any_extent_and_a_name_only_its_own() {
    let anonymous = ArrayLen::Dynamic(None);
    let named = ArrayLen::Dynamic(Some("B".to_string()));
    assert!(ArrayLen::Fixed(3).satisfies(&anonymous));
    assert!(named.satisfies(&anonymous));
    assert!(named.satisfies(&named));
    assert!(!anonymous.satisfies(&named));
    assert!(!ArrayLen::Fixed(3).satisfies(&named));
    assert!(!named.satisfies(&ArrayLen::Fixed(3)));
    assert!(!anonymous.satisfies(&ArrayLen::Fixed(3)));
}

#[test]
fn a_dynamic_axis_aligns_only_with_the_same_name() {
    let anonymous = ArrayLen::Dynamic(None);
    let named = ArrayLen::Dynamic(Some("B".to_string()));
    assert!(named.aligns_with(&named));
    assert!(!anonymous.aligns_with(&anonymous));
    assert!(!named.aligns_with(&ArrayLen::Dynamic(Some("C".to_string()))));
    assert!(!named.aligns_with(&ArrayLen::Fixed(1)));
    assert!(ArrayLen::Fixed(4).aligns_with(&ArrayLen::Fixed(4)));
}

#[test]
fn a_dynamic_extent_displays_as_its_written_name() {
    assert_eq!(ArrayLen::Dynamic(None).to_string(), "?");
    assert_eq!(ArrayLen::Dynamic(Some("B".to_string())).to_string(), "?B");
}
