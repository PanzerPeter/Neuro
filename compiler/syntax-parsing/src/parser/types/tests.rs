use crate::errors::ParseError;
use crate::parse;
use ast_types::{GenericArg, Item, Stmt, TensorDim, TensorExtent, Type};

/// An unnamed axis of a literal extent, the shape a test without dimension names writes.
fn dim(extent: usize) -> TensorDim {
    TensorDim {
        name: None,
        extent: TensorExtent::Literal(extent),
    }
}

/// The declared type of the first `val` in the first function body.
fn first_var_type(items: &[Item]) -> Option<Type> {
    for item in items {
        if let Item::Function(func) = item {
            for stmt in &func.body {
                if let Stmt::VarDecl { ty, .. } = stmt {
                    return ty.clone();
                }
            }
        }
    }
    None
}

/// Regression: the span of a generic type application ended at its last argument,
/// leaving the closing `>` out of every diagnostic that pointed at the type.
#[test]
fn generic_type_span_covers_the_closing_angle_bracket() {
    let src = "func main() -> i32 { val b: Box<i32> = 0\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    let Type::Generic { span, .. } = ty else {
        panic!("expected a generic type application, got {ty:?}");
    };
    assert_eq!(&src[span.start..span.end], "Box<i32>");
}

#[test]
fn slice_type_parses_without_a_length() {
    let src = "func sum(xs: &[i32]) -> i32 { return 0 }";
    let items = parse(src).expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Reference { inner, mutable, .. } = &func.params[0].ty else {
        panic!("expected a reference parameter type");
    };
    assert!(!mutable);
    let Type::Slice { element, span } = inner.as_ref() else {
        panic!("expected a slice referent, got {inner:?}");
    };
    assert!(matches!(element.as_ref(), Type::Named(id) if id.name == "i32"));
    assert_eq!(&src[span.start..span.end], "[i32]");
}

#[test]
fn mutable_slice_type_parses() {
    let src = "func fill(xs: &mut [u8]) { }";
    let items = parse(src).expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Reference { inner, mutable, .. } = &func.params[0].ty else {
        panic!("expected a reference parameter type");
    };
    assert!(mutable);
    assert!(matches!(inner.as_ref(), Type::Slice { .. }));
}

/// `[T; N]` keeps its own shape now that `[T]` shares the opening bracket.
#[test]
fn sized_array_type_still_parses() {
    let src = "func main() -> i32 { val a: [i32; 3] = [1, 2, 3]\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    assert!(matches!(ty, Type::Array { .. }));
}

#[test]
fn multi_argument_generic_type_span_covers_the_closing_angle_bracket() {
    let src = "func main() -> i32 { val p: Pair<i32, bool> = 0\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    let Type::Generic { span, .. } = ty else {
        panic!("expected a generic type application, got {ty:?}");
    };
    assert_eq!(&src[span.start..span.end], "Pair<i32, bool>");
}

#[test]
fn tensor_type_parses_element_and_static_shape() {
    let src = "func main() -> i32 { val m: Tensor<f32, [2, 3]> = 0\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    let Type::Tensor {
        element_type,
        shape,
        span,
    } = ty
    else {
        panic!("expected a tensor type, got {ty:?}");
    };
    assert!(matches!(element_type.as_ref(), Type::Named(id) if id.name == "f32"));
    assert_eq!(shape, vec![dim(2), dim(3)]);
    assert_eq!(&src[span.start..span.end], "Tensor<f32, [2, 3]>");
}

#[test]
fn rank_zero_tensor_type_parses_with_an_empty_shape() {
    let src = "func main() -> i32 { val s: Tensor<f32, []> = 0\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    let Type::Tensor { shape, .. } = ty else {
        panic!("expected a tensor type, got {ty:?}");
    };
    assert!(shape.is_empty());
}

#[test]
fn higher_rank_tensor_type_parses() {
    let src = "func load(x: Tensor<f32, [3, 224, 224]>) { }";
    let items = parse(src).expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(shape, &vec![dim(3), dim(224), dim(224)]);
}

/// A shape argument is what marks a tensor, so `[T; N]` and `[T]` type arguments
/// must still reach `parse_type` unchanged.
#[test]
fn bracketed_type_argument_is_still_an_array_or_slice() {
    let src = "func main() -> i32 { val b: Box<[i32; 3]> = 0\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    let Type::Generic { args, .. } = ty else {
        panic!("expected a generic type application, got {ty:?}");
    };
    assert!(matches!(&args[0], GenericArg::Type(Type::Array { .. })));
}

#[test]
fn a_shape_argument_on_another_type_is_a_shape_generic_argument() {
    let items = parse("func f(x: Grid<f32, [2, ..S]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Generic { args, .. } = &func.params[0].ty else {
        panic!("expected a generic type application");
    };
    let GenericArg::Shape { dims, .. } = &args[1] else {
        panic!("expected a shape argument, got {:?}", args[1]);
    };
    assert!(matches!(&dims[1].extent, TensorExtent::Splice(id) if id.name == "S"));
}

#[test]
fn a_bare_shape_name_is_the_whole_shape() {
    let items =
        parse("func f<S>(x: Tensor<f32, S>, y: Tensor<f32, [..S, 4]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert!(
        matches!(&shape[..], [d] if matches!(&d.extent, TensorExtent::Splice(id) if id.name == "S"))
    );
    let Type::Tensor { shape, .. } = &func.params[1].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(shape.len(), 2);
    assert!(matches!(
        func.generics[0].kind,
        ast_types::GenericParamKind::Shape
    ));
}

/// A path to `Tensor` keeps its name so resolution can check it, and its shape,
/// including a bare shape parameter, is read the same as for the unqualified form.
#[test]
fn a_qualified_tensor_keeps_its_path_and_its_shape() {
    let items = parse("func f<S>(x: std::prelude::Tensor<f32, S>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Generic { name, args, .. } = &func.params[0].ty else {
        panic!("expected a generic type, got {:?}", func.params[0].ty);
    };
    assert_eq!(name.name, "std::prelude::Tensor");
    let [GenericArg::Type(_), GenericArg::Shape { dims, .. }] = &args[..] else {
        panic!("expected an element type and a shape, got {args:?}");
    };
    assert!(
        matches!(&dims[..], [d] if matches!(&d.extent, TensorExtent::Splice(id) if id.name == "S"))
    );
    assert!(matches!(
        func.generics[0].kind,
        ast_types::GenericParamKind::Shape
    ));
}

#[test]
fn a_splice_takes_no_dimension_name() {
    assert!(parse("func f<S>(x: Tensor<f32, [b: ..S]>) { }").is_err());
}

#[test]
fn tensor_without_an_element_type_is_rejected() {
    let err = parse("func f(x: Tensor<[2, 2]>) { }").expect_err("rejected");
    assert!(
        matches!(err, ParseError::TensorTypeArity { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn tensor_with_a_third_argument_is_rejected() {
    let err = parse("func f(x: Tensor<f32, [2, 2], i32>) { }").expect_err("rejected");
    assert!(
        matches!(err, ParseError::TensorTypeArity { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn negative_tensor_dimension_is_rejected() {
    let err = parse("func f(x: Tensor<f32, [2, -1]>) { }").expect_err("rejected");
    assert!(
        matches!(&err, ParseError::UnexpectedToken { expected, .. }
            if expected.contains("tensor dimension")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn a_named_tensor_dimension_parses_as_a_shape_parameter() {
    let items = parse("func f<N>(x: Tensor<f32, [2, N]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[0], dim(2));
    assert!(matches!(&shape[1].extent, TensorExtent::Param(id) if id.name == "N"));
    assert!(shape[1].name.is_none());
}

#[test]
fn a_dimension_name_parses_alongside_its_extent() {
    let src = "func f(x: Tensor<f32, [batch: 32, embed: 768]>) { }";
    let items = parse(src).expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(shape.len(), 2);
    assert_eq!(
        shape[0].name.as_ref().map(|n| n.name.as_str()),
        Some("batch")
    );
    assert_eq!(shape[0].extent, TensorExtent::Literal(32));
    assert_eq!(
        shape[1].name.as_ref().map(|n| n.name.as_str()),
        Some("embed")
    );
    assert_eq!(shape[1].extent, TensorExtent::Literal(768));
}

#[test]
fn a_question_mark_parses_as_a_dynamic_extent() {
    let items = parse("func f(x: Tensor<f32, [?, 784]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(shape.len(), 2);
    assert!(matches!(shape[0].extent, TensorExtent::Dynamic(_)));
    assert!(shape[0].name.is_none());
    assert_eq!(shape[1].extent, TensorExtent::Literal(784));
}

/// `?B` is a `?` followed by a name: a named dynamic extent, which re-kinds nothing
/// into a generic parameter.
#[test]
fn a_dynamic_extent_may_be_named() {
    let items = parse("func f(x: Tensor<f32, [batch: ?B, 784]>, y: Tensor<i32, [?B]>) { }")
        .expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert!(matches!(&shape[0].extent, TensorExtent::NamedDynamic(id) if id.name == "B"));
    assert_eq!(
        shape[0].name.as_ref().map(|n| n.name.as_str()),
        Some("batch")
    );
    assert!(func.generics.is_empty());
}

/// A `?` axis documents itself like any other: the name and the extent are
/// independent, so `[batch: ?]` is both named and dynamic.
#[test]
fn a_named_axis_may_be_dynamic() {
    let items = parse("func f(x: Tensor<f32, [batch: ?, embed: 768]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(
        shape[0].name.as_ref().map(|n| n.name.as_str()),
        Some("batch")
    );
    assert!(matches!(shape[0].extent, TensorExtent::Dynamic(_)));
    // A `?` is not a name, so it re-kinds nothing into a shape parameter.
    assert!(func.generics.is_empty());
}

/// The colon is the whole distinction: `[N]` names the extent, `[batch: N]` names
/// the axis and leaves `N` as the extent.
#[test]
fn a_named_axis_may_still_take_a_shape_parameter_as_its_extent() {
    let items = parse("func f<N>(x: Tensor<f32, [batch: N]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(
        shape[0].name.as_ref().map(|n| n.name.as_str()),
        Some("batch")
    );
    assert!(matches!(&shape[0].extent, TensorExtent::Param(id) if id.name == "N"));
    // The extent re-kinds the generic; the axis name is not a parameter at all.
    assert_eq!(func.generics.len(), 1);
    assert!(matches!(
        func.generics[0].kind,
        ast_types::GenericParamKind::Extent
    ));
}

/// A shape parameter used only as a dimension extent is re-kinded to an extent
/// parameter.
#[test]
fn a_shape_parameter_is_re_kinded_to_an_extent() {
    let items = parse("func f<N>(x: Tensor<f32, [N, N]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let [param] = &func.generics[..] else {
        panic!("expected one generic parameter, got {:?}", func.generics);
    };
    assert_eq!(param.kind, ast_types::GenericParamKind::Extent);
}

/// A type parameter used only in ordinary positions keeps its kind: the re-kinding
/// is driven by the shape positions the signature actually writes.
#[test]
fn a_type_parameter_outside_a_shape_keeps_its_kind() {
    let items = parse("func f<T>(x: T) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let [param] = &func.generics[..] else {
        panic!("expected one generic parameter");
    };
    assert!(matches!(param.kind, ast_types::GenericParamKind::Type));
}

/// A `?` is claimed as a shape wherever it appears in the list, so a static axis
/// before it does not decide how the rest is read.
#[test]
fn a_dynamic_axis_parses_after_a_static_one() {
    let items = parse("func f(x: Tensor<f32, [2, ?]>) { }").expect("parses");
    let Some(Item::Function(func)) = items.first() else {
        panic!("expected a function item");
    };
    let Type::Tensor { shape, .. } = &func.params[0].ty else {
        panic!("expected a tensor parameter type");
    };
    assert_eq!(shape[0].extent, TensorExtent::Literal(2));
    assert!(matches!(shape[1].extent, TensorExtent::Dynamic(_)));
}

/// A shape is not a type, so `?` still fails loudly where a type belongs.
#[test]
fn a_question_mark_is_not_a_type() {
    let err = parse("func f(x: ?) { }").expect_err("rejected");
    assert!(
        matches!(&err, ParseError::UnexpectedToken { .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn self_assoc_path_carries_its_qualifier_and_spans_both_halves() {
    let src = "func main() -> i32 { val x: Self::Item = 0\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    let Type::Named(ident) = ty else {
        panic!("expected a named type, got {ty:?}");
    };
    assert_eq!(ident.name, "Self::Item");
    assert_eq!(&src[ident.span.start..ident.span.end], "Self::Item");
}

/// The initializer expression of the first `val` in the first function body.
fn first_var_init(items: &[Item]) -> Option<ast_types::Expr> {
    for item in items {
        if let Item::Function(func) = item {
            for stmt in &func.body {
                if let Stmt::VarDecl { init, .. } = stmt {
                    return init.clone();
                }
            }
        }
    }
    None
}

#[test]
fn a_tensor_turbofish_constructor_parses_as_a_call_on_a_path() {
    let src = "func main() -> i32 { val z = Tensor::<f32, [3, 3]>::zeros()\n return 0 }";
    let items = parse(src).expect("parses");
    let init = first_var_init(&items).expect("has a var decl");
    let ast_types::Expr::Call {
        func,
        type_args,
        args,
        ..
    } = init
    else {
        panic!("expected a call, got {init:?}");
    };
    assert!(args.is_empty());
    let [
        GenericArg::Type(Type::Tensor {
            element_type,
            shape,
            ..
        }),
    ] = &type_args[..]
    else {
        panic!("expected one tensor type argument, got {type_args:?}");
    };
    assert!(matches!(**element_type, Type::Named(ref i) if i.name == "f32"));
    assert_eq!(*shape, vec![dim(3), dim(3)]);
    let ast_types::Expr::Path {
        type_name, member, ..
    } = *func
    else {
        panic!("expected a path callee");
    };
    assert_eq!(type_name.name, "Tensor");
    assert_eq!(member.name, "zeros");
}

/// A rank-0 constructor is spelled with an empty shape, which is also the one
/// shape argument that carries no integer to key on.
#[test]
fn a_rank_zero_turbofish_constructor_parses() {
    let src = "func main() -> i32 { val s = Tensor::<f32, []>::scalar(1.0)\n return 0 }";
    let items = parse(src).expect("parses");
    let init = first_var_init(&items).expect("has a var decl");
    let ast_types::Expr::Call { type_args, .. } = init else {
        panic!("expected a call");
    };
    let [GenericArg::Type(Type::Tensor { shape, .. })] = &type_args[..] else {
        panic!("expected one tensor type argument");
    };
    assert!(shape.is_empty());
}

/// Without a shape the turbofish names no tensor, so the arity error fires rather
/// than the form being read as a plain generic application.
#[test]
fn a_tensor_turbofish_without_a_shape_is_an_arity_error() {
    let src = "func main() -> i32 { val z = Tensor::<f32>::zeros()\n return 0 }";
    let err = parse(src).expect_err("should not parse");
    assert!(
        matches!(&err, ParseError::TensorTypeArity { .. }),
        "unexpected error: {err:?}"
    );
}
