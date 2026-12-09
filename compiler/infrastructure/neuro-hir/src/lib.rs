//! Typed High-Level IR (HIR).
//!
//! Infrastructure crate defining the **typed HIR**: the stable, backend-agnostic
//! contract between the frontend (parser + type checker) and every backend. Both
//! `llvm-backend` (scalar / control-flow path) and `mlir-backend` (tensor / GPU
//! path) lower from this HIR rather than from the AST.
//!
//! # Relationship to the AST
//!
//! The HIR mirrors the surface AST ([`ast_types`]) one-to-one in structure, with
//! two defining differences:
//!
//! - **Every expression carries its resolved type** ([`HirExpr::ty`]). Types are
//!   fully resolved [`HirType`]s, never unresolved name annotations, and there is
//!   no error-recovery `Unknown` variant: a program that reaches the HIR has
//!   type-checked.
//! - **Syntactic noise is normalized away**: the parenthesis grouping node is
//!   dropped, since tree structure already encodes grouping.
//!
//! This crate is pure data with no business logic, following the same VSA
//! infrastructure pattern as [`ast_types`]. `hir-lowering` produces it and the
//! backends consume it; this crate is only the shared type contract they exchange.

pub mod expressions;
pub mod items;
pub mod statements;
pub mod types;

pub use expressions::{
    HirDistribution, HirExpr, HirExprKind, HirExtent, HirFieldInit, HirGridIndex, HirInterpPart,
    HirMatchArm, HirMatchBinding, HirMatchTest, HirMathOp, HirPatternStep, HirReduceOp,
    HirSortKind, HirSquareKind, HirTensorApply, HirTensorAxis, REDUCE_LANES, SHORT_LANES,
};
pub use items::{
    HirCapture, HirClosure, HirConst, HirEnum, HirEnumField, HirEnumVariant, HirField, HirFunction,
    HirImpl, HirItem, HirMethod, HirParam, HirProgram, HirSelfParam, HirStruct, HirTarget,
    HirTrait,
};
pub use statements::{HirPlace, HirStmt, MapView};

/// The hidden trailing `string` parameter of a `@track_caller` function. Every direct call
/// fills it with the location of the call (or, from inside another such function, passes its
/// own on), and a `panic`, `assert` or `unreachable` in the function's own body reports it in
/// place of where it is written.
pub const CALLER_LOCATION_PARAM: &str = "__caller_location";
pub use types::{AxisNames, HirCollectionKind, HirType, extent_display, static_shape};

#[cfg(test)]
mod tests {
    use super::*;
    use ast_types::BinaryOp;
    use shared_types::{Literal, Span};

    fn span() -> Span {
        Span::new(0, 1)
    }

    #[test]
    fn type_display_covers_scalars_and_composites() {
        assert_eq!(HirType::I32.to_string(), "i32");
        assert_eq!(HirType::F64.to_string(), "f64");
        assert_eq!(HirType::Bool.to_string(), "bool");
        assert_eq!(HirType::String.to_string(), "string");
        assert_eq!(HirType::Struct("Point".to_string()).to_string(), "Point");
        assert_eq!(
            HirType::Reference {
                inner: Box::new(HirType::String),
                mutable: false,
            }
            .to_string(),
            "&string"
        );
        assert_eq!(
            HirType::Reference {
                inner: Box::new(HirType::I32),
                mutable: true,
            }
            .to_string(),
            "&mut i32"
        );
        assert_eq!(
            HirType::Array {
                element: Box::new(HirType::I64),
                size: 3,
            }
            .to_string(),
            "[i64; 3]"
        );
        assert_eq!(
            HirType::Function {
                params: vec![HirType::I32, HirType::Bool],
                ret: Box::new(HirType::Void),
            }
            .to_string(),
            "fn(i32, bool) -> void"
        );
    }

    #[test]
    fn referent_peels_exactly_one_reference_layer() {
        let r = HirType::Reference {
            inner: Box::new(HirType::I32),
            mutable: true,
        };
        assert_eq!(r.referent(), &HirType::I32);
        // A non-reference returns itself unchanged.
        assert_eq!(HirType::I32.referent(), &HirType::I32);
    }

    #[test]
    fn expression_carries_resolved_type() {
        let lit = HirExpr::new(
            HirExprKind::Literal(Literal::Integer(1, None)),
            HirType::I32,
            span(),
        );
        let sum = HirExpr::new(
            HirExprKind::Binary {
                op: BinaryOp::Add,
                left: Box::new(lit.clone()),
                right: Box::new(lit),
            },
            HirType::I32,
            span(),
        );
        assert_eq!(sum.ty, HirType::I32);
        // Equality is structural, so an identically-built node compares equal.
        assert_eq!(sum, sum.clone());
    }

    #[test]
    fn tensor_types_compare_equal_whatever_their_axis_names() {
        // Axis names ride along outside type identity; a derived PartialEq would break this.
        let tensor = |names: Vec<Option<&str>>| HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![Some(2), Some(3)],
            names: AxisNames(names.into_iter().map(|n| n.map(str::to_string)).collect()),
        };
        assert_eq!(
            tensor(vec![Some("rows"), Some("cols")]),
            tensor(vec![None, Some("width")])
        );
        assert_ne!(
            tensor(vec![]),
            HirType::Tensor {
                element: Box::new(HirType::F32),
                shape: vec![Some(3), Some(2)],
                names: AxisNames::default(),
            }
        );
    }

    #[test]
    fn program_assembles_a_typed_function() {
        // func answer() -> i32 { return 42 }
        let body = vec![HirStmt::Return {
            value: Some(HirExpr::new(
                HirExprKind::Literal(Literal::Integer(42, None)),
                HirType::I32,
                span(),
            )),
            span: span(),
        }];
        let program = HirProgram {
            items: vec![HirItem::Function(HirFunction {
                name: "answer".to_string(),
                params: vec![],
                return_type: HirType::I32,
                body,
                target: HirTarget::Host,
                span: span(),
                result_extents: Vec::new(),
            })],
        };

        let HirItem::Function(f) = &program.items[0] else {
            panic!("expected a function item");
        };
        assert_eq!(f.name, "answer");
        assert_eq!(f.return_type, HirType::I32);
        assert_eq!(f.body.len(), 1);
    }
}
