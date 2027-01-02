use super::{substitute_shape, unify_tensor_shape};
use crate::types::{ArrayLen, TensorAxis, Type};
use std::collections::HashMap;

fn axis(extent: ArrayLen) -> TensorAxis {
    TensorAxis { name: None, extent }
}

fn fixed(extents: &[usize]) -> Vec<TensorAxis> {
    extents.iter().map(|e| axis(ArrayLen::Fixed(*e))).collect()
}

fn splice(name: &str) -> TensorAxis {
    axis(ArrayLen::Splice(name.to_string()))
}

fn param(name: &str) -> TensorAxis {
    axis(ArrayLen::Param(name.to_string()))
}

#[test]
fn a_splice_takes_the_axes_the_entries_around_it_leave() {
    let mut subst = HashMap::new();
    let template = [param("B"), splice("S"), param("N")];
    assert!(unify_tensor_shape(
        &template,
        &fixed(&[2, 3, 4, 5]),
        &mut subst
    ));
    assert_eq!(subst["B"], Type::ConstValue(2));
    assert_eq!(subst["N"], Type::ConstValue(5));
    assert_eq!(subst["S"], Type::Shape(fixed(&[3, 4])));
    assert_eq!(substitute_shape(&template, &subst), fixed(&[2, 3, 4, 5]));
}

#[test]
fn a_splice_may_take_no_axes_but_not_fewer() {
    let mut subst = HashMap::new();
    assert!(unify_tensor_shape(
        &[splice("S"), param("N")],
        &fixed(&[7]),
        &mut subst
    ));
    assert_eq!(subst["S"], Type::Shape(Vec::new()));
    let mut subst = HashMap::new();
    assert!(!unify_tensor_shape(
        &[param("M"), splice("S"), param("N")],
        &fixed(&[7]),
        &mut subst
    ));
}

#[test]
fn a_callers_own_splice_is_passed_on_by_name() {
    let mut subst = HashMap::new();
    let caller = [splice("R"), axis(ArrayLen::Fixed(3))];
    assert!(unify_tensor_shape(&[splice("S")], &caller, &mut subst));
    assert_eq!(subst["S"], Type::Shape(caller.to_vec()));
    let mut subst = HashMap::new();
    assert!(unify_tensor_shape(
        &[splice("S")],
        &[splice("R")],
        &mut subst
    ));
    assert_eq!(subst["S"], Type::Generic("R".to_string()));
    assert_eq!(
        substitute_shape(&[splice("S"), param("N")], &subst)[0],
        splice("R")
    );
}

#[test]
fn a_dynamic_axis_binds_no_splice() {
    let mut subst = HashMap::new();
    let found = [axis(ArrayLen::Dynamic(None)), axis(ArrayLen::Fixed(2))];
    assert!(!unify_tensor_shape(
        &[splice("S"), param("N")],
        &found,
        &mut subst
    ));
}

#[test]
fn an_extent_parameter_passes_on_the_callers_own() {
    let mut subst = HashMap::new();
    assert!(unify_tensor_shape(&[param("N")], &[param("M")], &mut subst));
    assert_eq!(subst["N"], Type::Generic("M".to_string()));
}
