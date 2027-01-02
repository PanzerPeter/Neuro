// Struct literals, newtype construction, and field reads.
//
// Reached from the `check_expr` dispatch in this module's `mod.rs`. Every file
// here adds methods to the same `impl TypeChecker` block.

use super::TypeChecker;
use crate::errors::TypeError;
use crate::types::Type;
use ast_types::{Expr, FieldInit};
use shared_types::{Identifier, Span};
use std::collections::HashMap;

impl TypeChecker {
    /// Type-check a newtype construction `Name(value)`: exactly one argument,
    /// whose type must match the newtype's inner type. Yields the newtype.
    pub(super) fn check_newtype_construction(
        &mut self,
        name: &str,
        inner: &Type,
        args: &[ast_types::Expr],
        span: shared_types::Span,
    ) -> Type {
        if args.len() != 1 {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 1,
                found: args.len(),
                span,
            });
            // Still type-check any arguments so their own errors surface.
            for arg in args {
                let _ = self.check_expr(arg, Some(inner));
            }
            return Type::Newtype(name.to_string());
        }

        if let Some(arg_ty) = self.check_expr(&args[0], Some(inner))
            && !arg_ty.is_compatible_with(inner)
        {
            self.record_error(TypeError::Mismatch {
                expected: inner.clone(),
                found: arg_ty,
                span: args[0].span(),
            });
        }
        self.record_move(&args[0]);
        Type::Newtype(name.to_string())
    }

    /// Type-check a generic struct literal: infer each type parameter by
    /// unifying the template's field types against the provided field values, then
    /// monomorphize into a concrete instance. Type arguments are Copy-restricted
    /// (enforced by [`Self::instantiate_generic_struct`]).
    pub(super) fn check_generic_struct_literal(
        &mut self,
        name: &shared_types::Identifier,
        fields: &[ast_types::FieldInit],
        base: &Option<Box<ast_types::Expr>>,
        expected: Option<&Type>,
        span: shared_types::Span,
    ) -> Type {
        let template_fields = self
            .struct_defs
            .get(&name.name)
            .cloned()
            .unwrap_or_default();
        let instance_fields = self.expected_struct_instance_fields(&name.name, expected);
        let generics: Vec<String> = self
            .generic_structs
            .get(&name.name)
            .map(|d| d.generics.iter().map(|g| g.name.name.clone()).collect())
            .unwrap_or_default();

        let mut subst: HashMap<String, Type> = HashMap::new();
        let mut recheck = Vec::new();
        let mut seen: HashMap<String, Span> = HashMap::new();
        for ast_types::FieldInit {
            name: fname,
            value,
            span: fspan,
        } in fields
        {
            if seen.insert(fname.name.clone(), *fspan).is_some() {
                self.record_error(TypeError::DuplicateStructField {
                    field_name: fname.name.clone(),
                    span: *fspan,
                });
                continue;
            }
            match template_fields.iter().find(|(n, _)| n == &fname.name) {
                Some((_, expected)) => {
                    self.reject_private_field(&name.name, &fname.name, *fspan);
                    let expected = expected.clone();
                    // A field whose type is fully concrete (mentions no type/const
                    // parameter) gives the value its contextual type so a bare literal
                    // infers correctly; a parameterized field takes its type from the
                    // instance the context names, and with no such context is checked
                    // with no expectation so it drives inference instead.
                    let instance_ty = instance_fields
                        .as_ref()
                        .and_then(|f| f.iter().find(|(n, _)| n == &fname.name))
                        .map(|(_, t)| t);
                    // A sized array with a concrete element (`[f32; CAP]`) still types a
                    // literal's elements; its length binds the parameter.
                    let expected_ctx = match instance_ty {
                        Some(concrete) => Some(concrete),
                        None if self.mentions_type_parameter(&expected) => match &expected {
                            Type::Array { element, .. }
                                if !self.mentions_type_parameter(element) =>
                            {
                                Some(&expected)
                            }
                            _ => None,
                        },
                        None => Some(&expected),
                    };
                    let actual = self
                        .check_expr(value, expected_ctx)
                        .unwrap_or(Type::Unknown);
                    let unified = matches!(actual, Type::Unknown)
                        || self.unify_generic(&expected, &actual, &mut subst);
                    if unified && crate::type_checkers::declarations::writes_extent_expr(&expected)
                    {
                        recheck.push((expected.clone(), actual.clone(), value.span()));
                    }
                    if !unified {
                        let expected = self.substitute_generic(&expected, &subst, value.span());
                        self.record_error(TypeError::Mismatch {
                            expected,
                            found: actual,
                            span: value.span(),
                        });
                    }
                    self.record_move(value);
                }
                None => {
                    self.record_error(TypeError::UnknownField {
                        struct_name: name.name.clone(),
                        field_name: fname.name.clone(),
                        span: *fspan,
                    });
                    let _ = self.check_expr(value, None);
                }
            }
        }

        // An extent expression is compared once every field has bound what it can.
        for (expected, actual, field_span) in recheck {
            if !matches!(actual, Type::Unknown)
                && !self.unify_generic(&expected, &actual, &mut subst)
            {
                let expected = self.substitute_generic(&expected, &subst, field_span);
                self.record_error(TypeError::Mismatch {
                    expected,
                    found: actual,
                    span: field_span,
                });
            }
        }

        // Without a `..base` source every field must be provided.
        if base.is_none() {
            for (field_name, _) in &template_fields {
                if !seen.contains_key(field_name) {
                    self.record_error(TypeError::MissingStructField {
                        struct_name: name.name.clone(),
                        field_name: field_name.clone(),
                        span,
                    });
                }
            }
        }

        // Every type parameter must have been inferred from a field value.
        let mut args = Vec::with_capacity(generics.len());
        for g in &generics {
            match subst.get(g) {
                Some(t) => args.push(t.clone()),
                None => return Type::Unknown,
            }
        }

        let inst = self.instantiate_generic(&name.name, &args, span);

        // A `..base` source, when present, must be the same monomorphized instance.
        if let Some(base_expr) = base {
            self.reject_private_update(&name.name, &seen, span);
            if let Some(base_ty) = self.check_expr(base_expr, Some(&inst))
                && !base_ty.is_compatible_with(&inst)
            {
                self.record_error(TypeError::Mismatch {
                    expected: inst.clone(),
                    found: base_ty,
                    span: base_expr.span(),
                });
            }
            self.record_update_base_move(&template_fields, &seen, base_expr);
        }

        inst
    }

    /// The concrete fields of the instance of generic struct `base` that `expected`
    /// names, if it names one. An annotation or a return type types the literals it
    /// covers, so `val w: W<i64> = W { a: 5 }` reads `5` as an `i64`, the way
    /// `Option::Some(5)` does under `Option<i64>`.
    fn expected_struct_instance_fields(
        &self,
        base: &str,
        expected: Option<&Type>,
    ) -> Option<Vec<(String, Type)>> {
        let Some(Type::Struct(instance)) = expected else {
            return None;
        };
        let names_base = instance
            .strip_prefix(base)
            .is_some_and(|rest| rest.starts_with('<'));
        if !names_base {
            return None;
        }
        self.struct_defs.get(instance).cloned()
    }

    pub(super) fn check_struct_literal_expr(
        &mut self,
        name: &Identifier,
        fields: &[FieldInit],
        base: &Option<Box<Expr>>,
        expected: Option<&Type>,
        span: &Span,
    ) -> Option<Type> {
        // A generic struct literal `Pair { first: 1, second: 2.0 }` infers its
        // type arguments from the field values and monomorphizes.
        if self.is_generic_struct(&name.name) {
            return Some(self.check_generic_struct_literal(name, fields, base, expected, *span));
        }

        let Some(def) = self.struct_defs.get(&name.name).cloned() else {
            self.record_error(TypeError::UnknownStruct {
                name: name.name.clone(),
                span: name.span,
            });
            return None;
        };

        // Track which fields have been provided to detect duplicates and missing fields
        let mut seen: HashMap<String, Span> = HashMap::new();
        for FieldInit {
            name: fname,
            value,
            span: fspan,
        } in fields
        {
            if let Some(prev_span) = seen.insert(fname.name.clone(), *fspan) {
                let _ = prev_span;
                self.record_error(TypeError::DuplicateStructField {
                    field_name: fname.name.clone(),
                    span: *fspan,
                });
                continue;
            }

            let expected_field_ty = def
                .iter()
                .find(|(n, _)| n == &fname.name)
                .map(|(_, t)| t.clone());

            if let Some(ref expected_ty) = expected_field_ty {
                self.reject_private_field(&name.name, &fname.name, *fspan);
                // Each literal binds the struct's dynamic names afresh, so a field takes any
                // extent at its axis: the run-time check that the names agree is the value's.
                let anonymous = self.anonymize_dynamic(expected_ty, value.span());
                if let Some(actual_ty) = self.check_expr(value, Some(&anonymous))
                    && !self.assignable(&actual_ty, &anonymous)
                {
                    self.record_error(TypeError::Mismatch {
                        expected: expected_ty.clone(),
                        found: actual_ty,
                        span: value.span(),
                    });
                }
                self.record_move(value);
            } else {
                self.record_error(TypeError::UnknownField {
                    struct_name: name.name.clone(),
                    field_name: fname.name.clone(),
                    span: *fspan,
                });
                // Still check the value expression for cascaded errors
                let _ = self.check_expr(value, None);
            }
        }

        // A `..base` source supplies every unlisted field, so missing
        // fields are only an error for a plain literal. The base itself
        // must be the same struct type.
        if let Some(base_expr) = base {
            self.reject_private_update(&name.name, &seen, *span);
            let expected = Type::Struct(name.name.clone());
            if let Some(base_ty) = self.check_expr(base_expr, Some(&expected))
                && !base_ty.is_compatible_with(&expected)
            {
                self.record_error(TypeError::Mismatch {
                    expected,
                    found: base_ty,
                    span: base_expr.span(),
                });
            }
            self.record_update_base_move(&def, &seen, base_expr);
        } else {
            for (field_name, _) in &def {
                if !seen.contains_key(field_name) {
                    self.record_error(TypeError::MissingStructField {
                        struct_name: name.name.clone(),
                        field_name: field_name.clone(),
                        span: *span,
                    });
                }
            }
        }

        Some(Type::Struct(name.name.clone()))
    }

    /// Record the move `Point { x: 1.0, ..p }` performs on `p`.
    ///
    /// `..base` supplies every field the literal does not list, so it moves each
    /// of them out of `base`. A single move-tracked one leaves `base` partially
    /// moved and unusable as a whole; when every unlisted field is `Copy` nothing
    /// moves and `base` stays valid.
    fn record_update_base_move(
        &mut self,
        fields: &[(String, Type)],
        listed: &HashMap<String, Span>,
        base: &Expr,
    ) {
        let supplies_owned = fields
            .iter()
            .filter(|(name, _)| !listed.contains_key(name))
            .any(|(_, ty)| self.is_type_move_tracked(ty));

        if supplies_owned {
            self.record_move(base);
        }
    }

    pub(super) fn check_field_access_expr(
        &mut self,
        object: &Expr,
        field: &Identifier,
        span: &Span,
    ) -> Option<Type> {
        if let Some(position) = self.check_grid_position(object, field) {
            return Some(position);
        }
        let obj_ty = self.check_expr(object, None).unwrap_or(Type::Unknown);
        if matches!(obj_ty, Type::Unknown) {
            return Some(Type::Unknown);
        }
        if matches!(obj_ty.referent(), Type::GridPosition) {
            return Some(self.check_grid_axis(field));
        }

        // A field is read through every borrow, as a method receiver is: `r.field` on
        // `r: &Struct` and on `rr: & &Struct` both read the referent's field.
        let struct_name = match obj_ty.auto_deref().referent() {
            Type::Struct(n) => n.clone(),
            other => {
                self.record_error(TypeError::UnknownField {
                    struct_name: other.to_string(),
                    field_name: field.name.clone(),
                    span: *span,
                });
                return Some(Type::Unknown);
            }
        };

        let def = self.struct_defs.get(&struct_name).cloned();
        if let Some(def) = def {
            if let Some((_, field_ty)) = def.iter().find(|(n, _)| n == &field.name) {
                self.reject_private_field(&struct_name, &field.name, field.span);
                self.note_temporary_drop_part(object, &obj_ty, field_ty, *span);
                self.note_temporary_borrow_part(object, &obj_ty, field_ty, *span);
                // The extent belongs to the value, not the struct type: a read sees the
                // field at any extent its name had, and the name itself is not in scope here.
                Some(self.anonymize_dynamic(field_ty, *span))
            } else {
                self.record_error(TypeError::UnknownField {
                    struct_name,
                    field_name: field.name.clone(),
                    span: field.span,
                });
                Some(Type::Unknown)
            }
        } else {
            self.record_error(TypeError::UnknownStruct {
                name: struct_name,
                span: *span,
            });
            Some(Type::Unknown)
        }
    }
}
