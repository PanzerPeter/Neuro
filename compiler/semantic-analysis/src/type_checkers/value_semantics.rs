// What a type's values do: copy or move on assignment, and compare, clone or render by derive.

use crate::types::{FunctionMode, Type};

use super::{TypeChecker, derivable};

impl TypeChecker {
    /// Whether a value of `ty` is `Copy`: duplicated on assignment rather than moved.
    ///
    /// Primitive scalars are always Copy; `string` never is; a struct is Copy only when it
    /// derives `Copy`. Other type forms (functions, void, unknown) are not Copy receivers
    /// in any move-tracked position, so the distinction is immaterial for them.
    pub(crate) fn is_type_copy(&self, ty: &Type) -> bool {
        self.copy_within(ty, &mut Vec::new())
    }

    /// [`Self::is_type_copy`], carrying the enums whose payloads are being asked about. A
    /// recursive enum is refused as unsized, but it is still registered, so the question
    /// can meet it again before that diagnostic ends compilation.
    fn copy_within(&self, ty: &Type, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::String | Type::Void | Type::Function { .. } | Type::Unknown => false,
            // An abstract type parameter answers for every instantiation at once, and a
            // generic body is checked exactly once, so without a `Copy` bound the only
            // sound answer is the conservative one. A caller whose position IS
            // re-validated per instance (a `@derive(Copy)` field scan) defers explicitly
            // at its own site instead, as `is_debug_renderable` does.
            Type::Generic(name) => self.has_copy_bound(name),
            Type::Struct(name) => self.struct_copies(name, visiting),
            // A newtype forwards `Copy` from its inner type. Cycles are
            // rejected at registration, so this recursion terminates.
            Type::Newtype(name) => self
                .newtype_defs
                .get(name)
                .map(|inner| self.copy_within(inner, visiting))
                .unwrap_or(false),
            // A shared borrow `&T` is `Copy`: copying it never moves the borrowed value.
            // A `&mut T` moves, since a copy would be a second exclusive borrow of one
            // value. A reference parameter reborrows it instead (`pass_argument`).
            Type::Reference { mutable, .. } => !mutable,
            // An array is `Copy` exactly when its element type is `Copy`: an array of
            // `string` owns each element and moves as a whole.
            Type::Array { element, .. } => self.copy_within(element, visiting),
            // A tuple is `Copy` exactly when every element is `Copy`.
            Type::Tuple(elements) => elements.iter().all(|e| self.copy_within(e, visiting)),
            // A collection owns a heap buffer, so duplicating its header would
            // alias, and later double-free, that buffer.
            Type::Collection { .. } => false,
            // A tensor owns its buffer for the same reason a collection does.
            Type::Tensor { .. } => false,
            // An enum is structural like a tuple: it holds an owner exactly when one of
            // its payloads does, and then it moves rather than copies.
            Type::Enum(name) if self.drop_types.contains(name) => false,
            Type::Enum(name) => {
                if visiting.contains(name) {
                    return true;
                }
                visiting.push(name.clone());
                let copy = self
                    .enum_payload_types(name)
                    .iter()
                    .all(|payload| self.copy_within(payload, visiting));
                visiting.pop();
                copy
            }
            _ => true,
        }
    }

    /// Every payload type an enum's variants carry, in declaration order. Empty for a
    /// payload-free enum and for a name `enum_defs` does not know.
    pub(crate) fn enum_payload_types(&self, name: &str) -> Vec<Type> {
        self.enum_defs
            .get(name)
            .map(|variants| {
                variants
                    .iter()
                    .flat_map(|variant| variant.fields.iter().map(|(_, ty)| ty.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Whether values of `ty` participate in move-by-default ownership.
    ///
    /// `string` is always tracked. A struct is tracked unless it derives `Copy`, mirroring
    /// the spec rule that user types are move-by-default and opt into copying via `@derive`.
    pub(crate) fn is_type_move_tracked(&self, ty: &Type) -> bool {
        self.tracked_within(ty, &mut Vec::new())
    }

    /// Whether struct `name` copies. A generic struct's template and each of its
    /// instances copy when the template has a `Copy` impl, derived or written, whose
    /// bounds the arguments meet, and every field copies too: `@derive(Copy)` writes
    /// `impl<T: Copy> Copy`, so `Cell<string>` moves. It is decided here, per question,
    /// because one instance name (`Cell<U>`) recurs in generic bodies whose bounds on `U`
    /// differ.
    fn struct_copies(&self, name: &str, visiting: &mut Vec<String>) -> bool {
        let (base, args) = match self.struct_instances.get(name) {
            Some((base, args)) => (base.as_str(), Some(args)),
            None => (name, None),
        };
        let Some(template) = self.generic_structs.get(base) else {
            return self.copy_structs.contains(name);
        };
        if visiting.iter().any(|v| v == name) {
            return true;
        }
        let bounds_met = if self.copy_structs.contains(base) {
            true
        } else if let Some(bounds) = self.generic_copy_bounds.get(base) {
            let own: Vec<Type>;
            let args = match args {
                Some(args) => args,
                None => {
                    own = template
                        .generics
                        .iter()
                        .map(|g| Type::Generic(g.name.name.clone()))
                        .collect();
                    &own
                }
            };
            bounds
                .iter()
                .zip(args)
                .all(|(bounded, arg)| !bounded || self.copy_within(arg, visiting))
        } else {
            false
        };
        if !bounds_met {
            return false;
        }
        visiting.push(name.to_string());
        let fields_copy = self
            .struct_defs
            .get(name)
            .is_some_and(|fields| fields.iter().all(|(_, ty)| self.copy_within(ty, visiting)));
        visiting.pop();
        fields_copy
    }

    /// Whether `name` has a `Copy` impl, derived or hand-written, whatever its instances
    /// then decide.
    pub(crate) fn declares_copy(&self, name: &str) -> bool {
        self.copy_structs.contains(name) || self.generic_copy_bounds.contains_key(name)
    }

    /// [`Self::is_type_move_tracked`], carrying the enums in progress for the reason
    /// [`Self::copy_within`] gives.
    fn tracked_within(&self, ty: &Type, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::String => true,
            // An abstract type parameter stands for whatever a call site substitutes, so
            // the only answer sound for EVERY instantiation is the conservative one:
            // track it. A body that survives this check is valid when `T` is `string` and
            // merely over-restricted when `T` is `i32`, whereas the reverse would let a
            // template move a buffer twice once it was instantiated with an owner. A
            // `Copy` bound is the exception: every instance it admits copies.
            Type::Generic(name) => !self.has_copy_bound(name),
            Type::Struct(name) => !self.struct_copies(name, visiting),
            Type::Collection { .. } => true,
            Type::Tensor { .. } => true,
            // See [`Self::copy_within`]: a `&mut` moves.
            Type::Reference { mutable: true, .. } => true,
            // Calling a `once` value may consume what it captured, so a second call must
            // be refused, and so must a copy that could make it. Copies of a `mut` value
            // would share an environment its calls write, so one copy's running call could
            // write it again through another. Only an `Fn` value copies.
            Type::Function { mode, .. } => *mode != FunctionMode::Shared,
            // An aggregate is tracked exactly when it holds something tracked: the
            // owner of a `[string; 3]` is the array binding, and duplicating it would
            // duplicate every buffer inside it.
            Type::Array { element, .. } => self.tracked_within(element, visiting),
            Type::Tuple(elements) => elements.iter().any(|e| self.tracked_within(e, visiting)),
            // A destructor runs once per value, so an enum with one moves even when every
            // payload copies.
            Type::Enum(name) if self.drop_types.contains(name) => true,
            Type::Enum(name) => {
                if visiting.contains(name) {
                    return false;
                }
                visiting.push(name.clone());
                let tracked = self
                    .enum_payload_types(name)
                    .iter()
                    .any(|payload| self.tracked_within(payload, visiting));
                visiting.pop();
                tracked
            }
            // A newtype is its inner value wearing another name.
            Type::Newtype(name) => self
                .newtype_defs
                .get(name)
                .cloned()
                .map(|inner| self.tracked_within(&inner, visiting))
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Whether a struct named `name` derives `PartialEq`.
    pub(crate) fn struct_is_partial_eq(&self, name: &str) -> bool {
        self.partial_eq_structs.contains(name)
    }

    /// Whether a `{x:?}` hole can render `ty`, and so whether a `@derive(Debug)` struct
    /// may hold it as a field.
    ///
    /// The scalars and `string` render directly; a struct renders here only when it
    /// derives `Debug` itself, because the rendering is generated field by field. A field
    /// whose `Debug` is written by hand is admitted by the field rule, which calls it. A
    /// borrow is NOT peeled: a field holding one is a stored address, and the rendering
    /// reads fields out of the aggregate directly.
    pub(crate) fn is_debug_renderable(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(name) => self.debug_structs.contains(name),
            // A generic template's field stands for whatever the instantiation
            // substitutes, so the template answers yes and each instance is validated
            // against its concrete field types instead.
            Type::Generic(_) | Type::Unknown => true,
            // A newtype renders as its inner value. Cycles are rejected at
            // registration, so this recursion terminates.
            Type::Newtype(name) => self
                .lookup_newtype_inner(name)
                .cloned()
                .map(|inner| self.is_debug_renderable(&inner))
                .unwrap_or(false),
            Type::Bool | Type::Char | Type::String => true,
            other => other.is_numeric() || other.is_half_float(),
        }
    }

    /// Whether a derived `.clone()` copies a field of type `ty` faithfully by its bytes,
    /// which covers a `Copy` value, a `string`, a tensor, a value with a `Clone` of its own
    /// and any part-by-part holder of those. A `Vec` and a `StringBuilder` have no `.clone()`.
    pub(crate) fn is_derived_cloneable(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(name) if self.clone_structs.contains(name) => true,
            // A template defers to its instances, which are validated where they are made.
            Type::Generic(_) | Type::Unknown => true,
            // The derive calls these fields' own `.clone()`.
            Type::String | Type::Tensor { .. } => true,
            // The derive clones each part.
            Type::Newtype(name) => self
                .lookup_newtype_inner(name)
                .cloned()
                .is_some_and(|inner| self.is_derived_cloneable(&inner)),
            Type::Array { element, .. } => self.is_derived_cloneable(element),
            Type::Tuple(elements) => elements.iter().all(|e| self.is_derived_cloneable(e)),
            other => {
                self.is_type_copy(other) || self.implements_by_hand(other, derivable::CLONE_TRAIT)
            }
        }
    }

    /// Whether a derived `==` can compare `ty`, and so whether a `@derive(PartialEq)`
    /// struct may hold it as a field.
    ///
    /// A hand-written `impl PartialEq` does NOT qualify here: this is the comparison
    /// emitted inline over the fields. The field rule admits one separately, and the
    /// derived comparison calls its `eq`.
    pub(crate) fn is_derived_comparable(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(name) => self.partial_eq_structs.contains(name),
            // See [`Self::is_debug_renderable`]: a template defers to its instances.
            Type::Generic(_) | Type::Unknown => true,
            Type::Newtype(name) => self
                .lookup_newtype_inner(name)
                .cloned()
                .map(|inner| self.is_derived_comparable(&inner))
                .unwrap_or(false),
            Type::Bool | Type::Char | Type::String => true,
            other => other.is_numeric() || other.is_half_float() || other.is_fp8(),
        }
    }
}
