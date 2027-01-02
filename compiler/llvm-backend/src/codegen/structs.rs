use inkwell::types::*;
use inkwell::values::*;
use neuro_hir::{HirExpr, HirExprKind, HirFieldInit, HirType};
use std::collections::HashMap;

use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

use super::context::CodegenContext;
use super::drops::{TakenPosition, reads_through_collection_slot};

impl<'ctx> CodegenContext<'ctx> {
    /// Populate the struct definition table before code generation begins. The field
    /// *types* are also handed to the [`crate::type_mapping::TypeMapper`], which needs
    /// them to build a struct's LLVM aggregate wherever one appears: a parameter, a
    /// return type, or a field of another struct.
    pub(crate) fn set_struct_defs(&mut self, defs: HashMap<String, Vec<(String, Type)>>) {
        let field_types = defs
            .iter()
            .map(|(name, fields)| {
                (
                    name.clone(),
                    fields.iter().map(|(_, ty)| ty.clone()).collect(),
                )
            })
            .collect();
        self.type_mapper.set_struct_fields(field_types);
        self.struct_defs = defs;
    }

    /// Record the source-level name of each struct key, for the derived debug rendering.
    pub(crate) fn set_struct_written_names(&mut self, names: HashMap<String, String>) {
        self.struct_written_names = names;
    }

    /// The newtype struct `name`'s `index`-th field was declared as, if any.
    pub(crate) fn field_newtype(&self, name: &str, index: usize) -> Option<&str> {
        self.field_newtypes
            .get(name)
            .and_then(|fields| fields.get(index))
            .and_then(Option::as_deref)
    }

    /// The LLVM struct type for a named struct. Field *names* live in `struct_defs`
    /// (for index lookup); the layout itself comes from the type mapper, so both
    /// paths agree on one aggregate.
    pub(crate) fn get_struct_llvm_type(&self, name: &str) -> CodegenResult<StructType<'ctx>> {
        self.type_mapper.struct_type(name)
    }

    /// The LLVM aggregate for a method receiver's nominal type, which an `impl` allows to
    /// be an enum's tagged union as well as a struct's field aggregate.
    pub(crate) fn nominal_llvm_type(&self, name: &str) -> CodegenResult<StructType<'ctx>> {
        if self.enum_variants.contains_key(name) {
            return self.type_mapper.enum_struct_type(name);
        }
        self.get_struct_llvm_type(name)
    }

    /// Build a struct aggregate value from a struct literal expression.
    ///
    /// `base` is the optional functional-update source (`Point { x, ..p }`): the
    /// aggregate is seeded from its value so that fields absent from `fields`
    /// retain the base's values, then each explicit field overwrites its slot.
    pub(crate) fn codegen_struct_literal(
        &mut self,
        name: &str,
        fields: &[HirFieldInit],
        base: Option<&HirExpr>,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let llvm_ty = self.get_struct_llvm_type(name)?;
        let def = self
            .struct_defs
            .get(name)
            .ok_or_else(|| CodegenError::UnsupportedType(format!("unknown struct '{}'", name)))?
            .clone();

        let mark = self.in_flight_mark();
        let mut agg = match base {
            Some(base_expr) => {
                let value = self.codegen_expr(base_expr)?.into_struct_value();
                let taken = |path: &[String]| {
                    path.first()
                        .is_some_and(|field| fields.iter().all(|init| &init.name != field))
                };
                // The update moves every field it does not write out of the base, so the
                // base stops owning those; the ones it overrides stay the base's to release.
                for (index, (field, field_ty)) in def.iter().enumerate() {
                    if taken(std::slice::from_ref(field)) {
                        let part =
                            self.builder
                                .build_extract_value(value, index as u32, "base.taken")?;
                        self.hold_in_flight(part, field_ty);
                        let taken = HirExpr::new(
                            HirExprKind::FieldAccess {
                                object: Box::new(base_expr.clone()),
                                field: field.clone(),
                            },
                            base_expr.ty.clone(),
                            base_expr.span,
                        );
                        self.mark_moved_for_drop(&taken)?;
                    } else if let Some(init) = fields.iter().find(|init| &init.name == field) {
                        // A temporary base has no later moment to release it at.
                        let overridden = HirExpr::new(
                            HirExprKind::FieldAccess {
                                object: Box::new(base_expr.clone()),
                                field: field.clone(),
                            },
                            init.value.ty.clone(),
                            base_expr.span,
                        );
                        if self.is_fresh_value(&overridden) && self.holds_owner(field_ty) {
                            let part = self.builder.build_extract_value(
                                value,
                                index as u32,
                                "base.overridden",
                            )?;
                            self.drop_unbound_temporary(&overridden, part)?;
                        }
                    }
                }
                value
            }
            None => llvm_ty.get_undef(),
        };
        for field_init in fields {
            let idx = def
                .iter()
                .position(|(n, _)| n == &field_init.name)
                .ok_or_else(|| {
                    CodegenError::InternalError(format!(
                        "struct '{}' has no field '{}'",
                        name, field_init.name
                    ))
                })?;
            // A place stored into a struct field is moved into the aggregate,
            // so it must not also be dropped at the surrounding scope's exit.
            let val = self.codegen_moved_into_literal(&field_init.value)?;
            agg = self
                .builder
                .build_insert_value(
                    agg,
                    val,
                    idx as u32,
                    &format!("{}.{}", name, field_init.name),
                )?
                .into_struct_value();
            self.hold_in_flight(val, &def[idx].1);
        }
        self.settle_in_flight(mark);
        Ok(agg.into())
    }

    /// Read a single field from a struct.
    ///
    /// A named binding is addressed and the field loaded through a GEP. Any other
    /// object (a chained access (`o.inner.v`), a call result, a struct literal)
    /// has no storage of its own, so it is evaluated to a first-class aggregate and
    /// the field extracted from that value.
    pub(crate) fn codegen_field_access(
        &mut self,
        object: &HirExpr,
        field_name: &str,
        struct_name: &str,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let idx = self.struct_field_index(struct_name, field_name)?;

        if !matches!(object.kind, HirExprKind::Variable(_)) {
            let aggregate = match self.codegen_expr(object)? {
                // A borrow that is not a binding (`(*rr).x` with `rr: &&P`) evaluates to
                // the struct's address.
                BasicValueEnum::PointerValue(ptr) => {
                    let llvm_ty = self.nominal_llvm_type(struct_name)?;
                    self.builder.build_load(llvm_ty, ptr, "deref.struct")?
                }
                other => other,
            };
            let BasicValueEnum::StructValue(struct_val) = aggregate else {
                return Err(CodegenError::InternalError(format!(
                    "field access on a non-aggregate value of struct '{}'",
                    struct_name
                )));
            };
            let field = self
                .builder
                .build_extract_value(struct_val, idx as u32, field_name)
                .map_err(|e| CodegenError::LlvmError(format!("failed to read field: {}", e)))?;
            // A temporary only read from is destroyed once the field is copied out. A
            // field that owns something is moved out instead, and the rest of the
            // temporary is destroyed around it.
            let field_owns = self
                .struct_defs
                .get(struct_name)
                .and_then(|def| def.get(idx))
                .is_some_and(|(_, ty)| self.drop_target_of(ty).is_some());
            // Unless the temporary has a destructor, which reads every field: the checker
            // lets its reader only borrow the field, so the whole value lives to the end
            // of the statement and is destroyed there, destructor first.
            let object_ty = Type::from_hir(&object.ty);
            if field_owns && self.runs_user_drop(&object_ty) && self.pool_depth == 0 {
                self.stash_unbound_temporary(object, aggregate, "drop.tmp")?;
                return Ok(field);
            }
            let moved = field_owns.then_some(TakenPosition::Named(field_name));
            self.drop_temporary_except(object, aggregate, moved)?;
            return Ok(field);
        }

        let (ptr, llvm_ty) = self.get_struct_ptr_and_type(object, struct_name)?;
        let field_ty = self
            .struct_defs
            .get(struct_name)
            .and_then(|def| def.get(idx))
            .map(|(_, ty)| ty.clone())
            .ok_or_else(|| {
                CodegenError::InternalError(format!(
                    "struct '{}' has no field '{}'",
                    struct_name, field_name
                ))
            })?;

        let field_ptr = self.builder.build_struct_gep(
            llvm_ty,
            ptr,
            idx as u32,
            &format!("{}.ptr", field_name),
        )?;

        let llvm_field_ty = self.type_mapper.map_type(&field_ty)?;
        self.builder
            .build_load(llvm_field_ty, field_ptr, field_name)
            .map_err(|e| CodegenError::LlvmError(format!("failed to load field: {}", e)))
    }

    /// The declaration-order position of `field_name` in `struct_name`, which is also
    /// its index in the LLVM aggregate.
    fn struct_field_index(&self, struct_name: &str, field_name: &str) -> CodegenResult<usize> {
        let def = self.struct_defs.get(struct_name).ok_or_else(|| {
            CodegenError::UnsupportedType(format!("unknown struct '{}'", struct_name))
        })?;
        def.iter()
            .position(|(n, _)| n == field_name)
            .ok_or_else(|| {
                CodegenError::InternalError(format!(
                    "struct '{}' has no field '{}'",
                    struct_name, field_name
                ))
            })
    }

    /// Store a value into a field of a struct place.
    ///
    /// `object` is the struct the field belongs to, already a place: a binding, or a
    /// field of one. Reaching it by GEP rather than as a value is what makes the write
    /// stick, since a loaded struct is a copy.
    pub(crate) fn codegen_field_assignment(
        &mut self,
        object: &HirExpr,
        field_name: &str,
        value: &HirExpr,
    ) -> CodegenResult<()> {
        let Type::Struct(struct_name) = Type::from_hir(&object.ty).referent().clone() else {
            return Err(CodegenError::UnsupportedType(format!(
                "field '{}' is not reached through a struct",
                field_name
            )));
        };

        // The value first, as the language evaluates it before the place. When the holder is
        // an element of a `Vec`, the value may grow that `Vec` and free the buffer an address
        // taken earlier points into.
        let val = self.codegen_expr(value)?;
        let Some(ptr) = self.holder_place_ptr(object)? else {
            return Err(CodegenError::UnsupportedType(format!(
                "the holder of field '{}' is not a place",
                field_name
            )));
        };
        let llvm_struct_ty = self.get_struct_llvm_type(&struct_name)?;
        let idx = self.struct_field_index(&struct_name, field_name)?;

        let field_ptr = self.builder.build_struct_gep(
            llvm_struct_ty,
            ptr,
            idx as u32,
            &format!("{}.ptr", field_name),
        )?;

        let field_ty = self
            .struct_defs
            .get(&struct_name)
            .and_then(|fields| fields.iter().find(|(name, _)| name == field_name))
            .map(|(_, ty)| ty.clone());
        if let Some(field_ty) = field_ty
            .as_ref()
            .filter(|_| reads_through_collection_slot(object))
        {
            return self.store_into_slot_position(field_ptr, field_ty, val, value);
        }
        // A place a borrow reaches belongs to whoever lent it, so no flag of this frame
        // tracks what the store displaces or what it leaves there.
        let borrowed = field_ty.filter(|_| self.reached_through_borrow(object));
        self.store_held_position(object, field_name, field_ptr, borrowed, val, value)
    }

    /// Store a value into an element of a tuple place, `object.index = value`.
    ///
    /// A tuple lowers to an anonymous LLVM struct, so the element is a field GEP and the
    /// store takes the same ownership steps a field store does.
    pub(crate) fn codegen_tuple_element_assignment(
        &mut self,
        object: &HirExpr,
        index: usize,
        element_ty: &HirType,
        value: &HirExpr,
    ) -> CodegenResult<()> {
        // The value first, as for a field: the holder may sit in a `Vec` the value grows.
        let val = self.codegen_expr(value)?;
        let Some(base) = self.holder_place_ptr(object)? else {
            return Err(CodegenError::UnsupportedType(format!(
                "the holder of tuple element {} is not a place",
                index
            )));
        };
        let tuple_llvm = self.get_any_llvm_type(&Type::from_hir(object.ty.referent()))?;
        if !tuple_llvm.is_struct_type() {
            return Err(CodegenError::InternalError(format!(
                "tuple element {} stored into a non-tuple '{}'",
                index, object.ty
            )));
        }
        let element_ptr = self.builder.build_struct_gep(
            tuple_llvm.into_struct_type(),
            base,
            index as u32,
            "tup.ptr",
        )?;
        if reads_through_collection_slot(object) {
            let element_ty = Type::from_hir(element_ty);
            return self.store_into_slot_position(element_ptr, &element_ty, val, value);
        }
        let borrowed = self
            .reached_through_borrow(object)
            .then(|| Type::from_hir(element_ty));
        self.store_held_position(
            object,
            &index.to_string(),
            element_ptr,
            borrowed,
            val,
            value,
        )
    }

    /// The store shared by a field and a tuple element: `segment` names the position
    /// inside `object`, and `borrowed` carries its type when a borrow reaches it.
    fn store_held_position(
        &mut self,
        object: &HirExpr,
        segment: &str,
        slot: PointerValue<'ctx>,
        borrowed: Option<Type>,
        val: BasicValueEnum<'ctx>,
        value: &HirExpr,
    ) -> CodegenResult<()> {
        // Ordered as a binding's reassignment is: the position may be read on the way to
        // replacing itself, so its prior value loses its owner only once the new one
        // has been built.
        self.displace_held_position(object, segment, slot, val.get_type())?;
        if let Some(slot_ty) = &borrowed {
            self.drop_displaced_through_borrow(slot, slot_ty)?;
        }
        self.builder
            .build_store(slot, val)
            .map_err(|e| CodegenError::LlvmError(format!("failed to store field: {}", e)))?;
        self.mark_moved_for_drop(value)?;
        Ok(())
    }

    /// The address of what a holder place borrows, given the holder's own storage address.
    ///
    /// A binding or a `*r` already names the borrowed place (see `held_place_ptr`). A
    /// field, a tuple element or an array element of borrow type names the slot that
    /// holds the borrow, so one load reaches the place a chained access or a store
    /// goes on to address. A fat borrow (`&string`, `&[T]`) is held by value and has
    /// no such place.
    fn through_held_borrow(
        &mut self,
        holder: &HirExpr,
        slot: PointerValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let in_a_slot = matches!(
            holder.kind,
            HirExprKind::FieldAccess { .. }
                | HirExprKind::TupleIndex { .. }
                | HirExprKind::Index { .. }
                | HirExprKind::NewtypeAccess { .. }
        );
        let ty = Type::from_hir(&holder.ty);
        // A newtype over a reference is that slot's own value: its `.0` is the borrow.
        if !in_a_slot
            || !matches!(holder.ty, HirType::Reference { .. })
            || !self.type_mapper.map_type(&ty)?.is_pointer_type()
        {
            return Ok(slot);
        }
        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
        Ok(self
            .builder
            .build_load(ptr_ty, slot, "borrow.target")?
            .into_pointer_value())
    }

    /// The storage address of a place expression, when it has one.
    ///
    /// A binding uses its alloca; a field of a struct that itself has storage is a GEP
    /// into the parent. Anything else is a temporary, which has no storage a write
    /// could reach, and the caller decides what to do about that.
    pub(crate) fn held_place_ptr(
        &mut self,
        expr: &HirExpr,
    ) -> CodegenResult<Option<PointerValue<'ctx>>> {
        match &expr.kind {
            HirExprKind::Variable(name) => {
                let Some(ptr) = self.variables.get(name).copied() else {
                    return Ok(None);
                };
                // A binding that reaches its value indirectly stores the value's
                // address, not the value, so one load reaches the place it names. Two
                // shapes do: a borrow of an aggregate, and the `self` of a `&mut self`
                // method, whose type is the struct itself. A borrowed slice is neither
                // (its slot holds the fat pointer by value), which is why the LLVM
                // representation, not the semantic type alone, decides.
                let ty = Type::from_hir(&expr.ty);
                // A newtype over a reference is not indirect: its slot is its own storage.
                let indirect_shape = !matches!(expr.ty, HirType::Newtype { .. })
                    && (matches!(ty, Type::Reference { .. })
                        || matches!(ty.referent(), Type::Struct(_)));
                let is_indirect = self
                    .variable_types
                    .get(name)
                    .is_some_and(|ty| ty.is_pointer_type());
                if indirect_shape && is_indirect {
                    let loaded = self
                        .builder
                        .build_load(
                            self.context.ptr_type(inkwell::AddressSpace::default()),
                            ptr,
                            "place.deref",
                        )?
                        .into_pointer_value();
                    return Ok(Some(loaded));
                }
                Ok(Some(ptr))
            }

            HirExprKind::FieldAccess { object, field } => {
                let Type::Struct(parent_name) = Type::from_hir(&object.ty).referent().clone()
                else {
                    return Ok(None);
                };
                let Some(parent_ptr) = self.holder_place_ptr(object)? else {
                    return Ok(None);
                };
                let parent_llvm = self.get_struct_llvm_type(&parent_name)?;
                let idx = self.struct_field_index(&parent_name, field)?;
                let field_ptr = self.builder.build_struct_gep(
                    parent_llvm,
                    parent_ptr,
                    idx as u32,
                    &format!("{}.ptr", field),
                )?;
                Ok(Some(field_ptr))
            }

            // An element of an array that itself has storage, or an aggregate element of
            // a `Vec` or a borrowed slice, whose slot lives in the buffer behind the
            // header or the fat pointer.
            HirExprKind::Index { object, index } => {
                let obj_ty = Type::from_hir(&object.ty);
                match obj_ty.referent() {
                    Type::Collection {
                        kind: crate::types::CollectionKind::Vec,
                        ..
                    } => return self.vec_element_place(object, &obj_ty, index),
                    Type::Slice(_) => return self.slice_element_place(object, &obj_ty, index),
                    _ => {}
                }
                let Type::Array { element, size } = obj_ty.referent().clone() else {
                    return Ok(None);
                };
                let base = if matches!(obj_ty, Type::Reference { .. }) {
                    self.codegen_expr(object)?.into_pointer_value()
                } else {
                    match self.held_place_ptr(object)? {
                        Some(ptr) => ptr,
                        None => return Ok(None),
                    }
                };
                let elem_llvm = self.get_any_llvm_type(&element)?;
                let slot =
                    self.array_element_ptr(base, elem_llvm, size, index, index.span.start)?;
                Ok(Some(slot))
            }

            // A tuple element, reached the same way a struct field is: a tuple lowers
            // to an anonymous LLVM struct, so the position IS the field index.
            HirExprKind::TupleIndex { object, index } => {
                let Some(base) = self.holder_place_ptr(object)? else {
                    return Ok(None);
                };
                let tuple_llvm = self.get_any_llvm_type(&Type::from_hir(object.ty.referent()))?;
                if !tuple_llvm.is_struct_type() {
                    return Ok(None);
                }
                let slot = self.builder.build_struct_gep(
                    tuple_llvm.into_struct_type(),
                    base,
                    *index as u32,
                    "tup.ptr",
                )?;
                Ok(Some(slot))
            }

            // A newtype is its inner value, so `.0` names the newtype's own storage.
            HirExprKind::NewtypeAccess { object } => self.holder_place_ptr(object),

            HirExprKind::Deref { operand } => {
                let slot = self.codegen_expr(operand)?.into_pointer_value();
                // `*rr` with `rr: &&P` is a slot holding a borrow. Like a borrow-typed
                // binding above, it names the place that borrow points to, so one load
                // reaches it; a fat borrow (`&string`, `&[T]`) is held by value instead.
                let ty = Type::from_hir(&expr.ty);
                if matches!(ty, Type::Reference { .. })
                    && self.type_mapper.map_type(&ty)?.is_pointer_type()
                {
                    let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                    let loaded = self.builder.build_load(ptr_ty, slot, "place.deref")?;
                    return Ok(Some(loaded.into_pointer_value()));
                }
                Ok(Some(slot))
            }

            _ => Ok(None),
        }
    }

    /// The storage of the value a part of `object` is read from or written to: `object`'s own
    /// place, or what it points at when it is a borrow. A borrow an expression computes
    /// (`view(&d).items`), or one a temporary holds (`pair(&d).0.items`), is that address
    /// itself. Copying the part out instead would give it a second owner.
    pub(crate) fn holder_place_ptr(
        &mut self,
        object: &HirExpr,
    ) -> CodegenResult<Option<PointerValue<'ctx>>> {
        let names_place = matches!(
            object.kind,
            HirExprKind::Variable(_)
                | HirExprKind::FieldAccess { .. }
                | HirExprKind::TupleIndex { .. }
                | HirExprKind::NewtypeAccess { .. }
                | HirExprKind::Index { .. }
                | HirExprKind::Deref { .. }
        );
        if names_place && let Some(slot) = self.held_place_ptr(object)? {
            return Ok(Some(self.through_held_borrow(object, slot)?));
        }
        // A fat borrow (`&string`, `&[T]`) is the value, with no storage to name.
        if matches!(object.ty, HirType::Reference { .. })
            && self
                .type_mapper
                .map_type(&Type::from_hir(&object.ty))?
                .is_pointer_type()
        {
            return Ok(Some(self.codegen_expr(object)?.into_pointer_value()));
        }
        Ok(None)
    }

    /// Get the storage pointer and LLVM struct type for a struct or enum object expression.
    pub(crate) fn get_struct_ptr_and_type(
        &mut self,
        object: &HirExpr,
        struct_name: &str,
    ) -> CodegenResult<(PointerValue<'ctx>, StructType<'ctx>)> {
        match &object.kind {
            HirExprKind::Variable(name) => {
                let alloca = self
                    .variables
                    .get(name)
                    .copied()
                    .ok_or_else(|| CodegenError::UndefinedVariable(name.clone()))?;
                let llvm_ty = self.nominal_llvm_type(struct_name)?;
                // A `&Struct` binding stores a pointer to the struct in its alloca (the
                // mapped LLVM type is `ptr`, not the aggregate). Load that pointer to reach
                // the borrowed struct; an owned struct binding's alloca is the struct itself.
                let var_ty = self.variable_types.get(name).ok_or_else(|| {
                    CodegenError::InternalError(format!("missing type for variable {}", name))
                })?;
                if var_ty.is_pointer_type() {
                    let struct_ptr = self
                        .builder
                        .build_load(*var_ty, alloca, "deref.struct.ptr")?
                        .into_pointer_value();
                    Ok((struct_ptr, llvm_ty))
                } else {
                    Ok((alloca, llvm_ty))
                }
            }
            // A field of a struct that itself has storage: GEP into the parent rather
            // than materializing a copy. This is what lets an adapter's `&mut self`
            // method drive the iterator it wraps (`self.inner.next()`) and have the
            // advance stick; reaching the field as a value would discard it.
            HirExprKind::FieldAccess {
                object: parent,
                field,
            } => {
                let Type::Struct(parent_name) = Type::from_hir(&parent.ty).referent().clone()
                else {
                    return Err(CodegenError::UnsupportedType(format!(
                        "field '{}' is not reached through a struct",
                        field
                    )));
                };
                let (parent_ptr, parent_llvm) =
                    self.get_struct_ptr_and_type(parent, &parent_name)?;
                let idx = self.struct_field_index(&parent_name, field)?;
                let field_ptr = self.builder.build_struct_gep(
                    parent_llvm,
                    parent_ptr,
                    idx as u32,
                    &format!("{}.ptr", field),
                )?;
                let place = self.through_held_borrow(object, field_ptr)?;
                Ok((place, self.nominal_llvm_type(struct_name)?))
            }
            // An array or `Vec` element, a tuple element, a `*r` or a borrow an expression
            // computes: the checker accepted it as a place, so `arr[i].advance()` writes
            // through to the element and `b.push(x).push(y)` to what the first call lent.
            other => match self.holder_place_ptr(object)? {
                Some(ptr) => Ok((ptr, self.nominal_llvm_type(struct_name)?)),
                None => Err(CodegenError::UnsupportedType(format!(
                    "a method receiver must be a place, not {:?}",
                    other
                ))),
            },
        }
    }
}
