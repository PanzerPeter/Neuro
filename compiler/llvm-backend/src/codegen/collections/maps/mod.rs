// `HashMap<K, V>` and `BTreeMap<K, V>`.
//
// `HashMap` is open-addressed with linear probing over `{ i8 state, K key, V value }`
// slots and a power-of-two capacity, so the bucket index is a mask rather than a
// division. Removal leaves a tombstone, which keeps a probe run intact; both live and
// tombstoned slots count towards `used`, and the load factor is measured against that,
// so a table churned by insert/remove still rehashes and reclaims its tombstones.
//
// `BTreeMap` keeps `{ K key, V value }` slots sorted by key: lookup is a binary search
// and insertion memmoves the tail. That gives the ordered iteration and total-order
// contract the type promises, with a shape small enough to be verifiable; a real
// multi-way tree only changes the insert/erase constant, not the surface.

use inkwell::IntPredicate;
use inkwell::types::StructType;
use inkwell::values::{BasicValueEnum, IntValue, PointerValue};
use neuro_hir::HirExpr;

use super::{FIELD_CAP, FIELD_LEN, collection_arg};
use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::{CollectionKind, Type};

/// Hash-map slot states. `EMPTY` must be zero so a zeroed buffer is a valid empty table.
const STATE_EMPTY: u64 = 0;
const STATE_FULL: u64 = 1;
const STATE_TOMBSTONE: u64 = 2;

/// Field indices inside a hash-map slot `{ i8 state, K key, V value }`.
const SLOT_STATE: u32 = 0;
const SLOT_KEY_HASHED: u32 = 1;
const SLOT_VALUE_HASHED: u32 = 2;

/// Field indices inside an ordered-map slot `{ K key, V value }`.
const SLOT_KEY_ORDERED: u32 = 0;
const SLOT_VALUE_ORDERED: u32 = 1;

/// Grow when occupied slots would exceed 3/4 of capacity. Linear probing degrades
/// sharply past that point, and the quarter kept free also bounds the probe run.
const LOAD_NUMERATOR: u64 = 4;
const LOAD_DENOMINATOR: u64 = 3;

/// The sentinel a lookup returns when the key is absent.
const NOT_FOUND: i64 = -1;

/// Which half of a slot record an address is wanted for.
#[derive(Clone, Copy)]
enum SlotField {
    Key,
    Value,
}

mod growth;
mod insertion;
mod iteration;
mod lookup;
mod probing;
mod release;

impl<'ctx> CodegenContext<'ctx> {
    /// Dispatch a `HashMap` / `BTreeMap` method.
    pub(super) fn codegen_map_method(
        &mut self,
        kind: CollectionKind,
        method: &str,
        header: PointerValue<'ctx>,
        params: &[Type],
        result_ty: &Type,
        args: &[HirExpr],
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        let key_ty = collection_arg(params, 0)?;
        let value_ty = collection_arg(params, 1)?;

        match method {
            "insert" => {
                // Both operands move into the map, so each is made to own its bytes here.
                // The helper stores the key only for a new entry and drops it otherwise.
                let key = self.lower_map_argument(args, 0, &key_ty)?;
                let key = match args.first() {
                    Some(expr) => self.value_for_collection_slot(expr, key)?,
                    None => key,
                };
                let mark = self.in_flight_mark();
                self.hold_in_flight(key, &key_ty);
                let value = self.lower_map_argument(args, 1, &value_ty)?;
                self.settle_in_flight(mark);
                let value = match args.get(1) {
                    Some(expr) => self.value_for_collection_slot(expr, value)?,
                    None => value,
                };
                let value_llvm = self.collection_value_type(&value_ty)?;
                let displaced = self.entry_alloca(value_llvm, "map.displaced")?;
                self.builder
                    .build_store(displaced, value_llvm.const_zero())?;
                let insert = self.build_map_insert_helper(kind, &key_ty, &value_ty)?;
                let replaced = self
                    .builder
                    .build_call(
                        insert,
                        &[header.into(), key.into(), value.into(), displaced.into()],
                        "map.replaced",
                    )?
                    .try_as_basic_value()
                    .basic()
                    .ok_or_else(|| CodegenError::InternalError("map insert returned void".into()))?
                    .into_int_value();
                let old = self
                    .builder
                    .build_load(value_llvm, displaced, "map.displaced.val")?;
                Ok(Some(
                    self.build_option_value(result_ty, replaced, old, &value_ty)?,
                ))
            }
            "get" | "get_mut" => {
                let slot = self.emit_map_find(kind, header, &key_ty, &value_ty, args)?;
                let present = self.slot_found(slot)?;
                let mutable = method == "get_mut";
                let borrow_ty = Type::Reference {
                    inner: Box::new(value_ty.clone()),
                    mutable,
                };
                let value = self.read_slot_value(
                    kind,
                    header,
                    (&key_ty, &value_ty),
                    slot,
                    present,
                    Some(mutable),
                )?;
                Ok(Some(self.build_option_value(
                    result_ty, present, value, &borrow_ty,
                )?))
            }
            "contains_key" => {
                let slot = self.emit_map_find(kind, header, &key_ty, &value_ty, args)?;
                Ok(Some(self.slot_found(slot)?.into()))
            }
            "remove" => {
                let slot = self.emit_map_find(kind, header, &key_ty, &value_ty, args)?;
                let present = self.slot_found(slot)?;
                let value =
                    self.read_slot_value(kind, header, (&key_ty, &value_ty), slot, present, None)?;
                self.emit_map_remove(kind, header, &key_ty, &value_ty, slot)?;
                Ok(Some(self.build_option_value(
                    result_ty, present, value, &value_ty,
                )?))
            }
            // The prelude-private steps a `keys()` / `values()` view walks with. A hashed
            // table's entries lie anywhere below its capacity; the ordered one keeps them
            // in a dense prefix of `len` slots.
            "__slot_count" => {
                let field = match kind {
                    CollectionKind::HashMap => FIELD_CAP,
                    _ => FIELD_LEN,
                };
                Ok(Some(
                    self.load_header_field(header, field, "map.slots")?.into(),
                ))
            }
            "__slot_live" => {
                let slot = self
                    .lower_map_argument(args, 0, &Type::U64)?
                    .into_int_value();
                let state = self.load_slot_state(header, &key_ty, &value_ty, slot)?;
                let full = self.builder.build_int_compare(
                    IntPredicate::EQ,
                    state,
                    self.context.i8_type().const_int(STATE_FULL, false),
                    "map.live",
                )?;
                Ok(Some(full.into()))
            }
            "__key_at" | "__value_at" => {
                let slot = self
                    .lower_map_argument(args, 0, &Type::U64)?
                    .into_int_value();
                let (field, half_ty) = match method {
                    "__key_at" => (SlotField::Key, &key_ty),
                    _ => (SlotField::Value, &value_ty),
                };
                let ptr = self.map_slot_field_ptr(kind, header, &key_ty, &value_ty, slot, field)?;
                Ok(Some(self.slot_borrow(ptr, half_ty, false)?))
            }
            _ => Err(CodegenError::InternalError(format!(
                "unknown map method '{}' reached codegen",
                method
            ))),
        }
    }

    /// The LLVM slot record for a map instantiation.
    pub(super) fn map_slot_type(
        &self,
        kind: CollectionKind,
        key_ty: &Type,
        value_ty: &Type,
    ) -> CodegenResult<StructType<'ctx>> {
        let key_llvm = self.collection_value_type(key_ty)?;
        let value_llvm = self.collection_value_type(value_ty)?;
        Ok(match kind {
            CollectionKind::HashMap => self.context.struct_type(
                &[self.context.i8_type().into(), key_llvm, value_llvm],
                false,
            ),
            _ => self.context.struct_type(&[key_llvm, value_llvm], false),
        })
    }

    /// Evaluate a call argument at the collection's key/value type.
    fn lower_map_argument(
        &mut self,
        args: &[HirExpr],
        index: usize,
        target_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let expr = args.get(index).ok_or_else(|| {
            CodegenError::InternalError(format!("map method is missing argument {}", index))
        })?;
        let value = self.codegen_expr(expr)?;
        let llvm_ty = self.collection_value_type(target_ty)?;
        self.coerce_if_needed(value, llvm_ty, target_ty)
    }

    /// Call the instantiation's lookup helper for the key in `args`, yielding the slot
    /// index or [`NOT_FOUND`].
    fn emit_map_find(
        &mut self,
        kind: CollectionKind,
        header: PointerValue<'ctx>,
        key_ty: &Type,
        value_ty: &Type,
        args: &[HirExpr],
    ) -> CodegenResult<IntValue<'ctx>> {
        let key = self.lower_map_argument(args, 0, key_ty)?;
        let find = self.build_map_find_helper(kind, key_ty, value_ty)?;
        let slot = self
            .builder
            .build_call(find, &[header.into(), key.into()], "map.find")?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| CodegenError::InternalError("map lookup returned void".into()))?
            .into_int_value();
        // The lookup only compared the key, so a key built for this call has no reader
        // left; what follows works on the slot index alone.
        if let Some(expr) = args.first() {
            self.drop_unbound_temporary(expr, key)?;
            if !self.is_fresh_value(expr) {
                self.release_string_temporary(expr, key)?;
            }
        }
        Ok(slot)
    }

    /// Whether a lookup result names a live slot.
    fn slot_found(&mut self, slot: IntValue<'ctx>) -> CodegenResult<IntValue<'ctx>> {
        self.builder
            .build_int_compare(
                IntPredicate::SGE,
                slot,
                self.context.i64_type().const_zero(),
                "map.hit",
            )
            .map_err(CodegenError::from)
    }

    /// Read slot `slot`'s value, predicated on the lookup having hit: the value itself,
    /// moved out, or with `borrow` a `&V` / `&mut V` to it in place. The buffer may be
    /// null, so even the address is only formed on the hit path.
    fn read_slot_value(
        &mut self,
        kind: CollectionKind,
        header: PointerValue<'ctx>,
        (key_ty, value_ty): (&Type, &Type),
        slot: IntValue<'ctx>,
        present: IntValue<'ctx>,
        borrow: Option<bool>,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("no current function".to_string()))?;
        let read_ty = match borrow {
            Some(mutable) => Type::Reference {
                inner: Box::new(value_ty.clone()),
                mutable,
            },
            None => value_ty.clone(),
        };
        let read_llvm = self.collection_value_type(&read_ty)?;
        let out = self.entry_alloca(read_llvm, "map.read")?;
        self.builder.build_store(out, read_llvm.const_zero())?;

        let read_bb = self.context.append_basic_block(parent_fn, "map.read.do");
        let done_bb = self.context.append_basic_block(parent_fn, "map.read.done");
        self.builder
            .build_conditional_branch(present, read_bb, done_bb)?;

        self.builder.position_at_end(read_bb);
        let value_ptr =
            self.map_slot_field_ptr(kind, header, key_ty, value_ty, slot, SlotField::Value)?;
        let value = match borrow {
            Some(mutable) => self.slot_borrow(value_ptr, value_ty, mutable)?,
            None => {
                let value_llvm = self.collection_value_type(value_ty)?;
                self.builder.build_load(value_llvm, value_ptr, "map.val")?
            }
        };
        self.builder.build_store(out, value)?;
        self.builder.build_unconditional_branch(done_bb)?;

        self.builder.position_at_end(done_bb);
        self.builder
            .build_load(read_llvm, out, "map.read.val")
            .map_err(CodegenError::from)
    }

    /// Give up slot `slot` when the lookup hit, after its value has been moved out: the
    /// key is released, the hashed map leaves a tombstone (its `used` count is unchanged,
    /// so the slot is still probed through), and the ordered map closes the gap so the
    /// slots stay sorted and dense.
    fn emit_map_remove(
        &mut self,
        kind: CollectionKind,
        header: PointerValue<'ctx>,
        key_ty: &Type,
        value_ty: &Type,
        slot: IntValue<'ctx>,
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("no current function".to_string()))?;
        let present = self.slot_found(slot)?;
        let do_bb = self.context.append_basic_block(parent_fn, "map.rm.do");
        let done_bb = self.context.append_basic_block(parent_fn, "map.rm.done");
        self.builder
            .build_conditional_branch(present, do_bb, done_bb)?;

        self.builder.position_at_end(do_bb);
        // The key goes with the entry: after the tombstone or the shift, nothing can name
        // it again. The value has already left with the caller.
        self.release_slot_entry(kind, header, key_ty, value_ty, slot, false)?;
        match kind {
            CollectionKind::HashMap => {
                let state_ptr = self.hashed_slot_state_ptr(header, key_ty, value_ty, slot)?;
                self.builder.build_store(
                    state_ptr,
                    self.context.i8_type().const_int(STATE_TOMBSTONE, false),
                )?;
            }
            _ => self.shift_ordered_slots_down(header, key_ty, value_ty, slot)?,
        }
        let len = self.load_header_field(header, FIELD_LEN, "map.len")?;
        let shrunk = self.builder.build_int_sub(
            len,
            self.context.i64_type().const_int(1, false),
            "map.len1",
        )?;
        self.store_header_field(header, FIELD_LEN, shrunk)?;
        self.builder.build_unconditional_branch(done_bb)?;

        self.builder.position_at_end(done_bb);
        Ok(())
    }

    /// Address of a slot's key (`key`) or value field.
    fn map_slot_field_ptr(
        &mut self,
        kind: CollectionKind,
        header: PointerValue<'ctx>,
        key_ty: &Type,
        value_ty: &Type,
        slot: IntValue<'ctx>,
        field: SlotField,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let slot_ptr = self.map_slot_ptr(kind, header, key_ty, value_ty, slot)?;
        let slot_ty = self.map_slot_type(kind, key_ty, value_ty)?;
        let field = match (kind, field) {
            (CollectionKind::HashMap, SlotField::Key) => SLOT_KEY_HASHED,
            (CollectionKind::HashMap, SlotField::Value) => SLOT_VALUE_HASHED,
            (_, SlotField::Key) => SLOT_KEY_ORDERED,
            (_, SlotField::Value) => SLOT_VALUE_ORDERED,
        };
        self.builder
            .build_struct_gep(slot_ty, slot_ptr, field, "map.slot.field")
            .map_err(|_| CodegenError::InternalError("map slot GEP failed".into()))
    }

    /// Address of the whole slot record at `slot`.
    fn map_slot_ptr(
        &mut self,
        kind: CollectionKind,
        header: PointerValue<'ctx>,
        key_ty: &Type,
        value_ty: &Type,
        slot: IntValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let buffer = self.load_header_buffer(header)?;
        let slot_ty = self.map_slot_type(kind, key_ty, value_ty)?;
        // SAFETY: `slot` always comes from a probe or binary search bounded by the
        // header's capacity, so the record lies inside the allocated slot buffer.
        unsafe {
            self.builder
                .build_in_bounds_gep(slot_ty, buffer, &[slot], "map.slot")
                .map_err(CodegenError::from)
        }
    }

    fn hashed_slot_state_ptr(
        &mut self,
        header: PointerValue<'ctx>,
        key_ty: &Type,
        value_ty: &Type,
        slot: IntValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let slot_ptr =
            self.map_slot_ptr(CollectionKind::HashMap, header, key_ty, value_ty, slot)?;
        let slot_ty = self.map_slot_type(CollectionKind::HashMap, key_ty, value_ty)?;
        self.builder
            .build_struct_gep(slot_ty, slot_ptr, SLOT_STATE, "map.state.ptr")
            .map_err(|_| CodegenError::InternalError("map state GEP failed".into()))
    }

    /// Close the gap left by an ordered-map removal by shifting the tail one slot down.
    fn shift_ordered_slots_down(
        &mut self,
        header: PointerValue<'ctx>,
        key_ty: &Type,
        value_ty: &Type,
        slot: IntValue<'ctx>,
    ) -> CodegenResult<()> {
        let i64_ty = self.context.i64_type();
        let len = self.load_header_field(header, FIELD_LEN, "map.len")?;
        let next = self
            .builder
            .build_int_add(slot, i64_ty.const_int(1, false), "rm.next")?;
        let tail = self.builder.build_int_sub(len, next, "rm.tail")?;
        let slot_ty = self.map_slot_type(CollectionKind::BTreeMap, key_ty, value_ty)?;
        let stride = self.size_of_type(slot_ty.into())?;
        let bytes = self.builder.build_int_mul(tail, stride, "rm.bytes")?;
        let dst = self.map_slot_ptr(CollectionKind::BTreeMap, header, key_ty, value_ty, slot)?;
        let src = self.map_slot_ptr(CollectionKind::BTreeMap, header, key_ty, value_ty, next)?;
        let memmove = self.get_or_declare_memmove();
        self.builder
            .build_call(memmove, &[dst.into(), src.into(), bytes.into()], "")?;
        Ok(())
    }

    /// The instantiation-specific helper name, e.g. `__neuro_hmap_find_string_i32`.
    fn map_helper_name(
        &self,
        kind: CollectionKind,
        op: &str,
        key_ty: &Type,
        value_ty: &Type,
    ) -> String {
        format!(
            "__neuro_{}_{}_{}_{}",
            kind.tag(),
            op,
            key_ty.mangle(),
            value_ty.mangle()
        )
    }
}
