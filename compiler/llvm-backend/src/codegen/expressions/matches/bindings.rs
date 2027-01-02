// The bindings of a `match` arm: their slots, and the names they take while the arm runs.

use inkwell::types::BasicTypeEnum;
use inkwell::values::{BasicValueEnum, PointerValue};
use neuro_hir::{HirMatchArm, HirMatchBinding};

use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

use super::{ArmOwnership, SavedBinding};

/// The alloca one binding lives in, shared by the alternatives of its arm.
pub(super) struct BindingSlot<'ctx> {
    alloca: PointerValue<'ctx>,
    llvm_ty: BasicTypeEnum<'ctx>,
    sem: Type,
}

impl<'ctx> CodegenContext<'ctx> {
    /// Create, fill and register a single alternative's bindings, returning the prior
    /// entries in the name maps so they can be restored afterwards.
    pub(crate) fn bind_arm(
        &mut self,
        bindings: &[HirMatchBinding],
        scrut_alloca: PointerValue<'ctx>,
        scrut_sem: &Type,
        ownership: ArmOwnership,
    ) -> CodegenResult<Vec<SavedBinding<'ctx>>> {
        let binding_slots = self.binding_slots(bindings)?;
        self.store_bindings(bindings, &binding_slots, 0, scrut_alloca, scrut_sem)?;
        self.register_bindings(bindings, &binding_slots, ownership)
    }

    /// One alloca per binding, shared by the alternatives of its arm.
    pub(super) fn binding_slots(
        &mut self,
        bindings: &[HirMatchBinding],
    ) -> CodegenResult<Vec<BindingSlot<'ctx>>> {
        bindings
            .iter()
            .map(|binding| {
                let sem = Type::from_hir(&binding.ty);
                let llvm_ty = self.get_any_llvm_type(&sem)?;
                let alloca = self.entry_alloca(llvm_ty, &binding.name)?;
                Ok(BindingSlot {
                    alloca,
                    llvm_ty,
                    sem,
                })
            })
            .collect()
    }

    /// Read each binding out of the scrutinee along `alternative`'s path.
    pub(super) fn store_bindings(
        &mut self,
        bindings: &[HirMatchBinding],
        binding_slots: &[BindingSlot<'ctx>],
        alternative: usize,
        scrut_alloca: PointerValue<'ctx>,
        scrut_sem: &Type,
    ) -> CodegenResult<()> {
        for (binding, slot) in bindings.iter().zip(binding_slots) {
            let path = binding.paths.get(alternative).ok_or_else(|| {
                CodegenError::InternalError(format!("'{}' has no path here", binding.name))
            })?;
            let mut place = scrut_alloca;
            let mut sem = scrut_sem.clone();
            for step in path {
                (place, sem) = self.pattern_part(place, &sem, step)?;
            }
            // A derivative borrows a payload it may not take.
            let lent = match &slot.sem {
                Type::Reference { inner, .. } if **inner == sem => Some(&**inner),
                _ => None,
            };
            let value = match lent {
                Some(Type::String) => {
                    let fat = self.builder.build_load(slot.llvm_ty, place, "match.bind")?;
                    self.string_view(fat.into_struct_value())?.into()
                }
                Some(_) => place.into(),
                None => self.builder.build_load(slot.llvm_ty, place, "match.bind")?,
            };
            self.builder.build_store(slot.alloca, value)?;
        }
        Ok(())
    }

    /// Put stored bindings in the name maps and hand what they took to `ownership`,
    /// returning what each name meant before.
    /// Whether the arm takes the scrutinee over: some binding holds an owner. A binding
    /// of only `Copy` parts reads them and leaves the scrutinee to its owner.
    pub(super) fn arm_takes_scrutinee(&self, arm: &HirMatchArm) -> bool {
        arm.bindings
            .iter()
            .any(|binding| self.holds_owner(&Type::from_hir(&binding.ty)))
    }

    pub(super) fn register_bindings(
        &mut self,
        bindings: &[HirMatchBinding],
        binding_slots: &[BindingSlot<'ctx>],
        ownership: ArmOwnership,
    ) -> CodegenResult<Vec<SavedBinding<'ctx>>> {
        let mut saved = Vec::with_capacity(bindings.len());
        for (binding, slot) in bindings.iter().zip(binding_slots) {
            let BindingSlot {
                alloca,
                llvm_ty,
                sem,
            } = slot;
            let payload = binding.paths.iter().any(|path| !path.is_empty());
            if let (ArmOwnership::Arm { shares }, true) = (ownership, payload) {
                if shares && self.holds_function(sem) {
                    self.retain_held_functions(*alloca, sem)?;
                }
                self.register_owned_binding(&binding.name, *alloca, sem)?;
            }
            saved.push(self.bind_name(&binding.name, *alloca, *llvm_ty, sem.clone()));
        }
        Ok(saved)
    }

    /// Register `name` in the three name maps, returning whatever the name meant
    /// before so an enclosing scope can put it back.
    ///
    /// Every binding form goes through here, which is what keeps the three maps in
    /// step: a name registered in one and missed in another resolves to a slot of the
    /// wrong type later.
    pub(crate) fn bind_name(
        &mut self,
        name: &str,
        alloca: PointerValue<'ctx>,
        llvm_ty: BasicTypeEnum<'ctx>,
        sem: Type,
    ) -> SavedBinding<'ctx> {
        SavedBinding {
            name: name.to_string(),
            ptr: self.variables.insert(name.to_string(), alloca),
            ty: self.variable_types.insert(name.to_string(), llvm_ty),
            sem: self.type_env.insert(name.to_string(), sem),
            constant: self.const_values.get(name).copied(),
        }
    }

    /// Bind a body-level `const`, handing back what the name meant before. A local of
    /// the same name is unbound for the constant's scope: identifiers resolve locals
    /// first, so leaving it in place would let the outer local win over the newer const.
    pub(crate) fn bind_const(
        &mut self,
        name: &str,
        value: BasicValueEnum<'ctx>,
        sem: Type,
    ) -> SavedBinding<'ctx> {
        SavedBinding {
            name: name.to_string(),
            ptr: self.variables.remove(name),
            ty: self.variable_types.remove(name),
            sem: self.type_env.insert(name.to_string(), sem),
            constant: self.const_values.insert(name.to_string(), value),
        }
    }

    /// Restore the name maps to their pre-arm state.
    pub(crate) fn restore_bindings(&mut self, saved: Vec<SavedBinding<'ctx>>) {
        for s in saved.into_iter().rev() {
            match s.ptr {
                Some(prev) => self.variables.insert(s.name.clone(), prev),
                None => self.variables.remove(&s.name),
            };
            match s.ty {
                Some(prev) => self.variable_types.insert(s.name.clone(), prev),
                None => self.variable_types.remove(&s.name),
            };
            match s.sem {
                Some(prev) => self.type_env.insert(s.name.clone(), prev),
                None => self.type_env.remove(&s.name),
            };
            match s.constant {
                Some(prev) => self.const_values.insert(s.name.clone(), prev),
                None => self.const_values.remove(&s.name),
            };
        }
    }
}
