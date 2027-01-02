// `pool` block escape rules.
//
// A pool's arena is released in one step at the block's closing brace, so anything
// that carries arena memory past that brace, or jumps over it, is rejected here.
// Three shapes reach past the brace: a store into a binding declared before the
// block, a store through a reference, and a `return` / `break` / `continue` that
// leaves the block. Everything else the block allocates dies with it.
//
// A store is judged by the place's type AND by the value's provenance. The type test
// alone refused a value that never touched the arena, so `carries_no_arena` answers the
// second half: it returns true only where the source *proves* the value carries no arena
// memory. Everything it cannot prove is assumed to carry arena memory: a refusal is safe,
// a missed escape is not.
//
// Provenance depends on where the backend emits the value, which is why the walk takes an
// `Emission`. A store into a place that outlives the block is ROUTED: the backend emits
// its whole right-hand side with the arena switched off, so the only arena memory such a
// value can hold is memory it read out of a binding the block already allocated. An
// argument handed to a callee is not routed, because the callee decides what it does with
// it, so that walk keeps the stricter reading.
//
// One rule here is not an escape rule: a `Drop`-only value the block owns is refused
// outright. Nothing about it escapes; the arena simply cannot run a destructor per
// object without giving up the single-store release it exists for. `PoolAware` is the
// opt-in that says otherwise.

mod provenance;
mod retention;

use std::collections::HashSet;

use ast_types::Expr;
use shared_types::Span;

use crate::errors::TypeError;
use crate::types::Type;

use super::{PoolContext, TypeChecker};
use provenance::Emission;

/// The trait a type implements to say its external resource can be released by the
/// arena's single sweep instead of by a per-object destructor. Declared in the
/// prelude and matched here by name, the way `Drop` is.
pub(crate) const POOL_AWARE_TRAIT: &str = "PoolAware";
/// `PoolAware`'s two methods, which a tensor answers without an `impl`.
pub(crate) const REGISTER_WITH_POOL_METHOD: &str = "register_with_pool";
pub(crate) const BULK_RELEASE_METHOD: &str = "bulk_release";
/// The prelude struct `register_with_pool` takes, the arena's handle.
pub(crate) const POOL_HANDLE_STRUCT: &str = "PoolHandle";

impl TypeChecker {
    /// Open a pool region for the body about to be checked. `label` is the pool's
    /// source label, used only to name it in a diagnostic.
    ///
    /// Call it after the body's scope has been pushed: the scope index recorded
    /// here is the floor that separates the block's own bindings from the ones it
    /// inherits.
    pub(super) fn push_pool(&mut self, label: Option<&str>) {
        let pool = match label {
            Some(name) => format!("the pool '{name}'"),
            None => "this 'pool' block".to_string(),
        };
        self.pool_stack.push(PoolContext {
            pool,
            scope_floor: self.symbols.depth().saturating_sub(1),
            loop_floor: self.loop_stack.len(),
            routable: HashSet::new(),
        });
    }

    pub(super) fn pop_pool(&mut self) {
        let _ = self.pool_stack.pop();
    }

    /// Reject storing `value`, of type `ty`, into a place rooted at the binding `name`
    /// when the place may outlive the innermost open pool and the value may carry arena
    /// memory. That is a binding declared before the pool, or, when `through_reference`
    /// says the place is reached through a reference, one the pool declares. Inert
    /// outside a pool.
    pub(crate) fn check_pool_store(
        &mut self,
        name: &str,
        ty: &Type,
        value: &Expr,
        span: Span,
        through_reference: bool,
    ) {
        let Some(pool) = self.pool_stack.last() else {
            return;
        };
        if self.pool_safe(ty) {
            return;
        }
        // A name the symbol table does not know is already an undefined-variable
        // error; reporting a second diagnostic about it would only add noise.
        let Some(depth) = self.symbols.defining_depth(name) else {
            return;
        };
        // The backend routes a store unless its root is one of the innermost block's own
        // bindings. A reference the block declares may still point at a place outliving
        // it, and that store is emitted where it is written, inside the arena. One that
        // borrows a binding of the block itself writes storage that dies with it.
        let (emission, place) = if depth < pool.scope_floor {
            (Emission::Routed, format!("'{name}'"))
        } else if through_reference && !self.borrows_block_local(name) {
            (Emission::InPlace, format!("the place behind '{name}'"))
        } else {
            return;
        };
        if self.carries_no_arena(value, emission)
            || (emission == Emission::Routed && self.moves_routable_local(value))
        {
            return;
        }
        let pool = pool.pool.clone();
        self.record_error(TypeError::PoolStoreEscapes {
            place,
            ty: ty.clone(),
            pool,
            span,
        });
    }

    /// Reject `*pointer = value` inside a pool when the referent can carry an
    /// allocation and the value is not provably off the arena. Which place the
    /// reference denotes is not known here, so the referent type stands in for it.
    /// Inert outside a pool.
    pub(crate) fn check_pool_ref_store(&mut self, referent: &Type, value: &Expr, span: Span) {
        let Some(pool) = self.pool_stack.last() else {
            return;
        };
        if self.pool_safe(referent)
            || self.carries_no_arena(value, Emission::Routed)
            || self.moves_routable_local(value)
        {
            return;
        }
        let pool = pool.pool.clone();
        self.record_error(TypeError::PoolStoreEscapes {
            place: "the place behind this reference".to_string(),
            ty: referent.clone(),
            pool,
            span,
        });
    }

    /// Record whether the binding `name` the innermost pool's body just declared is one a
    /// store may move out of the block: a `val` declared in this body (not a closure's
    /// inside it), of a type the block does not register, whose initializer carries no
    /// arena memory when emitted routed. `init_routable` is that last test, taken before
    /// the binding was defined, while its initializer's names still meant what they read.
    pub(super) fn note_routable_local(&mut self, name: &str, mutable: bool, init_routable: bool) {
        let Some(depth) = self.symbols.defining_depth(name) else {
            return;
        };
        let registered = self.symbols.lookup(name).is_some_and(|symbol| {
            matches!(&symbol.ty, Type::Struct(owner)
                if self.trait_impls.contains(&(POOL_AWARE_TRAIT.to_string(), owner.clone())))
        });
        let in_body = self.pool_stack.len() > self.jump_pool_floor;
        let Some(pool) = self.pool_stack.last_mut() else {
            return;
        };
        let key = (name.to_string(), depth);
        if !mutable && init_routable && in_body && !registered && depth >= pool.scope_floor {
            let _ = pool.routable.insert(key);
        } else {
            let _ = pool.routable.remove(&key);
        }
    }

    /// Record what the `val` reference `holder` borrows (`val holder = &mut place`), when
    /// `place` reaches no storage but its own. Only that shape is tracked: a reference
    /// from a call, a `mut` one, or one to a field is not, and stays read as reaching
    /// out. Inert outside a pool.
    pub(super) fn note_block_referent(&mut self, holder: &str, place: &str) {
        if self.pool_stack.is_empty() {
            return;
        }
        let Some(symbol) = self.symbols.lookup(place) else {
            return;
        };
        if self.self_contained(&symbol.ty, &mut HashSet::new()) {
            self.symbols.set_block_referent(holder, place);
        }
    }

    /// The key into `functions` for a callee the program declares, or `None` where the
    /// callee is a trait object, a builtin, or a generic template (which is not in
    /// `functions` at all, since each call site monomorphizes its own instance).
    pub(crate) fn callee_key(&self, func: &Expr) -> Option<String> {
        match func {
            Expr::Identifier(id) => self
                .functions
                .contains_key(&id.name)
                .then(|| id.name.clone()),
            Expr::Path {
                type_name, member, ..
            } => self.method_key(&type_name.name, &member.name).cloned(),
            Expr::FieldAccess { object, field, .. } => {
                let struct_name = self.receiver_struct(object)?;
                self.method_key(&struct_name, &field.name).cloned()
            }
            _ => None,
        }
    }

    /// The struct a method receiver denotes: a binding, or a field chain rooted in one
    /// (`outer.inner`), each step read off the struct table. `None` for anything that is
    /// not a struct, including a trait object, whose method is not known statically.
    fn receiver_struct(&self, receiver: &Expr) -> Option<String> {
        let ty = match receiver {
            Expr::Identifier(id) => self.symbols.lookup(&id.name)?.ty.clone(),
            Expr::FieldAccess { object, field, .. } => {
                let owner = self.receiver_struct(object)?;
                self.struct_defs
                    .get(&owner)?
                    .iter()
                    .find(|(name, _)| *name == field.name)?
                    .1
                    .clone()
            }
            _ => return None,
        };
        match ty.referent() {
            Type::Struct(name) => Some(name.clone()),
            _ => None,
        }
    }

    /// The binding a place expression is rooted in, quoted for a diagnostic, when that
    /// binding was declared before the INNERMOST open pool. `None` when the expression is
    /// not rooted in such a binding, which includes every expression that is not a place.
    ///
    /// The innermost, as the store rule reads it: an argument is emitted in place, in the
    /// innermost arena, so a place an enclosing pool declared still outlives its release.
    fn outliving_root(&self, place: &Expr) -> Option<String> {
        let name = root_binding(place)?;
        // A binding of pointerless type has nowhere to keep an address, so nothing
        // stored into it can be left pointing into the arena.
        let holds_pointers = self
            .symbols
            .lookup(name)
            .is_none_or(|symbol| !self.pool_safe(symbol.ty.referent()));
        // A `&mut` the block declares reaches whatever it borrows, which may predate
        // every open pool however recently the reference itself was made, unless it
        // borrows one of the innermost block's own bindings.
        let declared_before = self.pool_stack.last().is_some_and(|pool| {
            self.symbols
                .defining_depth(name)
                .is_some_and(|depth| depth < pool.scope_floor)
        });
        let reaches_out =
            declared_before || (self.reaches_through_mut(place) && !self.borrows_block_local(name));
        (holds_pointers && reaches_out).then(|| format!("'{name}'"))
    }

    fn method_key(&self, struct_name: &str, method: &str) -> Option<&String> {
        self.impl_methods.get(struct_name)?.get(method)
    }

    /// Reject a value of a `Drop`-only type that the innermost open pool would own.
    ///
    /// `produced_by` names the function that built it, when a call did; a struct literal
    /// was written in the block itself and names nothing. Inert outside a pool.
    pub(crate) fn check_pool_construction(
        &mut self,
        ty: &Type,
        produced_by: Option<&str>,
        span: Span,
    ) {
        let Some(pool) = self.pool_stack.last() else {
            return;
        };
        let Some(name) = self.drop_only_within(ty, &mut HashSet::new()) else {
            return;
        };
        let origin = match produced_by {
            Some(func) => format!(" returned by '{func}'"),
            None => String::new(),
        };
        let pool = pool.pool.clone();
        self.record_error(TypeError::PoolDropOnlyValue {
            type_name: name,
            origin,
            pool,
            span,
        });
    }

    /// The first `Drop`-only type the pool would own through `ty`, if any.
    ///
    /// A destructor costs the arena the same whether the value wearing it is named
    /// directly or reached through an aggregate, so the rule looks through arrays,
    /// tuples, newtypes, enum payloads and struct fields rather than at the annotation
    /// alone. A `PoolAware` type answers for everything it holds, so the walk stops
    /// there. `seen` keeps a nominal cycle from recursing forever.
    fn drop_only_within(&self, ty: &Type, seen: &mut HashSet<String>) -> Option<String> {
        match ty {
            Type::Struct(name) => {
                if self
                    .trait_impls
                    .contains(&(POOL_AWARE_TRAIT.to_string(), name.clone()))
                {
                    return None;
                }
                if self.drop_types.contains(name) {
                    return Some(name.clone());
                }
                if !seen.insert(name.clone()) {
                    return None;
                }
                self.struct_defs
                    .get(name)?
                    .iter()
                    .find_map(|(_, field)| self.drop_only_within(field, seen))
            }
            Type::Enum(name) => {
                if self
                    .trait_impls
                    .contains(&(POOL_AWARE_TRAIT.to_string(), name.clone()))
                {
                    return None;
                }
                if self.drop_types.contains(name) {
                    return Some(name.clone());
                }
                if !seen.insert(name.clone()) {
                    return None;
                }
                self.enum_defs
                    .get(name)?
                    .iter()
                    .flat_map(|variant| variant.fields.iter())
                    .find_map(|(_, payload)| self.drop_only_within(payload, seen))
            }
            Type::Newtype(name) => {
                if !seen.insert(name.clone()) {
                    return None;
                }
                self.drop_only_within(self.newtype_defs.get(name)?, seen)
            }
            Type::Array { element, .. } => self.drop_only_within(element, seen),
            Type::Tuple(elements) => elements
                .iter()
                .find_map(|element| self.drop_only_within(element, seen)),
            _ => None,
        }
    }

    /// Whether a value of this type can cross a pool boundary whatever its provenance.
    ///
    /// Only types that carry no pointer at all qualify. A `string`, collection, tensor,
    /// reference or struct MAY hold an address into the arena, so one of those is admitted
    /// only when [`TypeChecker::carries_no_arena`] proves this particular value does not.
    /// An enum or newtype is looked through rather than trusted by name: a payload may be
    /// non-`Copy`, so `Option<string>` holds exactly the pointer a `string` does.
    fn pool_safe(&self, ty: &Type) -> bool {
        self.pool_safe_within(ty, &mut HashSet::new())
    }

    /// [`pool_safe`](TypeChecker::pool_safe) over a nominal walk. `seen` keeps a cycle
    /// from recursing forever; a revisited name adds no position the walk has not judged.
    fn pool_safe_within(&self, ty: &Type, seen: &mut HashSet<String>) -> bool {
        match ty {
            Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::F16
            | Type::BF16
            | Type::F32
            | Type::F64
            | Type::Bool
            | Type::Char
            | Type::Void
            | Type::ConstValue(_)
            | Type::Extent(_)
            | Type::Shape(_)
            | Type::Unknown => true,
            Type::Enum(name) => {
                if !seen.insert(name.clone()) {
                    return true;
                }
                self.enum_defs.get(name).is_some_and(|variants| {
                    variants
                        .iter()
                        .flat_map(|variant| variant.fields.iter())
                        .all(|(_, payload)| self.pool_safe_within(payload, seen))
                })
            }
            Type::Newtype(name) => {
                if !seen.insert(name.clone()) {
                    return true;
                }
                self.newtype_defs
                    .get(name)
                    .is_some_and(|inner| self.pool_safe_within(inner, seen))
            }
            Type::Array { element, .. } => self.pool_safe_within(element, seen),
            Type::Tuple(elements) => elements
                .iter()
                .all(|element| self.pool_safe_within(element, seen)),
            _ => false,
        }
    }

    /// The innermost open pool a jump can leave: one the function or closure body being
    /// checked opened itself. `None` when every open pool encloses that body from outside.
    fn jump_pool(&self) -> Option<&PoolContext> {
        self.pool_stack[self.jump_pool_floor.min(self.pool_stack.len())..].last()
    }

    /// Reject a `return` inside a pool block that carries a value the block's arena may
    /// hold. Leaving the block releases its arena on the way out, so a bare `return` and
    /// one carrying a number, `bool` or `char` are fine. A `?` is the same exit, named by
    /// `keyword`, and `value` is what its failure carries. Inert outside a pool.
    pub(crate) fn check_pool_return(&mut self, keyword: &str, value: &Type, span: Span) {
        let Some(pool) = self.jump_pool() else {
            return;
        };
        if jump_value_outlives_arena(value) {
            return;
        }
        let pool = pool.pool.clone();
        self.record_error(TypeError::PoolControlFlowEscapes {
            keyword: keyword.to_string(),
            pool,
            span,
        });
    }

    /// Reject a `break value` whose target loop encloses the innermost pool and whose
    /// value the block's arena may hold, as [`check_pool_return`] does for `return`.
    /// A jump to a loop opened *inside* the block stays inside it. Inert outside a pool.
    ///
    /// [`check_pool_return`]: TypeChecker::check_pool_return
    pub(crate) fn check_pool_loop_jump(
        &mut self,
        keyword: &str,
        label: Option<&str>,
        value: &Type,
        span: Span,
    ) {
        let Some(pool) = self.jump_pool() else {
            return;
        };
        if jump_value_outlives_arena(value) {
            return;
        }
        let target = match label {
            Some(name) => self
                .loop_stack
                .iter()
                .rposition(|ctx| ctx.label.as_deref() == Some(name)),
            None => self.loop_stack.len().checked_sub(1),
        };
        // No target at all is `break` outside a loop, reported on its own.
        let Some(target) = target else {
            return;
        };
        if target >= pool.loop_floor {
            return;
        }
        let pool = pool.pool.clone();
        self.record_error(TypeError::PoolControlFlowEscapes {
            keyword: keyword.to_string(),
            pool,
            span,
        });
    }
}

/// Whether a value a jump carries out of a `pool` cannot point into its arena: a number,
/// `bool` or `char`, or no value at all.
fn jump_value_outlives_arena(value: &Type) -> bool {
    value.is_scalar() || matches!(value, Type::Void | Type::Unknown)
}

/// The binding at the base of a place expression: the one a write through the
/// expression ultimately lands in.
fn root_binding(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Identifier(id) => Some(&id.name),
        Expr::Paren(inner, _) => root_binding(inner),
        Expr::Reference { operand, .. } | Expr::Deref { operand, .. } => root_binding(operand),
        Expr::FieldAccess { object, .. }
        | Expr::Index { object, .. }
        | Expr::TupleIndex { object, .. } => root_binding(object),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
