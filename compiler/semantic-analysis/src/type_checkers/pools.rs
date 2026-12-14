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

use std::collections::HashSet;

use ast_types::{BinaryOp, Expr, InterpPart, SelfParam, Stmt};
use shared_types::{Literal, Span};

use crate::errors::TypeError;
use crate::types::Type;

use super::{PoolContext, TraitMethodSig, TypeChecker};

/// The trait a type implements to say its external resource can be released by the
/// arena's single sweep instead of by a per-object destructor. Declared in the
/// prelude and matched here by name, the way `Drop` is.
pub(crate) const POOL_AWARE_TRAIT: &str = "PoolAware";
/// `PoolAware`'s two methods, which a tensor answers without an `impl`.
pub(crate) const REGISTER_WITH_POOL_METHOD: &str = "register_with_pool";
pub(crate) const BULK_RELEASE_METHOD: &str = "bulk_release";
/// The prelude struct `register_with_pool` takes, the arena's handle.
pub(crate) const POOL_HANDLE_STRUCT: &str = "PoolHandle";

/// The builtin methods that copy their receiver's bytes into a fresh allocation:
/// `.clone()`, and `StringBuilder::to_string`, which the language defines as a copy.
const BUILTIN_COPY_METHODS: [&str; 2] = ["clone", "to_string"];

/// Where the backend emits a value, which is what decides whether an allocation the
/// value makes for itself can come from the arena.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Emission {
    /// At the point it is written, inside the open pool: an allocation made here takes
    /// the bump path.
    InPlace,
    /// With the arena switched off, because the value is being stored into a place that
    /// outlives the block. The language routes such an allocation to the ordinary heap.
    Routed,
}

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

    /// Whether `init` carries no arena memory when built with the arena off: the test a
    /// `val` must pass for [`Self::note_routable_local`]. False outside a pool.
    pub(super) fn routable_initializer(&self, init: &Expr) -> bool {
        !self.pool_stack.is_empty() && self.carries_no_arena(init, Emission::Routed)
    }

    /// Whether `value` moves whole a `val` the innermost pool, opened in this body, built
    /// off the arena for the purpose (`note_routable_local`).
    fn moves_routable_local(&self, value: &Expr) -> bool {
        let name = match value {
            Expr::Identifier(id) => &id.name,
            Expr::Paren(inner, _) => return self.moves_routable_local(inner),
            _ => return false,
        };
        if self.pool_stack.len() <= self.jump_pool_floor {
            return false;
        }
        let (Some(pool), Some(depth)) = (self.pool_stack.last(), self.symbols.defining_depth(name))
        else {
            return false;
        };
        pool.routable.contains(&(name.to_string(), depth))
    }

    /// Whether the source proves `value` holds no memory from any open pool's arena,
    /// given where the backend emits it.
    ///
    /// False is the answer for everything not enumerated here, including every expression
    /// shape added later. An allocation whose owner is unproven may be the arena's, so
    /// only a proof lets a value leave the block.
    fn carries_no_arena(&self, value: &Expr, emission: Emission) -> bool {
        match value {
            // A scalar literal carries no pointer, and a string literal's bytes live in
            // `.rodata` for the program's lifetime rather than in any allocation.
            Expr::Literal(_, _) => true,
            // A binding of pointerless type has nothing to carry; otherwise it must
            // predate every open arena mark, since a store into such a binding from
            // inside a pool is exactly what this rule rejects.
            Expr::Identifier(id) => self.binding_carries_no_arena(&id.name),
            // A closure's environment is a heap block of its own, never the arena, so
            // the value carries arena memory only through a capture.
            Expr::Closure { params, body, .. } => super::closures::closure_reads(params, body)
                .iter()
                .all(|name| self.binding_carries_no_arena(name)),
            // A path in value position names a unit variant, a constant or a function
            // item, none of which the block allocated.
            Expr::Path { .. } => true,
            Expr::Paren(inner, _) => self.carries_no_arena(inner, emission),
            Expr::Cast { expr, .. } => self.carries_no_arena(expr, emission),
            Expr::Unary { operand, .. } => self.carries_no_arena(operand, emission),
            Expr::Reference { operand, .. } => self.carries_no_arena(operand, emission),
            Expr::Deref { operand, .. } => self.carries_no_arena(operand, emission),
            // An operator that allocates does so inline at the point it is written, so
            // only a routed emission puts its buffer on the heap. Either way it can still
            // carry an operand's arena memory out, which the walk below rules out.
            // A `string` `+` is the exception: it copies both operands into its buffer and
            // keeps neither. Operator dispatch reads the left operand, so a `string` there
            // rules out a user `Add` that could hand an operand back.
            Expr::Binary {
                op, left, right, ..
            } => {
                emission == Emission::Routed
                    && ((*op == BinaryOp::Add && self.is_string_operand(left))
                        || (self.carries_no_arena(left, emission)
                            && self.carries_no_arena(right, emission)))
            }
            // Interpolation builds one fresh buffer, on the same terms as the operator
            // above: routed, that buffer is heap memory. Text around the holes means the
            // buffer is a copy of every rendering; a lone hole is walked, because a
            // formatter is free to hand back its operand rather than a copy of it.
            Expr::InterpString { parts, .. } => {
                emission == Emission::Routed
                    && (parts.iter().any(|part| matches!(part, InterpPart::Text(_)))
                        || parts.iter().all(|part| match part {
                            InterpPart::Text(_) => true,
                            InterpPart::Formatted { expr, .. } => {
                                self.carries_no_arena(expr, emission)
                            }
                        }))
            }
            // A builtin `.clone()` or `.to_string()` copies its receiver into an allocation
            // of its own, and a routed emission makes that allocation on the heap, so
            // whatever the receiver holds stays behind in the block.
            Expr::Call { func, args, .. }
                if emission == Emission::Routed
                    && args.is_empty()
                    && self.is_builtin_copy(func) =>
            {
                true
            }
            // A callee's allocations are emitted while its own body is generated, with
            // the backend's pool depth back at zero, so they come from libc however deep
            // inside a pool the call sits. The result is therefore heap memory unless the
            // callee was handed arena memory to give back, which is what the operand walk
            // rules out.
            Expr::Call { func, args, .. } => {
                self.callee_provenance_is_provable(func, emission)
                    && self
                        .callee_operand(func)
                        .is_none_or(|obj| self.carries_no_arena(obj, emission))
                    && args.iter().all(|arg| self.carries_no_arena(arg, emission))
            }
            // A struct or tuple value is its fields laid side by side and allocates
            // nothing of its own, so it carries arena memory only through a leaf.
            Expr::StructLiteral { fields, base, .. } => {
                fields
                    .iter()
                    .all(|field| self.carries_no_arena(&field.value, emission))
                    && base
                        .as_deref()
                        .is_none_or(|base| self.carries_no_arena(base, emission))
            }
            Expr::TupleLiteral { elements, .. } => elements
                .iter()
                .all(|element| self.carries_no_arena(element, emission)),
            // An array literal is a tensor literal when a tensor is expected, and that
            // allocates its buffer where it is written, as an operator does.
            Expr::ArrayLiteral { elements, .. } => {
                emission == Emission::Routed
                    && elements
                        .iter()
                        .all(|element| self.carries_no_arena(element, emission))
            }
            // A branch yields one of its arms' values.
            Expr::If {
                then_block,
                else_if_blocks,
                else_block: Some(else_block),
                ..
            } => [then_block, else_block]
                .into_iter()
                .chain(else_if_blocks.iter().map(|(_, block)| block))
                .all(|block| self.block_carries_no_arena(block, emission)),
            // An arm's pattern bindings are parts of the scrutinee, so once the scrutinee
            // is proven off the arena, a binding the arm reads is too.
            Expr::Match {
                scrutinee, arms, ..
            } => {
                self.carries_no_arena(scrutinee, emission)
                    && arms
                        .iter()
                        .all(|arm| self.carries_no_arena(&arm.body, emission))
            }
            Expr::Block { stmts, .. } => self.block_carries_no_arena(stmts, emission),
            _ => false,
        }
    }

    /// Whether a block's value is proven off the arena: a tail that passes, after
    /// declarations whose initializers all pass. Argument binding produces this shape for
    /// a reordered named call, and an arm of a branch is often one.
    ///
    /// The walk may run after the block's scope is gone, so a name the block declares can
    /// be unknown here and would read as "not a binding". That is sound only because each
    /// such name was bound to an initializer the walk has just proven; any statement but a
    /// declaration could change what a name holds, so a block with one is refused.
    fn block_carries_no_arena(&self, stmts: &[Stmt], emission: Emission) -> bool {
        let Some((Stmt::Expr(tail), decls)) = stmts.split_last() else {
            return false;
        };
        decls.iter().all(|stmt| {
            matches!(stmt, Stmt::VarDecl { init: Some(init), .. }
                if self.carries_no_arena(init, emission))
        }) && self.carries_no_arena(tail, emission)
    }

    /// Whether `expr` is a `string` (or `&string`) operand, read from the source and the
    /// symbol table alone: the walk may run before the expression has been checked.
    fn is_string_operand(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Literal(Literal::String(_), _) | Expr::InterpString { .. } => true,
            Expr::Identifier(id) => self
                .symbols
                .lookup(&id.name)
                .is_some_and(|symbol| matches!(symbol.ty.referent(), Type::String)),
            Expr::Paren(inner, _) => self.is_string_operand(inner),
            Expr::Binary {
                op: BinaryOp::Add,
                left,
                ..
            } => self.is_string_operand(left),
            _ => false,
        }
    }

    fn binding_carries_no_arena(&self, name: &str) -> bool {
        match self.symbols.lookup(name) {
            Some(symbol) => self.pool_safe(&symbol.ty) || self.declared_before_pools(name),
            // Not a binding: a unit variant such as `None`, or a function item. Neither
            // holds an allocation.
            None => true,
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

    /// Whether `name` is a reference [`note_block_referent`] traced to a binding the
    /// innermost open pool declares, so a write through it cannot outlive the block.
    ///
    /// [`note_block_referent`]: TypeChecker::note_block_referent
    fn borrows_block_local(&self, name: &str) -> bool {
        let (Some(pool), Some(symbol)) = (self.pool_stack.last(), self.symbols.lookup(name)) else {
            return false;
        };
        symbol
            .block_referent
            .is_some_and(|scope| scope >= pool.scope_floor)
    }

    /// Whether a value of `ty` reaches no storage but its own and what it owns: no
    /// reference, function value (its captures may borrow), trait object or type
    /// parameter anywhere inside it. A name the declarations do not know is not.
    fn self_contained(&self, ty: &Type, seen: &mut HashSet<String>) -> bool {
        match ty {
            Type::Reference { .. }
            | Type::Function { .. }
            | Type::DynObject(..)
            | Type::Generic(_)
            | Type::Slice(_)
            | Type::Unknown => false,
            Type::Struct(name) => {
                !seen.insert(name.clone())
                    || self.struct_defs.get(name).is_some_and(|fields| {
                        fields
                            .iter()
                            .all(|(_, field)| self.self_contained(field, seen))
                    })
            }
            Type::Enum(name) => {
                !seen.insert(name.clone())
                    || self.enum_defs.get(name).is_some_and(|variants| {
                        variants
                            .iter()
                            .flat_map(|variant| variant.fields.iter())
                            .all(|(_, payload)| self.self_contained(payload, seen))
                    })
            }
            Type::Newtype(name) => {
                !seen.insert(name.clone())
                    || self
                        .newtype_defs
                        .get(name)
                        .is_some_and(|inner| self.self_contained(inner, seen))
            }
            Type::Array { element, .. } | Type::Tensor { element, .. } => {
                self.self_contained(element, seen)
            }
            Type::Tuple(elements) => elements
                .iter()
                .all(|element| self.self_contained(element, seen)),
            Type::Collection { args, .. } => args.iter().all(|arg| self.self_contained(arg, seen)),
            _ => true,
        }
    }

    /// Whether `name` resolves to a binding declared before the OUTERMOST open pool.
    ///
    /// The outermost, not the innermost: a binding made in an enclosing pool's body may
    /// hold that arena's memory, and carrying it out of the inner block would leave it
    /// live past the outer block's release just the same.
    fn declared_before_pools(&self, name: &str) -> bool {
        let Some(outermost) = self.pool_stack.first() else {
            return true;
        };
        self.symbols
            .defining_depth(name)
            .is_some_and(|depth| depth < outermost.scope_floor)
    }

    /// Whether the memory `func`'s result holds can be traced at all.
    ///
    /// A function this program declares can: the backend emits its body on its own
    /// outside every pool, so what it allocates is libc's. A builtin or collection
    /// method cannot be traced that way: its body is not a function at all, but
    /// instructions inlined where the call was written, which take the bump path. Under
    /// a routed emission it can, because routing switches the arena off across the whole
    /// call site, including those inlined instructions.
    ///
    /// Dynamic dispatch is the one case neither emission rescues: the callee is not known
    /// until runtime, so the compiler does not guess what it allocates or who owns it.
    fn callee_provenance_is_provable(&self, func: &Expr, emission: Emission) -> bool {
        // A function value runs a closure body, which may return one of its captures as it
        // stands; one the block built may have captured the block's arena memory.
        let mut callee = func;
        while let Expr::Paren(inner, _) = callee {
            callee = inner;
        }
        match callee {
            Expr::Identifier(id) if self.symbols.lookup(&id.name).is_some() => {
                return self.binding_carries_no_arena(&id.name);
            }
            // A function item, an associated function, or a method or field whose
            // receiver the operand walk judges.
            Expr::Identifier(_) | Expr::Path { .. } | Expr::FieldAccess { .. } => {}
            // An element or tuple field holds what its root binding holds: a store of a
            // closure the block built into an older one is refused by the store rule.
            Expr::Index { .. } | Expr::TupleIndex { .. } => {
                return root_binding(callee)
                    .is_some_and(|root| self.binding_carries_no_arena(root));
            }
            // Any other callee (`fs[0]`, `p.0`, `(*r)`, a branch, a closure literal)
            // computes a function value, judged by what that value can hold.
            other => return self.carries_no_arena(other, emission),
        }
        if self.callee_key(func).is_some() {
            return true;
        }
        emission == Emission::Routed && !self.dispatches_dynamically(func)
    }

    /// Whether `func` is one of [`BUILTIN_COPY_METHODS`] on a receiver whose method the
    /// compiler provides. Only when no `impl` in the program declares a method of that
    /// name: a user's one may take `self` by value and hand the receiver itself back.
    fn is_builtin_copy(&self, func: &Expr) -> bool {
        let Expr::FieldAccess { field, .. } = func else {
            return false;
        };
        let method = field.name.as_str();
        BUILTIN_COPY_METHODS.contains(&method)
            && !self.dispatches_dynamically(func)
            && !self
                .impl_methods
                .values()
                .any(|methods| methods.contains_key(method))
    }

    /// Whether `func` reaches its body through a trait object's vtable.
    fn dispatches_dynamically(&self, func: &Expr) -> bool {
        let Some(Expr::Identifier(receiver)) = self.callee_operand(func) else {
            return false;
        };
        self.symbols
            .lookup(&receiver.name)
            .is_some_and(|symbol| matches!(symbol.ty.referent(), Type::DynObject(..)))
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

    /// Reject a call inside a pool that hands a value the block may have allocated to a
    /// callee able to store it somewhere outliving the block.
    ///
    /// The store rules above watch places written in the block's own source; this one
    /// covers the store a callee performs on the caller's behalf, which no amount of
    /// looking at the block's text reveals. Inert outside a pool.
    pub(crate) fn check_pool_retention(&mut self, func: &Expr, args: &[Expr], span: Span) {
        if self.pool_stack.is_empty() {
            return;
        }
        let places = self.retaining_places(func, args);
        let Some(place) = places.first().cloned() else {
            return;
        };
        // Nothing the block owns is being handed over, so there is nothing to retain. A
        // parameter of pointerless type receives no address, whatever computed the argument.
        // A function value is judged by what it captured: a callee may keep one. With one
        // channel only, an argument rooted at that very place can only be stored back
        // into itself; a second channel could carry it into an older place.
        let params = self.declared_params(func).unwrap_or_default();
        let handed_over = args.iter().enumerate().any(|(i, arg)| {
            !params.get(i).is_some_and(|param| self.pool_safe(param))
                && !(places.len() == 1
                    && root_binding(arg).is_some_and(|root| format!("'{root}'") == place))
                && !self.carries_no_arena(arg, Emission::InPlace)
        });
        if !handed_over {
            return;
        }
        let Some(pool) = self.pool_stack.last() else {
            return;
        };
        let pool = pool.pool.clone();
        let callee = callee_label(func);
        self.record_error(TypeError::PoolValueRetainedByCallee {
            callee,
            place,
            pool,
            span,
        });
    }

    /// Reject a collection `push` / `insert` inside a pool that stores a value the block
    /// may have allocated into a collection declared before it. The receiver keeps its
    /// argument exactly as a `&mut self` method would, but a builtin has no signature for
    /// [`check_pool_retention`](TypeChecker::check_pool_retention) to read, so the
    /// collection surface names the stored positions itself in `stored`. Inert outside a
    /// pool.
    pub(crate) fn check_pool_collection_store(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        stored: &[Type],
        span: Span,
    ) {
        if self.pool_stack.is_empty() {
            return;
        }
        let handed_over = args
            .iter()
            .zip(stored)
            .any(|(arg, ty)| !self.pool_safe(ty) && !self.carries_no_arena(arg, Emission::InPlace));
        if !handed_over {
            return;
        }
        let Some(place) = self.outliving_root(receiver) else {
            return;
        };
        let Some(pool) = self.pool_stack.last() else {
            return;
        };
        let pool = pool.pool.clone();
        self.record_error(TypeError::PoolValueRetainedByCallee {
            callee: format!("'{method}'"),
            place,
            pool,
            span,
        });
    }

    /// Every outliving place this call gives the callee write access to, quoted.
    ///
    /// Write access is read from the signature, not from the callee's body: a `&mut`
    /// parameter, or a `&mut self` receiver, is the whole set of channels through which
    /// a callee can leave something behind in its caller. Whether the body actually
    /// stores through one is not asked, for the same reason `carries_no_arena` does not
    /// ask what a callee allocates: an unproven answer has to keep the value inside the
    /// block.
    fn retaining_places(&self, func: &Expr, args: &[Expr]) -> Vec<String> {
        let mut places = Vec::new();
        // The receiver is not in `args`; it rides inside a field-access callee. A declared
        // method's mutability lives in `mut_self_methods` rather than in the signature,
        // where `self` is recorded as the bare struct type; a method dispatched through a
        // trait (a `dyn` or a bounded type parameter) reads it off the trait.
        if let Some(object) = self.callee_operand(func) {
            let writes = match (self.retention_key(func), self.trait_method_sig(func)) {
                (Some(key), _) => self.mut_self_methods.contains(&key),
                (None, Some(sig)) => matches!(sig.self_param, Some(SelfParam::RefMut)),
                // No signature in view: any receiver that is not a shared borrow.
                (None, None) => {
                    self.dispatched_by_trait(func)
                        && !self
                            .projection_type(object)
                            .is_some_and(|ty| matches!(ty, Type::Reference { mutable: false, .. }))
                }
            };
            if writes {
                places.extend(self.outliving_root(object));
            }
        }
        // A closure that captured an outer binding by `&mut` can store its arguments
        // there, a channel its parameter list does not show.
        if let Expr::Identifier(ident) = func
            && let Some(pool) = self.pool_stack.last()
            && self
                .symbols
                .lookup(&ident.name)
                .is_some_and(|info| matches!(info.ty, Type::Function { .. }))
        {
            for (place, scope) in self.symbols.exclusive_borrows(&ident.name) {
                let holds_pointers = self
                    .symbols
                    .lookup(&place)
                    .is_none_or(|symbol| !self.pool_safe(symbol.ty.referent()));
                if scope < pool.scope_floor && holds_pointers {
                    places.push(format!("'{place}'"));
                }
            }
        }
        match self.declared_params(func) {
            Some(params) => places.extend(
                params
                    .iter()
                    .zip(args)
                    .filter(|(param, _)| matches!(param, Type::Reference { mutable: true, .. }))
                    .filter_map(|(_, arg)| self.outliving_root(arg)),
            ),
            // A trait method whose signature names `Self` has no usable parameter list, so
            // every argument that is itself a `&mut` is taken to keep what the call hands over.
            None if self.dispatched_by_trait(func) => places.extend(
                args.iter()
                    .filter(|arg| self.is_mut_reference(arg))
                    .filter_map(|arg| self.outliving_root(arg)),
            ),
            None => {}
        }
        places.dedup();
        places
    }

    /// Whether `func` is a method reached through a trait object or a type parameter, whose
    /// body is not in view at the call.
    fn dispatched_by_trait(&self, func: &Expr) -> bool {
        self.callee_operand(func)
            .and_then(|object| self.projection_type(object))
            .is_some_and(|ty| matches!(ty.referent(), Type::DynObject(..) | Type::Generic(_)))
    }

    /// The trait signature of a method called through a trait object, or through a type
    /// parameter one of whose bounds declares it.
    pub(crate) fn trait_method_sig(&self, func: &Expr) -> Option<&TraitMethodSig> {
        let Expr::FieldAccess { object, field, .. } = func else {
            return None;
        };
        match self.projection_type(object)?.referent() {
            Type::DynObject(name, _) => self.trait_member(name, &field.name),
            Type::Generic(name) => self
                .generic_bounds
                .get(name)?
                .iter()
                .find_map(|bound| self.trait_member(&bound.trait_name, &field.name)),
            _ => None,
        }
    }

    /// [`callee_key`](TypeChecker::callee_key), widened for the retention rule to a method
    /// whose receiver is reached through an index or a tuple field (`arr[0].set(..)`,
    /// `p.0.set(..)`), or is an enum or newtype.
    fn retention_key(&self, func: &Expr) -> Option<String> {
        if let Some(key) = self.callee_key(func) {
            return Some(key);
        }
        let Expr::FieldAccess { object, field, .. } = func else {
            return None;
        };
        match self.projection_type(object)?.referent() {
            Type::Struct(name) | Type::Enum(name) | Type::Newtype(name) => {
                self.method_key(name, &field.name).cloned()
            }
            _ => None,
        }
    }

    /// Whether `expr` is a `&mut` borrow written at the call (`&mut a`) or a value of
    /// `&mut` type.
    fn is_mut_reference(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Reference { mutable: true, .. })
            || self
                .projection_type(expr)
                .is_some_and(|ty| matches!(ty, Type::Reference { mutable: true, .. }))
    }

    /// The callee's declared parameter types, aligned with the call's positional
    /// arguments: a declared function or method, a generic template, or a function value
    /// (a closure binding or a struct field of function type), whose type carries them,
    /// or a trait method dispatched through a `dyn` or a type parameter. `None` for a
    /// callee with no signature to read: a builtin, or a trait method whose registered
    /// parameters are placeholders for `Self`.
    pub(crate) fn declared_params(&self, func: &Expr) -> Option<&[Type]> {
        if let Some(key) = self.retention_key(func) {
            let Some(Type::Function { params, .. }) = self.functions.get(&key) else {
                return None;
            };
            // An instance method's signature carries the implicit `self` in front of the
            // declared parameters, so the positional arguments start one later.
            return match self.callee_operand(func) {
                Some(_) => params.get(1..),
                None => Some(params.as_slice()),
            };
        }
        if let Some(sig) = self.trait_method_sig(func) {
            // A trait signature's `params` exclude `self` already.
            return (!sig.resolved_per_use).then_some(sig.params.as_slice());
        }
        // A generic template is not in `functions`, since each call site monomorphizes
        // its own instance, but its signature still says which parameters are `&mut`.
        if let Expr::Identifier(id) = func
            && let Some(sig) = self.generic_funcs.get(&id.name)
        {
            return Some(sig.params.as_slice());
        }
        let value_ty = match func {
            Expr::Identifier(id) => &self.symbols.lookup(&id.name)?.ty,
            Expr::FieldAccess { object, field, .. } => {
                let Type::Struct(owner) = self.projection_type(object)?.referent().clone() else {
                    return None;
                };
                &self
                    .struct_defs
                    .get(&owner)?
                    .iter()
                    .find(|(name, _)| *name == field.name)?
                    .1
            }
            _ => return None,
        };
        match value_ty.referent() {
            Type::Function { params, .. } => Some(params.as_slice()),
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

    /// Whether the place `expr` names (or borrows, for `&place` / `&mut place`) is
    /// reached through a mutable reference.
    fn reaches_through_mut(&self, expr: &Expr) -> bool {
        let place = match expr {
            Expr::Reference { operand, .. } => operand,
            Expr::Paren(inner, _) => return self.reaches_through_mut(inner),
            other => other,
        };
        self.projection_type(place)
            .is_some_and(|ty| self.nearest_reference(place, &ty) == Some(true))
    }

    /// The receiver a method call passes as `self`, which the operand walk must clear
    /// alongside the explicit arguments. `None` for a call that has none.
    fn callee_operand<'a>(&self, func: &'a Expr) -> Option<&'a Expr> {
        match func {
            Expr::FieldAccess { object, .. } => Some(object),
            _ => None,
        }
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

/// The callee's own name, quoted for a diagnostic. A callee with no name to quote is
/// already excluded by [`TypeChecker::callee_key`].
fn callee_label(func: &Expr) -> String {
    let name = match func {
        Expr::Identifier(id) => &id.name,
        Expr::Path { member, .. } => &member.name,
        Expr::FieldAccess { field, .. } => &field.name,
        _ => return "the callee".to_string(),
    };
    format!("'{name}'")
}

#[cfg(test)]
mod tests {
    use crate::type_check;
    use syntax_parsing::parse;

    /// The driver prepends the prelude; `type_check` does not, so these declare the two
    /// prelude items the rule reads exactly as `prelude.nr` spells them.
    const POOL_AWARE_DECL: &str = "\
struct PoolHandle { id: u64 }
trait PoolAware {
    func register_with_pool(&self, arena: &PoolHandle)
    func bulk_release(&mut self)
}
";

    fn errors(source: &str) -> Vec<String> {
        let ast = parse(&format!("{POOL_AWARE_DECL}{source}")).expect("source should parse");
        match type_check(&ast) {
            Ok(_) => Vec::new(),
            Err(errs) => errs.iter().map(|e| e.to_string()).collect(),
        }
    }

    const DROP_ONLY: &str = "\
struct Handle { id: i32 }
impl Drop for Handle {
    func drop(&mut self) { }
}
";

    #[test]
    fn a_drop_only_literal_in_a_pool_is_rejected() {
        let errs = errors(&format!(
            "{DROP_ONLY}
func main() -> i32 {{
    pool scratch {{
        val h = Handle {{ id: 1 }}
    }}
    return 0
}}"
        ));
        assert!(
            errs.iter()
                .any(|e| e.contains("'Handle' implements 'Drop'") && e.contains("'scratch'")),
            "expected a Drop-only rejection naming the pool, got {errs:?}"
        );
    }

    #[test]
    fn the_diagnostic_names_the_constructing_function() {
        let errs = errors(&format!(
            "{DROP_ONLY}
func open(id: i32) -> Handle {{ Handle {{ id: id }} }}
func main() -> i32 {{
    pool {{
        val h = open(3)
    }}
    return 0
}}"
        ));
        assert!(
            errs.iter().any(|e| e.contains("returned by 'open'")),
            "expected the callee named, got {errs:?}"
        );
    }

    #[test]
    fn a_pool_aware_type_is_accepted_in_a_pool() {
        let errs = errors(&format!(
            "{DROP_ONLY}
impl PoolAware for Handle {{
    func register_with_pool(&self, arena: &PoolHandle) {{ }}
    func bulk_release(&mut self) {{ }}
}}
func main() -> i32 {{
    pool {{
        val h = Handle {{ id: 1 }}
    }}
    return 0
}}"
        ));
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// The rejection reads through an aggregate: a value returned as a struct field, a
    /// tuple element or an array element costs the arena the same per-object destructor
    /// as a bare one.
    #[test]
    fn a_drop_only_value_inside_an_aggregate_is_rejected() {
        let errs = errors(&format!(
            "{DROP_ONLY}
struct Wrapper {{ inner: Handle }}
enum Slot {{ Full(Handle), Empty }}
func make_wrapper() -> Wrapper {{ Wrapper {{ inner: Handle {{ id: 1 }} }} }}
func make_pair() -> (Handle, i32) {{ (Handle {{ id: 2 }}, 7) }}
func make_arr() -> [Handle; 2] {{ [Handle {{ id: 3 }}, Handle {{ id: 4 }}] }}
func make_slot() -> Slot {{ Slot::Full(Handle {{ id: 5 }}) }}
func main() -> i32 {{
    pool scratch {{
        val w = make_wrapper()
        val p = make_pair()
        val a = make_arr()
        val s = make_slot()
    }}
    return 0
}}"
        ));
        assert_eq!(
            errs.iter()
                .filter(|e| e.contains("'Handle' implements 'Drop'"))
                .count(),
            4,
            "expected every aggregate to be rejected, got {errs:?}"
        );
    }

    /// An aggregate of types that own nothing keeps crossing the boundary.
    #[test]
    fn an_aggregate_without_a_drop_type_is_untouched() {
        let errs = errors(&format!(
            "{DROP_ONLY}
struct Plain {{ n: i32 }}
func make_plain() -> Plain {{ Plain {{ n: 1 }} }}
func make_pair() -> (i32, i32) {{ (1, 2) }}
func main() -> i32 {{
    pool {{
        val p = make_plain()
        val q = make_pair()
    }}
    return 0
}}"
        ));
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// The rule is about what the block OWNS. A value built before the block keeps its
    /// ordinary destructor and never enters the arena, so reading it inside is fine.
    #[test]
    fn a_drop_only_value_built_outside_the_pool_is_untouched() {
        let errs = errors(&format!(
            "{DROP_ONLY}
func main() -> i32 {{
    val outer = Handle {{ id: 1 }}
    pool {{
        val n = outer.id
    }}
    return 0
}}"
        ));
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// Judging by the place's type alone would refuse a value the block never allocated,
    /// along with one it did. A call to a declared function is emitted as its own body
    /// outside every arena, which the source proves.
    #[test]
    fn a_value_a_declared_function_built_may_cross_the_boundary() {
        let errs = errors(
            "func label(n: i32) -> string { \"row {n}\" }
func main() -> i32 {
    mut out: string = \"\"
    pool {
        out = label(1)
    }
    return 0
}",
        );
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// The same call with an operand the block already took from the arena: the callee
    /// can hand that very pointer back, and routing the call site cannot move a buffer
    /// that was allocated before it.
    #[test]
    fn a_call_taking_an_arena_operand_is_still_rejected() {
        let errs = errors(
            "func echo(s: string) -> string { s }
func main() -> i32 {
    mut out: string = \"\"
    pool scratch {
        val local = \"a\" + \"b\"
        out = echo(local)
    }
    return 0
}",
        );
        assert!(
            errs.iter().any(|e| e.contains("outlives")),
            "expected an escape rejection, got {errs:?}"
        );
    }

    /// An operand built at the routed call site is not that case: the arena is switched
    /// off across the whole store, so the concatenation below is libc's and the callee
    /// can only hand back heap memory.
    #[test]
    fn a_call_taking_an_operand_built_at_the_call_site_is_allowed() {
        let errs = errors(
            "func echo(s: string) -> string { s }
func main() -> i32 {
    mut out: string = \"\"
    pool scratch {
        out = echo(\"a\" + \"b\")
    }
    return 0
}",
        );
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// The language rule's own example of an unprovable owner: behind a trait object the
    /// callee is not known until runtime, so neither is what it allocates.
    #[test]
    fn a_value_from_a_dyn_call_may_not_cross_the_boundary() {
        let errs = errors(
            "trait Namer { func name(&self) -> string }
struct Plain { tag: i32 }
impl Namer for Plain {
    func name(&self) -> string { \"plain\" }
}
func main() -> i32 {
    val p = Plain { tag: 1 }
    val d: &dyn Namer = &p
    mut out: string = \"\"
    pool scratch {
        out = d.name()
    }
    return 0
}",
        );
        assert!(
            errs.iter().any(|e| e.contains("outlives")),
            "expected the dyn call to be refused, got {errs:?}"
        );
    }

    /// The same method reached on the concrete type is provable, which is what makes the
    /// test above a statement about dispatch rather than about the method.
    #[test]
    fn the_same_method_on_a_concrete_receiver_is_accepted() {
        let errs = errors(
            "trait Namer { func name(&self) -> string }
struct Plain { tag: i32 }
impl Namer for Plain {
    func name(&self) -> string { \"plain\" }
}
func main() -> i32 {
    val p = Plain { tag: 1 }
    mut out: string = \"\"
    pool scratch {
        out = p.name()
    }
    return 0
}",
        );
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// A receiver the block itself declared may hold arena memory, so a method on it
    /// proves nothing about its result even though the method is declared code.
    #[test]
    fn a_method_on_a_receiver_the_block_built_is_rejected() {
        let errs = errors(
            "struct Wrap { tag: i32 }
impl Wrap {
    func name(&self) -> string { \"wrapped\" }
}
func main() -> i32 {
    mut out: string = \"\"
    pool scratch {
        val w = Wrap { tag: 1 }
        out = w.name()
    }
    return 0
}",
        );
        assert!(
            errs.iter().any(|e| e.contains("outlives")),
            "expected an escape rejection, got {errs:?}"
        );
    }

    /// A scalar operand carries no pointer at all, so a call taking one proves as much
    /// as a call taking none. Without this the rule would refuse every summary line a
    /// loop counter feeds, which is the shape it exists to permit.
    #[test]
    fn a_scalar_the_block_declared_is_a_safe_operand() {
        let errs = errors(
            "func label(n: i32) -> string { \"row {n}\" }
func main() -> i32 {
    mut out: string = \"\"
    pool {
        val step = 3
        out = label(step)
    }
    return 0
}",
        );
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// A `&mut self` method can stash its argument in a receiver that outlives the
    /// block, which no rule watching the block's own stores can see. This is the shape
    /// the retention rule exists for.
    const STASH: &str = "\
struct Box { s: string }
impl Box {
    func stash(&mut self, v: string) { self.s = v }
    func peek(&self, v: string) -> i32 { 1 }
}
";

    #[test]
    fn a_callee_storing_an_arena_argument_is_rejected() {
        let errs = errors(&format!(
            "{STASH}
func main() -> i32 {{
    mut b = Box {{ s: \"\" }}
    pool scratch {{
        b.stash(\"a\" + \"b\")
    }}
    return 0
}}"
        ));
        assert!(
            errs.iter()
                .any(|e| e.contains("'stash'") && e.contains("'b'") && e.contains("'scratch'")),
            "expected the callee, the place and the pool named, got {errs:?}"
        );
    }

    /// The rule turns on the argument's provenance, not on the method: a value the
    /// block never allocated may be stashed anywhere.
    #[test]
    fn a_callee_storing_an_off_arena_argument_is_accepted() {
        let errs = errors(&format!(
            "{STASH}
func label() -> string {{ \"fixed\" }}
func main() -> i32 {{
    mut b = Box {{ s: \"\" }}
    pool {{
        b.stash(\"literal\")
        b.stash(label())
    }}
    return 0
}}"
        ));
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// A `&self` method has no channel to write back through, so it keeps taking
    /// arena arguments. Without this the rule would refuse every read of a temporary.
    #[test]
    fn a_read_only_method_on_an_outer_receiver_is_accepted() {
        let errs = errors(&format!(
            "{STASH}
func main() -> i32 {{
    val b = Box {{ s: \"\" }}
    pool {{
        val n = b.peek(\"a\" + \"b\")
    }}
    return 0
}}"
        ));
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// A receiver the block itself declared dies with the arena, so a store into it is
    /// exactly as safe as the value being stored.
    #[test]
    fn a_callee_storing_into_a_receiver_the_block_built_is_accepted() {
        let errs = errors(&format!(
            "{STASH}
func main() -> i32 {{
    pool {{
        mut b = Box {{ s: \"\" }}
        b.stash(\"a\" + \"b\")
    }}
    return 0
}}"
        ));
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// Place expressions made a plain `&mut` parameter assignable, so `&mut self` on a
    /// method stopped being the only spelling that reaches the caller's memory.
    #[test]
    fn a_mut_reference_parameter_is_the_same_channel() {
        let errs = errors(&format!(
            "{STASH}
func stash_into(target: &mut Box, v: string) {{ target.s = v }}
func main() -> i32 {{
    mut b = Box {{ s: \"\" }}
    pool scratch {{
        stash_into(&mut b, \"a\" + \"b\")
    }}
    return 0
}}"
        ));
        assert!(
            errs.iter()
                .any(|e| e.contains("'stash_into'") && e.contains("'b'")),
            "expected a plain &mut parameter to be caught, got {errs:?}"
        );
    }

    /// A shared reference parameter is not a channel back, so it stays open.
    #[test]
    fn a_shared_reference_parameter_is_not_a_channel() {
        let errs = errors(
            "struct Box { s: string }
func read_from(target: &Box, v: string) -> i32 { 1 }
func main() -> i32 {
    val b = Box { s: \"\" }
    pool {
        val n = read_from(&b, \"a\" + \"b\")
    }
    return 0
}",
        );
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    /// A struct with no destructor is plain data: the bulk arena free reclaims it and
    /// nothing else is owed, which is the row the rule must not widen onto.
    #[test]
    fn a_plain_struct_in_a_pool_is_untouched() {
        let errs = errors(
            "struct Point { x: i32 }
func main() -> i32 {
    pool {
        val p = Point { x: 1 }
    }
    return 0
}",
        );
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }
}
