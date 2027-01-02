// What the source proves about where a value's memory comes from. Anything unproven is assumed
// to be in the arena.

use std::collections::HashSet;

use ast_types::{BinaryOp, Expr, InterpPart, Stmt};
use shared_types::Literal;

use crate::type_checkers::TypeChecker;
use crate::types::Type;

use super::root_binding;

/// The builtin methods that copy their receiver's bytes into a fresh allocation:
/// `.clone()`, and `StringBuilder::to_string`, which the language defines as a copy.
const BUILTIN_COPY_METHODS: [&str; 2] = ["clone", "to_string"];

/// Where the backend emits a value, which is what decides whether an allocation the
/// value makes for itself can come from the arena.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Emission {
    /// At the point it is written, inside the open pool: an allocation made here takes
    /// the bump path.
    InPlace,
    /// With the arena switched off, because the value is being stored into a place that
    /// outlives the block. The language routes such an allocation to the ordinary heap.
    Routed,
}

impl TypeChecker {
    /// Whether `init` carries no arena memory when built with the arena off: the test a
    /// `val` must pass for [`Self::note_routable_local`]. False outside a pool.
    pub(crate) fn routable_initializer(&self, init: &Expr) -> bool {
        !self.pool_stack.is_empty() && self.carries_no_arena(init, Emission::Routed)
    }

    /// Whether `value` moves whole a `val` the innermost pool, opened in this body, built
    /// off the arena for the purpose (`note_routable_local`).
    pub(super) fn moves_routable_local(&self, value: &Expr) -> bool {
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
    pub(super) fn carries_no_arena(&self, value: &Expr, emission: Emission) -> bool {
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
            Expr::Closure { params, body, .. } => {
                crate::type_checkers::closures::closure_reads(params, body)
                    .iter()
                    .all(|name| self.binding_carries_no_arena(name))
            }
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

    /// Whether `name` is a reference [`note_block_referent`] traced to a binding the
    /// innermost open pool declares, so a write through it cannot outlive the block.
    ///
    /// [`note_block_referent`]: TypeChecker::note_block_referent
    pub(super) fn borrows_block_local(&self, name: &str) -> bool {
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
    pub(super) fn self_contained(&self, ty: &Type, seen: &mut HashSet<String>) -> bool {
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
}
