// Values an expression has built and nothing owns yet.
//
// A call's first argument, an aggregate's first element or the left operand of a `+` is
// nobody's until the last operand has been evaluated and the operation takes them all. No
// drop scope names such a value, so a `?`, `return`, `break` or `continue` in a later
// operand releases it from here.

use inkwell::values::BasicValueEnum;

use crate::codegen::context::CodegenContext;
use crate::codegen::expressions::interp::Piece;
use crate::errors::CodegenResult;
use crate::types::Type;

/// One value in flight, with the number of drop scopes open when it was built: an exit
/// that leaves the innermost of those leaves the value behind too.
#[derive(Clone)]
pub(crate) struct InFlight<'ctx> {
    depth: usize,
    value: InFlightValue<'ctx>,
}

#[derive(Clone)]
enum InFlightValue<'ctx> {
    Owner(BasicValueEnum<'ctx>, Type),
    Piece(Piece<'ctx>),
}

impl<'ctx> CodegenContext<'ctx> {
    /// Where the values the next operation builds begin. [`Self::settle_in_flight`] takes
    /// it back once the operation owns them.
    pub(crate) fn in_flight_mark(&self) -> usize {
        self.in_flight.len()
    }

    /// Note that `value`, of type `ty`, is owned by the expression being built. Inside a
    /// `pool` the arena answers for it.
    pub(crate) fn hold_in_flight(&mut self, value: BasicValueEnum<'ctx>, ty: &Type) {
        if self.pool_depth == 0 && self.holds_owner(ty) {
            self.in_flight.push(InFlight {
                depth: self.drop_scopes.len(),
                value: InFlightValue::Owner(value, ty.clone()),
            });
        }
    }

    /// [`Self::hold_in_flight`] for a rendered piece of an interpolated string.
    pub(crate) fn hold_piece_in_flight(&mut self, piece: &Piece<'ctx>) {
        if self.pool_depth == 0 {
            self.in_flight.push(InFlight {
                depth: self.drop_scopes.len(),
                value: InFlightValue::Piece(piece.clone()),
            });
        }
    }

    /// The operation begun at `mark` has taken every value it built.
    pub(crate) fn settle_in_flight(&mut self, mark: usize) {
        self.in_flight.truncate(mark);
    }

    /// Release what is in flight in the scope at `index`, newest first, on a path that
    /// leaves it. The values stay listed: the other paths still hold them.
    pub(super) fn emit_in_flight_drops(&mut self, index: usize) -> CodegenResult<()> {
        let left: Vec<InFlight<'ctx>> = self
            .in_flight
            .iter()
            .rev()
            .filter(|held| held.depth == index + 1)
            .cloned()
            .collect();
        for InFlight { value, .. } in left {
            if self.current_block_terminated() {
                return Ok(());
            }
            match value {
                InFlightValue::Owner(value, ty) => {
                    let slot = self.entry_alloca(value.get_type(), "in.flight")?;
                    self.builder.build_store(slot, value)?;
                    self.emit_captured_drop(slot, &ty)?;
                }
                InFlightValue::Piece(piece) => self.free_piece(&piece)?,
            }
        }
        Ok(())
    }
}
