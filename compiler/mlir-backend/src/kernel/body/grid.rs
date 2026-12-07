//! The thread's place in the grid: block and thread positions, `partition` runs, and the
//! slices and indexed reads they hand a thread.

use super::{
    Binding, BodyEmitter, GRID_DIMENSIONS, INDEX_OUT_OF_BOUNDS, Lowered, Refused, SliceView,
};
use neuro_hir::{HirExpr, HirExprKind, HirGridIndex, HirStmt, HirTensorAxis, HirType};
use shared_types::Span;

impl BodyEmitter<'_> {
    pub(super) fn grid_position(&mut self, of: HirGridIndex, axis: u8) -> String {
        let axis = usize::from(axis).min(GRID_DIMENSIONS.len() - 1);
        let position = match of {
            HirGridIndex::Block => self.assign(&format!("gpu.block_id {}", GRID_DIMENSIONS[axis])),
            HirGridIndex::Thread => self.thread_position(axis),
        };
        self.assign(&format!("arith.index_cast {position} : index to i64"))
    }

    /// The thread's global position along grid axis `axis`, as an `index`. The block size
    /// is written as the constant it is rather than read with `gpu.block_dim`, which ROCDL
    /// lowers to a call into ROCm's device library.
    pub(super) fn thread_position(&mut self, axis: usize) -> String {
        let dimension = GRID_DIMENSIONS[axis];
        let block = self.assign(&format!("gpu.block_id {dimension}"));
        let size = self.assign(&format!("arith.constant {} : index", self.threads[axis]));
        let local = self.assign(&format!("gpu.thread_id {dimension}"));
        let first = self.assign(&format!("arith.muli {block}, {size} : index"));
        self.assign(&format!("arith.addi {first}, {local} : index"))
    }

    /// `out.partition(|base, slice| body)`. A thread's number is the row-major position
    /// of the grid element it owns, so thread `n` gets elements `n * chunk` up to
    /// `(n + 1) * chunk` of `out`: every run disjoint, and every element in one. A thread
    /// in the overhang owns no grid element and skips the body. The body's `return`
    /// leaves the closure, so it ends at the partition's own exit.
    pub(super) fn partition(
        &mut self,
        out: &HirExpr,
        base: &str,
        slice: &str,
        body: &[HirStmt],
        span: Span,
    ) -> Lowered<()> {
        let (memref, ty, extents) = self.tensor(out)?;
        let threads: usize = self.grid.iter().product();
        let elements: usize = extents.iter().product();
        if threads == 0 || !elements.is_multiple_of(threads) {
            return Err(Refused::new(
                span,
                &format!(
                    "a `partition` of {elements} elements, which the grid's {threads} threads cannot share equally,"
                ),
            ));
        }
        let chunk = elements / threads;

        let mut owned = None;
        let mut number = None;
        for (axis, extent) in self.grid.clone().into_iter().enumerate() {
            let position = self.thread_position(axis);
            let bound = self.assign(&format!("arith.constant {extent} : index"));
            let inside = self.assign(&format!("arith.cmpi ult, {position}, {bound} : index"));
            owned = Some(match owned {
                None => inside,
                Some(all) => self.assign(&format!("arith.andi {all}, {inside} : i1")),
            });
            number = Some(match number {
                None => position,
                Some(outer) => {
                    let scaled = self.assign(&format!("arith.muli {outer}, {bound} : index"));
                    self.assign(&format!("arith.addi {scaled}, {position} : index"))
                }
            });
        }
        let (Some(owned), Some(number)) = (owned, number) else {
            return Err(Refused::new(span, "a `partition` in a kernel with no grid"));
        };
        let run = self.block();
        let after = self.block();
        self.cond_branch(&owned, &run, &after);
        self.start(&run);
        let number = self.assign(&format!("arith.index_cast {number} : index to i64"));
        let size = self.assign(&format!("arith.constant {chunk} : i64"));
        let first = self.assign(&format!("arith.muli {number}, {size} : i64"));
        let slot = self.slot("i64");
        self.line(&format!("memref.store {first}, {slot}[] : memref<i64>"));
        let view = SliceView {
            memref,
            ty,
            extents,
            base: first,
            chunk,
        };
        self.scopes.push(vec![
            (
                base.to_string(),
                Binding::Slot {
                    slot,
                    ty: HirType::U64,
                },
            ),
            (slice.to_string(), Binding::Slice(view)),
        ]);
        let loops = std::mem::take(&mut self.loops);
        let walked = self.statements(body, &after);
        self.loops = loops;
        self.scopes.pop();
        walked?;
        self.branch(&after);
        self.start(&after);
        Ok(())
    }

    /// The partition slice `object` names, if it names one.
    pub(super) fn slice(&self, object: &HirExpr) -> Option<SliceView> {
        let inner = match &object.kind {
            HirExprKind::Deref { operand } => operand.as_ref(),
            _ => object,
        };
        let HirExprKind::Variable(name) = &inner.kind else {
            return None;
        };
        match self.lookup(name) {
            Some(Binding::Slice(view)) => Some(view),
            _ => None,
        }
    }

    /// Where `object[index]` lives: an element of a partition slice or of a rank-1 tensor
    /// parameter, as the `memref`, its type and the bounds-checked indices into it.
    pub(super) fn indexed(
        &mut self,
        object: &HirExpr,
        index: &HirExpr,
        span: Span,
        exit: &str,
    ) -> Lowered<(String, String, String)> {
        let Some(view) = self.slice(object) else {
            let (memref, ty, extents) = self.tensor(object)?;
            let axes = [HirTensorAxis::Position(index.clone())];
            let indices = self.indices(&axes, &extents, span, exit)?;
            return Ok((memref, ty, indices));
        };
        let raw = self.expr(index, exit)?;
        let wide = self.widen_to_i64(&raw, &index.ty, span)?;
        let bound = self.assign(&format!("arith.constant {} : i64", view.chunk));
        let inside = self.assign(&format!("arith.cmpi ult, {wide}, {bound} : i64"));
        self.guard(&inside, INDEX_OUT_OF_BOUNDS);
        let flat = self.assign(&format!("arith.addi {}, {wide} : i64", view.base));
        let indices = self.delinearize(&flat, &view.extents);
        Ok((view.memref, view.ty, indices))
    }

    /// `flat`, an `i64` row-major position already known to be in range, as one `index`
    /// per axis of `extents`. An empty axis gets the unwrapped quotient, as `.flat` does.
    pub(super) fn delinearize(&mut self, flat: &str, extents: &[usize]) -> String {
        self.delinearize_each(flat, extents).join(", ")
    }

    /// [`Self::delinearize`], one `index` value per axis.
    pub(super) fn delinearize_each(&mut self, flat: &str, extents: &[usize]) -> Vec<String> {
        let mut indices = Vec::with_capacity(extents.len());
        for (axis, &extent) in extents.iter().enumerate() {
            let stride: usize = extents[axis + 1..].iter().map(|&e| e.max(1)).product();
            let mut value = flat.to_string();
            if stride > 1 {
                let divisor = self.assign(&format!("arith.constant {stride} : i64"));
                value = self.assign(&format!("arith.divui {value}, {divisor} : i64"));
            }
            if axis > 0 && extent > 0 {
                let modulus = self.assign(&format!("arith.constant {extent} : i64"));
                value = self.assign(&format!("arith.remui {value}, {modulus} : i64"));
            }
            indices.push(self.assign(&format!("arith.index_cast {value} : i64 to index")));
        }
        indices
    }
}
