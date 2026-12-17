//! `for x in xs` over a fixed array or a `partition` view, `.rev()` and `.enumerate()`
//! included: a counted loop over positions, the binding naming the element at each.

use super::values::Place;
use super::{Binding, BodyEmitter, LoopTargets, Lowered, Refused, is_aggregate, value_type};
use neuro_hir::{HirStmt, HirType};

impl BodyEmitter<'_> {
    pub(super) fn for_each(&mut self, statement: &HirStmt, exit: &str) -> Lowered<()> {
        let HirStmt::ForEach {
            label,
            index,
            iterator,
            iterable,
            view: None,
            reversed,
            body,
            span,
        } = statement
        else {
            return Err(Refused::new(
                super::stmt_span(statement),
                "a loop over a map",
            ));
        };
        let span = *span;
        let borrowed = matches!(iterable.ty, HirType::Reference { .. });
        // The array's place, or the view; the count is a constant for an array.
        let (array, slice, count) = match iterable.ty.referent() {
            HirType::Array { size, .. } => {
                let place = self.place(iterable, exit)?;
                let count = self.assign(&format!("arith.constant {size} : i64"));
                (Some(place), None, count)
            }
            HirType::Slice(_) => {
                let view = self.slice_view(iterable, exit)?;
                let count = view.len.clone();
                (None, Some(view), count)
            }
            _ => {
                return Err(Refused::new(
                    span,
                    "a loop over a collection a GPU thread does not hold",
                ));
            }
        };
        let element_ty = match iterable.ty.referent() {
            HirType::Array { element, .. } | HirType::Slice(element) => (**element).clone(),
            _ => HirType::Void,
        };

        let counter = self.slot("i64");
        let zero = self.assign("arith.constant 0 : i64");
        self.line(&format!("memref.store {zero}, {counter}[] : memref<i64>"));
        let head = self.block();
        let inside = self.block();
        let next = self.block();
        let after = self.block();
        self.branch(&head);
        self.start(&head);
        let walked = self.assign(&format!("memref.load {counter}[] : memref<i64>"));
        let more = self.assign(&format!("arith.cmpi ult, {walked}, {count} : i64"));
        self.cond_branch(&more, &inside, &after);

        self.start(&inside);
        let position = match reversed {
            false => walked.clone(),
            true => {
                let one = self.assign("arith.constant 1 : i64");
                let last = self.assign(&format!("arith.subi {count}, {one} : i64"));
                self.assign(&format!("arith.subi {last}, {walked} : i64"))
            }
        };
        let element = match (&array, &slice) {
            (Some(array), _) => {
                let at = self.assign(&format!("arith.index_cast {position} : i64 to index"));
                array
                    .element(at)
                    .ok_or_else(|| Refused::new(span, "a loop over a non-array"))?
            }
            (_, Some(view)) => {
                let flat = self.assign(&format!("arith.addi {}, {position} : i64", view.base));
                let indices = self.delinearize_each(&flat, &view.extents);
                value_type(&element_ty)
                    .ok_or_else(|| Refused::new(span, "a view of a non-scalar"))?;
                Place {
                    store: super::values::Store::Leaf {
                        slot: view.memref.clone(),
                        ty: view.ty.clone(),
                    },
                    at: indices,
                }
            }
            _ => return Err(Refused::new(span, "a loop over nothing")),
        };
        // A view or a borrowed array hands out its elements in place; an owned array a copy.
        let binding = match (borrowed || slice.is_some(), value_type(&element_ty)) {
            (true, _) => Binding::Place(element),
            (false, Some(_)) => Binding::Param {
                value: self.load_leaf(&element, span)?,
                ty: element_ty.clone(),
            },
            (false, None) if is_aggregate(&element_ty) => {
                let copy = self.fresh(&element_ty, span)?;
                self.copy(&copy, &element, span)?;
                Binding::Place(copy)
            }
            (false, None) => return Err(Refused::new(span, "a loop over values of this type")),
        };
        let mut names = vec![(iterator.clone(), binding)];
        if let Some(index) = index {
            names.push((
                index.clone(),
                Binding::Param {
                    value: walked.clone(),
                    ty: HirType::U64,
                },
            ));
        }
        self.scopes.push(names);
        self.loops.push(LoopTargets {
            label: label.clone(),
            next: next.clone(),
            exit: after.clone(),
            value: None,
        });
        let ran = self.statements(body, exit);
        self.loops.pop();
        self.scopes.pop();
        ran?;
        self.branch(&next);

        self.start(&next);
        let walked = self.assign(&format!("memref.load {counter}[] : memref<i64>"));
        let one = self.assign("arith.constant 1 : i64");
        let stepped = self.assign(&format!("arith.addi {walked}, {one} : i64"));
        self.line(&format!(
            "memref.store {stepped}, {counter}[] : memref<i64>"
        ));
        self.branch(&head);
        self.start(&after);
        Ok(())
    }
}
