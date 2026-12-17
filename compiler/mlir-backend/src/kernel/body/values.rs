//! Values that are not one scalar: structs, tuples, fixed arrays and enums. Each lives in
//! one `memref.alloca` per scalar leaf, so LLVM promotes every leaf to a register as it does
//! a scalar local. An array's leaves carry its extent as a leading axis (an array of structs
//! is a struct of arrays), which is what lets a run-time position select an element with
//! one index and no copy. An enum is its tag and one store per `(payload slot, type)` its
//! variants use, so a variant reads back the fields it wrote.

use super::{BodyEmitter, INDEX_OUT_OF_BOUNDS, Lowered, Refused, value_type};
use neuro_hir::{HirExpr, HirExprKind, HirField, HirItem, HirType};
use shared_types::Span;

/// Where a non-scalar value lives: a tree of leaf slots shaped like its type.
#[derive(Clone)]
pub(super) enum Store {
    /// One scalar per element of the enclosing arrays: the slot and its `memref` type.
    Leaf { slot: String, ty: String },
    /// A struct's fields in declaration order, or a tuple's elements.
    Fields(Vec<Store>),
    /// `[T; size]`: the element's store, each leaf one axis longer.
    Array { element: Box<Store>, size: usize },
    /// The tag, an `i32` as on the host, and each payload slot the variants use.
    Enum {
        tag: Box<Store>,
        payload: Vec<(usize, HirType, Store)>,
    },
}

/// A value's place: its store, and the position chosen along each array axis entered so
/// far (`index` values, outermost first).
#[derive(Clone)]
pub(super) struct Place {
    pub(super) store: Store,
    pub(super) at: Vec<String>,
}

impl Place {
    fn inside(&self, store: &Store) -> Place {
        Place {
            store: store.clone(),
            at: self.at.clone(),
        }
    }

    /// The `index`th field of a struct or element of a tuple.
    pub(super) fn field(&self, index: usize) -> Option<Place> {
        match &self.store {
            Store::Fields(fields) => fields.get(index).map(|field| self.inside(field)),
            _ => None,
        }
    }

    /// The element at `position`, an `index` value already checked against the extent.
    pub(super) fn element(&self, position: String) -> Option<Place> {
        let Store::Array { element, .. } = &self.store else {
            return None;
        };
        let mut at = self.at.clone();
        at.push(position);
        Some(Place {
            store: (**element).clone(),
            at,
        })
    }

    /// The enum payload slot `slot` holding a `ty`.
    pub(super) fn payload(&self, slot: usize, ty: &HirType) -> Option<Place> {
        let Store::Enum { payload, .. } = &self.store else {
            return None;
        };
        payload
            .iter()
            .find(|(s, t, _)| *s == slot && t == ty)
            .map(|(_, _, store)| self.inside(store))
    }

    pub(super) fn tag(&self) -> Option<Place> {
        match &self.store {
            Store::Enum { tag, .. } => Some(self.inside(tag)),
            _ => None,
        }
    }

    pub(super) fn size(&self) -> Option<usize> {
        match &self.store {
            Store::Array { size, .. } => Some(*size),
            _ => None,
        }
    }
}

/// Where a value an `if`, `match`, block, `loop` or call produces goes: a scalar's slot and
/// its MLIR type, or a non-scalar's place.
#[derive(Clone)]
pub(super) enum Sink {
    Slot(String, &'static str),
    Place(Place),
}

/// Whether a value of `ty` lives in a [`Store`] rather than in one SSA value.
pub(super) fn is_aggregate(ty: &HirType) -> bool {
    match ty {
        HirType::Struct(_) | HirType::Tuple(_) | HirType::Array { .. } | HirType::Enum(_) => true,
        HirType::Newtype { inner, .. } => is_aggregate(inner),
        _ => false,
    }
}

impl<'f> BodyEmitter<'f> {
    pub(super) fn struct_fields(&self, name: &str) -> Option<&'f [HirField]> {
        self.program.items.iter().find_map(|item| match item {
            HirItem::Struct(def) if def.name == name => Some(def.fields.as_slice()),
            _ => None,
        })
    }

    /// The position of variant `variant` of enum `name`, which is its tag.
    pub(super) fn variant_tag(&self, name: &str, variant: &str) -> Option<usize> {
        self.program.items.iter().find_map(|item| match item {
            HirItem::Enum(def) if def.name == name => {
                def.variants.iter().position(|v| v.name == variant)
            }
            _ => None,
        })
    }

    /// Fresh slots for a value of `ty`, each leaf with `axes` (the enclosing arrays'
    /// extents) in front.
    pub(super) fn alloc(&mut self, ty: &HirType, axes: &[usize], span: Span) -> Lowered<Store> {
        if let Some(mlir) = value_type(ty) {
            let shape: String = axes.iter().map(|axis| format!("{axis}x")).collect();
            let slot = self.slot(&format!("{shape}{mlir}"));
            return Ok(Store::Leaf {
                slot,
                ty: format!("memref<{shape}{mlir}>"),
            });
        }
        let program = self.program;
        Ok(match ty {
            HirType::Newtype { inner, .. } => self.alloc(inner, axes, span)?,
            HirType::Tuple(parts) => Store::Fields(
                parts
                    .iter()
                    .map(|part| self.alloc(part, axes, span))
                    .collect::<Lowered<_>>()?,
            ),
            HirType::Struct(name) => {
                let fields = self
                    .struct_fields(name)
                    .ok_or_else(|| Refused::new(span, "a value of an undeclared struct"))?;
                Store::Fields(
                    fields
                        .iter()
                        .map(|field| self.alloc(&field.ty, axes, span))
                        .collect::<Lowered<_>>()?,
                )
            }
            HirType::Array { element, size } => {
                let mut inner = axes.to_vec();
                inner.push(*size);
                Store::Array {
                    element: Box::new(self.alloc(element, &inner, span)?),
                    size: *size,
                }
            }
            HirType::Enum(name) => {
                let def = program
                    .items
                    .iter()
                    .find_map(|item| match item {
                        HirItem::Enum(def) if def.name == *name => Some(def),
                        _ => None,
                    })
                    .ok_or_else(|| Refused::new(span, "a value of an undeclared enum"))?;
                let tag = self.alloc(&HirType::I32, axes, span)?;
                let mut payload: Vec<(usize, HirType, Store)> = Vec::new();
                for variant in &def.variants {
                    for (slot, field) in variant.fields.iter().enumerate() {
                        if payload.iter().any(|(s, t, _)| *s == slot && *t == field.ty) {
                            continue;
                        }
                        let store = self.alloc(&field.ty, axes, span)?;
                        payload.push((slot, field.ty.clone(), store));
                    }
                }
                Store::Enum {
                    tag: Box::new(tag),
                    payload,
                }
            }
            _ => return Err(Refused::new(span, "a value of this type")),
        })
    }

    /// A fresh place for a value of `ty`.
    pub(super) fn fresh(&mut self, ty: &HirType, span: Span) -> Lowered<Place> {
        let store = self.alloc(ty, &[], span)?;
        Ok(Place {
            store,
            at: Vec::new(),
        })
    }

    pub(super) fn load_leaf(&mut self, place: &Place, span: Span) -> Lowered<String> {
        let Store::Leaf { slot, ty, .. } = &place.store else {
            return Err(Refused::new(span, "a non-scalar read as a scalar"));
        };
        let at = place.at.join(", ");
        Ok(self.assign(&format!("memref.load {slot}[{at}] : {ty}")))
    }

    pub(super) fn store_leaf(&mut self, place: &Place, value: &str, span: Span) -> Lowered<()> {
        let Store::Leaf { slot, ty, .. } = &place.store else {
            return Err(Refused::new(span, "a scalar stored into a non-scalar"));
        };
        let at = place.at.join(", ");
        self.line(&format!("memref.store {value}, {slot}[{at}] : {ty}"));
        Ok(())
    }

    /// Every leaf of `from` into the same leaf of `to`. An array is copied element by
    /// element at constant positions.
    pub(super) fn copy(&mut self, to: &Place, from: &Place, span: Span) -> Lowered<()> {
        match (&to.store, &from.store) {
            (Store::Leaf { .. }, Store::Leaf { .. }) => {
                let value = self.load_leaf(from, span)?;
                self.store_leaf(to, &value, span)
            }
            (Store::Fields(a), Store::Fields(b)) if a.len() == b.len() => {
                for index in 0..a.len() {
                    let (Some(to), Some(from)) = (to.field(index), from.field(index)) else {
                        break;
                    };
                    self.copy(&to, &from, span)?;
                }
                Ok(())
            }
            // ponytail: unrolled per element, a loop if large per-thread arrays get copied whole.
            (Store::Array { size, .. }, Store::Array { size: other, .. }) if size == other => {
                for index in 0..*size {
                    let position = self.assign(&format!("arith.constant {index} : index"));
                    let (Some(to), Some(from)) =
                        (to.element(position.clone()), from.element(position))
                    else {
                        break;
                    };
                    self.copy(&to, &from, span)?;
                }
                Ok(())
            }
            (Store::Enum { payload: a, .. }, Store::Enum { payload: b, .. })
                if a.len() == b.len() =>
            {
                if let (Some(to_tag), Some(from_tag)) = (to.tag(), from.tag()) {
                    self.copy(&to_tag, &from_tag, span)?;
                }
                for ((slot, ty, _), _) in a.iter().zip(b) {
                    if let (Some(to), Some(from)) = (to.payload(*slot, ty), from.payload(*slot, ty))
                    {
                        self.copy(&to, &from, span)?;
                    }
                }
                Ok(())
            }
            _ => Err(Refused::new(span, "a value copied between two shapes")),
        }
    }

    /// The element of the array at `place` that `index` names, bounds-checked as the host
    /// checks an array index, in every build.
    pub(super) fn array_element(
        &mut self,
        place: &Place,
        index: &HirExpr,
        span: Span,
        exit: &str,
    ) -> Lowered<Place> {
        let size = place
            .size()
            .ok_or_else(|| Refused::new(span, "an index into something other than an array"))?;
        let raw = self.expr(index, exit)?;
        let wide = self.widen_to_i64(&raw, &index.ty, span)?;
        let bound = self.assign(&format!("arith.constant {size} : i64"));
        let inside = self.assign(&format!("arith.cmpi ult, {wide}, {bound} : i64"));
        self.guard(&inside, INDEX_OUT_OF_BOUNDS);
        let position = self.assign(&format!("arith.index_cast {wide} : i64 to index"));
        place
            .element(position)
            .ok_or_else(|| Refused::new(span, "an index into something other than an array"))
    }

    /// The field of struct type `ty` named `field`, as its position.
    pub(super) fn field_index(&self, ty: &HirType, field: &str, span: Span) -> Lowered<usize> {
        let name = match ty.referent() {
            HirType::Struct(name) => name,
            HirType::Newtype { inner, .. } => return self.field_index(inner, field, span),
            _ => {
                return Err(Refused::new(
                    span,
                    "a field of something other than a struct",
                ));
            }
        };
        self.struct_fields(name)
            .and_then(|fields| fields.iter().position(|f| f.name == field))
            .ok_or_else(|| Refused::new(span, "a field the struct does not declare"))
    }

    /// Where the value `expr` denotes lives. A name, a field, an element or a borrow is the
    /// place it already has; anything computed is built in fresh slots.
    pub(super) fn place(&mut self, expr: &HirExpr, exit: &str) -> Lowered<Place> {
        let span = expr.span;
        match &expr.kind {
            HirExprKind::Variable(name) => match self.lookup(name) {
                Some(super::Binding::Place(place)) => return Ok(place),
                Some(super::Binding::Slot { slot, ty }) => {
                    let mlir = value_type(&ty).unwrap_or("i1");
                    return Ok(Place {
                        store: Store::Leaf {
                            slot,
                            ty: format!("memref<{mlir}>"),
                        },
                        at: Vec::new(),
                    });
                }
                _ => {}
            },
            HirExprKind::Deref { operand }
            | HirExprKind::Reference { operand, .. }
            | HirExprKind::NewtypeAccess { object: operand }
            | HirExprKind::NewtypeConstruct { value: operand, .. } => {
                return self.place(operand, exit);
            }
            HirExprKind::FieldAccess { object, field } => {
                let index = self.field_index(&object.ty, field, span)?;
                let holder = self.place(object, exit)?;
                return holder
                    .field(index)
                    .ok_or_else(|| Refused::new(span, "a field of a non-struct"));
            }
            HirExprKind::TupleIndex { object, index } => {
                let holder = self.place(object, exit)?;
                return holder
                    .field(*index)
                    .ok_or_else(|| Refused::new(span, "an element of a non-tuple"));
            }
            HirExprKind::Index { object, index }
                if matches!(object.ty.referent(), HirType::Array { .. }) =>
            {
                let holder = self.place(object, exit)?;
                return self.array_element(&holder, index, span, exit);
            }
            HirExprKind::Index { object, index } => {
                let (memref, ty, indices) = self.indexed(object, index, span, exit)?;
                return self.cell(memref, ty, &indices, &expr.ty, span);
            }
            HirExprKind::TensorIndex { object, axes } => {
                let (memref, ty, extents) = self.tensor(object)?;
                let indices = self.indices(axes, &extents, span, exit)?;
                return self.cell(memref, ty, &indices, &expr.ty, span);
            }
            _ => {}
        }
        let place = self.fresh(&expr.ty, span)?;
        self.fill(&place, expr, exit)?;
        Ok(place)
    }

    /// One element of a tensor `memref` as a place.
    fn cell(
        &mut self,
        memref: String,
        ty: String,
        indices: &str,
        element: &HirType,
        span: Span,
    ) -> Lowered<Place> {
        value_type(element).ok_or_else(|| Refused::new(span, "a tensor slice"))?;
        Ok(Place {
            store: Store::Leaf { slot: memref, ty },
            at: indices.split(", ").map(str::to_string).collect(),
        })
    }

    /// Evaluate `expr` into `place`, building a literal in place.
    pub(super) fn fill(&mut self, place: &Place, expr: &HirExpr, exit: &str) -> Lowered<()> {
        let span = expr.span;
        if !is_aggregate(&expr.ty) {
            let value = self.expr(expr, exit)?;
            return self.store_leaf(place, &value, span);
        }
        match &expr.kind {
            HirExprKind::StructLiteral { fields, base, .. } => {
                if let Some(base) = base {
                    let from = self.place(base, exit)?;
                    self.copy(place, &from, span)?;
                }
                for init in fields {
                    let index = self.field_index(&expr.ty, &init.name, init.span)?;
                    let to = place
                        .field(index)
                        .ok_or_else(|| Refused::new(span, "a field of a non-struct"))?;
                    self.fill(&to, &init.value, exit)?;
                }
                Ok(())
            }
            HirExprKind::TupleLiteral { elements } => {
                for (index, element) in elements.iter().enumerate() {
                    let to = place
                        .field(index)
                        .ok_or_else(|| Refused::new(span, "an element of a non-tuple"))?;
                    self.fill(&to, element, exit)?;
                }
                Ok(())
            }
            HirExprKind::ArrayLiteral { elements } => {
                for (index, element) in elements.iter().enumerate() {
                    let position = self.assign(&format!("arith.constant {index} : index"));
                    let to = place
                        .element(position)
                        .ok_or_else(|| Refused::new(span, "an element of a non-array"))?;
                    self.fill(&to, element, exit)?;
                }
                Ok(())
            }
            HirExprKind::ArrayRest { array, start } => {
                let from = self.place(array, exit)?;
                let size = from.size().unwrap_or(0);
                for index in *start..size {
                    let source = self.assign(&format!("arith.constant {index} : index"));
                    let target = self.assign(&format!("arith.constant {} : index", index - start));
                    let (Some(to), Some(from)) = (place.element(target), from.element(source))
                    else {
                        return Err(Refused::new(span, "the rest of a non-array"));
                    };
                    self.copy(&to, &from, span)?;
                }
                Ok(())
            }
            HirExprKind::EnumConstruct {
                enum_name,
                variant,
                tag,
                payload,
            } => {
                let tag_place = place
                    .tag()
                    .ok_or_else(|| Refused::new(span, "a variant of a non-enum"))?;
                let value = self.assign(&format!("arith.constant {tag} : i32"));
                self.store_leaf(&tag_place, &value, span)?;
                let fields = self.variant_fields(enum_name, variant);
                for (slot, value) in payload.iter().enumerate() {
                    let ty = fields
                        .get(slot)
                        .cloned()
                        .unwrap_or_else(|| value.ty.clone());
                    let to = place
                        .payload(slot, &ty)
                        .ok_or_else(|| Refused::new(span, "a payload the variant does not have"))?;
                    self.fill(&to, value, exit)?;
                }
                Ok(())
            }
            HirExprKind::If { .. }
            | HirExprKind::Match { .. }
            | HirExprKind::Block { .. }
            | HirExprKind::Unsafe { .. }
            | HirExprKind::Loop { .. }
            | HirExprKind::Call { .. } => {
                self.produce(expr, Some(&Sink::Place(place.clone())), exit)?;
                Ok(())
            }
            _ => {
                let from = self.place(expr, exit)?;
                self.copy(place, &from, span)
            }
        }
    }

    /// The field types of `variant` of enum `name`, in slot order.
    fn variant_fields(&self, name: &str, variant: &str) -> Vec<HirType> {
        self.program
            .items
            .iter()
            .find_map(|item| match item {
                HirItem::Enum(def) if def.name == name => def
                    .variants
                    .iter()
                    .find(|v| v.name == variant)
                    .map(|v| v.fields.iter().map(|f| f.ty.clone()).collect()),
                _ => None,
            })
            .unwrap_or_default()
    }

    /// Store `expr` into `sink`.
    pub(super) fn sink(&mut self, sink: &Sink, expr: &HirExpr, exit: &str) -> Lowered<()> {
        match sink {
            Sink::Slot(slot, ty) => {
                let value = self.expr(expr, exit)?;
                if !self.terminated {
                    self.line(&format!("memref.store {value}, {slot}[] : memref<{ty}>"));
                }
                Ok(())
            }
            Sink::Place(place) => {
                if self.terminated {
                    return Ok(());
                }
                self.fill(place, expr, exit)
            }
        }
    }
}
