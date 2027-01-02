//! The copy a `@no_grad` call takes of an argument passed by value.
//!
//! The call consumes what it is given, and the reverse pass reads the same value again, so
//! the derivative gives it a copy. A type with a `clone` of its own is cloned by it, and any
//! other value is copied part by part: written out in place for a struct, a tuple or an
//! array, and by a generated function for an enum or a collection, whose parts are known
//! only at run time.

use neuro_hir::{
    HirCollectionKind, HirExpr, HirExprKind, HirFieldInit, HirFunction, HirItem, HirMatchArm,
    HirMatchBinding, HirMatchTest, HirParam, HirStmt, HirTarget, HirType,
};
use shared_types::{Literal, Span};

use crate::LoweringError;
use crate::autodiff::METHOD_SEPARATOR;
use crate::autodiff::emit::{self, Emitter};
use crate::collections::OPTION_ENUM;

use super::calls::{KEY_AT, SLOT_COUNT, SLOT_LIVE, VALUE_AT, builtin_call};
use super::leaf::{clone_call, is_copied_field};
use super::{CLONE_METHOD, Functions, Leaf};

/// The parameter a generated copy function borrows the value through.
const COPIED: &str = "__ad_copied";

/// The value a copy function builds up.
const BUILT: &str = "__ad_built";

/// The prefix of the names a copy function's `match` binds a payload to.
const PAYLOAD: &str = "__ad_payload";

fn shared(ty: &HirType) -> HirType {
    HirType::Reference {
        inner: Box::new(ty.clone()),
        mutable: false,
    }
}

fn read_through(borrow: HirExpr, ty: &HirType) -> HirExpr {
    let span = borrow.span;
    let kind = HirExprKind::Deref {
        operand: Box::new(borrow),
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// The name of a type a program may give an `impl`.
fn nominal(ty: &HirType) -> Option<&str> {
    match ty {
        HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } => Some(name),
        _ => None,
    }
}

impl Functions<'_> {
    /// A copy of what `borrow` is of, the elements of a slice as a `Vec`. `None` for a value
    /// nothing can copy, or one holding borrows, which the copy would share.
    pub(in crate::autodiff) fn referent(
        &self,
        borrow: &Leaf,
        span: Span,
    ) -> Result<Option<HirExpr>, LoweringError> {
        let ty = borrow.value_ty();
        if self.holds_any_borrow(ty) {
            return Ok(None);
        }
        let read = emit::operand_owned(borrow, span);
        match ty {
            HirType::Tensor { .. } | HirType::String => Ok(Some(emit::copied(borrow, span))),
            HirType::Slice(element) => {
                let whole = HirType::Collection {
                    kind: HirCollectionKind::Vec,
                    args: vec![(**element).clone()],
                };
                let Some(function) = self.copy_function(ty, &whole, span)? else {
                    return Ok(None);
                };
                let copied = emit::call(
                    &function,
                    std::slice::from_ref(borrow),
                    Vec::new(),
                    &whole,
                    span,
                );
                Ok(Some(copied))
            }
            _ => self.copied(read_through(read, ty), ty),
        }
    }

    /// A copy of the value `read` of type `ty`, or `None` for one nothing can copy: a value
    /// holding a function or a `&mut`, or a type with a `Drop` impl and no `Clone`, whose
    /// destructor a copy made here would run twice.
    pub(super) fn copied(
        &self,
        read: HirExpr,
        ty: &HirType,
    ) -> Result<Option<HirExpr>, LoweringError> {
        let span = read.span;
        let of = |kind: HirExprKind, ty: &HirType| HirExpr::new(kind, ty.clone(), span);
        if is_copied_field(ty) || matches!(ty, HirType::Reference { mutable: false, .. }) {
            return Ok(Some(read));
        }
        if let Some(name) = nominal(ty) {
            let clone = format!("{name}{METHOD_SEPARATOR}{CLONE_METHOD}");
            let clones = self.callee(&clone).is_some_and(|clone| {
                matches!(clone.params, [receiver] if matches!(receiver.ty, HirType::Reference { mutable: false, .. }))
                    && clone.return_type == ty
            });
            if clones {
                return Ok(Some(clone_call(read, ty)));
            }
            if self.dropped.contains(name) && !self.marks.cloned.contains(name) {
                return Ok(None);
            }
        }
        // Each part of an aggregate, copied, or `None` when one cannot be.
        let parts = |parts: Vec<(HirExprKind, &HirType)>| {
            let mut copies = Vec::with_capacity(parts.len());
            for (part, ty) in parts {
                match self.copied(of(part, ty), ty)? {
                    Some(copy) => copies.push(copy),
                    None => return Ok(None),
                }
            }
            Ok::<_, LoweringError>(Some(copies))
        };
        let object = || Box::new(read.clone());
        let kind = match ty {
            HirType::Tensor { .. } | HirType::String => return Ok(Some(clone_call(read, ty))),
            HirType::Struct(name) => {
                let Some(declared) = self.structs.get(name.as_str()) else {
                    return Ok(None);
                };
                let fields = declared.fields.iter().map(|field| {
                    let access = HirExprKind::FieldAccess {
                        object: object(),
                        field: field.name.clone(),
                    };
                    (access, &field.ty)
                });
                parts(fields.collect())?.map(|copies| HirExprKind::StructLiteral {
                    name: name.clone(),
                    fields: declared
                        .fields
                        .iter()
                        .zip(copies)
                        .map(|(field, copy)| HirFieldInit {
                            name: field.name.clone(),
                            value: Box::new(copy),
                            span,
                        })
                        .collect(),
                    base: None,
                })
            }
            HirType::Tuple(elements) => {
                let element = |(index, ty)| {
                    let object = object();
                    (HirExprKind::TupleIndex { object, index }, ty)
                };
                parts(elements.iter().enumerate().map(element).collect())?
                    .map(|elements| HirExprKind::TupleLiteral { elements })
            }
            HirType::Array { element, size } => {
                let at = |index: usize| {
                    let position = Literal::Integer(index as i128, None);
                    let position = of(HirExprKind::Literal(position), &HirType::U64);
                    let access = HirExprKind::Index {
                        object: object(),
                        index: Box::new(position),
                    };
                    (access, &**element)
                };
                parts((0..*size).map(at).collect())?
                    .map(|elements| HirExprKind::ArrayLiteral { elements })
            }
            HirType::Newtype { name, inner } => {
                let part = HirExprKind::NewtypeAccess { object: object() };
                let copy = self.copied(of(part, inner), inner)?;
                copy.map(|copy| HirExprKind::NewtypeConstruct {
                    name: name.clone(),
                    value: Box::new(copy),
                })
            }
            HirType::Enum(_) | HirType::Collection { .. } => {
                let Some(function) = self.copy_function(ty, ty, span)? else {
                    return Ok(None);
                };
                let lent = HirExprKind::Reference {
                    operand: object(),
                    mutable: false,
                };
                let callee = HirType::Function {
                    params: vec![shared(ty)],
                    ret: Box::new(ty.clone()),
                };
                Some(HirExprKind::Call {
                    callee: Box::new(of(HirExprKind::Variable(function), &callee)),
                    args: vec![of(lent, &shared(ty))],
                })
            }
            _ => None,
        };
        Ok(kind.map(|kind| of(kind, ty)))
    }

    /// The function giving a copy, of type `to`, of the enum, collection or slice of type `ty` it
    /// borrows, generated once per type. It is named before its body is built, which for a
    /// recursive type calls it.
    fn copy_function(
        &self,
        ty: &HirType,
        to: &HirType,
        span: Span,
    ) -> Result<Option<String>, LoweringError> {
        let known = self
            .calls
            .borrow()
            .copies
            .get(&crate::mangle_type(ty))
            .cloned();
        if let Some(known) = known {
            return Ok(known);
        }
        let name = self.calls.borrow_mut().copy(ty, true);
        let from = HirExpr::new(HirExprKind::Variable(COPIED.to_string()), shared(ty), span);
        let body = match to {
            HirType::Enum(declared) => self.copied_variant(read_through(from, ty), declared)?,
            HirType::Collection { kind, args } => self.copied_entries(from, to, *kind, args)?,
            _ => None,
        };
        let Some(body) = body else {
            let _ = self.calls.borrow_mut().copy(ty, false);
            return Ok(None);
        };
        self.calls.borrow_mut().add(HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: name.clone(),
            params: vec![HirParam {
                name: COPIED.to_string(),
                ty: shared(ty),
                span,
            }],
            return_type: to.clone(),
            body,
            target: HirTarget::Host,
            span,
        }));
        Ok(Some(name))
    }

    /// `return match from { Variant(a, b) => Variant(copy of a, copy of b), .. }`.
    fn copied_variant(
        &self,
        from: HirExpr,
        name: &str,
    ) -> Result<Option<Vec<HirStmt>>, LoweringError> {
        let Some(declared) = self.enums.get(name) else {
            return Ok(None);
        };
        let (ty, span) = (from.ty.clone(), from.span);
        let mut arms = Vec::with_capacity(declared.variants.len());
        for (tag, variant) in declared.variants.iter().enumerate() {
            let mut bindings = Vec::with_capacity(variant.fields.len());
            let mut payload = Vec::with_capacity(variant.fields.len());
            for (slot, field) in variant.fields.iter().enumerate() {
                let name = format!("{PAYLOAD}{slot}");
                let read = HirExprKind::Variable(name.clone());
                let read = HirExpr::new(read, field.ty.clone(), span);
                let Some(copy) = self.copied(read, &field.ty)? else {
                    return Ok(None);
                };
                payload.push(copy);
                bindings.push(HirMatchBinding::of_payload_slot(
                    name,
                    field.ty.clone(),
                    slot,
                ));
            }
            let tag = u32::try_from(tag).map_err(|_| LoweringError::Malformed {
                detail: format!("enum '{name}' has too many variants"),
            })?;
            let built = HirExprKind::EnumConstruct {
                enum_name: name.to_string(),
                variant: variant.name.clone(),
                tag,
                payload,
            };
            arms.push(HirMatchArm {
                tests: vec![HirMatchTest::Tag { tag }],
                bindings,
                guard: None,
                body: HirExpr::new(built, ty.clone(), span),
            });
        }
        let matched = HirExprKind::Match {
            scrutinee: Box::new(from),
            arms,
        };
        Ok(Some(vec![HirStmt::Return {
            value: Some(HirExpr::new(matched, ty, span)),
            span,
        }]))
    }

    /// A new collection of `ty`, filled with a copy of each entry of `from` in order.
    fn copied_entries(
        &self,
        from: HirExpr,
        ty: &HirType,
        kind: HirCollectionKind,
        args: &[HirType],
    ) -> Result<Option<Vec<HirStmt>>, LoweringError> {
        let span = from.span;
        let mut em = Emitter::new(span, self.regions());
        em.declare_stack(BUILT, ty);
        let built = HirExpr::new(HirExprKind::Variable(BUILT.to_string()), ty.clone(), span);
        let read = |method: &str, args: Vec<HirExpr>, ty: &HirType| {
            builtin_call(from.clone(), method, args, ty, span)
        };
        // A slice is its own borrow, and has no value to read through one.
        let sequence = match from.ty.referent() {
            HirType::Slice(_) => from.clone(),
            whole => read_through(from.clone(), whole),
        };
        let fill = |method: &str, args: Vec<HirExpr>, ty: &HirType| {
            HirStmt::Expr(builtin_call(built.clone(), method, args, ty, span))
        };
        // What a map's `insert` returns, the entry it replaces, is an instance every program
        // filling such a map has. Without one the map is empty.
        let value = args.last().map(|value| crate::MonoArg::Type(value.clone()));
        let replaced = crate::mangle_struct_instance(OPTION_ENUM, value.as_slice());
        let is_filled = kind == HirCollectionKind::Vec || self.enums.contains_key(&*replaced);
        let replaced = HirType::Enum(replaced);
        if kind == HirCollectionKind::StringBuilder {
            let text = read("to_string", Vec::new(), &HirType::String);
            em.push(fill("push_str", vec![text], &HirType::Void));
        } else if is_filled {
            let at = em.fresh();
            em.declare_mut(at.clone(), em.count(0));
            let position = HirExprKind::Cast {
                value: em.counter(&at),
            };
            let position = HirExpr::new(position, HirType::U64, span);
            let mut entry = Vec::with_capacity(args.len());
            for (index, arg) in args.iter().enumerate() {
                let place = if kind == HirCollectionKind::Vec {
                    let element = HirExprKind::Index {
                        object: Box::new(sequence.clone()),
                        index: Box::new(position.clone()),
                    };
                    HirExpr::new(element, arg.clone(), span)
                } else {
                    let method = [KEY_AT, VALUE_AT][index.min(1)];
                    read_through(read(method, vec![position.clone()], &shared(arg)), arg)
                };
                let Some(copy) = self.copied(place, arg)? else {
                    return Ok(None);
                };
                entry.push(copy);
            }
            let (count, add) = match kind {
                HirCollectionKind::Vec => ("len", fill("push", entry, &HirType::Void)),
                _ => (SLOT_COUNT, fill("insert", entry, &replaced)),
            };
            // A hashed map's entries lie anywhere among its slots.
            let add = match kind {
                HirCollectionKind::HashMap => HirStmt::If {
                    condition: read(SLOT_LIVE, vec![position], &HirType::Bool),
                    then_block: vec![add],
                    else_if_blocks: Vec::new(),
                    else_block: None,
                    span,
                },
                _ => add,
            };
            let slots = em.fresh();
            let counted = HirExprKind::Cast {
                value: Box::new(read(count, Vec::new(), &HirType::U64)),
            };
            em.declare(slots.clone(), HirExpr::new(counted, HirType::I64, span));
            let (body, ()) = em.nested(|em| {
                em.push(add);
                em.step(&at, 1);
                Ok(())
            })?;
            let condition = em.compare(ast_types::BinaryOp::Less, &at, Some(&slots));
            em.push(HirStmt::While {
                label: None,
                condition,
                body,
                span,
            });
        }
        let whole = Leaf::Var {
            name: BUILT.to_string(),
            ty: ty.clone(),
        };
        em.push(HirStmt::Return {
            value: Some(emit::operand_owned(&whole, span)),
            span,
        });
        Ok(Some(em.stmts))
    }
}
