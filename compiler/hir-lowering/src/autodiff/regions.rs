//! The parts of a tensor larger than one element that a derivative reads and adds into: a
//! slice, the rows a gather picked, the elements a sort or a reduction along an axis
//! picked, and a diagonal.
//!
//! Such a part's adjoint is added where it was read from, in place, by a generated function
//! that is only a loop:
//!
//! ```text
//! __ad_region<N>(into: &mut T, value: &V, <positions>)
//! ```
//!
//! It is a function and not a loop written where it is needed because a second derivative,
//! which reads the first one back, recognises the call by its name and treats it as the one
//! operation it is, whose adjoint reads the same part. An executable's loops are vectorized,
//! inlined or not.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use ast_types::BinaryOp;
use neuro_hir::{
    HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirPlace, HirStmt, HirTarget,
    HirTensorAxis, HirType,
};
use shared_types::{Literal, Span};

use crate::LoweringError;

use super::HOME_METHOD;
use super::emit::{self, Emitter};
use super::tape::Leaf;

/// The prefix of a generated function's name. No user name contains `__`.
const REGION_PREFIX: &str = "__ad_region";

const INTO: &str = "__ad_into";
const VALUE: &str = "__ad_value";
const LOCAL_VALUE: &str = "__ad_local";
const INDICES: &str = "__ad_indices";
const LOCAL_INDICES: &str = "__ad_local_indices";
const PICKED: &str = "__ad_picked";
const POSITION_PREFIX: &str = "__ad_position";
const LOOP_PREFIX: &str = "__ad_i";
const ROW: &str = "__ad_row";

/// A part of a tensor, and the type of the tensor holding a copy of it.
#[derive(Debug, Clone)]
pub(super) struct Region {
    pub(super) part: Part,
    pub(super) ty: HirType,
}

#[derive(Debug, Clone)]
pub(super) enum Part {
    /// `t[axes]`, each axis a position or a range.
    Slice(Vec<HirTensorAxis>),
    /// `t.gather(indices, axis:)`.
    Rows { indices: Leaf, axis: usize },
    /// One element of `axis` per position of the other axes, or as many as `indices` has
    /// along it when it has that axis too.
    Along { indices: Leaf, axis: usize },
    /// `t[l, l, m]`: the letter of each axis, each the position of that letter's own axis in
    /// the copy.
    Diagonal(Vec<usize>),
}

/// What a generated function does with the part.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Task {
    /// Adds a value into it.
    Add,
    /// Copies it out.
    Pick,
    /// Finds the first element of a whole tensor equal to a number. It has no part.
    First,
}

/// A generated function, as a call of it is read back.
#[derive(Clone)]
pub(super) struct Helper {
    pub(super) task: Task,
    /// Its part, whose run-time positions stand for the call's last arguments.
    part: Option<Region>,
}

#[derive(Default)]
struct Registry {
    names: HashMap<String, String>,
    helpers: HashMap<String, Helper>,
    ready: Vec<HirItem>,
    /// Whether the program moves a tensor to a device. An element of a device tensor is
    /// copied to the host by itself, so what a loop reads is then brought there first.
    transfers: bool,
}

/// The generated functions, shared by every emitter of a program's derivatives.
#[derive(Clone, Default)]
pub(super) struct Regions(Rc<RefCell<Registry>>);

impl Region {
    /// The run-time values the part is chosen by, which a call passes last.
    fn operands(&self, span: Span) -> Vec<HirExpr> {
        match &self.part {
            Part::Slice(axes) => axes
                .iter()
                .filter_map(|axis| match axis {
                    HirTensorAxis::Position(at) if !is_literal(at) => Some(at.clone()),
                    _ => None,
                })
                .collect(),
            Part::Rows { indices, .. } | Part::Along { indices, .. } => {
                vec![emit::operand(indices, span)]
            }
            Part::Diagonal(_) => Vec::new(),
        }
    }

    /// The part with each run-time value replaced by the next of `operands`.
    fn with(&self, operands: Vec<Leaf>, span: Span) -> Option<Self> {
        let mut operands = operands.into_iter();
        let part = match &self.part {
            Part::Slice(axes) => {
                let mut bound = Vec::with_capacity(axes.len());
                for axis in axes {
                    bound.push(match axis {
                        HirTensorAxis::Position(at) if !is_literal(at) => {
                            HirTensorAxis::Position(emit::operand(&operands.next()?, span))
                        }
                        axis => axis.clone(),
                    });
                }
                Part::Slice(bound)
            }
            Part::Rows { axis, .. } => Part::Rows {
                indices: operands.next()?,
                axis: *axis,
            },
            Part::Along { axis, .. } => Part::Along {
                indices: operands.next()?,
                axis: *axis,
            },
            Part::Diagonal(letters) => Part::Diagonal(letters.clone()),
        };
        Some(Self {
            part,
            ty: self.ty.clone(),
        })
    }

    /// The part with each run-time value replaced by what `carry` gives for it.
    pub(super) fn map(
        &self,
        em: &mut Emitter,
        carry: &mut dyn FnMut(&mut Emitter, &Leaf) -> Result<Leaf, LoweringError>,
    ) -> Result<Self, LoweringError> {
        let span = em.span();
        let held = match &self.part {
            Part::Rows { indices, .. } | Part::Along { indices, .. } => vec![indices.clone()],
            _ => self.operands(span).into_iter().map(position).collect(),
        };
        let mut carried = Vec::with_capacity(held.len());
        for value in &held {
            carried.push(carry(em, value)?);
        }
        self.with(carried, span)
            .ok_or_else(|| LoweringError::Malformed {
                detail: "derivative transform: a region without its positions".to_string(),
            })
    }

    /// The part and the types it is read at, without the names of its run-time values.
    fn key(&self) -> String {
        match &self.part {
            Part::Slice(axes) => {
                let axes: Vec<String> = axes
                    .iter()
                    .map(|axis| match axis {
                        HirTensorAxis::Position(HirExpr {
                            kind: HirExprKind::Literal(value),
                            ..
                        }) => format!("{value:?}"),
                        HirTensorAxis::Position(at) => format!("{:?}", at.ty),
                        range => format!("{range:?}"),
                    })
                    .collect();
                format!("slice {axes:?} {:?}", self.ty)
            }
            Part::Rows { indices, axis } => {
                format!("rows {axis} {:?} {:?}", indices.value_ty(), self.ty)
            }
            Part::Along { indices, axis } => {
                format!("along {axis} {:?} {:?}", indices.value_ty(), self.ty)
            }
            Part::Diagonal(letters) => format!("diagonal {letters:?} {:?}", self.ty),
        }
    }
}

/// The tape value a position reads.
fn position(at: HirExpr) -> Leaf {
    match &at.kind {
        HirExprKind::Variable(name) => Leaf::Var {
            name: name.clone(),
            ty: at.ty,
        },
        _ => Leaf::Const(at),
    }
}

fn is_literal(position: &HirExpr) -> bool {
    matches!(position.kind, HirExprKind::Literal(_))
}

impl Helper {
    /// The part a call passing `operands` last reads or adds into.
    pub(super) fn region(&self, operands: Vec<Leaf>, span: Span) -> Option<Region> {
        self.part.as_ref()?.with(operands, span)
    }
}

impl Regions {
    pub(super) fn set_transfers(&self, transfers: bool) {
        self.0.borrow_mut().transfers = transfers;
    }

    pub(super) fn helper(&self, name: &str) -> Option<Helper> {
        self.0.borrow().helpers.get(name).cloned()
    }

    /// Every function generated since the last time.
    pub(super) fn take_ready(&self) -> Vec<HirItem> {
        std::mem::take(&mut self.0.borrow_mut().ready)
    }

    /// `into[region] += value`, where `into` is a `&mut` of a tensor.
    pub(super) fn add(&self, into: HirExpr, region: &Region, value: &Leaf, span: Span) -> HirExpr {
        let mut args = vec![into, emit::operand(value, span)];
        args.extend(region.operands(span));
        self.call(Task::Add, Some(region), args, HirType::Void, span)
    }

    /// `object[region]`, for a part no operation of the language reads.
    pub(super) fn pick(&self, object: &Leaf, region: &Region, span: Span) -> HirExpr {
        let mut args = vec![emit::operand(object, span)];
        args.extend(region.operands(span));
        self.call(Task::Pick, Some(region), args, region.ty.clone(), span)
    }

    /// The row-major offset of the first element of `tensor` that is `value`, one of its
    /// elements. A NaN is every element's value or none's.
    pub(super) fn first(&self, tensor: &Leaf, value: &Leaf, span: Span) -> HirExpr {
        let args = vec![emit::operand(tensor, span), emit::operand(value, span)];
        self.call(Task::First, None, args, HirType::U64, span)
    }

    fn call(
        &self,
        task: Task,
        region: Option<&Region>,
        args: Vec<HirExpr>,
        ty: HirType,
        span: Span,
    ) -> HirExpr {
        let types: Vec<HirType> = args.iter().map(|arg| arg.ty.clone()).collect();
        let key = format!("{task:?} {types:?} {:?}", region.map(Region::key));
        let known = self.0.borrow().names.get(&key).cloned();
        let name = known.unwrap_or_else(|| {
            let mut registry = self.0.borrow_mut();
            let name = format!("{REGION_PREFIX}{}", registry.names.len());
            let _ = registry.names.insert(key, name.clone());
            let helper = Helper {
                task,
                part: region.cloned(),
            };
            let _ = registry.helpers.insert(name.clone(), helper);
            let build = Build {
                transfers: registry.transfers,
                types: &types,
                span,
            };
            let function = build.function(name.clone(), task, region, &ty);
            registry.ready.push(HirItem::Function(function));
            name
        });
        let callee = HirType::Function {
            params: types,
            ret: Box::new(ty.clone()),
        };
        let kind = HirExprKind::Call {
            callee: Box::new(HirExpr::new(HirExprKind::Variable(name), callee, span)),
            args,
        };
        HirExpr::new(kind, ty, span)
    }
}

/// The two sides of one step of a loop nest over a part's copy: the indices in the tensor and
/// in the copy, and what the innermost loops do not change, read ahead of them.
struct Nest {
    whole: Vec<HirTensorAxis>,
    copy: Vec<HirTensorAxis>,
    /// How many loops are around the position read ahead, and that position.
    ahead: Option<(usize, HirExpr)>,
}

/// One generated function being written.
struct Build<'a> {
    transfers: bool,
    types: &'a [HirType],
    span: Span,
}

impl Build<'_> {
    fn of(&self, kind: HirExprKind, ty: &HirType) -> HirExpr {
        HirExpr::new(kind, ty.clone(), self.span)
    }

    fn variable(&self, name: &str, ty: &HirType) -> HirExpr {
        self.of(HirExprKind::Variable(name.to_string()), ty)
    }

    fn whole(&self, value: usize) -> HirExpr {
        let literal = Literal::Integer(value as i128, None);
        self.of(HirExprKind::Literal(literal), &HirType::U64)
    }

    fn binary(&self, op: BinaryOp, left: HirExpr, right: HirExpr, ty: &HirType) -> HirExpr {
        let kind = HirExprKind::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        };
        self.of(kind, ty)
    }

    fn declare(&self, name: &str, init: HirExpr, mutable: bool) -> HirStmt {
        HirStmt::VarDecl {
            name: name.to_string(),
            ty: init.ty.clone(),
            init: Some(init),
            mutable,
            span: self.span,
        }
    }

    fn give(&self, value: HirExpr) -> HirStmt {
        HirStmt::Return {
            value: Some(value),
            span: self.span,
        }
    }

    /// `for iterator in 0..count { body }`.
    fn each(&self, iterator: String, count: HirExpr, body: Vec<HirStmt>) -> HirStmt {
        HirStmt::ForRange {
            label: None,
            index: None,
            iterator,
            start: self.whole(0),
            end: count,
            inclusive: false,
            reversed: false,
            step: None,
            body,
            span: self.span,
        }
    }

    /// The element of `tensor` at `axes`. A tensor of rank 0 has one, at offset 0.
    fn element(&self, tensor: &HirExpr, axes: &[HirTensorAxis]) -> (HirPlace, HirExpr) {
        let ty = emit::element_type(&tensor.ty).clone();
        let axes = match axes {
            [] => vec![HirTensorAxis::Flat(self.whole(0))],
            axes => axes.to_vec(),
        };
        let object = Box::new(tensor.clone());
        let place = HirPlace::TensorIndex {
            object: object.clone(),
            axes: axes.clone(),
            ty: ty.clone(),
        };
        let read = HirExprKind::TensorIndex { object, axes };
        (place, self.of(read, &ty))
    }

    /// Statements after which `local` is `name`, a borrowed tensor parameter, on the host.
    fn on_host(&self, name: &str, local: &str, ty: &HirType, host: &HirExpr) -> Option<HirStmt> {
        if !self.transfers {
            return None;
        }
        let owned = ty.referent();
        let copy = Leaf::Var {
            name: name.to_string(),
            ty: ty.clone(),
        };
        let method = HirExprKind::FieldAccess {
            object: Box::new(host.clone()),
            field: HOME_METHOD.to_string(),
        };
        let kind = HirExprKind::Call {
            callee: Box::new(self.of(method, owned)),
            args: vec![emit::copied(&copy, self.span)],
        };
        Some(self.declare(local, self.of(kind, owned), false))
    }

    /// What reads the borrowed tensor parameter `name`: itself, or its copy on the host.
    fn read(
        &self,
        body: &mut Vec<HirStmt>,
        [name, local]: [&str; 2],
        ty: &HirType,
        host: &HirExpr,
    ) -> HirExpr {
        match self.on_host(name, local, ty, host) {
            Some(copy) => {
                body.push(copy);
                self.variable(local, ty.referent())
            }
            None => self.variable(name, ty),
        }
    }

    fn function(
        &self,
        name: String,
        task: Task,
        region: Option<&Region>,
        ret: &HirType,
    ) -> HirFunction {
        let names: [&str; 2] = match task {
            Task::Add => [INTO, VALUE],
            Task::Pick => [INTO, INDICES],
            Task::First => [INTO, VALUE],
        };
        let first = if task == Task::Pick { 1 } else { 2 };
        let positional = matches!(region.map(|r| &r.part), Some(Part::Slice(_)));
        let params: Vec<HirParam> = self
            .types
            .iter()
            .enumerate()
            .map(|(index, ty)| HirParam {
                name: match index.checked_sub(first) {
                    None => names[index].to_string(),
                    Some(at) if positional => format!("{POSITION_PREFIX}{at}"),
                    Some(_) => INDICES.to_string(),
                },
                ty: ty.clone(),
                span: self.span,
            })
            .collect();
        let body = match region {
            Some(region) => self.moved(task, region, &params, ret),
            None => self.first(&params),
        };
        HirFunction {
            result_extents: Vec::new(),
            name,
            params,
            return_type: ret.clone(),
            body,
            target: HirTarget::Host,
            span: self.span,
        }
    }

    /// The loops adding a copy of the part into it, or copying it out.
    fn moved(
        &self,
        task: Task,
        region: &Region,
        params: &[HirParam],
        ret: &HirType,
    ) -> Vec<HirStmt> {
        let mut body = Vec::new();
        let whole = self.variable(INTO, &params[0].ty);
        let indices = params.iter().find(|param| param.name == INDICES);
        // A sum is a tensor the derivative made on the host, and so is what is picked.
        let (whole, copy, host) = match task {
            Task::Pick => {
                let picked = self.variable(PICKED, ret);
                let like = Leaf::Var {
                    name: INDICES.to_string(),
                    ty: indices.map_or(HirType::Void, |param| param.ty.clone()),
                };
                let zero = Literal::Float(0.0, None);
                let zero = self.of(HirExprKind::Literal(zero), emit::element_type(ret));
                let zeros = emit::filled(ret, &like, zero, self.span);
                body.push(self.declare(PICKED, zeros, true));
                let whole = self.read(&mut body, [INTO, LOCAL_VALUE], &params[0].ty, &picked);
                (whole, picked.clone(), picked)
            }
            _ => {
                let copy = self.read(&mut body, [VALUE, LOCAL_VALUE], &params[1].ty, &whole);
                (whole.clone(), copy, whole)
            }
        };
        let indices =
            indices.map(|param| self.read(&mut body, [INDICES, LOCAL_INDICES], &param.ty, &host));
        let rank = |ty: &HirType| match ty.referent() {
            HirType::Tensor { shape, .. } => shape.len(),
            _ => 0,
        };
        let loops = rank(&region.ty);
        let nest = self.nest(&region.part, loops, indices.as_ref(), rank(&params[0].ty));
        let (target, held) = self.element(&whole, &nest.whole);
        let (made, value) = self.element(&copy, &nest.copy);
        let (place, value) = match task {
            Task::Pick => (made, held),
            _ => {
                let ty = held.ty.clone();
                (target, self.binary(BinaryOp::Add, held, value, &ty))
            }
        };
        let mut inner = vec![HirStmt::Assign {
            place,
            value,
            span: self.span,
        }];
        let extents = match &copy.kind {
            HirExprKind::Variable(name) => Leaf::Var {
                name: name.clone(),
                ty: copy.ty.clone(),
            },
            _ => Leaf::Unset,
        };
        for depth in (0..=loops).rev() {
            if let Some((_, row)) = nest.ahead.as_ref().filter(|(at, _)| *at == depth) {
                inner.insert(0, self.declare(ROW, row.clone(), false));
            }
            if let Some(axis) = depth.checked_sub(1) {
                let count = emit::extent(&extents, axis, self.span);
                inner = vec![self.each(format!("{LOOP_PREFIX}{axis}"), count, inner)];
            }
        }
        body.extend(inner);
        if task == Task::Pick {
            body.push(self.give(copy));
        }
        body
    }

    /// Where each step of the loops over the `loops` axes of a copy of `part` is in the copy
    /// and in the whole tensor, of rank `rank`.
    fn nest(&self, part: &Part, loops: usize, indices: Option<&HirExpr>, rank: usize) -> Nest {
        let at = |axis: usize| self.variable(&format!("{LOOP_PREFIX}{axis}"), &HirType::U64);
        let position = |axis: usize| HirTensorAxis::Position(at(axis));
        let copy: Vec<HirTensorAxis> = (0..loops).map(position).collect();
        let row = |axes: &[HirTensorAxis]| {
            indices.map_or_else(|| self.whole(0), |indices| self.element(indices, axes).1)
        };
        let picked = HirTensorAxis::Position(self.variable(ROW, &HirType::I32));
        let (whole, ahead) = match part {
            Part::Slice(axes) => (self.sliced(axes, &at), None),
            Part::Rows { axis, .. } => {
                let taken = (loops + 1).saturating_sub(rank);
                let mut whole = copy.clone();
                let read = whole.splice(*axis..*axis + taken, [picked]);
                let read: Vec<HirTensorAxis> = read.collect();
                (whole, Some((axis + taken, row(&read))))
            }
            Part::Along { axis, .. } => {
                let mut whole = copy.clone();
                if loops == rank {
                    whole[*axis] = picked;
                } else {
                    whole.insert(*axis, picked);
                }
                (whole, Some((loops, row(&copy))))
            }
            Part::Diagonal(letters) => (letters.iter().map(|at| position(*at)).collect(), None),
        };
        Nest { whole, copy, ahead }
    }

    /// The position of each axis of a slice at the loops over the axes it keeps.
    fn sliced(&self, axes: &[HirTensorAxis], at: &impl Fn(usize) -> HirExpr) -> Vec<HirTensorAxis> {
        let (mut kept, mut given) = (0, 0);
        let mut whole = Vec::with_capacity(axes.len());
        for axis in axes {
            let (first, reversed, step) = match axis {
                HirTensorAxis::Position(at) if !is_literal(at) => {
                    let name = format!("{POSITION_PREFIX}{given}");
                    given += 1;
                    whole.push(HirTensorAxis::Position(self.variable(&name, &at.ty)));
                    continue;
                }
                HirTensorAxis::Position(_) | HirTensorAxis::Flat(_) => {
                    whole.push(axis.clone());
                    continue;
                }
                HirTensorAxis::From { start } => (*start, false, 1),
                HirTensorAxis::Range {
                    start,
                    end,
                    reversed,
                    step,
                } => match reversed {
                    true => (end.saturating_sub(1), true, *step),
                    false => (*start, false, *step),
                },
            };
            let mut walked = at(kept);
            kept += 1;
            if step != 1 {
                walked = self.binary(BinaryOp::Multiply, walked, self.whole(step), &HirType::U64);
            }
            let op = match reversed {
                true => BinaryOp::Subtract,
                false => BinaryOp::Add,
            };
            if reversed || first != 0 {
                walked = self.binary(op, self.whole(first), walked, &HirType::U64);
            }
            whole.push(HirTensorAxis::Position(walked));
        }
        whole
    }

    /// `for at in 0..count { if tensor[at] == value { return at } }`, and 0 for a NaN, which is
    /// the extreme only of a tensor holding nothing else.
    fn first(&self, params: &[HirParam]) -> Vec<HirStmt> {
        let mut body = Vec::new();
        let held = &params[0].ty;
        let one = emit::tensor_type(emit::element_type(held), &[1]);
        let zero = self.of(
            HirExprKind::Literal(Literal::Float(0.0, None)),
            emit::element_type(held),
        );
        if self.transfers {
            let host = emit::filled(&one, &Leaf::Unset, zero, self.span);
            body.push(self.declare(PICKED, host, false));
        }
        let host = self.variable(PICKED, &one);
        let tensor = self.read(&mut body, [INTO, LOCAL_VALUE], held, &host);
        let counted = Leaf::Var {
            name: INTO.to_string(),
            ty: held.clone(),
        };
        let at = self.variable(ROW, &HirType::U64);
        let axes = [HirTensorAxis::Flat(at.clone())];
        let (_, element) = self.element(&tensor, &axes);
        let value = self.variable(VALUE, &params[1].ty);
        let found = HirStmt::If {
            condition: self.binary(BinaryOp::Equal, element, value, &HirType::Bool),
            then_block: vec![self.give(at)],
            else_if_blocks: Vec::new(),
            else_block: None,
            span: self.span,
        };
        let count = emit::element_count(&counted, self.span);
        body.push(self.each(ROW.to_string(), count, vec![found]));
        body.push(self.give(self.whole(0)));
        body
    }
}
