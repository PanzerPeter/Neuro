//! A `@kernel` body as the region of a `gpu.launch`: one thread's code.
//!
//! Every local lives in a `memref.alloca` slot hoisted to the region's entry, and control
//! flow is `cf` branches between blocks, so a loop needs no loop-carried SSA values and a
//! `break`, `continue` or `return` is a plain branch. LLVM promotes the slots to registers.
//! A value an `if` or `&&` produces goes through a slot too, which keeps every SSA value
//! used only in the block that defines it or one it dominates.

mod calls;
mod control;
mod grid;
mod iteration;
mod matches;
mod operators;
mod traversal;
mod values;

use std::fmt::Write as _;

use ast_types::BinaryOp;
use neuro_hir::{
    HirExpr, HirExprKind, HirFunction, HirItem, HirPlace, HirProgram, HirStmt, HirTensorAxis,
    HirType,
};
use shared_types::{Literal, Span};

use super::GuardStyle;
use crate::guards::{Guard, Overflow};

pub(super) use traversal::{Launch, outlined_launch};
use values::{Place, Sink, is_aggregate};

/// The grid axes as `gpu` dialect dimensions, in field order.
const GRID_DIMENSIONS: [&str; 3] = ["x", "y", "z"];

/// What a kernel body, which is per-element code, refuses for a computed tensor.
const WHOLE_TENSOR: &str = "a whole-tensor operation (every thread would run all of it)";
const INDEX_OUT_OF_BOUNDS: &str = "index out of bounds in a `@kernel` body";
const DIVIDE_BY_ZERO: &str = "integer division by zero in a `@kernel` body";
const REMAINDER_BY_ZERO: &str = "integer remainder by zero in a `@kernel` body";
const OVERFLOW: &str = "integer overflow in a `@kernel` body";
const SHIFT_OVERFLOW: &str = "shift overflow in a `@kernel` body";
const RANGE_STEP: &str = "range step must be positive in a `@kernel` body";

/// The launcher parameter a checked body stores a failed check's number into.
pub(super) const STATUS: &str = "%status";

/// The construct a body stopped at, and what it is, completing "cannot lower ...".
#[derive(Debug)]
pub(crate) struct Refused {
    pub(crate) span: Span,
    pub(crate) what: String,
}

impl Refused {
    pub(crate) fn new(span: Span, what: &str) -> Self {
        Refused {
            span,
            what: what.to_string(),
        }
    }
}

type Lowered<T> = Result<T, Refused>;

/// The MLIR spelling of a scalar a kernel computes with. A half-precision value computes in
/// its own type, each operation rounded to it, as on the host.
pub(crate) fn scalar_type(ty: &HirType) -> Option<&'static str> {
    Some(match ty {
        HirType::I8 | HirType::U8 => "i8",
        HirType::I16 | HirType::U16 => "i16",
        HirType::I32 | HirType::U32 => "i32",
        HirType::I64 | HirType::U64 => "i64",
        HirType::F16 => "f16",
        HirType::BF16 => "bf16",
        HirType::F32 => "f32",
        HirType::F64 => "f64",
        HirType::Bool => "i1",
        HirType::Newtype { inner, .. } => return scalar_type(inner),
        _ => return None,
    })
}

/// The row-major `memref` a tensor of static shape is read and written through.
pub(crate) fn memref_type(ty: &HirType) -> Option<String> {
    let HirType::Tensor { element, shape, .. } = ty else {
        return None;
    };
    let element = scalar_type(element)?;
    let mut text = String::from("memref<");
    for extent in shape {
        write!(text, "{}x", (*extent)?).ok()?;
    }
    Some(format!("{text}{element}>"))
}

/// [`scalar_type`], and a `char` as the 32-bit code point the host holds it in. A `char` is
/// only a local's or a `match`'s type here: no kernel parameter or tensor element is one.
fn value_type(ty: &HirType) -> Option<&'static str> {
    match ty {
        HirType::Char => Some("i32"),
        other => scalar_type(other),
    }
}

/// The width a `match` tests a scrutinee at, or a cast converts it at: an integer's, or a
/// `char`'s 32 bits. `None` for a `bool`, whose one bit `match_value` supplies itself.
fn int_like_width(ty: &HirType) -> Option<u32> {
    match ty {
        HirType::Char => Some(32),
        other => int_width(other),
    }
}

fn is_unsigned(ty: &HirType) -> bool {
    matches!(ty, HirType::U8 | HirType::U16 | HirType::U32 | HirType::U64)
}

fn is_float(ty: &HirType) -> bool {
    matches!(
        ty,
        HirType::F16 | HirType::BF16 | HirType::F32 | HirType::F64
    )
}

fn is_half(ty: &HirType) -> bool {
    matches!(ty, HirType::F16 | HirType::BF16)
}

fn int_width(ty: &HirType) -> Option<u32> {
    match ty {
        HirType::I8 | HirType::U8 => Some(8),
        HirType::I16 | HirType::U16 => Some(16),
        HirType::I32 | HirType::U32 => Some(32),
        HirType::I64 | HirType::U64 => Some(64),
        _ => None,
    }
}

/// A name the body can read: a local's slot, a parameter's block argument, a view of a
/// `partition` run, the place of a non-scalar or of what a borrow names, or a closure.
#[derive(Clone)]
enum Binding {
    Slot {
        slot: String,
        ty: HirType,
    },
    Param {
        value: String,
        ty: HirType,
    },
    Slice(SliceView),
    Place(Place),
    /// A closure literal bound to a name: the lifted closure, and what each capture names
    /// where the closure was made.
    Closure {
        name: String,
        captures: Vec<(String, Binding)>,
    },
}

/// A run of a partitioned output: `len` elements (an `i64` value) from the row-major
/// position `base`, an `i64` value, of the tensor behind `memref`.
#[derive(Clone)]
struct SliceView {
    memref: String,
    ty: String,
    extents: Vec<usize>,
    base: String,
    len: String,
}

/// How a thread that failed an integer check stops. A `@kernel` stops the kernel, as an
/// index past an extent does ([`GuardStyle`]). An outlined body lowers [`STATUS`] to the
/// check's key and leaves the launch, so its caller panics as the host would.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Failure {
    Stop,
    Report,
}

/// Where `break` and `continue` go for one enclosing loop, and, for a `loop` with a value,
/// where a `break` stores it.
struct LoopTargets {
    label: Option<String>,
    next: String,
    exit: String,
    value: Option<Sink>,
}

/// Emits one kernel body as the text of a `gpu.launch` region.
pub(crate) struct BodyEmitter<'f> {
    function: &'f HirFunction,
    guard: GuardStyle,
    /// The launch's block shape, a constant the body multiplies block positions by.
    threads: [u32; 3],
    /// The grid tensor's extents: which threads own an element, and so a `partition` run.
    grid: Vec<usize>,
    /// The slots, emitted at the top of the region's entry block.
    slots: String,
    /// Everything after them.
    text: String,
    next_value: u32,
    next_block: u32,
    scopes: Vec<Vec<(String, Binding)>>,
    loops: Vec<LoopTargets>,
    /// Whether the block being emitted already ends in a terminator. Code after one is
    /// unreachable and is not emitted.
    terminated: bool,
    /// Whether integer overflow is a failed check, the debug tier, or wraps. A zero divisor
    /// fails on both.
    overflow: Overflow,
    /// What a failed integer check does to the thread.
    pub(super) failure: Failure,
    /// The checks emitted so far, in the order their numbers count.
    sites: Vec<Guard>,
    /// The block a thread leaves the launch through, which a failed check branches to.
    stop: Option<String>,
    /// The row-major position, an `i64`, of the element this thread computes, where a failed
    /// check's key needs it: a thread stops at its first failure, so the earliest element's
    /// is the one the host meets first.
    element: Option<String>,
    /// Where a `return` with a value stores it: the result of the function being called. A
    /// `@kernel` returns nothing.
    returns: Option<Sink>,
    /// The program's items: module constants, struct and enum layouts, and the functions a
    /// body calls.
    program: &'f HirProgram,
    /// The functions being inlined, innermost last, so a recursive call is refused.
    calls: Vec<String>,
}

impl<'f> BodyEmitter<'f> {
    pub(crate) fn new(
        (program, function): (&'f HirProgram, &'f HirFunction),
        (guard, overflow): (GuardStyle, Overflow),
        threads: [u32; 3],
        grid: Vec<usize>,
    ) -> Self {
        let params = function
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                let binding = Binding::Param {
                    value: format!("%arg{index}"),
                    ty: param.ty.clone(),
                };
                (param.name.clone(), binding)
            })
            .collect();
        BodyEmitter {
            function,
            guard,
            threads,
            grid,
            slots: String::new(),
            text: String::new(),
            next_value: 0,
            next_block: 0,
            scopes: vec![params],
            loops: Vec::new(),
            terminated: false,
            overflow,
            failure: Failure::Stop,
            sites: Vec::new(),
            stop: None,
            element: None,
            returns: None,
            program,
            calls: Vec::new(),
        }
    }

    /// The region's text, ending in the block that terminates the launch.
    pub(crate) fn emit(mut self) -> Lowered<String> {
        let exit = self.block();
        let function = self.function;
        self.statements(&function.body, &exit)?;
        self.branch(&exit);
        self.start(&exit);
        self.line("gpu.terminator");
        Ok(format!("{}{}", self.slots, self.text))
    }

    fn value(&mut self) -> String {
        self.next_value += 1;
        format!("%v{}", self.next_value)
    }

    fn block(&mut self) -> String {
        self.next_block += 1;
        format!("^bb{}", self.next_block)
    }

    fn line(&mut self, line: &str) {
        if self.terminated {
            return;
        }
        let _ = writeln!(self.text, "      {line}");
    }

    /// `%v = <rhs>`, returning `%v`.
    fn assign(&mut self, rhs: &str) -> String {
        let value = self.value();
        self.line(&format!("{value} = {rhs}"));
        value
    }

    fn branch(&mut self, target: &str) {
        self.line(&format!("cf.br {target}"));
        self.terminated = true;
    }

    fn cond_branch(&mut self, condition: &str, then: &str, otherwise: &str) {
        self.line(&format!("cf.cond_br {condition}, {then}, {otherwise}"));
        self.terminated = true;
    }

    fn start(&mut self, block: &str) {
        let _ = writeln!(self.text, "    {block}:");
        self.terminated = false;
    }

    fn slot(&mut self, ty: &str) -> String {
        self.next_value += 1;
        let slot = format!("%s{}", self.next_value);
        let _ = writeln!(self.slots, "      {slot} = memref.alloca() : memref<{ty}>");
        slot
    }

    fn lookup(&self, name: &str) -> Option<Binding> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.iter().rev().find(|(n, _)| n == name))
            .map(|(_, binding)| binding.clone())
    }

    fn define(&mut self, name: &str, binding: Binding) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.push((name.to_string(), binding));
        }
    }

    /// Stop the thread unless `condition` holds.
    fn guard(&mut self, condition: &str, message: &str) {
        match self.guard {
            GuardStyle::Assert => self.line(&format!("cf.assert {condition}, \"{message}\"")),
            // `gpu.launch` wants every block that leaves the region to end in
            // `gpu.terminator`, so the trap block branches on rather than ending in
            // `unreachable`; the trap never returns to take it.
            GuardStyle::Trap => {
                let ok = self.block();
                let trap = self.block();
                self.cond_branch(condition, &ok, &trap);
                self.start(&trap);
                self.line("llvm.intr.trap");
                self.branch(&ok);
                self.start(&ok);
            }
        }
    }

    fn statements(&mut self, statements: &[HirStmt], exit: &str) -> Lowered<()> {
        self.scopes.push(Vec::new());
        for statement in statements {
            if self.terminated {
                break;
            }
            self.statement(statement, exit)?;
        }
        self.scopes.pop();
        Ok(())
    }

    fn statement(&mut self, statement: &HirStmt, exit: &str) -> Lowered<()> {
        match statement {
            HirStmt::VarDecl { name, ty, init, .. } => {
                self.local(name, ty, init.as_ref(), stmt_span(statement), exit)
            }
            // A local `const` is a scalar local nothing reassigns.
            HirStmt::Const {
                name,
                ty,
                value,
                span,
            } => self.local(name, ty, Some(value), *span, exit),
            HirStmt::Assign { place, value, span } => self.store(place, value, *span, exit),
            HirStmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => self.if_chain(
                condition,
                then_block,
                else_if_blocks,
                else_block,
                None,
                exit,
            ),
            HirStmt::While {
                label,
                condition,
                body,
                ..
            } => self.while_loop(label, Some(condition), body, None, exit),
            HirStmt::Break { label, value, span } => {
                let target = self.loop_target(label, *span)?;
                let (target, slot) = (target.exit.clone(), target.value.clone());
                match (value, slot) {
                    (None, _) => {}
                    (Some(value), Some(sink)) => self.sink(&sink, value, exit)?,
                    (Some(_), None) => return Err(Refused::new(*span, "a `break` with a value")),
                }
                self.branch(&target);
                Ok(())
            }
            HirStmt::Continue { label, span } => {
                let target = self.loop_target(label, *span)?.next.clone();
                self.branch(&target);
                Ok(())
            }
            HirStmt::Return { value: None, .. } => {
                self.branch(exit);
                Ok(())
            }
            HirStmt::Return {
                value: Some(value), ..
            } if self.returns.is_some() => {
                if let Some(sink) = self.returns.clone() {
                    self.sink(&sink, value, exit)?;
                }
                self.branch(exit);
                Ok(())
            }
            HirStmt::ForRange { .. } => self.for_range(statement, exit),
            HirStmt::ForEach { .. } => self.for_each(statement, exit),
            HirStmt::ValElse {
                scrutinee,
                test,
                bindings,
                else_binding,
                else_block,
                span,
            } => self.val_else(
                scrutinee,
                test,
                (bindings, else_binding.as_ref()),
                else_block,
                *span,
                exit,
            ),
            HirStmt::Expr(expr) => self.expr(expr, exit).map(|_| ()),
            other => Err(Refused::new(stmt_span(other), statement_kind(other))),
        }
    }

    /// The value of the module constant `name` when it is a scalar, which a read of it in
    /// the body computes in place.
    fn module_constant(&self, name: &str) -> Option<&'f HirExpr> {
        self.program.items.iter().find_map(|item| match item {
            HirItem::Const(constant)
                if constant.name == name && scalar_type(&constant.ty).is_some() =>
            {
                Some(&constant.value)
            }
            _ => None,
        })
    }

    /// A local: a scalar in a slot of its own, a non-scalar in fresh slots, each stored from
    /// `init` when it has one. A borrow, a tensor, a `partition` view or a closure names what
    /// its initializer names.
    fn local(
        &mut self,
        name: &str,
        ty: &HirType,
        init: Option<&HirExpr>,
        span: Span,
        exit: &str,
    ) -> Lowered<()> {
        let binding = match (value_type(ty), init) {
            (Some(mlir), _) => {
                let slot = self.slot(mlir);
                if let Some(init) = init {
                    let value = self.expr(init, exit)?;
                    self.line(&format!("memref.store {value}, {slot}[] : memref<{mlir}>"));
                }
                Binding::Slot {
                    slot,
                    ty: ty.clone(),
                }
            }
            (None, Some(init)) if !is_aggregate(ty) => self.bound(ty, init, exit)?,
            (None, init) => {
                let place = self.fresh(ty, span)?;
                if let Some(init) = init {
                    self.fill(&place, init, exit)?;
                }
                Binding::Place(place)
            }
        };
        self.define(name, binding);
        Ok(())
    }

    /// What a name of type `ty` bound to `init` reads: for a borrow of a scalar or of a
    /// non-scalar, the place it borrows; for a tensor, a `partition` view or a closure, the
    /// binding `init` names. A by-value scalar or non-scalar is copied by the caller.
    fn bound(&mut self, ty: &HirType, init: &HirExpr, exit: &str) -> Lowered<Binding> {
        match ty.referent() {
            HirType::Tensor { .. } => self.tensor_binding(init),
            HirType::Slice(_) => Ok(Binding::Slice(self.slice_view(init, exit)?)),
            HirType::Function { .. } => self.closure_binding(init),
            _ if matches!(ty, HirType::Reference { .. }) => {
                Ok(Binding::Place(self.place(init, exit)?))
            }
            _ => Err(Refused::new(init.span, "a local of this type")),
        }
    }

    /// The tensor parameter `expr` names, through any borrow.
    fn tensor_binding(&self, expr: &HirExpr) -> Lowered<Binding> {
        let mut inner = expr;
        while let HirExprKind::Deref { operand } | HirExprKind::Reference { operand, .. } =
            &inner.kind
        {
            inner = operand;
        }
        if let HirExprKind::Variable(name) = &inner.kind
            && let Some(binding @ Binding::Param { .. }) = self.lookup(name)
        {
            return Ok(binding);
        }
        if matches!(inner.kind, HirExprKind::Variable(_)) {
            return Err(Refused::new(expr.span, "a tensor that is not a parameter"));
        }
        Err(Refused::new(expr.span, WHOLE_TENSOR))
    }

    fn loop_target(&self, label: &Option<String>, span: Span) -> Lowered<&LoopTargets> {
        self.loops
            .iter()
            .rev()
            .find(|targets| label.is_none() || targets.label == *label)
            .ok_or_else(|| Refused::new(span, "a `break` or `continue` outside a loop"))
    }

    fn store(&mut self, place: &HirPlace, value: &HirExpr, span: Span, exit: &str) -> Lowered<()> {
        match place {
            HirPlace::Var { name, .. }
                if matches!(self.lookup(name), Some(Binding::Param { .. })) =>
            {
                Err(Refused::new(span, "an assignment to a parameter"))
            }
            HirPlace::TensorIndex { object, axes, .. } => {
                let (memref, ty, extents) = self.tensor(object)?;
                let indices = self.indices(axes, &extents, span, exit)?;
                let value = self.expr(value, exit)?;
                self.line(&format!("memref.store {value}, {memref}[{indices}] : {ty}"));
                Ok(())
            }
            _ => {
                let target = self.place(&place.to_expr(span), exit)?;
                if !is_aggregate(place.ty()) {
                    let value = self.expr(value, exit)?;
                    return self.store_leaf(&target, &value, span);
                }
                // The value may read the place it replaces (`p = P { x: p.y, y: p.x }`), so
                // it is built whole before any of it lands.
                let built = self.fresh(place.ty(), span)?;
                self.fill(&built, value, exit)?;
                self.copy(&target, &built, span)
            }
        }
    }

    /// The parameter a tensor read or write goes through: its `memref`, the `memref`'s
    /// type, and its extents.
    fn tensor(&self, object: &HirExpr) -> Lowered<(String, String, Vec<usize>)> {
        let inner = match &object.kind {
            HirExprKind::Deref { operand } => operand.as_ref(),
            _ => object,
        };
        let HirExprKind::Variable(name) = &inner.kind else {
            return Err(Refused::new(
                object.span,
                "a tensor that is not a parameter",
            ));
        };
        let Some(Binding::Param { value, ty }) = self.lookup(name) else {
            return Err(Refused::new(
                object.span,
                "a tensor that is not a parameter",
            ));
        };
        let tensor = ty.referent();
        let (Some(memref), HirType::Tensor { shape, .. }) = (memref_type(tensor), tensor) else {
            return Err(Refused::new(
                object.span,
                "an index into something other than a tensor",
            ));
        };
        Ok((value, memref, shape.iter().flatten().copied().collect()))
    }

    /// Each position as a bounds-checked `index`. A signed position is widened with its
    /// sign, so a negative one reads as a huge unsigned value and fails the same check.
    fn indices(
        &mut self,
        axes: &[HirTensorAxis],
        extents: &[usize],
        span: Span,
        exit: &str,
    ) -> Lowered<String> {
        if axes.len() != extents.len() {
            return Err(Refused::new(span, "a tensor slice"));
        }
        let mut indices = Vec::with_capacity(axes.len());
        for (axis, extent) in axes.iter().zip(extents) {
            let HirTensorAxis::Position(position) = axis else {
                return Err(Refused::new(span, "a tensor slice"));
            };
            let raw = self.expr(position, exit)?;
            let wide = self.widen_to_i64(&raw, &position.ty, span)?;
            let bound = self.assign(&format!("arith.constant {extent} : i64"));
            let inside = self.assign(&format!("arith.cmpi ult, {wide}, {bound} : i64"));
            self.guard(&inside, INDEX_OUT_OF_BOUNDS);
            indices.push(self.assign(&format!("arith.index_cast {wide} : i64 to index")));
        }
        Ok(indices.join(", "))
    }

    fn widen_to_i64(&mut self, value: &str, ty: &HirType, span: Span) -> Lowered<String> {
        let width = int_width(ty).ok_or_else(|| Refused::new(span, "a non-integer index"))?;
        if width == 64 {
            return Ok(value.to_string());
        }
        let extend = if is_unsigned(ty) { "extui" } else { "extsi" };
        Ok(self.assign(&format!("arith.{extend} {value} : i{width} to i64")))
    }

    /// Lower `expr`, returning the SSA value it produces (empty for one with no value, or
    /// for a non-scalar, which is built in fresh slots and read through [`Self::place`]).
    fn expr(&mut self, expr: &HirExpr, exit: &str) -> Lowered<String> {
        if is_aggregate(&expr.ty) {
            self.place(expr, exit)?;
            return Ok(String::new());
        }
        match &expr.kind {
            HirExprKind::Literal(literal) => self.literal(literal, &expr.ty, expr.span),
            HirExprKind::Variable(name) => match self.lookup(name) {
                Some(Binding::Slot { slot, ty }) => {
                    let mlir = value_type(&ty).unwrap_or("i1");
                    Ok(self.assign(&format!("memref.load {slot}[] : memref<{mlir}>")))
                }
                Some(Binding::Param { value, ty }) if value_type(&ty).is_some() => Ok(value),
                Some(Binding::Param { .. }) => {
                    Err(Refused::new(expr.span, "a tensor used as a whole"))
                }
                Some(Binding::Place(place)) => self.load_leaf(&place, expr.span),
                Some(Binding::Slice(_)) => Err(Refused::new(
                    expr.span,
                    "a `partition` slice used other than as a view",
                )),
                Some(Binding::Closure { .. }) => Err(Refused::new(
                    expr.span,
                    "a closure used other than by a call",
                )),
                None => match self.module_constant(name) {
                    Some(value) => self.expr(value, exit),
                    None => Err(Refused::new(expr.span, "a name from outside the kernel")),
                },
            },
            HirExprKind::GridPosition { of, axis } => Ok(self.grid_position(*of, *axis)),
            HirExprKind::Binary { op, left, right } => self.binary(*op, left, right, expr, exit),
            HirExprKind::Unary { op, operand } => self.unary(*op, operand, expr, exit),
            HirExprKind::Cast { value } => self.cast(value, &expr.ty, exit),
            HirExprKind::Math { op, operand, args } => self.math(*op, operand, args, expr, exit),
            HirExprKind::TensorIndex { object, axes } if scalar_type(&expr.ty).is_some() => {
                let (memref, ty, extents) = self.tensor(object)?;
                let indices = self.indices(axes, &extents, expr.span, exit)?;
                Ok(self.assign(&format!("memref.load {memref}[{indices}] : {ty}")))
            }
            HirExprKind::Index { .. }
            | HirExprKind::FieldAccess { .. }
            | HirExprKind::TupleIndex { .. }
            | HirExprKind::Deref { .. }
            | HirExprKind::NewtypeAccess { .. }
                if value_type(&expr.ty).is_some() =>
            {
                let place = self.place(expr, exit)?;
                self.load_leaf(&place, expr.span)
            }
            HirExprKind::Reference { operand, .. }
            | HirExprKind::NewtypeConstruct { value: operand, .. }
                if value_type(&expr.ty.referent().clone()).is_some() =>
            {
                self.expr(operand, exit)
            }
            HirExprKind::KernelPartition {
                out,
                base,
                slice,
                body,
            } => {
                self.partition(out, base, slice, body, expr.span)?;
                Ok(String::new())
            }
            HirExprKind::If { .. }
            | HirExprKind::Block { .. }
            | HirExprKind::Unsafe { .. }
            | HirExprKind::Loop { .. }
            | HirExprKind::Match { .. }
            | HirExprKind::Call { .. } => {
                let Some(mlir) = value_type(&expr.ty) else {
                    self.produce(expr, None, exit)?;
                    return Ok(String::new());
                };
                let slot = self.slot(mlir);
                self.produce(expr, Some(&Sink::Slot(slot.clone(), mlir)), exit)?;
                Ok(self.assign(&format!("memref.load {slot}[] : memref<{mlir}>")))
            }
            _ => Err(Refused::new(expr.span, expression_kind(&expr.kind))),
        }
    }

    /// An `if`, `match`, block, `loop` or call, its value (if it has one) stored into `into`.
    fn produce(&mut self, expr: &HirExpr, into: Option<&Sink>, exit: &str) -> Lowered<()> {
        match &expr.kind {
            HirExprKind::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
            } => self.if_chain(
                condition,
                then_block,
                else_if_blocks,
                else_block,
                into,
                exit,
            ),
            HirExprKind::Block { stmts } | HirExprKind::Unsafe { stmts } => {
                self.arm(stmts, into, exit)
            }
            HirExprKind::Loop { label, body } => {
                self.while_loop(label, None, body, into.cloned(), exit)
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.match_value(scrutinee, arms, expr, into, exit)
            }
            HirExprKind::Call { callee, args } => self.call(callee, args, expr, into, exit),
            _ => Err(Refused::new(expr.span, expression_kind(&expr.kind))),
        }
    }

    /// A method of a scalar receiver that the LLVM backend computes as plain arithmetic, as
    /// it computes it: `.wrapping_add` / `_sub` / `_mul`, `.saturating_add` / `_sub` / `_mul`,
    /// `.shr(n)` and `.abs()` on an integer, and `.is_nan()` on a float. `None`, with nothing
    /// emitted, for any other method.
    fn scalar_method(
        &mut self,
        object: &HirExpr,
        method: &str,
        args: &[HirExpr],
        exit: &str,
    ) -> Lowered<Option<String>> {
        let ty = &object.ty;
        let Some(mlir) = scalar_type(ty) else {
            return Ok(None);
        };
        if method == "is_nan" && is_float(ty) && args.is_empty() {
            let value = self.expr(object, exit)?;
            return Ok(Some(
                self.assign(&format!("arith.cmpf uno, {value}, {value} : {mlir}")),
            ));
        }
        // `.abs()` on a signed integer, as the host writes it: `0 - x` behind the overflow
        // guard, so `MIN.abs()` fails as `-MIN` does, selected when `x` is negative.
        if method == "abs" && args.is_empty() && int_width(ty).is_some() && !is_unsigned(ty) {
            let value = self.expr(object, exit)?;
            let zero = self.assign(&format!("arith.constant 0 : {mlir}"));
            let negated =
                self.checked_int(BinaryOp::Subtract, (&zero, &value), ty, object.span.start);
            let negative = self.assign(&format!("arith.cmpi slt, {value}, {zero} : {mlir}"));
            return Ok(Some(self.assign(&format!(
                "arith.select {negative}, {negated}, {value} : {mlir}"
            ))));
        }
        let ([arg], Some(width)) = (args, int_width(ty)) else {
            return Ok(None);
        };
        let integer_methods = [
            "wrapping_add",
            "wrapping_sub",
            "wrapping_mul",
            "saturating_add",
            "saturating_sub",
            "saturating_mul",
            "shr",
        ];
        if !integer_methods.contains(&method) || arg.ty != *ty {
            return Ok(None);
        }
        let lhs = self.expr(object, exit)?;
        let rhs = self.expr(arg, exit)?;
        let unsigned = is_unsigned(ty);
        let sign = if unsigned { "u" } else { "s" };
        let text = match method {
            "wrapping_add" => format!("arith.addi {lhs}, {rhs} : {mlir}"),
            "wrapping_sub" => format!("arith.subi {lhs}, {rhs} : {mlir}"),
            "wrapping_mul" => format!("arith.muli {lhs}, {rhs} : {mlir}"),
            "saturating_add" | "saturating_sub" => {
                let op = &method["saturating_".len()..];
                format!(
                    "llvm.call_intrinsic \"llvm.{sign}{op}.sat.{mlir}\"({lhs}, {rhs}) : ({mlir}, {mlir}) -> {mlir}"
                )
            }
            "saturating_mul" => {
                return Ok(Some(self.saturating_mul((&lhs, &rhs), unsigned, width)));
            }
            // The host's diagnostic for `.shr` points at the receiver.
            _ => {
                let op = if unsigned { "shrui" } else { "shrsi" };
                return Ok(Some(self.shift(op, (&lhs, &rhs), ty, object.span.start)));
            }
        };
        Ok(Some(self.assign(&text)))
    }

    /// `lhs.saturating_mul(rhs)`: the wrapped product unless it overflowed, and then the
    /// bound on the side the exact product lies, which the operands' signs give.
    fn saturating_mul(&mut self, (lhs, rhs): (&str, &str), unsigned: bool, width: u32) -> String {
        let mlir = format!("i{width}");
        let sign = if unsigned { "u" } else { "s" };
        let pair = format!("!llvm.struct<({mlir}, i1)>");
        let both = self.assign(&format!(
            "\"llvm.intr.{sign}mul.with.overflow\"({lhs}, {rhs}) : ({mlir}, {mlir}) -> {pair}"
        ));
        let product = self.assign(&format!("llvm.extractvalue {both}[0] : {pair}"));
        let overflowed = self.assign(&format!("llvm.extractvalue {both}[1] : {pair}"));
        let bound = if unsigned {
            self.assign(&format!("arith.constant -1 : {mlir}"))
        } else {
            let max = signed_bits((1i128 << (width - 1)) - 1, width);
            let min = signed_bits(1i128 << (width - 1), width);
            let max = self.assign(&format!("arith.constant {max} : {mlir}"));
            let min = self.assign(&format!("arith.constant {min} : {mlir}"));
            let zero = self.assign(&format!("arith.constant 0 : {mlir}"));
            let signs = self.assign(&format!("arith.xori {lhs}, {rhs} : {mlir}"));
            let negative = self.assign(&format!("arith.cmpi slt, {signs}, {zero} : {mlir}"));
            self.assign(&format!("arith.select {negative}, {min}, {max} : {mlir}"))
        };
        self.assign(&format!(
            "arith.select {overflowed}, {bound}, {product} : {mlir}"
        ))
    }

    fn literal(&mut self, literal: &Literal, ty: &HirType, span: Span) -> Lowered<String> {
        let text = match (literal, ty) {
            (Literal::Boolean(value), HirType::Bool) => format!("arith.constant {value}"),
            (Literal::Char(value), HirType::Char) => {
                format!("arith.constant {} : i32", u32::from(*value))
            }
            (Literal::Integer(value, _), ty) if int_width(ty).is_some() => {
                let width = int_width(ty).unwrap_or(64);
                format!("arith.constant {} : i{width}", signed_bits(*value, width))
            }
            (Literal::Integer(value, _), HirType::F32) => float_constant(*value as f64, ty),
            (Literal::Integer(value, _), HirType::F64) => float_constant(*value as f64, ty),
            (Literal::Float(value, _), HirType::F32 | HirType::F64) => float_constant(*value, ty),
            // A half literal rounds once from the `f64` it was written as, to nearest even,
            // which `truncf` does and folds to the constant.
            (Literal::Integer(_, _) | Literal::Float(_, _), half) if is_half(half) => {
                let value = match literal {
                    Literal::Integer(value, _) => *value as f64,
                    Literal::Float(value, _) => *value,
                    _ => 0.0,
                };
                let wide = self.assign(&float_constant(value, &HirType::F64));
                let mlir = scalar_type(half).unwrap_or("f16");
                format!("arith.truncf {wide} : f64 to {mlir}")
            }
            _ => return Err(Refused::new(span, "a literal of this type")),
        };
        Ok(self.assign(&text))
    }
}

/// `value` truncated to `width` bits and read back as signed: MLIR parses an integer
/// constant against the signed range of its type, so a `u32` above `i32::MAX` is written
/// as the negative number with the same bits.
fn signed_bits(value: i128, width: u32) -> i128 {
    let shift = 128 - width;
    (value << shift) >> shift
}

/// A float constant as its bit pattern, which MLIR reads exactly and which spells
/// infinities and NaNs as well as any finite value.
fn float_constant(value: f64, ty: &HirType) -> String {
    match ty {
        HirType::F32 => format!("arith.constant 0x{:08X} : f32", (value as f32).to_bits()),
        _ => format!("arith.constant 0x{:016X} : f64", value.to_bits()),
    }
}

fn stmt_span(statement: &HirStmt) -> Span {
    match statement {
        HirStmt::VarDecl { span, .. }
        | HirStmt::Assign { span, .. }
        | HirStmt::TensorCompoundAssign { span, .. }
        | HirStmt::Return { span, .. }
        | HirStmt::If { span, .. }
        | HirStmt::While { span, .. }
        | HirStmt::ForRange { span, .. }
        | HirStmt::ForEach { span, .. }
        | HirStmt::Break { span, .. }
        | HirStmt::Continue { span, .. }
        | HirStmt::ValElse { span, .. }
        | HirStmt::Const { span, .. } => *span,
        HirStmt::Expr(expr) => expr.span,
    }
}

fn statement_kind(statement: &HirStmt) -> &'static str {
    match statement {
        HirStmt::TensorCompoundAssign { .. } => "a whole-tensor update",
        HirStmt::ForRange { .. } => "an enumerated range loop",
        HirStmt::ForEach { .. } => "a loop over a collection",
        HirStmt::Return { .. } => "a `return` with a value",
        HirStmt::ValElse { .. } => "a `val ... else`",
        HirStmt::Const { .. } => "a local constant",
        _ => "this statement",
    }
}

fn expression_kind(kind: &HirExprKind) -> &'static str {
    match kind {
        HirExprKind::Closure { .. } => "a closure",
        HirExprKind::TensorIndex { .. } | HirExprKind::Index { .. } => "a tensor slice",
        HirExprKind::Loop { .. } => "a `loop` with a value of this type",
        HirExprKind::Pool { .. } => "a `pool` block",
        _ => "this expression",
    }
}
