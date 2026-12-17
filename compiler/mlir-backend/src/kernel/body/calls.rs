//! Calls: device functions, methods and closures, each inlined into the calling thread's
//! code; the methods of a scalar the LLVM backend computes as arithmetic; and the views of a
//! `partition` run.
//!
//! A device function is the callee's body emitted in place, its parameters bound to the
//! arguments and its `return` branching to the code after the call. That is what a GPU
//! compiler does with a small function anyway, and it needs no call frame, which on a GPU
//! lives in thread-local memory. A recursive call is refused: a thread's stack is small and
//! fixed, so no GPU compiler unrolls one either.

use super::values::{Place, Sink};
use super::{
    Binding, BodyEmitter, INDEX_OUT_OF_BOUNDS, Lowered, Refused, SliceView, int_width,
    is_aggregate, is_unsigned, scalar_type, value_type,
};
use neuro_hir::{
    HirClosure, HirExpr, HirExprKind, HirItem, HirMethod, HirSelfParam, HirStmt, HirTarget, HirType,
};
use shared_types::Span;

impl<'f> BodyEmitter<'f> {
    /// The call `expr`, its result (when it has one) stored into `into`.
    pub(super) fn call(
        &mut self,
        callee: &HirExpr,
        args: &[HirExpr],
        expr: &HirExpr,
        into: Option<&Sink>,
        exit: &str,
    ) -> Lowered<()> {
        let span = expr.span;
        // A value nobody reads still needs somewhere for the callee's `return` to go.
        let discarded;
        let into = match into {
            None if expr.ty != HirType::Void => {
                discarded = self.sink_for(&expr.ty, span)?;
                Some(&discarded)
            }
            into => into,
        };
        if let HirExprKind::FieldAccess { object, field } = &callee.kind
            && let Some(value) = self.builtin_method(object, field, args, expr, into, exit)?
        {
            if let (Some(sink), false) = (into, value.is_empty()) {
                self.deliver(sink, &value, span)?;
            }
            return Ok(());
        }
        let program = self.program;
        match &callee.kind {
            HirExprKind::Variable(name) => {
                if let Some(Binding::Closure { name, captures }) = self.lookup(name) {
                    return self.call_closure_named(&name, captures, args, into, span, exit);
                }
                let function = program
                    .items
                    .iter()
                    .find_map(|item| match item {
                        HirItem::Function(f) if f.name == *name => Some(f),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        Refused::new(span, "a call to a function only the run time knows")
                    })?;
                if !matches!(function.target, HirTarget::Host | HirTarget::Kernel { .. }) {
                    return Err(Refused::new(
                        span,
                        "a call to a whole-tensor function (every thread would run all of it)",
                    ));
                }
                let params: Vec<(&str, &HirType)> = function
                    .params
                    .iter()
                    .map(|p| (p.name.as_str(), &p.ty))
                    .collect();
                let bindings = self.arguments(&params, args, exit)?;
                self.inlined(&function.name, bindings, &function.body, into, span)
            }
            HirExprKind::Closure { .. } => {
                let Binding::Closure { name, captures } = self.closure_binding(callee)? else {
                    return Err(Refused::new(span, "a call to a closure"));
                };
                self.call_closure_named(&name, captures, args, into, span, exit)
            }
            HirExprKind::Path { type_name, member } => {
                let (method, self_type) = self
                    .method(|imp| imp.type_name == *type_name, member)
                    .ok_or_else(|| {
                        Refused::new(span, "a call to a function only the run time knows")
                    })?;
                let (receiver, rest) = match (&method.self_param, args.split_first()) {
                    (Some(kind), Some((receiver, rest))) => {
                        let bound = self.receiver(kind, &self_type, receiver, exit)?;
                        (Some(bound), rest)
                    }
                    _ => (None, args),
                };
                self.call_method(method, receiver, rest, into, span, exit)
            }
            HirExprKind::FieldAccess { object, field } => {
                let ty = object.ty.referent().clone();
                let (method, self_type) = self
                    .method(|imp| imp.self_type == ty, field)
                    .ok_or_else(|| Refused::new(span, "a call to a method only the host has"))?;
                let kind = method.self_param.clone().unwrap_or(HirSelfParam::Owned);
                let receiver = self.receiver(&kind, &self_type, object, exit)?;
                self.call_method(method, Some(receiver), args, into, span, exit)
            }
            _ => Err(Refused::new(
                span,
                "a call to a function only the run time knows",
            )),
        }
    }

    /// A slot or fresh place for a value of `ty`.
    pub(super) fn sink_for(&mut self, ty: &HirType, span: Span) -> Lowered<Sink> {
        match value_type(ty) {
            Some(mlir) => Ok(Sink::Slot(self.slot(mlir), mlir)),
            None => Ok(Sink::Place(self.fresh(ty, span)?)),
        }
    }

    fn deliver(&mut self, sink: &Sink, value: &str, span: Span) -> Lowered<()> {
        match sink {
            Sink::Slot(slot, ty) => {
                self.line(&format!("memref.store {value}, {slot}[] : memref<{ty}>"));
                Ok(())
            }
            Sink::Place(place) => self.store_leaf(place, value, span),
        }
    }

    /// The method `name` of the first impl `owns` picks, and that impl's `Self` type.
    fn method(
        &self,
        owns: impl Fn(&neuro_hir::HirImpl) -> bool,
        name: &str,
    ) -> Option<(&'f HirMethod, HirType)> {
        self.program.items.iter().find_map(|item| match item {
            HirItem::Impl(imp) if owns(imp) => imp
                .methods
                .iter()
                .find(|m| m.name == name)
                .map(|m| (m, imp.self_type.clone())),
            _ => None,
        })
    }

    /// `self` bound as the method takes it: borrowed, the receiver's own place; owned, a
    /// copy.
    fn receiver(
        &mut self,
        kind: &HirSelfParam,
        self_type: &HirType,
        receiver: &HirExpr,
        exit: &str,
    ) -> Lowered<Binding> {
        match kind {
            HirSelfParam::Ref | HirSelfParam::RefMut => {
                Ok(Binding::Place(self.place(receiver, exit)?))
            }
            HirSelfParam::Owned => self.argument(self_type, receiver, exit),
        }
    }

    fn call_method(
        &mut self,
        method: &'f HirMethod,
        receiver: Option<Binding>,
        args: &[HirExpr],
        into: Option<&Sink>,
        span: Span,
        exit: &str,
    ) -> Lowered<()> {
        let params: Vec<(&str, &HirType)> = method
            .params
            .iter()
            .map(|p| (p.name.as_str(), &p.ty))
            .collect();
        let mut bindings = Vec::with_capacity(params.len() + 1);
        if let Some(receiver) = receiver {
            bindings.push(("self".to_string(), receiver));
        }
        bindings.extend(self.arguments(&params, args, exit)?);
        let name = format!("{:p}", method as *const HirMethod);
        self.inlined(&name, bindings, &method.body, into, span)
    }

    /// Each parameter bound to its argument, in order.
    fn arguments(
        &mut self,
        params: &[(&str, &HirType)],
        args: &[HirExpr],
        exit: &str,
    ) -> Lowered<Vec<(String, Binding)>> {
        params
            .iter()
            .zip(args)
            .map(|((name, ty), arg)| Ok((name.to_string(), self.argument(ty, arg, exit)?)))
            .collect()
    }

    /// A parameter of type `ty` bound to `arg`: a scalar in a slot of its own, a non-scalar
    /// copied into fresh slots, a borrow, tensor, view or closure naming what `arg` names.
    pub(super) fn argument(&mut self, ty: &HirType, arg: &HirExpr, exit: &str) -> Lowered<Binding> {
        if let Some(mlir) = value_type(ty) {
            let value = self.expr(arg, exit)?;
            let slot = self.slot(mlir);
            self.line(&format!("memref.store {value}, {slot}[] : memref<{mlir}>"));
            return Ok(Binding::Slot {
                slot,
                ty: ty.clone(),
            });
        }
        if is_aggregate(ty) {
            let place = self.fresh(ty, arg.span)?;
            self.fill(&place, arg, exit)?;
            return Ok(Binding::Place(place));
        }
        self.bound(ty, arg, exit)
    }

    /// `body` emitted in place with `bindings` as its only names, its value stored into
    /// `into`, and `return` leaving to the code after it.
    pub(super) fn inlined(
        &mut self,
        name: &str,
        bindings: Vec<(String, Binding)>,
        body: &[HirStmt],
        into: Option<&Sink>,
        span: Span,
    ) -> Lowered<()> {
        if self.calls.iter().any(|call| call == name) {
            return Err(Refused::new(
                span,
                "a recursive call (a GPU thread's stack is too small to hold one)",
            ));
        }
        self.calls.push(name.to_string());
        let scopes = std::mem::replace(&mut self.scopes, vec![bindings]);
        let loops = std::mem::take(&mut self.loops);
        let returns = std::mem::replace(&mut self.returns, into.cloned());
        let done = self.block();
        let walked = self.arm(body, into, &done);
        self.scopes = scopes;
        self.loops = loops;
        self.returns = returns;
        self.calls.pop();
        walked?;
        self.branch(&done);
        self.start(&done);
        Ok(())
    }

    pub(super) fn closure_item(&self, name: &str, span: Span) -> Lowered<&'f HirClosure> {
        self.program
            .items
            .iter()
            .find_map(|item| match item {
                HirItem::Closure(closure) if closure.name == name => Some(closure),
                _ => None,
            })
            .ok_or_else(|| Refused::new(span, "a closure with no body"))
    }

    fn call_closure_named(
        &mut self,
        name: &str,
        captures: Vec<(String, Binding)>,
        args: &[HirExpr],
        into: Option<&Sink>,
        span: Span,
        exit: &str,
    ) -> Lowered<()> {
        let closure = self.closure_item(name, span)?;
        let params: Vec<(&str, &HirType)> = closure
            .params
            .iter()
            .map(|p| (p.name.as_str(), &p.ty))
            .collect();
        let mut bindings = captures;
        bindings.extend(self.arguments(&params, args, exit)?);
        self.inlined(&closure.name, bindings, &closure.body, into, span)
    }

    /// The closure `init` names: a closure literal, its captures taken where it stands (a
    /// borrowed one naming its source, one taken by value a copy), or a name bound to one.
    pub(super) fn closure_binding(&mut self, init: &HirExpr) -> Lowered<Binding> {
        match &init.kind {
            HirExprKind::Variable(name) => match self.lookup(name) {
                Some(binding @ Binding::Closure { .. }) => Ok(binding),
                _ => Err(Refused::new(
                    init.span,
                    "a function only the run time knows",
                )),
            },
            HirExprKind::Closure { name, captures } => {
                let mut bound = Vec::with_capacity(captures.len());
                for capture in captures {
                    let binding =
                        self.capture(&capture.name, &capture.ty, capture.borrowed, init.span)?;
                    bound.push((capture.name.clone(), binding));
                }
                Ok(Binding::Closure {
                    name: name.clone(),
                    captures: bound,
                })
            }
            _ => Err(Refused::new(
                init.span,
                "a function only the run time knows",
            )),
        }
    }

    /// What capture `name` of type `ty` binds inside the closure. A by-value scalar or
    /// non-scalar is copied now, so a later write to the source does not reach it.
    fn capture(
        &mut self,
        name: &str,
        ty: &HirType,
        borrowed: bool,
        span: Span,
    ) -> Lowered<Binding> {
        let Some(source) = self.lookup(name) else {
            return self.gathered_capture(name, ty, span);
        };
        if borrowed || !(value_type(ty).is_some() || is_aggregate(ty)) {
            return Ok(source);
        }
        let read = HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span);
        self.argument(ty, &read, "")
    }

    /// A non-scalar capture of a traversal's closure, which reaches the launcher as one
    /// parameter per scalar leaf, each named by the path to it (`p.x`, `t.0`, `a.3`).
    fn gathered_capture(&mut self, name: &str, ty: &HirType, span: Span) -> Lowered<Binding> {
        let ty = ty.referent();
        let place = self.fresh(ty, span)?;
        self.gather(&place, ty, name, span)?;
        Ok(Binding::Place(place))
    }

    fn gather(&mut self, place: &Place, ty: &HirType, path: &str, span: Span) -> Lowered<()> {
        let missing = || Refused::new(span, "a capture the launcher was not handed");
        if value_type(ty).is_some() {
            let Some(Binding::Param { value, .. }) = self.lookup(path) else {
                return Err(missing());
            };
            return self.store_leaf(place, &value, span);
        }
        match ty {
            HirType::Newtype { inner, .. } => self.gather(place, inner, path, span),
            HirType::Tuple(parts) => {
                for (index, part) in parts.iter().enumerate() {
                    let field = place.field(index).ok_or_else(missing)?;
                    self.gather(&field, part, &format!("{path}.{index}"), span)?;
                }
                Ok(())
            }
            HirType::Struct(name) => {
                let fields = self.struct_fields(name).ok_or_else(missing)?;
                for (index, field) in fields.iter().enumerate() {
                    let at = place.field(index).ok_or_else(missing)?;
                    self.gather(&at, &field.ty, &format!("{path}.{}", field.name), span)?;
                }
                Ok(())
            }
            HirType::Array { element, size } => {
                for index in 0..*size {
                    let position = self.assign(&format!("arith.constant {index} : index"));
                    let at = place.element(position).ok_or_else(missing)?;
                    self.gather(&at, element, &format!("{path}.{index}"), span)?;
                }
                Ok(())
            }
            _ => Err(missing()),
        }
    }

    /// The `partition` view `expr` denotes: a name bound to one, or `.slice(a..b)` of one.
    pub(super) fn slice_view(&mut self, expr: &HirExpr, exit: &str) -> Lowered<SliceView> {
        match &expr.kind {
            HirExprKind::Deref { operand } | HirExprKind::Reference { operand, .. } => {
                self.slice_view(operand, exit)
            }
            HirExprKind::Variable(name) => match self.lookup(name) {
                Some(Binding::Slice(view)) => Ok(view),
                _ => Err(Refused::new(
                    expr.span,
                    "a slice that is not a `partition` view",
                )),
            },
            HirExprKind::Call { callee, args } => {
                let (HirExprKind::FieldAccess { object, field }, [range]) =
                    (&callee.kind, args.as_slice())
                else {
                    return Err(Refused::new(
                        expr.span,
                        "a slice that is not a `partition` view",
                    ));
                };
                let HirExprKind::Range {
                    start,
                    end,
                    inclusive,
                } = &range.kind
                else {
                    return Err(Refused::new(
                        expr.span,
                        "a `.slice` of something other than a range",
                    ));
                };
                if field != "slice" {
                    return Err(Refused::new(
                        expr.span,
                        "a slice that is not a `partition` view",
                    ));
                }
                let view = self.slice_view(object, exit)?;
                self.sub_view(view, (start, end, *inclusive), expr.span, exit)
            }
            _ => Err(Refused::new(
                expr.span,
                "a slice that is not a `partition` view",
            )),
        }
    }

    /// `view.slice(start..end)`: the run from `start` to `end`, checked to lie inside the
    /// view in every build, as the host checks a slice's range.
    fn sub_view(
        &mut self,
        view: SliceView,
        (start, end, inclusive): (&HirExpr, &HirExpr, bool),
        span: Span,
        exit: &str,
    ) -> Lowered<SliceView> {
        let first = self.expr(start, exit)?;
        let first = self.widen_to_i64(&first, &start.ty, span)?;
        let last = self.expr(end, exit)?;
        let mut last = self.widen_to_i64(&last, &end.ty, span)?;
        if inclusive {
            let one = self.assign("arith.constant 1 : i64");
            last = self.assign(&format!("arith.addi {last}, {one} : i64"));
        }
        let ordered = self.assign(&format!("arith.cmpi ule, {first}, {last} : i64"));
        let inside = self.assign(&format!("arith.cmpi ule, {last}, {} : i64", view.len));
        let both = self.assign(&format!("arith.andi {ordered}, {inside} : i1"));
        self.guard(&both, INDEX_OUT_OF_BOUNDS);
        let base = self.assign(&format!("arith.addi {}, {first} : i64", view.base));
        let len = self.assign(&format!("arith.subi {last}, {first} : i64"));
        Ok(SliceView { base, len, ..view })
    }

    /// A method the language defines on a builtin receiver, computed here: `.len()` of a
    /// view or an array, a scalar's arithmetic methods, `checked_*` and `.to_checked`. The
    /// value of a scalar one, an empty string for one stored into `into` itself, `None`
    /// when the method is no builtin.
    fn builtin_method(
        &mut self,
        object: &HirExpr,
        method: &str,
        args: &[HirExpr],
        expr: &HirExpr,
        into: Option<&Sink>,
        exit: &str,
    ) -> Lowered<Option<String>> {
        let span = expr.span;
        if method == "len" && args.is_empty() {
            if let HirType::Array { size, .. } = object.ty.referent() {
                return Ok(Some(self.assign(&format!("arith.constant {size} : i64"))));
            }
            if matches!(object.ty.referent(), HirType::Slice(_)) {
                return Ok(Some(self.slice_view(object, exit)?.len));
            }
        }
        if let Some(value) = self.scalar_method(object, method, args, exit)? {
            return Ok(Some(value));
        }
        let checked = matches!(method, "checked_add" | "checked_sub" | "checked_mul");
        if !(checked && int_width(&object.ty).is_some()
            || method == "to_checked" && super::is_float(&object.ty))
        {
            return Ok(None);
        }
        let (Some(Sink::Place(option)), HirType::Enum(name)) = (into, &expr.ty) else {
            return Err(Refused::new(
                span,
                "a checked method whose `Option` has nowhere to go",
            ));
        };
        let (Some(some), Some(none)) = (
            self.variant_tag(name, "Some"),
            self.variant_tag(name, "None"),
        ) else {
            return Err(Refused::new(
                span,
                "a checked method without the prelude's `Option`",
            ));
        };
        let (value, failed, payload) = if checked {
            let [rhs] = args else {
                return Err(Refused::new(span, "a checked method of another arity"));
            };
            let mlir = scalar_type(&object.ty).unwrap_or("i64");
            let sign = if is_unsigned(&object.ty) { "u" } else { "s" };
            let op = &method["checked_".len()..];
            let lhs = self.expr(object, exit)?;
            let rhs = self.expr(rhs, exit)?;
            let pair = format!("!llvm.struct<({mlir}, i1)>");
            let both = self.assign(&format!(
                "\"llvm.intr.{sign}{op}.with.overflow\"({lhs}, {rhs}) : ({mlir}, {mlir}) -> {pair}"
            ));
            let value = self.assign(&format!("llvm.extractvalue {both}[0] : {pair}"));
            let failed = self.assign(&format!("llvm.extractvalue {both}[1] : {pair}"));
            (value, failed, object.ty.clone())
        } else {
            let target = self
                .option_payload(name, some)
                .ok_or_else(|| Refused::new(span, "a `.to_checked` to a non-integer"))?;
            let (value, failed) = self.checked_conversion(object, &target, span, exit)?;
            (value, failed, target)
        };
        let some = self.assign(&format!("arith.constant {some} : i32"));
        let none = self.assign(&format!("arith.constant {none} : i32"));
        let tag = self.assign(&format!("arith.select {failed}, {none}, {some} : i32"));
        let tag_place = option
            .tag()
            .ok_or_else(|| Refused::new(span, "an `Option` that is no enum"))?;
        self.store_leaf(&tag_place, &tag, span)?;
        let slot = option
            .payload(0, &payload)
            .ok_or_else(|| Refused::new(span, "an `Option` without a payload"))?;
        self.store_leaf(&slot, &value, span)?;
        Ok(Some(String::new()))
    }

    fn option_payload(&self, name: &str, some: usize) -> Option<HirType> {
        self.program.items.iter().find_map(|item| match item {
            HirItem::Enum(def) if def.name == name => def
                .variants
                .get(some)
                .and_then(|v| v.fields.first())
                .map(|f| f.ty.clone()),
            _ => None,
        })
    }

    /// `x.to_checked::<I>()` as the host computes it: a half widened to `f32`, truncated
    /// toward zero, in range when the truncation lies in `[MIN, MAX + 1)` (which a NaN never
    /// does), and then converted. The integer, and whether it failed.
    fn checked_conversion(
        &mut self,
        object: &HirExpr,
        target: &HirType,
        span: Span,
        exit: &str,
    ) -> Lowered<(String, String)> {
        let bits = int_width(target)
            .ok_or_else(|| Refused::new(span, "a `.to_checked` to a non-integer"))?;
        let to = scalar_type(target).unwrap_or("i64");
        let mut from = scalar_type(&object.ty).unwrap_or("f64");
        let mut value = self.expr(object, exit)?;
        if super::is_half(&object.ty) {
            value = self.assign(&format!("arith.extf {value} : {from} to f32"));
            from = "f32";
        }
        let truncated = self.assign(&format!("math.trunc {value} : {from}"));
        let (lo, hi) = if is_unsigned(target) {
            (0.0, 2f64.powi(bits as i32))
        } else {
            (-(2f64.powi(bits as i32 - 1)), 2f64.powi(bits as i32 - 1))
        };
        let float = |v: f64| match from {
            "f32" => format!("arith.constant 0x{:08X} : f32", (v as f32).to_bits()),
            _ => format!("arith.constant 0x{:016X} : f64", v.to_bits()),
        };
        let lo = self.assign(&float(lo));
        let hi = self.assign(&float(hi));
        let above = self.assign(&format!("arith.cmpf oge, {truncated}, {lo} : {from}"));
        let below = self.assign(&format!("arith.cmpf olt, {truncated}, {hi} : {from}"));
        let inside = self.assign(&format!("arith.andi {above}, {below} : i1"));
        let all = self.assign("arith.constant true");
        let failed = self.assign(&format!("arith.xori {inside}, {all} : i1"));
        let convert = if is_unsigned(target) {
            "fptoui"
        } else {
            "fptosi"
        };
        // Saturating, so a value that failed converts to something defined before it is
        // left in the payload nobody reads.
        let converted = self.assign(&format!(
            "llvm.call_intrinsic \"llvm.{convert}.sat.{to}.{from}\"({truncated}) : ({from}) -> {to}"
        ));
        Ok((converted, failed))
    }
}
