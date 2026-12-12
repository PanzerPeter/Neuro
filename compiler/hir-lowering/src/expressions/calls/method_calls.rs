//! Method calls: user methods, the tensor accessors (gradients, casts, shapes, flat views),
//! the string views and iterators, and the remaining builtin methods.

use super::{PARSE_ERROR_ENUM, RESULT_ENUM, coerce_to_params, sliceable_element};
use crate::expressions::grid::PARTITION_METHOD;
use crate::expressions::{
    CHAR_AT_METHOD, CHARS_METHOD, CHARS_OFFSET_FIELD, CHARS_STRUCT, CLONE_METHOD, DEVICE_TYPE_NAME,
    SLICE_METHOD, TENSOR_TO_METHOD,
};
use crate::{Lowerer, LoweringError, is_float, is_integer};
use ast_types::{BinaryOp, Expr};
use neuro_hir::{AxisNames, HirExpr, HirExprKind, HirFieldInit, HirStmt, HirTensorAxis, HirType};
use shared_types::Literal;

impl Lowerer {
    /// Lower `instance.method(args)`: a struct method (or the `.clone()` builtin on a
    /// `Clone` struct), or a compiler-known intrinsic on a builtin receiver.
    pub(crate) fn lower_method_call(
        &mut self,
        object: &Expr,
        method: &str,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
        expected: Option<&HirType>,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let object = self.lower_expr(object, None)?;
        // Inside an instance's own bodies this call is the only thing that reaches them.
        self.ensure_deferred_method(&object.ty, method)?;
        if crate::safetensors::is_safetensors_method(&object.ty, method) {
            let object = crate::expressions::coercion::auto_deref(object);
            return self.lower_safetensors_method(object, method, args, expected, span);
        }
        if method == CLONE_METHOD
            && let Some(copy) = self.clone_of_declared_param(&object, span)
        {
            return Ok(copy);
        }
        // Mirrors the checker: the receiver is read through every borrow.
        let object = crate::expressions::coercion::auto_deref(object);
        let recv = object.ty.clone();

        // `for x in v.rev()` over an array or `Vec` held by value: the head is the receiver,
        // which the loop walks from the end.
        if self.rev_head == Some(span) && crate::iteration::walks_reversed(&recv) {
            self.rev_head = None;
            return Ok(object);
        }

        // `.chars()` is the one intrinsic that produces a value the HIR can already
        // build: the prelude declares the iterator, so the call becomes its literal and
        // no backend learns that `.chars()` exists.
        if method == CHARS_METHOD && matches!(recv.referent(), HirType::String) {
            return self.lower_chars_iterator(object, span);
        }
        if (method == LINES_METHOD || method == SPLIT_METHOD)
            && matches!(recv.referent(), HirType::String)
        {
            return self.lower_text_pieces(object, method, args, span);
        }
        if let Some(iterator) = self.lower_container_iterator(&object, method, span)? {
            return Ok(iterator);
        }

        // The shape-manipulation intrinsics consume an owned tensor and read a borrowed one.
        // Their arguments are never lowered as values: `.permute([height])` names an axis,
        // not a variable.
        if crate::tensor_shape::is_shape_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            let object = crate::tensor_shape::owned_unless_lent(object, method);
            return self.lower_tensor_shape_cast(object, method, args, span);
        }
        // `.as_shape::<[...]>()` narrows an owned tensor to a written shape.
        if method == AS_SHAPE_METHOD
            && let HirType::Tensor { .. } = recv
            && let [ast_types::GenericArg::Shape { dims, .. }] = type_args
        {
            return self.lower_as_shape(object, dims, span);
        }

        // `.detach()` consumes an owned tensor and copies a borrowed one, which it then
        // hands on as it would an owned one.
        if method == DETACH_METHOD && matches!(recv.referent(), HirType::Tensor { .. }) {
            let receiver = crate::tensor_shape::owned_unless_lent(object, method);
            let ty = receiver.ty.clone();
            let kind = HirExprKind::TensorDetach {
                receiver: Box::new(receiver),
            };
            return Ok(HirExpr::new(kind, ty, span));
        }

        // `.cast::<U>()` converts each element as `as` does. Its receiver is taken as an
        // operator takes an operand: an owned tensor is consumed and a borrowed one read.
        if method == CAST_METHOD
            && let HirType::Tensor { shape, names, .. } = recv.referent()
            && let [ast_types::GenericArg::Type(target)] = type_args
        {
            let ty = HirType::Tensor {
                element: Box::new(self.resolve_type(target)?),
                shape: shape.clone(),
                names: names.clone(),
            };
            let kind = HirExprKind::Cast {
                value: Box::new(object),
            };
            return Ok(HirExpr::new(kind, ty, span));
        }

        // `.item()` is the index `t[]` with no axes, which the surface cannot spell: one
        // element at offset zero, read through a borrow as any index is.
        if method == ITEM_METHOD
            && let HirType::Tensor { element, shape, .. } = recv.referent()
            && shape.is_empty()
        {
            let element = (**element).clone();
            let kind = HirExprKind::TensorIndex {
                object: Box::new(object),
                axes: Vec::new(),
            };
            return Ok(HirExpr::new(kind, element, span));
        }

        if method == FLAT_METHOD
            && let HirType::Tensor { element, shape, .. } = recv.referent()
        {
            let element = (**element).clone();
            let shape = shape.clone();
            return self.lower_tensor_flat(object, element, &shape, args, span);
        }

        if method == PARTITION_METHOD
            && self.in_kernel
            && matches!(recv, HirType::Reference { mutable: true, .. })
        {
            return self.lower_kernel_partition(object, args, span);
        }

        // A reduction reads its receiver rather than consuming it, so a borrowed one is
        // lowered here too. Its `axis:` argument is never lowered as a value:
        // `.sum(axis: width)` names an axis, not a variable.
        if crate::tensor_reduce::is_reduce_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_tensor_reduce(object, method, args, span);
        }

        // The mask methods: the reductions and `.is_nan()` read the receiver, `.select` takes
        // its operands as an operator does.
        if crate::tensor_masks::is_mask_method(&recv, method) {
            return self.lower_mask_method(object, method, args, span);
        }

        // Elementwise math reads a tensor receiver too, and takes a float scalar by value,
        // as the checker does.
        if let Some(op) = crate::elementwise_math::math_op(method)
            && (matches!(recv.referent(), HirType::Tensor { .. }) || is_float(&recv))
        {
            return self.lower_elementwise_math(object, op, args, span);
        }

        // A functional traversal reads its receiver too. Every argument IS a value here,
        // so they are lowered by the shared path rather than read as syntax.
        if crate::tensor_apply::is_apply_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_tensor_apply(object, method, args, span);
        }

        // A gather reads its receiver; its indices are a value and its axis a constant.
        if method == crate::tensor_gather::GATHER_METHOD
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_gather(object, args, span);
        }

        // `.split_at` takes its receiver as a shape cast does, and its arguments are constants.
        if method == crate::tensor_join::SPLIT_AT_METHOD
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_split_at(object, args, span);
        }

        // A selection reads its receiver too, and its arguments are never lowered as
        // values: `.topk(k: 5, axis: classes)` names a width and an axis, not variables.
        if crate::tensor_sort::is_sort_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_tensor_sort(object, method, args, span);
        }

        if let Some(key) = self.generic_method_key(recv.referent(), method) {
            let lowered_args = self.lower_generic_method_args(&key, type_args, args)?;
            let (name, params, ret) =
                self.instantiate_generic_method(&key, type_args, &lowered_args, span)?;
            let lowered_args = coerce_to_params(lowered_args, &params);
            let callee = HirExpr::new(
                HirExprKind::FieldAccess {
                    object: Box::new(object),
                    field: name,
                },
                ret.clone(),
                span,
            );
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args: lowered_args,
                },
                ret,
                span,
            ));
        }

        if let Some(lowered) = self.lower_supplied_trait_method(&object, method, args, span)? {
            return Ok(lowered);
        }
        if let Some(lowered) = self.lower_range_intrinsic(&object, method, args, span)? {
            return Ok(lowered);
        }

        let impl_receiver = match recv.referent() {
            HirType::Struct(name) => Some(name.clone()),
            // An enum's own method; anything else on an enum is the compiler-known
            // `Option` / `Result` surface, lowered as a builtin below.
            HirType::Enum(name) | HirType::Newtype { name, .. }
                if self
                    .impl_methods
                    .get(name)
                    .is_some_and(|m| m.contains_key(method)) =>
            {
                Some(name.clone())
            }
            _ => None,
        };
        // An iterator with no method of the name is given the prelude adapter, as the
        // checker types it.
        if let Some(name) = &impl_receiver
            && crate::iterator_adapters::is_iterator_adapter(method)
            && !self
                .impl_methods
                .get(name)
                .is_some_and(|m| m.contains_key(method))
            && self
                .trait_impls
                .contains(&(crate::iteration::ITERATOR_TRAIT.to_string(), name.clone()))
        {
            return self.lower_iterator_adapter(object, method, args, span);
        }
        // Mirrors the checker: one trait implemented once per argument list (`add`,
        // `add#2`) is called as its operator is, the argument picking the impl.
        if let Some(name) = &impl_receiver
            && let [arg] = args
            && let Some(dispatches) = self.trait_arg_dispatches(name, method)
        {
            let (dispatch, typed) = self.select_operator_dispatch(dispatches, arg, false)?;
            self.ensure_deferred_method(&object.ty, &dispatch.method)?;
            let arg = match typed {
                Some(lowered) if lowered.ty == dispatch.rhs_param => lowered,
                _ => self.lower_expr(arg, Some(&dispatch.rhs_param))?,
            };
            return self.build_operator_call(object, arg, dispatch, span);
        }
        let (lowered_args, result_ty) = if let Some(struct_name) = impl_receiver {
            if let Some(mangled) = self
                .impl_methods
                .get(&struct_name)
                .and_then(|m| m.get(method))
                .cloned()
            {
                let (params, ret) = self.functions.get(&mangled).cloned().ok_or_else(|| {
                    LoweringError::UnresolvedCall {
                        target: mangled.clone(),
                    }
                })?;
                // params[0] is the implicit `self`; callers pass only the rest.
                let visible = if params.is_empty() {
                    &params[..]
                } else {
                    &params[1..]
                };
                let args = self.lower_args(args, visible)?;
                let ret =
                    crate::extents::instantiate_result(self.extent_sigs.get(&mangled), &args, ret);
                (args, ret)
            } else if method == CLONE_METHOD && self.clone_structs.contains(&struct_name) {
                (self.lower_args(args, &[])?, HirType::Struct(struct_name))
            } else {
                return Err(LoweringError::UnresolvedCall {
                    target: format!("{}.{}", struct_name, method),
                });
            }
        } else if let HirType::DynObject(trait_name, assoc) = recv.referent() {
            // Dynamic dispatch: the call is typed from the trait's declaration,
            // no implementor is named here, since the concrete method is selected at
            // runtime through the vtable. The backend keys off the receiver's type.
            let (trait_name, assoc) = (trait_name.clone(), assoc.clone());
            let (params, ret) = self.dyn_method_signature(&trait_name, &assoc, method)?;
            (self.lower_args(args, &params)?, ret)
        } else if method == SLICE_METHOD && sliceable_element(recv.referent()).is_some() {
            // `.slice(range)` borrows the receiver's buffer, so it is a slice intrinsic
            // on every contiguous container, a `Vec` included, whose own method surface
            // acts on the header rather than handing out a view into it.
            self.lower_sequence_slice(&recv, args)?
        } else if matches!(recv.referent(), HirType::Collection { .. }) {
            self.lower_collection_method(&recv, method, args)?
        } else {
            self.lower_builtin_method(&recv, method, type_args, args)?
        };

        // The method-name callee is a synthetic node (the language has no first-class
        // method value); it carries the call's result type as a convenience for
        // backends that key dispatch off the field name and receiver type.
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(object),
                field: method.to_string(),
            },
            result_ty.clone(),
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: lowered_args,
            },
            result_ty,
            span,
        ))
    }

    /// The impls `type_name.method(arg)` picks among when the type implements one trait
    /// once per argument list, in impl order; `None` with one impl.
    fn trait_arg_dispatches(
        &self,
        type_name: &str,
        method: &str,
    ) -> Option<Vec<crate::OpDispatch>> {
        let own = self.impl_methods.get(type_name)?;
        if !own.contains_key(&format!("{method}#2")) {
            return None;
        }
        let names = std::iter::once(method.to_string())
            .chain((2..).map(|n| format!("{method}#{n}")))
            .map_while(|name| own.get(&name).map(|mangled| (name, mangled)));
        Some(
            names
                .filter_map(|(name, mangled)| {
                    let (params, ret) = self.functions.get(mangled)?;
                    Some(crate::OpDispatch {
                        method: name,
                        rhs_param: params.get(1)?.clone(),
                        result: ret.clone(),
                    })
                })
                .collect(),
        )
    }

    /// `t.flat(i)` as the index `t[i / s0, (i / s1) % e1, ...]` over the row-major strides,
    /// which every backend already lowers and bounds-checks: the first axis is in range
    /// exactly when `i` is below the element count. A tensor with an empty axis has no
    /// element to wrap onto, so that axis takes the unwrapped quotient and fails its check.
    pub(super) fn lower_tensor_flat(
        &mut self,
        object: HirExpr,
        element: HirType,
        shape: &[Option<usize>],
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let position = self
            .lower_args(args, &[HirType::U64])?
            .into_iter()
            .next()
            .ok_or_else(|| LoweringError::Malformed {
                detail: "`.flat` expects a position".to_string(),
            })?;
        let u64_expr = |kind| HirExpr::new(kind, HirType::U64, span);
        let literal =
            |value: usize| u64_expr(HirExprKind::Literal(Literal::Integer(value as i128, None)));
        let binary = |op, left: HirExpr, right: HirExpr| {
            u64_expr(HirExprKind::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            })
        };

        let mut stmts = Vec::new();
        // A dynamic extent is read from the receiver at run time. A temporary receiver is bound
        // first, so the reads and the index see one tensor.
        let object = if shape.iter().any(Option::is_none) && !crate::tensor_index::is_place(&object)
        {
            let owner = self.fresh_extent_temp();
            let ty = object.ty.clone();
            stmts.push(HirStmt::VarDecl {
                name: owner.clone(),
                ty: ty.clone(),
                init: Some(object),
                mutable: false,
                span,
            });
            HirExpr::new(HirExprKind::Variable(owner), ty, span)
        } else {
            object
        };
        let source = crate::extents::borrow(object.clone());
        let extent_of = |axis: usize| match shape[axis] {
            Some(value) => literal(value),
            None => crate::extents::extent_read(source.clone(), axis, span),
        };

        let read = if shape.len() > 1 {
            let name = format!("__flat_{}", self.flat_counter);
            self.flat_counter += 1;
            stmts.push(HirStmt::VarDecl {
                name: name.clone(),
                ty: HirType::U64,
                init: Some(position),
                mutable: false,
                span,
            });
            u64_expr(HirExprKind::Variable(name))
        } else {
            position
        };
        let mut axes = Vec::with_capacity(shape.len());
        for axis in 0..shape.len() {
            let behind = &shape[axis + 1..];
            let mut index = read.clone();
            if behind.iter().any(Option::is_none) {
                let stride = (axis + 1..shape.len())
                    .map(extent_of)
                    .reduce(|left, right| binary(BinaryOp::Multiply, left, right))
                    .unwrap_or_else(|| literal(1));
                index = binary(BinaryOp::Divide, index, stride);
            } else {
                let stride: usize = behind.iter().flatten().map(|&e| e.max(1)).product();
                if stride > 1 {
                    index = binary(BinaryOp::Divide, index, literal(stride));
                }
            }
            // The first axis is the whole tensor's bound, so it needs no modulo; a static
            // zero extent has no element to read, so it needs none either.
            if axis > 0 && shape[axis] != Some(0) {
                index = binary(BinaryOp::Modulo, index, extent_of(axis));
            }
            axes.push(HirTensorAxis::Position(index));
        }
        let index = HirExpr::new(
            HirExprKind::TensorIndex {
                object: Box::new(object),
                axes,
            },
            element.clone(),
            span,
        );
        if stmts.is_empty() {
            return Ok(index);
        }
        stmts.push(HirStmt::Expr(index));
        Ok(HirExpr::new(HirExprKind::Block { stmts }, element, span))
    }

    /// Build the `Chars` iterator `text.chars()` yields: a borrow of the receiver's UTF-8
    /// bytes paired with a byte cursor at zero.
    pub(crate) fn lower_chars_iterator(
        &mut self,
        receiver: HirExpr,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let offset = text_field(CHARS_OFFSET_FIELD, zero_offset(span));
        Ok(text_iterator(CHARS_STRUCT, receiver, vec![offset], span))
    }

    /// Build the iterator `text.lines()` or `text.split(sep)` yields: a borrow of the
    /// receiver, the separator for `.split`, and a cursor at the first piece.
    pub(super) fn lower_text_pieces(
        &mut self,
        receiver: HirExpr,
        method: &str,
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let start = text_field(TEXT_START_FIELD, zero_offset(span));
        if method == LINES_METHOD {
            return Ok(text_iterator(LINES_STRUCT, receiver, vec![start], span));
        }
        let [separator] = args else {
            return Err(LoweringError::Malformed {
                detail: "`.split` takes one separator argument".to_string(),
            });
        };
        let separator = self.lower_expr(separator, Some(&string_view()))?;
        let done = HirExpr::new(
            HirExprKind::Literal(Literal::Boolean(false)),
            HirType::Bool,
            span,
        );
        let fields = vec![
            text_field(SPLIT_SEPARATOR_FIELD, separator),
            start,
            text_field(SPLIT_DONE_FIELD, done),
        ];
        Ok(text_iterator(SPLIT_STRUCT, receiver, fields, span))
    }

    /// Lower `seq.slice(range)` on an array, `Vec`, or slice: the single range argument
    /// and the `&[T]` view it yields.
    pub(super) fn lower_sequence_slice(
        &mut self,
        recv: &HirType,
        args: &[Expr],
    ) -> Result<(Vec<HirExpr>, HirType), LoweringError> {
        let element =
            sliceable_element(recv.referent()).ok_or_else(|| LoweringError::Malformed {
                detail: format!("`{}` cannot be sliced", recv),
            })?;
        let arg = args.first().ok_or_else(|| LoweringError::Malformed {
            detail: "`.slice` expects a range argument".to_string(),
        })?;
        let range = self.lower_slice_range(arg)?;
        let slice_ty = HirType::Reference {
            inner: Box::new(HirType::Slice(Box::new(element))),
            mutable: false,
        };
        Ok((vec![range], slice_ty))
    }

    /// Resolve a compiler-known intrinsic on a builtin (non-struct) receiver,
    /// returning the lowered arguments and the result type.
    pub(crate) fn lower_builtin_method(
        &mut self,
        recv: &HirType,
        method: &str,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
    ) -> Result<(Vec<HirExpr>, HirType), LoweringError> {
        // String intrinsics auto-deref through `&string`, so match on the referent.
        match (recv.referent(), method) {
            (HirType::String, "len") => Ok((self.lower_args(args, &[])?, HirType::U64)),
            (HirType::String, "clone") => Ok((self.lower_args(args, &[])?, HirType::String)),
            // `.slice` indexes bytes and `.char_slice` codepoints, but both take one
            // range and yield the same borrowed `&string`; the index unit is a backend
            // concern, so the lowering is shared.
            (HirType::String, method @ ("slice" | "char_slice")) => {
                let arg = args.first().ok_or_else(|| LoweringError::Malformed {
                    detail: format!("string.{} expects a range argument", method),
                })?;
                let range = self.lower_slice_range(arg)?;
                let slice_ty = HirType::Reference {
                    inner: Box::new(HirType::String),
                    mutable: false,
                };
                Ok((vec![range], slice_ty))
            }
            // `string.parse::<T>()`: nullary, `Result<T, ParseError>` over the turbofish's
            // type, which the checker has already required to be parsable.
            (HirType::String, "parse") => {
                let [ast_types::GenericArg::Type(target)] = type_args else {
                    return Err(LoweringError::Malformed {
                        detail: "`.parse` expects one type argument".to_string(),
                    });
                };
                let target = self.resolve_type(target)?;
                let error = HirType::Enum(PARSE_ERROR_ENUM.to_string());
                let result = self.instantiate_generic_enum(
                    RESULT_ENUM,
                    &[crate::MonoArg::Type(target), crate::MonoArg::Type(error)],
                )?;
                Ok((self.lower_args(args, &[])?, HirType::Enum(result)))
            }
            // The prelude-private decode step behind `Chars::next`. The semantic pass has
            // already refused it to every module but the prelude's own.
            (HirType::String, CHAR_AT_METHOD) => {
                let args = self.lower_args(args, &[HirType::U64])?;
                Ok((args, HirType::Char))
            }
            (HirType::Array { .. } | HirType::Slice(_), "len") => {
                Ok((self.lower_args(args, &[])?, HirType::U64))
            }
            // `float.is_nan()`: nullary, `bool`. A value receiver only, matching the
            // integer intrinsics below.
            (_, "is_nan") if is_float(recv) => Ok((self.lower_args(args, &[])?, HirType::Bool)),
            // The checker has already refused an unsigned receiver.
            (_, "abs") if is_integer(recv) => Ok((self.lower_args(args, &[])?, recv.clone())),
            (
                _,
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add"
                | "saturating_sub" | "saturating_mul" | "shr",
            ) if is_integer(recv) => {
                let args = self.lower_args(args, std::slice::from_ref(recv))?;
                Ok((args, recv.clone()))
            }
            // `float.to_checked::<T>()`: nullary, `Option<T>` over the turbofish's integer
            // type, which the checker has already required.
            (_, "to_checked") if is_float(recv) => {
                let [ast_types::GenericArg::Type(target)] = type_args else {
                    return Err(LoweringError::Malformed {
                        detail: "`.to_checked` expects one type argument".to_string(),
                    });
                };
                let target = self.resolve_type(target)?;
                let result = self.option_of(target)?;
                Ok((self.lower_args(args, &[])?, result))
            }
            (_, "checked_add" | "checked_sub" | "checked_mul") if is_integer(recv) => {
                let args = self.lower_args(args, std::slice::from_ref(recv))?;
                let result = self.option_of(recv.clone())?;
                Ok((args, result))
            }
            // `tensor.clone()`: nullary, and the same tensor type as the receiver.
            // Auto-derefs `&Tensor<T, S>`, so the result is the referent, not the borrow.
            (tensor @ HirType::Tensor { .. }, CLONE_METHOD) => {
                let cloned = tensor.clone();
                Ok((self.lower_args(args, &[])?, cloned))
            }
            // `tensor.grad()`: a shared borrow of the receiver's gradient, typed like the
            // receiver's tensor, owned or borrowed.
            (tensor @ HirType::Tensor { .. }, GRAD_METHOD) => {
                let view = HirType::Reference {
                    inner: Box::new(tensor.clone()),
                    mutable: false,
                };
                Ok((self.lower_args(args, &[])?, view))
            }
            // `tensor.hessian()`: a shared borrow of the receiver's second derivative,
            // shaped like the receiver twice over.
            (HirType::Tensor { element, shape, .. }, HESSIAN_METHOD) => {
                let hessian = HirType::Tensor {
                    element: element.clone(),
                    shape: shape.iter().chain(shape).copied().collect(),
                    names: AxisNames::default(),
                };
                let view = HirType::Reference {
                    inner: Box::new(hessian),
                    mutable: false,
                };
                Ok((self.lower_args(args, &[])?, view))
            }
            (HirType::Tensor { .. }, ZERO_GRAD_METHOD) => {
                Ok((self.lower_args(args, &[])?, HirType::Void))
            }
            // `tensor.to(device)`: one `Device` argument, and the receiver's own type
            // back. A borrow cannot be consumed, so this matches `recv` rather than the
            // referent, exactly as the type checker does.
            (HirType::Tensor { .. }, TENSOR_TO_METHOD)
                if !matches!(recv, HirType::Reference { .. }) =>
            {
                let device = HirType::Enum(DEVICE_TYPE_NAME.to_string());
                self.transfers = true;
                Ok((self.lower_args(args, &[device])?, recv.clone()))
            }
            _ => Err(LoweringError::UnresolvedCall {
                target: format!("{}.{}", recv, method),
            }),
        }
    }
}

/// `string.lines()` and `string.split(sep)`, the prelude iterators they build, and the
/// fields the lowering fills in beside the borrowed `source`.
pub(super) const LINES_METHOD: &str = "lines";
pub(super) const SPLIT_METHOD: &str = "split";
pub(super) const LINES_STRUCT: &str = "Lines";
pub(super) const SPLIT_STRUCT: &str = "Split";
pub(super) const TEXT_SOURCE_FIELD: &str = "source";
pub(super) const TEXT_START_FIELD: &str = "start";
pub(super) const SPLIT_SEPARATOR_FIELD: &str = "separator";
pub(super) const SPLIT_DONE_FIELD: &str = "done";

/// The immutable borrow `&string`.
pub(super) fn string_view() -> HirType {
    HirType::Reference {
        inner: Box::new(HirType::String),
        mutable: false,
    }
}

/// A `u64` zero, where a text iterator's cursor starts.
fn zero_offset(span: shared_types::Span) -> HirExpr {
    HirExpr::new(
        HirExprKind::Literal(Literal::Integer(0, None)),
        HirType::U64,
        span,
    )
}

fn text_field(name: &str, value: HirExpr) -> HirFieldInit {
    let span = value.span;
    HirFieldInit {
        name: name.to_string(),
        value: Box::new(value),
        span,
    }
}

/// The prelude iterator `name` over `receiver`'s text, its `source` field a borrow of the
/// receiver followed by `rest`.
///
/// The borrow is what keeps the iterator from consuming the string. An immutable borrow
/// of a `string` IS the fat pointer by value, so it holds a temporary receiver
/// (`(a + b).chars()`) exactly as safely as it holds a named one.
fn text_iterator(
    name: &str,
    receiver: HirExpr,
    rest: Vec<HirFieldInit>,
    span: shared_types::Span,
) -> HirExpr {
    let source = match receiver.ty {
        HirType::Reference { .. } => receiver,
        _ => HirExpr::new(
            HirExprKind::Reference {
                operand: Box::new(receiver),
                mutable: false,
            },
            string_view(),
            span,
        ),
    };
    let mut fields = vec![text_field(TEXT_SOURCE_FIELD, source)];
    fields.extend(rest);
    HirExpr::new(
        HirExprKind::StructLiteral {
            name: name.to_string(),
            fields,
            base: None,
        },
        HirType::Struct(name.to_string()),
        span,
    )
}

/// Gradient accessors on a tensor. `.backward()` is a statement, which the block lowering
/// pairs with its `@grad` call, never an expression.
pub(super) const GRAD_METHOD: &str = "grad";
pub(super) const HESSIAN_METHOD: &str = "hessian";
pub(super) const ZERO_GRAD_METHOD: &str = "zero_grad";
pub(super) const DETACH_METHOD: &str = "detach";

/// `tensor.cast::<U>()`, the element conversion.
pub(super) const CAST_METHOD: &str = "cast";
pub(super) const ITEM_METHOD: &str = "item";
pub(super) const AS_SHAPE_METHOD: &str = "as_shape";
pub(super) const FLAT_METHOD: &str = "flat";
pub(super) const SHAPE_RANK_METHOD: &str = "rank";
pub(super) const SHAPE_COUNT_METHOD: &str = "count";

#[cfg(test)]
mod tests {
    use super::{text_field, text_iterator, zero_offset};
    use neuro_hir::{HirExpr, HirExprKind, HirType};
    use shared_types::{Literal, Span};

    /// An owned receiver is borrowed into `source`, which comes first, and the other
    /// fields follow in the order given.
    #[test]
    fn a_text_iterator_borrows_an_owned_receiver_first() {
        let span = Span::new(0, 3);
        let text = HirExpr::new(
            HirExprKind::Literal(Literal::String("a,b".to_string())),
            HirType::String,
            span,
        );
        let built = text_iterator(
            "Lines",
            text,
            vec![text_field("start", zero_offset(span))],
            span,
        );
        assert_eq!(built.ty, HirType::Struct("Lines".to_string()));
        let HirExprKind::StructLiteral { name, fields, .. } = &built.kind else {
            panic!("expected a struct literal, got {built:?}");
        };
        assert_eq!(name, "Lines");
        let names: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["source", "start"]);
        assert!(matches!(
            fields[0].value.kind,
            HirExprKind::Reference { mutable: false, .. }
        ));
    }
}
