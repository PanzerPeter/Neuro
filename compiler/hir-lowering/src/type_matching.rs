//! Matching a declared type against a lowered one, which infers the arguments of a generic
//! call, and resolving the extents a type is written with.

use std::collections::{HashMap, HashSet};

use neuro_hir::{AxisNames, HirType};
use shared_types::Span;

use super::errors::{LoweringError, instance_check, malformed};
use super::{Chain, Lowerer, MAX_INSTANCE_DEPTH, MonoArg, tensor_shape};

impl Lowerer {
    /// Unify a generic template's parameter annotation against a concrete argument type,
    /// recording each type parameter's binding in `subst`. The program is already
    /// well-typed, so the structures always align; positions that mention no type
    /// parameter contribute no binding.
    pub(super) fn unify_ast_hir(
        &self,
        param: &ast_types::Type,
        arg: &HirType,
        gnames: &HashSet<String>,
        cnames: &HashSet<String>,
        subst: &mut HashMap<String, HirType>,
        const_subst: &mut HashMap<String, u64>,
    ) {
        match (param, arg) {
            (ast_types::Type::Named(ident), _) if gnames.contains(&ident.name) => {
                subst
                    .entry(ident.name.clone())
                    .or_insert_with(|| arg.clone());
            }
            (
                ast_types::Type::Reference { inner: pi, .. },
                HirType::Reference { inner: ai, .. },
            ) => self.unify_ast_hir(pi, ai, gnames, cnames, subst, const_subst),
            (
                ast_types::Type::Array {
                    element: pe,
                    size: psize,
                    ..
                },
                HirType::Array {
                    element: ae,
                    size: asize,
                },
            ) => {
                // A const-parameter length binds that parameter to the argument's length.
                if let ast_types::ArraySize::Const(id) = psize
                    && cnames.contains(&id.name)
                {
                    const_subst.entry(id.name.clone()).or_insert(*asize as u64);
                }
                self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst)
            }
            // A tensor parameter's shape binds every extent parameter it names to the
            // argument's extent at that axis, which is what makes `matmul<M, N, K>` infer
            // its three extents from two arguments, and its splice to the axes between.
            (
                ast_types::Type::Tensor {
                    element_type: pe,
                    shape: pshape,
                    ..
                },
                HirType::Tensor {
                    element: ae,
                    shape: ashape,
                    names,
                },
            ) => {
                // A splice takes the axes the entries around it leave over, as the
                // checker's unification splits them; the template holds at most one.
                let at = pshape
                    .iter()
                    .position(|dim| matches!(dim.extent, ast_types::TensorExtent::Splice(_)));
                let (before, after) = match at {
                    Some(at) => (at, pshape.len() - at - 1),
                    None => (pshape.len(), 0),
                };
                if before + after > ashape.len() || (at.is_none() && pshape.len() != ashape.len()) {
                    return;
                }
                let taken = before..ashape.len() - after;
                let aligned = pshape.iter().take(before).zip(&ashape[..before]).chain(
                    pshape
                        .iter()
                        .skip(before + 1)
                        .zip(&ashape[ashape.len() - after..]),
                );
                for (dim, extent) in aligned {
                    // A `?` argument axis carries no value, so it binds no shape parameter;
                    // the checker has already refused the call that would need one.
                    let (ast_types::TensorExtent::Param(id), Some(extent)) = (&dim.extent, extent)
                    else {
                        continue;
                    };
                    if cnames.contains(&id.name) {
                        const_subst.entry(id.name.clone()).or_insert(*extent as u64);
                    }
                }
                if let Some(at) = at
                    && let ast_types::TensorExtent::Splice(id) = &pshape[at].extent
                    && gnames.contains(&id.name)
                {
                    let names = names.0.get(taken.clone()).map(<[_]>::to_vec);
                    let names = names.unwrap_or_else(|| vec![None; taken.len()]);
                    subst.entry(id.name.clone()).or_insert_with(|| {
                        crate::types::shape_carrier(ashape[taken].to_vec(), AxisNames(names))
                    });
                }
                self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst)
            }
            // `&[T]` takes a slice, an array or a `Vec`, as the checker's unification does.
            (
                ast_types::Type::Slice { element: pe, .. },
                HirType::Slice(ae) | HirType::Array { element: ae, .. },
            ) => self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst),
            (
                ast_types::Type::Slice { element: pe, .. },
                HirType::Collection {
                    kind: neuro_hir::HirCollectionKind::Vec,
                    args,
                },
            ) => {
                if let [ae] = args.as_slice() {
                    self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst);
                }
            }
            (ast_types::Type::Tuple { elements: pe, .. }, HirType::Tuple(ae))
                if pe.len() == ae.len() =>
            {
                for (p, a) in pe.iter().zip(ae) {
                    self.unify_ast_hir(p, a, gnames, cnames, subst, const_subst);
                }
            }
            (
                ast_types::Type::Function {
                    params: pp,
                    ret: pr,
                    ..
                },
                HirType::Function {
                    params: ap,
                    ret: ar,
                },
            ) if pp.len() == ap.len() => {
                for (p, a) in pp.iter().zip(ap) {
                    self.unify_ast_hir(p, a, gnames, cnames, subst, const_subst);
                }
                self.unify_ast_hir(pr, ar, gnames, cnames, subst, const_subst);
            }
            (ast_types::Type::Generic { args, .. }, HirType::Collection { args: built, .. }) => {
                for (arg, ty) in args.iter().zip(built) {
                    if let ast_types::GenericArg::Type(arg) = arg {
                        self.unify_ast_hir(arg, ty, gnames, cnames, subst, const_subst);
                    }
                }
            }
            // `Inner<U>` against the instance `Inner<i32>`: an instance carries its arguments,
            // so the parameters its annotation names bind through them.
            (
                ast_types::Type::Generic { name, args, .. },
                HirType::Struct(instance) | HirType::Enum(instance),
            ) => {
                let Some((base, built_with)) = self.instance_args(instance) else {
                    return;
                };
                if base != name.name {
                    return;
                }
                for (p, a) in args.iter().zip(built_with) {
                    match (p, a) {
                        // `Ring<N>`: the instance's extent binds the size parameter passed.
                        (
                            ast_types::GenericArg::Type(ast_types::Type::Named(id)),
                            MonoArg::Const(value),
                        ) if cnames.contains(&id.name) => {
                            const_subst.entry(id.name.clone()).or_insert(*value);
                        }
                        (ast_types::GenericArg::Type(p), MonoArg::Type(a)) => {
                            self.unify_ast_hir(p, a, gnames, cnames, subst, const_subst);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// Where a new instance requested by the body being lowered sits: one deeper, and
    /// started from `request` when the body is ordinary code rather than an instance.
    pub(super) fn next_link(
        &self,
        name: &str,
        request: Option<Span>,
    ) -> Result<Chain, LoweringError> {
        let depth = self.mono_chain.depth + 1;
        if depth > MAX_INSTANCE_DEPTH {
            return Err(LoweringError::InstantiationTooDeep {
                name: name.to_string(),
                limit: MAX_INSTANCE_DEPTH,
            });
        }
        Ok(Chain {
            depth,
            origin: self.mono_chain.origin.or(request),
        })
    }

    /// The template a struct or enum instance was built from, with its arguments.
    pub(super) fn instance_args(&self, instance: &str) -> Option<(&str, &[MonoArg])> {
        if let Some((base, args)) = self.struct_instances.get(instance) {
            return Some((base, args));
        }
        let base = self.enum_instance_base.get(instance)?;
        Some((base, self.enum_instance_args.get(instance)?))
    }
}

/// Resolve a tensor extent to a concrete value. A literal is taken as-is; a shape
/// parameter is looked up in `const_subst` (populated while a monomorphized instance
/// body is lowered), so no symbolic extent reaches the HIR.
pub(super) fn resolve_tensor_dim(
    dim: &ast_types::TensorDim,
    const_subst: &HashMap<String, u64>,
    count: &dyn Fn(&str) -> Option<i128>,
) -> Result<Option<usize>, LoweringError> {
    match &dim.extent {
        ast_types::TensorExtent::Literal(extent) => Ok(Some(*extent)),
        ast_types::TensorExtent::Dynamic(_) | ast_types::TensorExtent::NamedDynamic(_) => Ok(None),
        ast_types::TensorExtent::Param(id) => const_subst
            .get(&id.name)
            .map(|v| Some(*v as usize))
            .ok_or_else(|| LoweringError::UnresolvedType {
                name: format!("tensor dimension '{}'", id.name),
            }),
        ast_types::TensorExtent::Splice(id) => Err(malformed(format!(
            "the splice `..{}` reached a single tensor axis",
            id.name
        ))),
        ast_types::TensorExtent::Expr(expr) => {
            let value = tensor_shape::extent_value(expr, const_subst, count)
                .and_then(|value| usize::try_from(value).ok());
            match value {
                Some(value) => Ok(Some(value)),
                None => Err(instance_check(
                    format!(
                        "the extent `{}` has no value at this instance: it divides by zero or \
                         is negative, and an axis has a non-negative extent",
                        tensor_shape::extent_text(expr)
                    ),
                    expr.span(),
                )),
            }
        }
    }
}

/// The extents of a shape every one of whose axes is static.
///
/// Only the sites that need every extent as a value call this: tensor literals and the
/// constructors that take their elements, which the checker keeps static. A `?` axis
/// reaching one is a compiler bug rather than a program error, reported as a value, since a
/// lowering pass has no business panicking.
pub(super) fn static_extents(shape: &[Option<usize>]) -> Result<Vec<usize>, LoweringError> {
    shape
        .iter()
        .map(|extent| {
            extent.ok_or_else(|| LoweringError::Malformed {
                detail: "a dynamic `?` extent reached an operation that needs its value"
                    .to_string(),
            })
        })
        .collect()
}

/// Resolve a fixed-size array length annotation to a concrete value. A
/// literal is taken as-is; a `const`-parameter length is looked up in `const_subst`
/// (populated while a monomorphized instance body is lowered).
pub(super) fn resolve_array_size(
    size: &ast_types::ArraySize,
    const_subst: &HashMap<String, u64>,
) -> Result<usize, LoweringError> {
    match size {
        ast_types::ArraySize::Literal(n) => Ok(*n as usize),
        ast_types::ArraySize::Const(id) => const_subst
            .get(&id.name)
            .map(|v| *v as usize)
            .ok_or_else(|| LoweringError::UnresolvedType {
                name: format!("const array length '{}'", id.name),
            }),
    }
}
