//! The one error type of this slice.

use shared_types::Span;

use super::Chain;

/// A failure encountered while lowering a type-checked program to HIR.
///
/// Every variant denotes a state the type checker should have already rejected;
/// lowering surfaces it as an error rather than panicking so the pipeline never
/// aborts the process on malformed input.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LoweringError {
    /// A type annotation named a type that does not resolve.
    #[error("cannot resolve type annotation '{name}' during lowering")]
    UnresolvedType { name: String },

    /// An identifier referenced no in-scope binding or constant.
    #[error("unresolved binding '{name}' during lowering")]
    UnresolvedBinding { name: String },

    /// A method, builtin intrinsic, or associated function could not be resolved
    /// on the receiver/type it was called on.
    #[error("unresolved call target '{target}' during lowering")]
    UnresolvedCall { target: String },

    /// A binary operator reached lowering with an operand type no instruction can
    /// take and no operator-trait impl covers. The checker rejects a concrete operand
    /// directly; a generic body types `a == b` as its type parameter and is checked once
    /// as a template, so an instantiation is the path that reaches here.
    #[error(
        "cannot apply binary operator {op} to operands of type '{ty}': '{ty}' has no built-in {op} and no operator-trait impl providing it"
    )]
    UnsupportedOperand { op: String, ty: String },

    /// A `@grad` body uses a construct the derivative transform has no rule for. Unlike
    /// every other variant this is a user-facing limit of the transform, not a checker
    /// escape: the transform owns its rule set, so it is the one place that can say
    /// precisely what it cannot differentiate, and it says where.
    #[error(
        "cannot differentiate {construct}, reached from `@grad` function '{function}'; the language reference's automatic differentiation chapter lists what a `@grad` body, and every function it calls, may use"
    )]
    NotDifferentiable {
        function: String,
        construct: String,
        span: Span,
    },

    /// A `@gpu` function's result has a dynamic axis its final expression does not take
    /// from a parameter, so its wrapper cannot size the result before the kernel runs.
    #[error(
        "cannot size the result of `@gpu` function '{function}': each dynamic result axis must come from a parameter's axis through the function's final expression; give the result a static shape, or compute it in that final expression"
    )]
    UnsizedGpuResult { function: String, span: Span },

    /// An expression appeared in a position whose type the well-typed contract
    /// guarantees against (e.g. a `??` operator the checker rejects, or indexing a
    /// non-array). Carries a short description for diagnosis.
    #[error("malformed expression reached lowering: {detail}")]
    Malformed { detail: String },

    /// A generic needs instances nested past `MAX_INSTANCE_DEPTH`: one that calls
    /// itself with a type built from its own parameter (`grow(Option::Some(x))` inside
    /// `grow<T>`) needs a new instance at every level, so the chain never closes. The
    /// checker sees one template and cannot tell; this is where the chain shows.
    #[error(
        "instantiating '{name}' nests generic instances more than {limit} deep: a generic that calls itself with a type built from its own parameter needs a new instance at every level"
    )]
    InstantiationTooDeep { name: String, limit: u32 },

    /// A `&string` value with no place behind it is coerced to `&dyn Trait`: a parameter, a
    /// view, or a generic body's `&T` with `T = string`.
    #[error(
        "a `&string` cannot become a `&dyn {trait_name}` here: a trait object holds a thin pointer, so it must borrow a `string` binding or field directly (`&s`)"
    )]
    StringTraitObject { trait_name: String },

    /// A rule a generic body can only check once its arguments are concrete: at this
    /// instance a reshape changes the element count, a reduction or a sort runs over no
    /// elements, an extent expression has no value, or a tensor built in the body over an
    /// unbounded type parameter gets an element that is not a scalar (the checker refuses
    /// that where the tensor shows in a signature). `span` is the operation; `origin` is
    /// the call in ordinary code whose instance chain reached it, which is where the
    /// arguments were supplied, and `instance` names the instance and its extents.
    #[error("{check}")]
    InstanceCheck {
        check: String,
        span: Span,
        origin: Option<Span>,
        instance: Option<String>,
    },

    /// Several [`LoweringError::InstanceCheck`] failures, one per failing instance, in
    /// source order of where each is reported.
    #[error("{} checks failed at instances of generics", .0.len())]
    InstanceChecks(Vec<LoweringError>),
}

impl LoweringError {
    /// The one shape failure, or all of them together in source order.
    pub(super) fn from_instance_errors(mut errors: Vec<LoweringError>) -> Self {
        if errors.len() == 1 {
            return errors.remove(0);
        }
        errors.sort_by_key(|error| match error {
            LoweringError::InstanceCheck { span, origin, .. } => origin.unwrap_or(*span).start,
            _ => 0,
        });
        LoweringError::InstanceChecks(errors)
    }

    /// Name the instance an [`LoweringError::InstanceCheck`] arose in, the first time it
    /// passes out of one: the innermost instance is the one whose extents failed.
    pub(super) fn in_instance(self, chain: Chain, instance: impl FnOnce() -> String) -> Self {
        match self {
            LoweringError::InstanceCheck {
                check,
                span,
                origin: None,
                instance: None,
            } => LoweringError::InstanceCheck {
                check,
                span,
                origin: chain.origin,
                instance: Some(instance()),
            },
            other => other,
        }
    }
}

/// An [`LoweringError::InstanceCheck`] at `span`, named for its instance on the way out.
pub(crate) fn instance_check(check: String, span: Span) -> LoweringError {
    LoweringError::InstanceCheck {
        check,
        span,
        origin: None,
        instance: None,
    }
}

/// A checker escape: a construct the type checker should have rejected reached lowering.
pub(crate) fn malformed(detail: String) -> LoweringError {
    LoweringError::Malformed { detail }
}
