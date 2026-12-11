use shared_types::Span;

use crate::expressions::HirExpr;
use crate::statements::HirStmt;
use crate::types::HirType;

/// A complete type-checked program: the ordered list of top-level items.
///
/// This is the HIR root: the stable hand-off from the frontend (parser + type
/// checker) to every backend.
#[derive(Debug, Clone, PartialEq)]
pub struct HirProgram {
    pub items: Vec<HirItem>,
}

/// A top-level HIR item.
#[derive(Debug, Clone, PartialEq)]
pub enum HirItem {
    Function(HirFunction),
    Struct(HirStruct),
    Enum(HirEnum),
    Impl(HirImpl),
    Const(HirConst),
    /// A trait's vtable layout. Static-dispatch traits are fully erased, so
    /// this item exists solely to give dynamic dispatch a stable method ordering.
    Trait(HirTrait),
    /// A closure's lifted body. Each closure literal produces one top-level item
    /// (`__closure_N`); the backend emits it as a function whose first parameter is
    /// the captured-environment pointer, prepended with a prologue that loads each
    /// capture into a local.
    Closure(HirClosure),
}

/// A closure literal lifted to a top-level item. `name` is the generated symbol;
/// `captures` are the environment fields in layout order (also the order the value
/// site populates them); `params` are the user-facing parameters. The environment
/// pointer is an implicit first parameter, not listed in `params`.
#[derive(Debug, Clone, PartialEq)]
pub struct HirClosure {
    pub name: String,
    pub captures: Vec<HirCapture>,
    pub params: Vec<HirParam>,
    pub return_type: HirType,
    pub body: Vec<HirStmt>,
    pub span: Span,
}

/// One captured variable of a closure: the enclosing binding's name (used both to
/// read it at the definition site and to bind it inside the body) and its type.
///
/// A `borrowed` capture holds `&mut name` instead of the value: `ty` is that reference
/// type, and the body reads and writes the binding through it (`*name`). Any other
/// capture is a copy of the value, or, for a type that owns something, the value moved
/// into the closure.
#[derive(Debug, Clone, PartialEq)]
pub struct HirCapture {
    pub name: String,
    pub ty: HirType,
    pub borrowed: bool,
}

/// The vtable contract of a declared trait.
///
/// Trait declarations are otherwise erased: an `impl Trait for T` lowers to ordinary
/// inherent methods. What dynamic dispatch additionally needs is a *canonical method
/// order*, shared by every implementor, so a vtable slot index is meaningful. That
/// order is the trait's declaration order, then each supertrait's, recorded here. A
/// generic method has no one symbol to fill a slot with, and its trait is never `dyn`,
/// so it takes none.
#[derive(Debug, Clone, PartialEq)]
pub struct HirTrait {
    pub name: String,
    /// Method names in vtable slot order, supertraits' included.
    pub methods: Vec<String>,
    /// Every trait this one reaches through its supertrait lists, nearest first. A
    /// vtable stores each one's table after its method slots, in this order, which is
    /// what lets a `&dyn` of this trait upcast to any of them with one load.
    pub supertraits: Vec<String>,
    pub span: Span,
}

/// An enum definition: an ordered list of variants. The order is the
/// declaration order, which backends use as the discriminant (tag) order.
#[derive(Debug, Clone, PartialEq)]
pub struct HirEnum {
    pub name: String,
    pub variants: Vec<HirEnumVariant>,
    pub span: Span,
}

/// A single enum variant with its resolved payload fields. A field's `name` is
/// `Some` for a struct variant and `None` for a tuple variant; a unit variant has
/// no fields. Fields are in declaration order: the order codegen packs them.
#[derive(Debug, Clone, PartialEq)]
pub struct HirEnumVariant {
    pub name: String,
    pub fields: Vec<HirEnumField>,
    pub span: Span,
}

/// A single payload field of an enum variant.
#[derive(Debug, Clone, PartialEq)]
pub struct HirEnumField {
    pub name: Option<String>,
    pub ty: HirType,
}

/// A free function. The return type is always resolved: `HirType::Void` when
/// the source declared none.
#[derive(Debug, Clone, PartialEq)]
pub struct HirFunction {
    pub name: String,
    pub params: Vec<HirParam>,
    pub return_type: HirType,
    pub body: Vec<HirStmt>,
    pub target: HirTarget,
    pub span: Span,
    /// For a function outlined from a tensor operation: the run-time extent of each
    /// dynamic (`None`) axis of its result, in axis order, a tuple result's parts in
    /// order. A backend that allocates the result sizes it from these. Empty for every
    /// other function and for a static result.
    pub result_extents: Vec<crate::HirExtent>,
}

/// Where a function's body must execute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HirTarget {
    /// Wherever its backend puts it: the host, or the host MLIR path.
    #[default]
    Host,
    /// A GPU kernel, and nowhere else: `@gpu`. A backend that cannot lower the body to
    /// one must refuse the program rather than run it on the host.
    Gpu,
    /// A GPU kernel when the program finds a usable GPU at startup, the host otherwise:
    /// `@gpu(fallback: true)`. The body must still lower to a kernel; the host copy is
    /// what runs where no GPU does.
    GpuOrHost,
    /// A hand-written kernel, `@kernel(threads: [...])`: the body runs once per thread of a
    /// grid covering the first `&mut` tensor parameter, in blocks shaped `threads`. An axis
    /// the attribute does not name is 1. The function returns nothing; what it computes is
    /// what it writes through its `&mut` tensors.
    Kernel { threads: [u32; 3] },
    /// Where its tensor operands live, decided per call: on the GPU holding a device
    /// operand (a host operand beside one is copied there, and the result stays on that
    /// GPU), on the host when every operand is a host tensor. Never written by the user:
    /// lowering outlines a tensor operation into one of these in a program that moves a
    /// tensor to a device. A backend that cannot lower the body to a kernel keeps only the
    /// host body, which refuses a device operand at run time.
    FollowsOperands,
    /// On the host, always: a tensor operation outlined in a program that moves no tensor
    /// to a device, so no operand can live anywhere else. Never written by the user.
    HostOperation,
}

impl HirTarget {
    /// Whether the function has a GPU body, with or without a host fallback.
    pub fn has_gpu_body(self) -> bool {
        matches!(self, Self::Gpu | Self::GpuOrHost | Self::Kernel { .. })
    }

    /// Whether the function runs on a GPU or not at all: a program with one needs a GPU.
    pub fn requires_gpu(self) -> bool {
        matches!(self, Self::Gpu | Self::Kernel { .. })
    }

    /// Whether lowering outlined the function out of a tensor operation, whose body every
    /// backend computes the same way wherever it runs.
    pub fn outlined(self) -> bool {
        matches!(self, Self::FollowsOperands | Self::HostOperation)
    }
}

/// A function or method parameter with its resolved type.
#[derive(Debug, Clone, PartialEq)]
pub struct HirParam {
    pub name: String,
    pub ty: HirType,
    pub span: Span,
}

/// A struct definition.
#[derive(Debug, Clone, PartialEq)]
pub struct HirStruct {
    pub name: String,
    /// The name the programmer wrote. Equal to [`Self::name`] for an ordinary struct;
    /// for a monomorphized generic instance it is the template's name, since the
    /// mangled instance key (`Wrapper$g_i32`) appears in no source text and must not
    /// appear in a rendering of the value either.
    pub written_name: String,
    pub fields: Vec<HirField>,
    pub span: Span,
}

/// A single field of a struct.
#[derive(Debug, Clone, PartialEq)]
pub struct HirField {
    pub name: String,
    pub ty: HirType,
    pub span: Span,
}

/// An `impl` block. `trait_name` is `Some` for a trait implementation
/// (`impl Drop for T`) and `None` for an inherent block. `type_name` is the prefix of
/// every method's mangled symbol; `self_type` is the receiver's type, a struct or an
/// enum, so a backend never has to guess which kind of nominal type the name denotes.
#[derive(Debug, Clone, PartialEq)]
pub struct HirImpl {
    pub type_name: String,
    pub self_type: HirType,
    pub trait_name: Option<String>,
    pub methods: Vec<HirMethod>,
    pub span: Span,
}

/// The `self` receiver of a method. `None` on a [`HirMethod`] marks an
/// associated function.
#[derive(Debug, Clone, PartialEq)]
pub enum HirSelfParam {
    /// `&self`: immutable borrow.
    Ref,
    /// `&mut self`: mutable borrow.
    RefMut,
    /// `self`: consuming receiver.
    Owned,
}

/// A method inside an `impl` block. `self_param: None` is an associated
/// function (`TypeName::f(args)`); `Some(_)` is an instance method.
#[derive(Debug, Clone, PartialEq)]
pub struct HirMethod {
    pub name: String,
    pub self_param: Option<HirSelfParam>,
    pub params: Vec<HirParam>,
    pub return_type: HirType,
    pub body: Vec<HirStmt>,
    pub span: Span,
}

/// A module-level compile-time constant.
#[derive(Debug, Clone, PartialEq)]
pub struct HirConst {
    pub name: String,
    pub ty: HirType,
    pub value: HirExpr,
    pub span: Span,
}
