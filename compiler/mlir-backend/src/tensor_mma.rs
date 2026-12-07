// A half-precision or FP8 `@` on an NVIDIA GPU whose chip has the warp-level matrix units
// (`mma.sync`): `f16` and `bf16` from sm_80, FP8 from sm_89. The language lets such a product
// add the products of one k-step in the order and at the precision the hardware chooses, so it
// is the one contraction a tensor core may compute; `f32` and `f64` never come here.
//
// The kernel is written out as MLIR text, one per operand shape, and called from the body like
// a library routine: the operands' buffers and a fresh result buffer are handed to a private
// function whose body is a `gpu.launch`. Its body would stop the buffer deallocation pass
// (`gpu.barrier` has no memory effects it knows), so the function is declared while the body is
// bufferized and its body is added after (`define`), carried until then as an attribute.
//
// A block of 128 threads (four warps) computes a 64 x 64 tile of one matrix of the batch. Each
// k-step it stages a 64-row slice of each operand in workgroup memory, packed into 32-bit words
// of two halves or four FP8 bytes, the units `mma.sync` reads: the left operand by rows, the
// right one by columns, so a word holds consecutive k either way. Each warp then runs a 2 x 4
// grid of `m16n8k16` (half) or `m16n8k32` (FP8) products into a 32 x 32 tile of `f32`
// accumulators held in registers. Loads past an edge read zero, so any extent works, and the
// result is rounded once, to the element type for a half product and not at all for FP8.

use std::{
    collections::hash_map::DefaultHasher,
    fmt::{Display, Write},
    hash::{Hash, Hasher},
};

use melior::{
    Context,
    dialect::{func, memref},
    ir::{
        Attribute, Block, BlockLike, Location, Module, Region, RegionLike, Type, Value,
        attribute::{FlatSymbolRefAttribute, StringAttribute, TypeAttribute},
        operation::{OperationBuilder, OperationLike, OperationMutLike},
        r#type::FunctionType,
    },
};
use neuro_hir::HirType;

use crate::{errors::MlirError, tensor_arithmetic::OperandAxes, tensor_reduce::append};

/// The attribute a declared kernel function carries its body in until [`define`] adds it.
const BODY: &str = "neuro.mma_body";

/// Result rows and columns one block computes.
const TILE: u64 = 64;

/// 32-bit words of k one block stages per step: two `mma` k-steps.
const WORDS: u64 = 16;

/// The words a staged row takes in workgroup memory: four more than it holds, so the eight
/// rows one fragment load reads fall in different banks.
const ROW_WORDS: u64 = WORDS + 4;

const THREADS: u64 = 128;

/// The largest grid extent along y and z; a longer axis is walked by a loop in the block.
const GRID_LIMIT: u64 = 65535;

/// Which `mma.sync` element types a chip computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatrixUnits {
    None,
    /// `f16` and `bf16`: sm_80 and up.
    Half,
    /// FP8 as well: sm_89 and up.
    HalfAndFp8,
}

impl MatrixUnits {
    /// Whether a product of `left` and `right` elements runs on these units.
    pub(crate) fn admit(self, left: &HirType, right: &HirType) -> Option<(Format, Format)> {
        let pair = (Format::of(left)?, Format::of(right)?);
        let admitted = match self {
            MatrixUnits::None => false,
            MatrixUnits::Half => !pair.0.fp8() && !pair.1.fp8(),
            MatrixUnits::HalfAndFp8 => true,
        };
        admitted.then_some(pair)
    }
}

/// An operand element `mma.sync` multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Format {
    F16,
    Bf16,
    E4m3,
    E5m2,
}

impl Format {
    fn of(element: &HirType) -> Option<Format> {
        match element {
            HirType::F16 => Some(Format::F16),
            HirType::BF16 => Some(Format::Bf16),
            HirType::F8E4M3 => Some(Format::E4m3),
            HirType::F8E5M2 => Some(Format::E5m2),
            _ => None,
        }
    }

    fn fp8(self) -> bool {
        matches!(self, Format::E4m3 | Format::E5m2)
    }

    /// The MLIR type a tensor holds the element as: FP8 is its byte (`tensor_fp8.rs`).
    fn storage(self) -> &'static str {
        match self {
            Format::F16 => "f16",
            Format::Bf16 => "bf16",
            Format::E4m3 | Format::E5m2 => "i8",
        }
    }

    fn zero(self) -> &'static str {
        match self {
            Format::F16 => "0.0 : f16",
            Format::Bf16 => "0.0 : bf16",
            Format::E4m3 | Format::E5m2 => "0 : i8",
        }
    }

    fn per_word(self) -> u64 {
        match self.fp8() {
            true => 4,
            false => 2,
        }
    }

    /// The product's element: a half product is rounded back to its own type, an FP8 one is
    /// an `f32`.
    fn result(self) -> &'static str {
        match self.fp8() {
            true => "f32",
            false => self.storage(),
        }
    }

    fn ptx(self) -> &'static str {
        match self {
            Format::F16 => "f16",
            Format::Bf16 => "bf16",
            Format::E4m3 => "e4m3",
            Format::E5m2 => "e5m2",
        }
    }
}

/// One product's operands: element formats, shapes (`None` a dynamic extent), and for each
/// operand's batch axes the result axis it walks, `None` where it is stretched and read at 0.
pub(crate) struct Product<'s> {
    pub(crate) formats: (Format, Format),
    pub(crate) shapes: [&'s [Option<usize>]; 3],
    pub(crate) axes: (&'s OperandAxes, &'s OperandAxes),
}

/// `lhs @ rhs` as a call to its kernel function, which is declared in `helpers` for the module
/// builder to add: the operands' buffers, a result buffer of `dynamic` sizes, and the result
/// read back as the tensor `result`.
pub(crate) fn build_product<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    (lhs, rhs): (Value<'c, 'a>, Value<'c, 'a>),
    (product, dynamic, result): (&Product, &[Value<'c, 'a>], Type<'c>),
    helpers: &mut Vec<Helper>,
) -> Result<Value<'c, 'a>, MlirError> {
    let (left, right) = product.formats;
    let types = [
        memref_text(product.shapes[0], left.storage()),
        memref_text(product.shapes[1], right.storage()),
        memref_text(product.shapes[2], left.result()),
    ];
    let mut hasher = DefaultHasher::new();
    (&types, product.formats, product.axes).hash(&mut hasher);
    let name = format!("__neuro_mma_{:016x}", hasher.finish());
    let parse = |text: &str| Type::parse(context, text).ok_or(MlirError::ModuleVerificationFailed);
    let memrefs = [parse(&types[0])?, parse(&types[1])?, parse(&types[2])?];

    let buffer = |tensor: Value<'c, 'a>, memref: Type<'c>| -> Result<Value<'c, 'a>, MlirError> {
        append(
            block,
            OperationBuilder::new("bufferization.to_buffer", location)
                .add_operands(&[tensor])
                .add_attributes(&[(
                    melior::ir::Identifier::new(context, "read_only"),
                    Attribute::unit(context),
                )])
                .add_results(&[memref])
                .build()?,
        )
    };
    let a = buffer(lhs, memrefs[0])?;
    let b = buffer(rhs, memrefs[1])?;
    let c = append(
        block,
        memref::alloc(
            context,
            memrefs[2].try_into()?,
            dynamic,
            &[],
            None,
            location,
        ),
    )?;
    block.append_operation(func::call(
        context,
        FlatSymbolRefAttribute::new(context, &name),
        &[a, b, c],
        &[],
        location,
    ));
    let tensor = append(
        block,
        OperationBuilder::new("bufferization.to_tensor", location)
            .add_operands(&[c])
            .add_attributes(&[
                (
                    melior::ir::Identifier::new(context, "restrict"),
                    Attribute::unit(context),
                ),
                (
                    melior::ir::Identifier::new(context, "writable"),
                    Attribute::unit(context),
                ),
            ])
            .add_results(&[result])
            .build()?,
    )?;

    if !helpers.iter().any(|helper| helper.name == name) {
        let body = kernel(&name, &types, product);
        helpers.push(Helper {
            name,
            fp8: left.fp8(),
            body,
            types,
        });
    }
    Ok(tensor)
}

/// A kernel function a body calls: declared by the module builder, its body added by
/// [`define`] once the module is bufferized.
pub(crate) struct Helper {
    name: String,
    fp8: bool,
    types: [String; 3],
    body: String,
}

/// Declare `helper` in `module`, unless an earlier body already did.
pub(crate) fn declare(
    context: &Context,
    module: &Module<'_>,
    helper: &Helper,
) -> Result<(), MlirError> {
    let mut declared = false;
    let mut next = module.body().first_operation();
    while let Some(operation) = next {
        declared |= operation
            .attribute("sym_name")
            .ok()
            .and_then(|name| StringAttribute::try_from(name).ok())
            .is_some_and(|name| name.value() == helper.name);
        next = operation.next_in_block();
    }
    if declared {
        return Ok(());
    }
    let location = Location::unknown(context);
    let mut inputs = Vec::with_capacity(helper.types.len());
    for text in &helper.types {
        inputs.push(Type::parse(context, text).ok_or(MlirError::ModuleVerificationFailed)?);
    }
    let mut declaration = func::func(
        context,
        StringAttribute::new(context, &helper.name),
        TypeAttribute::new(FunctionType::new(context, &inputs, &[]).into()),
        Region::new(),
        &[(
            melior::ir::Identifier::new(context, "sym_visibility"),
            StringAttribute::new(context, "private").into(),
        )],
        location,
    );
    declaration.set_attribute(BODY, StringAttribute::new(context, &helper.body).into());
    if helper.fp8 {
        declaration.set_attribute(FP8, Attribute::unit(context));
    }
    module.body().append_operation(declaration);
    Ok(())
}

/// Set on a kernel function that multiplies FP8, whose `mma.sync` needs PTX 8.4.
const FP8: &str = "neuro.mma_fp8";

/// Give every kernel function [`declare`] left in `module` its body. Run after bufferization.
/// Whether any of them multiplies FP8.
///
/// # Errors
///
/// [`MlirError::ModuleVerificationFailed`] if a body does not parse, a bug in [`kernel`].
pub(crate) fn define(context: &Context, module: &Module<'_>) -> Result<bool, MlirError> {
    let mut fp8 = false;
    let mut next = module.body().first_operation_mut();
    while let Some(mut operation) = next {
        if let Some(text) = operation
            .attribute(BODY)
            .ok()
            .and_then(|body| StringAttribute::try_from(body).ok())
            .map(|body| body.value().to_string())
        {
            let parsed =
                Module::parse(context, &text).ok_or(MlirError::ModuleVerificationFailed)?;
            let source = parsed
                .body()
                .first_operation()
                .ok_or(MlirError::ModuleVerificationFailed)?
                .region(0)?
                .first_block()
                .ok_or(MlirError::ModuleVerificationFailed)?;
            // SAFETY: the block belongs to `parsed`'s function, which nothing else refers to,
            // and is detached before `parsed` is dropped; once appended it is owned by the
            // declaration's region, whose signature it was generated for.
            let body = unsafe { source.detach() }.ok_or(MlirError::ModuleVerificationFailed)?;
            operation.region(0)?.append_block(body);
            operation.remove_attribute(BODY)?;
            fp8 |= operation.remove_attribute(FP8).is_ok();
        }
        next = operation.next_in_block_mut();
    }
    Ok(fp8)
}

/// `memref<...xT>` over `shape`.
fn memref_text(shape: &[Option<usize>], element: &str) -> String {
    let mut text = String::from("memref<");
    for extent in shape {
        match extent {
            Some(extent) => {
                let _ = write!(text, "{extent}x");
            }
            None => text.push_str("?x"),
        }
    }
    let _ = write!(text, "{element}>");
    text
}

/// SSA text being written: each operation a fresh value.
struct Text {
    out: String,
    count: usize,
}

impl Text {
    fn op(&mut self, operation: impl Display) -> String {
        let name = format!("%v{}", self.count);
        self.count += 1;
        let _ = writeln!(self.out, "{name} = {operation}");
        name
    }

    fn line(&mut self, line: impl Display) {
        let _ = writeln!(self.out, "{line}");
    }

    fn index(&mut self, value: u64) -> String {
        self.op(format_args!("arith.constant {value} : index"))
    }

    fn binary(&mut self, op: &str, lhs: &str, rhs: &str) -> String {
        self.op(format_args!("arith.{op} {lhs}, {rhs} : index"))
    }

    fn binary_constant(&mut self, op: &str, lhs: &str, rhs: u64) -> String {
        let rhs = self.index(rhs);
        self.binary(op, lhs, &rhs)
    }

    fn ceil_div(&mut self, value: &str, by: u64) -> String {
        let up = self.binary_constant("addi", value, by - 1);
        self.binary_constant("divui", &up, by)
    }
}

/// The text of a module holding the kernel function `name` over buffers of `types` (left,
/// right, result).
fn kernel(name: &str, types: &[String; 3], product: &Product) -> String {
    let (left, right) = product.formats;
    let [a_type, b_type, c_type] = types;
    let [a_shape, b_shape, c_shape] = product.shapes;
    let batch_axes = c_shape.len() - 2;
    let per_word = left.per_word();
    let shared = format!("memref<{TILE}x{ROW_WORDS}xi32, #gpu.address_space<workgroup>>");
    let mut t = Text {
        out: String::new(),
        count: 0,
    };
    t.line(format_args!(
        "module {{\nfunc.func private @{name}(%a: {a_type}, %b: {b_type}, %c: {c_type}) {{"
    ));
    let dim = |t: &mut Text, buffer: &str, ty: &str, axis: usize| {
        let axis = t.index(axis as u64);
        t.op(format_args!("memref.dim {buffer}, {axis} : {ty}"))
    };
    let m = dim(&mut t, "%c", c_type, batch_axes);
    let n = dim(&mut t, "%c", c_type, batch_axes + 1);
    let k = dim(&mut t, "%a", a_type, a_shape.len() - 1);
    let extents: Vec<String> = (0..batch_axes)
        .map(|axis| dim(&mut t, "%c", c_type, axis))
        .collect();
    let one = t.index(1);
    let mut batch = one.clone();
    for extent in &extents {
        batch = t.binary("muli", &batch, extent);
    }
    let row_tiles = t.ceil_div(&m, TILE);
    let column_tiles = t.ceil_div(&n, TILE);
    let k_steps = t.ceil_div(&k, WORDS * per_word);
    let grid_y = t.binary_constant("minui", &row_tiles, GRID_LIMIT);
    let grid_z = t.binary_constant("minui", &batch, GRID_LIMIT);
    let tiles = t.binary("muli", &row_tiles, &column_tiles);
    let blocks = t.binary("muli", &tiles, &batch);
    let zero = t.index(0);
    let any = t.op(format_args!("arith.cmpi ne, {blocks}, {zero} : index"));
    let last_row = t.binary("subi", &m, &one);
    let last_column = t.binary("subi", &n, &one);
    let last_k = t.binary("subi", &k, &one);
    let threads = t.index(THREADS);
    // A launch of no blocks is an error, and an empty result has nothing to compute.
    t.line(format_args!("scf.if {any} {{"));
    t.line(format_args!(
        "gpu.launch blocks(%bx, %by, %bz) in (%gx = {column_tiles}, %gy = {grid_y}, %gz = {grid_z}) \
         threads(%tx, %ty, %tz) in (%sx = {threads}, %sy = {one}, %sz = {one}) \
         workgroup(%as : {shared}, %bs : {shared}) {{"
    ));
    let element_zero = t.op(format_args!("arith.constant {}", left.zero()));
    let accumulator_zero = t.op("arith.constant 0.0 : f32");
    let lane = t.binary_constant("remui", "%tx", 32);
    let warp = t.binary_constant("divui", "%tx", 32);
    let group = t.binary_constant("divui", &lane, 4);
    let thread = t.binary_constant("remui", &lane, 4);
    let warp_row = t.binary_constant("divui", &warp, 2);
    let warp_row = t.binary_constant("muli", &warp_row, 32);
    let warp_column = t.binary_constant("remui", &warp, 2);
    let warp_column = t.binary_constant("muli", &warp_column, 32);
    let column0 = t.binary_constant("muli", "%bx", TILE);

    t.line(format_args!("scf.for %z = %bz to {batch} step %gz {{"));
    let mut index = vec![String::new(); batch_axes];
    let mut rest = "%z".to_string();
    for axis in (0..batch_axes).rev() {
        index[axis] = t.binary("remui", &rest, &extents[axis]);
        rest = t.binary("divui", &rest, &extents[axis]);
    }
    let batch_index = |shape: &[Option<usize>], axes: &OperandAxes| -> Vec<String> {
        let walked = axes.as_deref().unwrap_or(&[]);
        (0..shape.len() - 2)
            .map(|axis| match walked.get(axis).copied().flatten() {
                Some(result_axis) => index[result_axis].clone(),
                None => zero.clone(),
            })
            .collect()
    };
    let a_batch = batch_index(a_shape, product.axes.0);
    let b_batch = batch_index(b_shape, product.axes.1);
    let c_batch = index.clone();

    t.line("scf.for %yt = %by to ".to_string() + &row_tiles + " step %gy {");
    let row0 = t.binary_constant("muli", "%yt", TILE);
    let accumulators: Vec<String> = (0..32).map(|at| format!("%i{at}")).collect();
    let f32s = vec!["f32"; 32].join(", ");
    t.line(format_args!(
        "%acc:32 = scf.for %kk = {zero} to {k_steps} step {one} iter_args({}) -> ({f32s}) {{",
        accumulators
            .iter()
            .map(|name| format!("{name} = {accumulator_zero}"))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    let k0 = t.binary_constant("muli", "%kk", WORDS * per_word);
    let vector = format!("vector<{per_word}x{}>", left.storage());

    // One staged word: `per_word` consecutive k of one row (left) or column (right), each read
    // at a clamped position and replaced by zero past an edge.
    let word = |t: &mut Text,
                buffer: (&str, &str),
                outer: (&str, &str),
                k_first: &str,
                batch: &[String],
                by_rows: bool| {
        let (row_ok, row) = outer;
        let mut elements = Vec::with_capacity(per_word as usize);
        for offset in 0..per_word {
            let at = t.binary_constant("addi", k_first, offset);
            let k_ok = t.op(format_args!("arith.cmpi ult, {at}, {k} : index"));
            let ok = t.op(format_args!("arith.andi {k_ok}, {row_ok} : i1"));
            let clamped = t.binary("minui", &at, &last_k);
            let mut position = batch.to_vec();
            match by_rows {
                true => position.extend([row.to_string(), clamped]),
                false => position.extend([clamped, row.to_string()]),
            }
            let loaded = t.op(format_args!(
                "memref.load {}[{}] : {}",
                buffer.0,
                position.join(", "),
                buffer.1
            ));
            elements.push(t.op(format_args!(
                "arith.select {ok}, {loaded}, {element_zero} : {}",
                left.storage()
            )));
        }
        let packed = t.op(format_args!(
            "vector.from_elements {} : {vector}",
            elements.join(", ")
        ));
        let cast = t.op(format_args!(
            "vector.bitcast {packed} : {vector} to vector<1xi32>"
        ));
        t.op(format_args!(
            "vector.extract {cast}[0] : i32 from vector<1xi32>"
        ))
    };
    for pass in 0..TILE * WORDS / THREADS {
        let at = t.binary_constant("addi", "%tx", pass * THREADS);
        let row = t.binary_constant("divui", &at, WORDS);
        let column = t.binary_constant("remui", &at, WORDS);
        let global = t.binary("addi", &row0, &row);
        let ok = t.op(format_args!("arith.cmpi ult, {global}, {m} : index"));
        let clamped = t.binary("minui", &global, &last_row);
        let k_offset = t.binary_constant("muli", &column, per_word);
        let k_first = t.binary("addi", &k0, &k_offset);
        let value = word(
            &mut t,
            ("%a", a_type),
            (&ok, &clamped),
            &k_first,
            &a_batch,
            true,
        );
        t.line(format_args!(
            "memref.store {value}, %as[{row}, {column}] : {shared}"
        ));
    }
    for pass in 0..TILE * WORDS / THREADS {
        let at = t.binary_constant("addi", "%tx", pass * THREADS);
        let column = t.binary_constant("remui", &at, TILE);
        let word_at = t.binary_constant("divui", &at, TILE);
        let global = t.binary("addi", &column0, &column);
        let ok = t.op(format_args!("arith.cmpi ult, {global}, {n} : index"));
        let clamped = t.binary("minui", &global, &last_column);
        let k_offset = t.binary_constant("muli", &word_at, per_word);
        let k_first = t.binary("addi", &k0, &k_offset);
        let value = word(
            &mut t,
            ("%b", b_type),
            (&ok, &clamped),
            &k_first,
            &b_batch,
            false,
        );
        t.line(format_args!(
            "memref.store {value}, %bs[{column}, {word_at}] : {shared}"
        ));
    }
    t.line("gpu.barrier");

    // A k-step spans eight words of each staged row: 16 halves or 32 FP8 bytes.
    let shape = match left.fp8() {
        true => "m = 16, n = 8, k = 32",
        false => "m = 16, n = 8, k = 16",
    };
    // `nvvm.mma.sync` takes `f16` pairs as vectors and every other format as packed words.
    let operand = match left {
        Format::F16 => "vector<2xf16>",
        _ => "i32",
    };
    let mut attributes = format!(
        "layoutA = #nvvm.mma_layout<row>, layoutB = #nvvm.mma_layout<col>, shape = #nvvm.shape<{shape}>"
    );
    if left != Format::F16 {
        let _ = write!(
            attributes,
            ", multiplicandAPtxType = #nvvm.mma_type<{}>, multiplicandBPtxType = #nvvm.mma_type<{}>",
            left.ptx(),
            right.ptx()
        );
    }
    let fragment = |t: &mut Text, word: String| match left {
        Format::F16 => {
            let packed = t.op(format_args!("vector.from_elements {word} : vector<1xi32>"));
            t.op(format_args!(
                "vector.bitcast {packed} : vector<1xi32> to vector<2xf16>"
            ))
        }
        _ => word,
    };
    let mut current = accumulators.clone();
    // A k-step reads 8 words of each staged row: its first four at `thread`, its last four
    // four further on, the fragment layout PTX gives for both shapes.
    for step in 0..WORDS / 8 {
        let near = t.binary_constant("addi", &thread, step * 8);
        let far = t.binary_constant("addi", &near, 4);
        let mut a_fragments = Vec::with_capacity(2);
        for row_tile in 0..2 {
            let base = t.binary_constant("addi", &warp_row, row_tile * 16);
            let upper = t.binary("addi", &base, &group);
            let lower = t.binary_constant("addi", &upper, 8);
            let mut registers = Vec::with_capacity(4);
            for (row, column) in [
                (&upper, &near),
                (&lower, &near),
                (&upper, &far),
                (&lower, &far),
            ] {
                let word = t.op(format_args!("memref.load %as[{row}, {column}] : {shared}"));
                registers.push(fragment(&mut t, word));
            }
            a_fragments.push(registers);
        }
        let mut b_fragments = Vec::with_capacity(4);
        for column_tile in 0..4 {
            let base = t.binary_constant("addi", &warp_column, column_tile * 8);
            let column = t.binary("addi", &base, &group);
            let mut registers = Vec::with_capacity(2);
            for at in [&near, &far] {
                let word = t.op(format_args!("memref.load %bs[{column}, {at}] : {shared}"));
                registers.push(fragment(&mut t, word));
            }
            b_fragments.push(registers);
        }
        for (row_tile, a) in a_fragments.iter().enumerate() {
            for (column_tile, b) in b_fragments.iter().enumerate() {
                let first = (row_tile * 4 + column_tile) * 4;
                let sum = t.op(format_args!(
                    "nvvm.mma.sync A[{}] B[{}] C[{}] {{{attributes}}} : ({operand}, {operand}, f32) -> !llvm.struct<(f32, f32, f32, f32)>",
                    a.join(", "),
                    b.join(", "),
                    current[first..first + 4].join(", ")
                ));
                for lane_value in 0..4 {
                    current[first + lane_value] = t.op(format_args!(
                        "llvm.extractvalue {sum}[{lane_value}] : !llvm.struct<(f32, f32, f32, f32)>"
                    ));
                }
            }
        }
    }
    t.line("gpu.barrier");
    t.line(format_args!("scf.yield {} : {f32s}", current.join(", ")));
    t.line("}");

    // Accumulator `q` of a product sits at row `group` (`q < 2`) or `group + 8`, column
    // `2 * thread + q % 2`.
    let pair = t.binary_constant("muli", &thread, 2);
    for row_tile in 0..2u64 {
        for column_tile in 0..4u64 {
            for q in 0..4u64 {
                let at = (row_tile * 4 + column_tile) * 4 + q;
                let row = t.binary("addi", &row0, &warp_row);
                let row = t.binary_constant("addi", &row, row_tile * 16 + (q / 2) * 8);
                let row = t.binary("addi", &row, &group);
                let column = t.binary("addi", &column0, &warp_column);
                let column = t.binary("addi", &column, &pair);
                let column = t.binary_constant("addi", &column, column_tile * 8 + q % 2);
                let row_ok = t.op(format_args!("arith.cmpi ult, {row}, {m} : index"));
                let column_ok = t.op(format_args!("arith.cmpi ult, {column}, {n} : index"));
                let ok = t.op(format_args!("arith.andi {row_ok}, {column_ok} : i1"));
                t.line(format_args!("scf.if {ok} {{"));
                let mut value = format!("%acc#{at}");
                if !left.fp8() {
                    value = t.op(format_args!(
                        "arith.truncf {value} : f32 to {}",
                        left.result()
                    ));
                }
                let mut position = c_batch.clone();
                position.extend([row, column]);
                t.line(format_args!(
                    "memref.store {value}, %c[{}] : {c_type}",
                    position.join(", ")
                ));
                t.line("}");
            }
        }
    }
    t.line("}\n}\ngpu.terminator\n}\n}\nreturn\n}\n}");
    t.out
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::context::new_context;

    fn parses(product: &Product) {
        let (left, right) = product.formats;
        let types = [
            memref_text(product.shapes[0], left.storage()),
            memref_text(product.shapes[1], right.storage()),
            memref_text(product.shapes[2], left.result()),
        ];
        let text = kernel("k", &types, product);
        let context = new_context();
        let module = Module::parse(&context, &text).unwrap_or_else(|| panic!("{text}"));
        assert!(module.as_operation().verify());
    }

    #[test]
    fn every_format_and_batch_layout_gives_a_valid_kernel() {
        let walked: OperandAxes = Some(vec![Some(0), Some(1), Some(3)]);
        let stretched: OperandAxes = Some(vec![None, Some(3), Some(2)]);
        for formats in [
            (Format::F16, Format::F16),
            (Format::Bf16, Format::Bf16),
            (Format::E4m3, Format::E5m2),
        ] {
            parses(&Product {
                formats,
                shapes: [
                    &[Some(3), None, Some(40)],
                    &[Some(1), Some(40), Some(24)],
                    &[Some(3), None, Some(24)],
                ],
                axes: (&walked, &stretched),
            });
            parses(&Product {
                formats,
                shapes: [&[Some(5), Some(7)], &[Some(7), None], &[Some(5), None]],
                axes: (&Some(vec![Some(0), Some(2)]), &Some(vec![Some(2), Some(1)])),
            });
        }
    }

    #[test]
    fn chips_admit_the_formats_their_units_multiply() {
        assert!(
            MatrixUnits::None
                .admit(&HirType::F16, &HirType::F16)
                .is_none()
        );
        assert!(
            MatrixUnits::Half
                .admit(&HirType::BF16, &HirType::BF16)
                .is_some()
        );
        assert!(
            MatrixUnits::Half
                .admit(&HirType::F8E4M3, &HirType::F8E4M3)
                .is_none()
        );
        assert!(
            MatrixUnits::HalfAndFp8
                .admit(&HirType::F8E4M3, &HirType::F8E5M2)
                .is_some()
        );
        assert!(
            MatrixUnits::HalfAndFp8
                .admit(&HirType::F32, &HirType::F32)
                .is_none()
        );
    }
}
