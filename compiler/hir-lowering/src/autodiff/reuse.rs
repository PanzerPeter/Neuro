//! Turning the copy of a tensor nothing reads again into a move.
//!
//! A tape value never changes, so an element store starts from a copy of the tensor it
//! writes, and a value that leaves an arm is copied out of the binding it came from. In a loop
//! that fills a tensor each of those would cost the whole tensor per element. Which copies
//! are needed depends on what the reverse pass reads, so it is decided on the finished
//! statements: a copy is a move where its source is dead.

use std::collections::HashSet;

use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirPlace, HirStmt, HirType};
use shared_types::Literal;

use super::names::Reads;
use super::tape::{CLONE_METHOD, Leaf};

/// What a statement means for the bindings around it.
#[derive(Default)]
struct Line {
    reads: HashSet<String>,
    /// The binding it gives a new value, whatever that held.
    sets: Option<String>,
    /// Whether it makes that binding.
    declares: bool,
    /// Whether it may end or restart a loop it is not itself.
    jumps: bool,
    /// The tensor binding it copies.
    copies: Option<String>,
    /// The blocks in it, and whether each is a loop's.
    blocks: Vec<(Vec<Line>, bool)>,
}

/// A block around a copy: its lines, which one the copy is in, and whether it is a loop's.
type Around<'l> = (&'l [Line], usize, bool);

/// Make a move of every copy in the function body `stmts` whose source is not read again.
/// `results` are read after all of them.
pub(super) fn move_last_uses<'n>(
    stmts: &mut [HirStmt],
    results: impl IntoIterator<Item = &'n Leaf>,
) {
    let names = results.into_iter().filter_map(Leaf::var_name);
    let mut lent: HashSet<String> = names.map(str::to_string).collect();
    let lines = lines(stmts, &mut lent);
    let mut moves = Vec::new();
    decide(&lines, false, &mut Vec::new(), &lent, &mut moves);
    apply(stmts, &mut moves.into_iter());
}

/// The blocks directly inside `stmt`, and whether each is a loop's.
fn blocks(stmt: &mut HirStmt) -> Vec<(&mut Vec<HirStmt>, bool)> {
    match stmt {
        HirStmt::If {
            then_block,
            else_if_blocks,
            else_block,
            ..
        } => std::iter::once(then_block)
            .chain(else_if_blocks.iter_mut().map(|(_, block)| block))
            .chain(else_block)
            .map(|block| (block, false))
            .collect(),
        HirStmt::While { body, .. }
        | HirStmt::ForRange { body, .. }
        | HirStmt::ForEach { body, .. } => vec![(body, true)],
        HirStmt::Expr(expr)
        | HirStmt::VarDecl {
            init: Some(expr), ..
        } => match &mut expr.kind {
            HirExprKind::Loop { body, .. } => vec![(body, true)],
            HirExprKind::Block { stmts } => vec![(stmts, false)],
            HirExprKind::Match { arms, .. } => arms
                .iter_mut()
                .filter_map(|arm| match &mut arm.body.kind {
                    HirExprKind::Block { stmts } => Some((stmts, false)),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// The tensor binding `init` is a fresh copy of: by `.clone()`, or by a product with one.
fn copied(init: &HirExpr) -> Option<&str> {
    let source = match &init.kind {
        HirExprKind::Call { callee, args } if args.is_empty() => match &callee.kind {
            HirExprKind::FieldAccess { object, field } if field == CLONE_METHOD => object,
            _ => return None,
        },
        HirExprKind::Binary {
            op: BinaryOp::Multiply,
            left,
            right,
        } if matches!(&right.kind, HirExprKind::Literal(Literal::Float(one, _)) if *one == 1.0) => {
            match &left.kind {
                HirExprKind::Reference { operand, .. } => operand,
                _ => return None,
            }
        }
        _ => return None,
    };
    match &source.kind {
        HirExprKind::Variable(name)
            if matches!(source.ty, HirType::Tensor { .. }) && source.ty == init.ty =>
        {
            Some(name)
        }
        _ => None,
    }
}

/// What each of `stmts` does, `lent` collecting the names a borrow that is kept reads.
fn lines(stmts: &mut [HirStmt], lent: &mut HashSet<String>) -> Vec<Line> {
    stmts
        .iter_mut()
        .map(|stmt| {
            let mut line = Line {
                reads: Reads::of(std::slice::from_mut(stmt)).names,
                ..Line::default()
            };
            match stmt {
                HirStmt::VarDecl { name, ty, init, .. } => {
                    line.sets = Some(name.clone());
                    line.declares = true;
                    line.copies = init.as_ref().and_then(copied).map(str::to_string);
                    if matches!(ty, HirType::Reference { .. }) {
                        lent.extend(line.reads.iter().cloned());
                    }
                }
                HirStmt::Assign {
                    place: HirPlace::Var { name, .. },
                    value,
                    ..
                } => {
                    let mut reads = Reads::default();
                    reads.add(value);
                    line.sets = Some(name.clone());
                    line.reads = reads.names;
                }
                HirStmt::Break { .. } | HirStmt::Continue { .. } => line.jumps = true,
                _ => {}
            }
            for (block, looped) in blocks(stmt) {
                let inner = lines(block, lent);
                line.jumps |= !looped && inner.iter().any(|line| line.jumps);
                line.blocks.push((inner, looped));
            }
            line
        })
        .collect()
}

/// Push onto `moves` whether each copy in `lines`, in order, may be a move.
fn decide<'l>(
    lines: &'l [Line],
    looped: bool,
    around: &mut Vec<Around<'l>>,
    lent: &HashSet<String>,
    moves: &mut Vec<bool>,
) {
    for (at, line) in lines.iter().enumerate() {
        around.push((lines, at, looped));
        if let Some(source) = &line.copies {
            moves.push(!lent.contains(source) && is_dead(source, around));
        }
        for (block, looped) in &line.blocks {
            decide(block, *looped, around, lent, moves);
        }
        let _ = around.pop();
    }
}

/// Whether nothing reads what `name` holds after the innermost line of `around`.
fn is_dead(name: &str, around: &[Around<'_>]) -> bool {
    for (lines, at, looped) in around.iter().rev() {
        for line in &lines[at + 1..] {
            if line.jumps || line.reads.contains(name) {
                return false;
            }
            if line.sets.as_deref() == Some(name) {
                return true;
            }
        }
        let declared = |line: &Line| line.declares && line.sets.as_deref() == Some(name);
        if lines[..*at].iter().any(declared) {
            return true;
        }
        // The next iteration may read it.
        if *looped {
            return false;
        }
    }
    false
}

/// Turn each copy in `stmts`, in the order [`decide`] met them, into a move where `moves` says.
fn apply(stmts: &mut [HirStmt], moves: &mut impl Iterator<Item = bool>) {
    for stmt in stmts {
        if let HirStmt::VarDecl {
            init: Some(init), ..
        } = stmt
            && let Some(source) = copied(init).map(str::to_string)
            && moves.next() == Some(true)
        {
            init.kind = HirExprKind::Variable(source);
        }
        for (block, _) in blocks(stmt) {
            apply(block, moves);
        }
    }
}
