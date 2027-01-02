//! Dropping what nothing reads: the loss, a tangent only the loss needed, a value only its
//! tangent's.

use std::collections::{HashMap, HashSet};

use neuro_hir::{HirExpr, HirExprKind, HirPlace, HirStmt, HirType};

use crate::autodiff::names::Reads;
use crate::autodiff::tape::CLONE_METHOD;

use super::written;

/// `stmts` without the bindings nothing they return or do depends on: the loss, a tangent only
/// the loss needed, a value only its tangent's.
pub(super) fn live(mut stmts: Vec<HirStmt>) -> Vec<HirStmt> {
    let mut uses = Uses::default();
    uses.block(&mut stmts);
    let mut open: Vec<String> = uses.roots.into_iter().collect();
    let mut live: HashSet<String> = open.iter().cloned().collect();
    while let Some(name) = open.pop() {
        for read in uses.reads.remove(&name).unwrap_or_default() {
            if live.insert(read.clone()) {
                open.push(read);
            }
        }
    }
    sweep(&mut stmts, &live);
    stmts
}

/// What each binding is made from, and what is needed whatever reads it.
#[derive(Default)]
struct Uses {
    reads: HashMap<String, HashSet<String>>,
    roots: HashSet<String>,
}

/// The binding a statement only gives a value to, by reading others.
fn gives(stmt: &HirStmt) -> Option<&str> {
    match stmt {
        HirStmt::VarDecl {
            name,
            init: Some(init),
            ..
        } if is_pure(init) => Some(name),
        HirStmt::Assign { place, value, .. } if is_pure(value) => match place {
            HirPlace::Deref { .. } => None,
            HirPlace::TensorIndex { object, .. }
                if matches!(object.ty, HirType::Reference { .. }) =>
            {
                None
            }
            place => written(place),
        },
        HirStmt::TensorCompoundAssign {
            place: HirPlace::Var { name, .. },
            value,
            ..
        } if is_pure(value) => Some(name),
        _ => None,
    }
}

/// Whether evaluating `expr` does nothing but give its value.
fn is_pure(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::Call { callee, args } => {
            args.is_empty()
                && matches!(&callee.kind, HirExprKind::FieldAccess { object, field }
                    if field == CLONE_METHOD && matches!(object.ty.referent(), HirType::Tensor { .. }))
        }
        HirExprKind::Block { .. }
        | HirExprKind::Loop { .. }
        | HirExprKind::Match { .. }
        | HirExprKind::TensorApply { .. } => false,
        HirExprKind::TupleLiteral { elements } => elements.iter().all(is_pure),
        HirExprKind::StructLiteral { fields, .. } => fields.iter().all(|f| is_pure(&f.value)),
        HirExprKind::EnumConstruct { payload, .. } => payload.iter().all(is_pure),
        _ => true,
    }
}

impl Uses {
    fn block(&mut self, stmts: &mut [HirStmt]) {
        for stmt in stmts {
            if let Some(name) = gives(stmt).map(str::to_string) {
                let reads = Reads::of(std::slice::from_mut(stmt)).names;
                self.reads.entry(name).or_default().extend(reads);
                continue;
            }
            match stmt {
                HirStmt::If {
                    condition,
                    then_block,
                    else_if_blocks,
                    else_block,
                    ..
                } => {
                    self.needs(condition);
                    self.block(then_block);
                    for (condition, block) in else_if_blocks {
                        self.needs(condition);
                        self.block(block);
                    }
                    if let Some(block) = else_block {
                        self.block(block);
                    }
                }
                HirStmt::While {
                    condition, body, ..
                } => {
                    self.needs(condition);
                    self.block(body);
                }
                HirStmt::ForRange {
                    start, end, body, ..
                } => {
                    self.needs(start);
                    self.needs(end);
                    self.block(body);
                }
                HirStmt::VarDecl {
                    init:
                        Some(HirExpr {
                            kind: HirExprKind::Block { stmts },
                            ..
                        }),
                    ..
                }
                | HirStmt::Expr(HirExpr {
                    kind: HirExprKind::Block { stmts } | HirExprKind::Loop { body: stmts, .. },
                    ..
                }) => self.block(stmts),
                HirStmt::Expr(HirExpr {
                    kind: HirExprKind::Match { scrutinee, arms },
                    ..
                }) => {
                    self.needs(scrutinee);
                    for arm in arms {
                        match &mut arm.body.kind {
                            HirExprKind::Block { stmts } => self.block(stmts),
                            _ => self.needs(&arm.body),
                        }
                    }
                }
                other => self
                    .roots
                    .extend(Reads::of(std::slice::from_mut(other)).names),
            }
        }
    }

    fn needs(&mut self, expr: &HirExpr) {
        let mut reads = Reads::default();
        reads.add(expr);
        self.roots.extend(reads.names);
    }
}

fn sweep(stmts: &mut Vec<HirStmt>, live: &HashSet<String>) {
    stmts.retain_mut(|stmt| {
        if let Some(name) = gives(stmt) {
            return live.contains(name);
        }
        match stmt {
            HirStmt::If {
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => {
                sweep(then_block, live);
                for (_, block) in else_if_blocks {
                    sweep(block, live);
                }
                if let Some(block) = else_block {
                    sweep(block, live);
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => sweep(body, live),
            HirStmt::VarDecl {
                init:
                    Some(HirExpr {
                        kind: HirExprKind::Block { stmts },
                        ..
                    }),
                ..
            }
            | HirStmt::Expr(HirExpr {
                kind: HirExprKind::Block { stmts } | HirExprKind::Loop { body: stmts, .. },
                ..
            }) => sweep(stmts, live),
            HirStmt::Expr(HirExpr {
                kind: HirExprKind::Match { arms, .. },
                ..
            }) => {
                for arm in arms {
                    if let HirExprKind::Block { stmts } = &mut arm.body.kind {
                        sweep(stmts, live);
                    }
                }
            }
            _ => {}
        }
        true
    });
}
