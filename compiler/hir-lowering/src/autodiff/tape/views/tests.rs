use super::*;

fn expr(kind: HirExprKind, ty: HirType, at: usize) -> HirExpr {
    HirExpr::new(kind, ty, Span::new(at, at + 1))
}

/// `&rows[index].items`, written at `at`.
fn items_of(index: &str, at: usize) -> HirExpr {
    let row = HirType::Struct("Row".to_string());
    let items = HirType::Collection {
        kind: neuro_hir::HirCollectionKind::Vec,
        args: vec![HirType::F32],
    };
    let rows = HirType::Slice(Box::new(row.clone()));
    let rows = expr(HirExprKind::Variable("rows".to_string()), shared(rows), at);
    let index = expr(HirExprKind::Variable(index.to_string()), HirType::U64, at);
    let element = HirExprKind::Index {
        object: Box::new(rows),
        index: Box::new(index),
    };
    let field = HirExprKind::FieldAccess {
        object: Box::new(expr(element, row, at)),
        field: "items".to_string(),
    };
    let borrow = HirExprKind::Reference {
        operand: Box::new(expr(field, items.clone(), at)),
        mutable: false,
    };
    expr(borrow, shared(items), at)
}

/// A loop settles only because the place it borrows at each position is one place.
#[test]
fn a_place_read_at_two_positions_is_one_place() {
    let opened = |index: &str, at: usize| {
        let mut open = Vec::new();
        let place = rebuilt(&items_of(index, at), &mut |node| match &node.kind {
            HirExprKind::Variable(name) if node.ty == HirType::U64 => {
                open.push(name.clone());
                let hole = HirExprKind::Variable(hole(0));
                Some(HirExpr::new(hole, HirType::U64, NOWHERE))
            }
            _ => None,
        });
        (place.expect("a place"), open)
    };
    let (first, read) = opened("i", 3);
    let (second, other) = opened("j", 90);
    assert_eq!(first, second);
    assert_eq!(
        (read, other),
        (vec!["i".to_string()], vec!["j".to_string()])
    );
}

#[test]
fn a_borrow_read_through_is_the_place_itself() {
    let borrow = items_of("i", 0);
    let ty = borrow.ty.referent().clone();
    let read = HirExprKind::Deref {
        operand: Box::new(borrow.clone()),
    };
    let again = HirExprKind::Reference {
        operand: Box::new(expr(read, ty, 7)),
        mutable: false,
    };
    let again = expr(again, borrow.ty.clone(), 7);
    let plain = |expr: &HirExpr| rebuilt(expr, &mut |_| None);
    assert_eq!(plain(&again), plain(&borrow));
}
