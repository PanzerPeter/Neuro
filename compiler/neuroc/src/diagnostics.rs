// Rendering parse errors, type errors, lowering errors and instance-check failures against
// the source, with a line, a column and a caret.

use shared_types::{SourceMap, Span};
use std::path::Path;

/// Render a syntax or lexical error in the file `source` parsed at `base` the way a type
/// error is rendered. An input that ended early is pointed at its end; an error with no
/// location keeps its message alone.
pub(super) fn render_parse_error(
    sources: &SourceMap,
    base: usize,
    source: &str,
    error: &syntax_parsing::ParseError,
) -> String {
    // The end of input is shown just past the last visible character: placed after a
    // trailing newline, the caret would sit on a line no editor shows.
    let end = base + source.trim_end().len();
    let span = match error {
        syntax_parsing::ParseError::UnexpectedEof { .. } => Some(Span::new(end, end)),
        other => other.span().map(|span| {
            if span.start > end {
                Span::new(end, end)
            } else {
                span
            }
        }),
    };
    match span {
        Some(span) => render_diagnostic(sources, &error.to_string(), span),
        None => format!("error: {}", error),
    }
}

/// Render one diagnostic with its source location: the message, the file the span
/// falls in, the line and column, the offending source line, and a caret under the span.
///
/// The column counts characters, not bytes: a caret placed at a byte column drifts
/// away from the text it is meant to underline as soon as the line holds a
/// multi-byte character.
pub(super) fn render_diagnostic(sources: &SourceMap, message: &str, span: Span) -> String {
    render_labeled("error", sources, message, span)
}

/// Render one labeled span, the body of `error:`, `warning[...]:` and `note:` lines. A
/// span no file holds, or one that runs past its file, prints the message alone.
pub(super) fn render_labeled(
    label: &str,
    sources: &SourceMap,
    message: &str,
    span: Span,
) -> String {
    let bare = || format!("{}: {}", label, message);
    let Some((file, start)) = sources.locate(span.start) else {
        return bare();
    };
    let (path, source) = (&file.path, file.text.as_str());
    let Some(len) = span.end.checked_sub(span.start) else {
        return bare();
    };
    let span = Span::new(start, start + len);
    if span.end > source.len()
        || !source.is_char_boundary(span.start)
        || !source.is_char_boundary(span.end)
    {
        return bare();
    }

    let line_start = source[..span.start].rfind('\n').map_or(0, |i| i + 1);
    let line_end = source[span.start..]
        .find('\n')
        .map_or(source.len(), |i| span.start + i);
    let line_no = source[..line_start].matches('\n').count() + 1;
    let column = source[line_start..span.start].chars().count() + 1;
    // A span may run past the end of its first line (a multi-line expression); the
    // caret underlines the part that is on the line being shown, and never nothing.
    let width = source[span.start..span.end.min(line_end)]
        .chars()
        .count()
        .max(1);

    let gutter = " ".repeat(line_no.to_string().len());
    format!(
        "{label}: {message}\n\
         {gutter}--> {path}:{line_no}:{column}\n\
         {gutter} |\n\
         {line_no} | {line}\n\
         {gutter} | {pad}{carets}",
        label = label,
        message = message,
        gutter = gutter,
        path = path,
        line_no = line_no,
        column = column,
        line = source[line_start..line_end].trim_end_matches('\r'),
        pad = " ".repeat(column - 1),
        carets = "^".repeat(width),
    )
}

/// Report type errors against the source they came from.
pub(super) fn report_type_errors(
    path: &Path,
    sources: &SourceMap,
    errors: &[semantic_analysis::TypeError],
) -> anyhow::Error {
    eprintln!("Type errors found in {:?}:", path);
    for error in errors {
        eprintln!(
            "{}",
            render_diagnostic(sources, &error.to_string(), error.span())
        );
        // A use-after-move carries a second location: where the value went. It is the
        // half of that diagnostic a reader cannot find on their own.
        if let semantic_analysis::TypeError::UseOfMovedValue { moved_at, .. } = error {
            eprintln!(
                "{}",
                render_labeled("note", sources, "moved here", *moved_at)
            );
        }
        eprintln!();
    }
    anyhow::anyhow!("{} type error(s) found", errors.len())
}

/// Render a lowering failure. The derivative transform's refusal, an unsized `@gpu`
/// result and a shape check that fails at one instance are user-facing diagnostics with a location; every other variant
/// is a checker escape and has none.
pub(super) fn report_lowering_error(
    sources: &SourceMap,
    error: &hir_lowering::LoweringError,
) -> anyhow::Error {
    match error {
        hir_lowering::LoweringError::NotDifferentiable { span, .. } => {
            eprintln!("{}", render_diagnostic(sources, &error.to_string(), *span));
            anyhow::anyhow!("`@grad` function could not be differentiated")
        }
        hir_lowering::LoweringError::UnsizedGpuResult { span, .. } => {
            eprintln!("{}", render_diagnostic(sources, &error.to_string(), *span));
            anyhow::anyhow!("`@gpu` function result could not be sized")
        }
        hir_lowering::LoweringError::InstanceCheck { .. } => {
            report_instance_check(sources, error);
            anyhow::anyhow!("a check failed at one instance of a generic")
        }
        hir_lowering::LoweringError::InstanceChecks(errors) => {
            errors
                .iter()
                .for_each(|error| report_instance_check(sources, error));
            anyhow::anyhow!("{} checks failed at instances of generics", errors.len())
        }
        _ => anyhow::anyhow!("HIR lowering error: {}", error),
    }
}

/// One shape check that failed at an instance, reported where the extents came from, as a
/// violated `where` predicate is, with the operation that needed them as a note.
pub(super) fn report_instance_check(sources: &SourceMap, error: &hir_lowering::LoweringError) {
    let hir_lowering::LoweringError::InstanceCheck {
        span,
        origin,
        instance,
        ..
    } = error
    else {
        return;
    };
    eprintln!(
        "{}",
        render_diagnostic(sources, &error.to_string(), origin.unwrap_or(*span))
    );
    let note = match instance {
        Some(instance) => format!("checked here, in the instance {instance}"),
        None => "checked here".to_string(),
    };
    eprintln!("{}\n", render_labeled("note", sources, &note, *span));
}
