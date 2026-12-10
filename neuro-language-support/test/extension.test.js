// Checks the two parts of extension.js that are logic rather than wiring: reading
// `neuroc check` output back into diagnostics, and the outline scanner. Runs on plain
// Node with a stand-in for the `vscode` module:
//
//   node --test neuro-language-support/test/extension.test.js

'use strict';

const test = require('node:test');
const assert = require('node:assert');
const Module = require('module');

class Position { constructor(line, character) { Object.assign(this, { line, character }); } }
class Range {
    constructor(a, b, c, d) {
        if (a instanceof Position) Object.assign(this, { start: a, end: b });
        else Object.assign(this, { start: new Position(a, b), end: new Position(c, d) });
    }
}
const vscode = {
    Position,
    Range,
    Diagnostic: class { constructor(range, message, severity = 0) { Object.assign(this, { range, message, severity }); } },
    DiagnosticRelatedInformation: class { constructor(location, message) { Object.assign(this, { location, message }); } },
    Location: class { constructor(uri, range) { Object.assign(this, { uri, range }); } },
    Uri: { file: (fsPath) => ({ fsPath }) },
    DiagnosticSeverity: { Error: 0, Warning: 1, Information: 2 },
    SymbolKind: new Proxy({}, { get: (_, kind) => kind }),
    DocumentSymbol: class {
        constructor(name, detail, kind, range, selectionRange) {
            Object.assign(this, { name, detail, kind, range, selectionRange, children: [] });
        }
    },
};
const load = Module._load;
Module._load = function (request, ...rest) {
    return request === 'vscode' ? vscode : load.call(this, request, ...rest);
};
const { parseDiagnostics, documentSymbols } = require('../extension.js');

test('an error with a note becomes one diagnostic with related information', () => {
    const stderr = [
        'Type errors found in "moved.nr":',
        "error: use of moved value 'b'",
        ' --> moved.nr:7:17',
        '  |',
        '7 |     return take(b)',
        '  |                 ^',
        'note: moved here',
        ' --> moved.nr:5:18',
        '  |',
        '5 |     val x = take(b)',
        '  |                  ^',
        '',
        'warning[unused_result]: result of `f` is ignored',
        '  --> lib/util.nr:12:5',
        '   |',
        '12 |     f(x)',
        '   |     ^^^^',
        '',
        'Error: 1 type error(s) found',
    ].join('\n');
    const found = parseDiagnostics(stderr, '/w');

    const [error] = found.get('/w/moved.nr');
    assert.equal(error.message, "use of moved value 'b'");
    assert.deepEqual([error.range.start, error.range.end], [new Position(6, 16), new Position(6, 17)]);
    assert.equal(error.relatedInformation[0].message, 'moved here');
    assert.equal(error.relatedInformation[0].location.range.start.line, 4);

    const [warning] = found.get('/w/lib/util.nr');
    assert.equal(warning.severity, vscode.DiagnosticSeverity.Warning);
    assert.equal(warning.code, 'unused_result');
    assert.equal(warning.range.end.character - warning.range.start.character, 4);
});

test('the outline nests impl members and skips locals, comments and strings', () => {
    const source = [
        'trait Speaker {',
        '    func volume(&self) -> i32',
        '}',
        '/* func hidden() { /* nested */ }',
        '   func still_hidden() {} */',
        'impl<S: Iterator<Item = i32>> Speaker for Dog<S> {',
        '    func volume(&self) -> i32 {',
        '        val s = "}"',
        '        struct Local { x: i32 }',
        '        3',
        '    }',
        '}',
        'func main() -> i32 { 0 }',
    ];
    const doc = {
        lineCount: source.length,
        lineAt: (i) => ({ text: source[i], range: new Range(i, 0, i, source[i].length) }),
    };
    const outline = (symbols) => symbols.map((s) => [s.name, s.range.start.line, s.range.end.line, outline(s.children)]);
    assert.deepEqual(outline(documentSymbols(doc)), [
        ['Speaker', 0, 2, [['volume', 1, 1, []]]],
        ['impl Speaker for Dog', 5, 11, [['volume', 6, 10, []]]],
        ['main', 12, 12, []],
    ]);
});
