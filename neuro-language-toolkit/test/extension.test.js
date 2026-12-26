// Checks the parts of extension.js that are logic rather than wiring: reading
// `neuroc check` output back into diagnostics, choosing what to check, noticing a replaced
// compiler, and the outline scanner. Runs on plain Node with a stand-in for the `vscode`
// module, and a shell script as the compiler (so those two tests skip on Windows):
//
//   node --test neuro-language-toolkit/test/extension.test.js

'use strict';

const test = require('node:test');
const assert = require('node:assert');
const Module = require('module');
const fs = require('fs');
const os = require('os');
const path = require('path');

class Position { constructor(line, character) { Object.assign(this, { line, character }); } }
class Range {
    constructor(a, b, c, d) {
        if (a instanceof Position) Object.assign(this, { start: a, end: b });
        else Object.assign(this, { start: new Position(a, b), end: new Position(c, d) });
    }
}
let compilerPath = '';
const vscode = {
    workspace: { isTrusted: true, getConfiguration: () => ({ get: () => compilerPath }) },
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
const { Checker, CompilerWatch, parseDiagnostics, documentSymbols } = require('../extension.js');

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

const skip = process.platform === 'win32' && 'the stand-in compiler is a shell script';

function scratch(t, files) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'neuro-ext-'));
    t.after(() => fs.rmSync(dir, { recursive: true }));
    for (const [name, text] of Object.entries(files)) {
        fs.mkdirSync(path.dirname(path.join(dir, name)), { recursive: true });
        fs.writeFileSync(path.join(dir, name), text, { mode: 0o755 });
    }
    compilerPath = path.join(dir, 'neuroc');
    return dir;
}

function checked(file) {
    return new Promise((resolve) => {
        const checker = new Checker({});
        checker.publish = (_, found) => resolve(found);
        checker.check({ uri: { scheme: 'file', fsPath: file } });
    });
}

test('a directory module that fails alone is checked through its main.nr', { skip }, async (t) => {
    const script = '#!/bin/sh\n[ "$2" = main.nr ] && exit 0\necho "Error: Module error: no model" >&2\nexit 1\n';
    const dir = scratch(t, { neuroc: script, 'main.nr': '', 'optim/mod.nr': '', 'lone.nr': '' });
    assert.equal((await checked(path.join(dir, 'optim/mod.nr'))).size, 0);
    const lone = path.join(dir, 'lone.nr');
    assert.equal((await checked(lone)).get(lone)[0].message, 'Module error: no model');
});

test('an error with no location is shown beside the warnings', { skip }, async (t) => {
    const script = '#!/bin/sh\nprintf "warning: slow\\n --> a.nr:1:1\\n\\nError: lowering failed\\n" >&2\nexit 1\n';
    const file = path.join(scratch(t, { neuroc: script }), 'a.nr');
    assert.deepEqual((await checked(file)).get(file).map((d) => d.message), ['slow', 'lowering failed']);
});

test('replacing the compiler reports the new version', { skip }, async (t) => {
    const dir = scratch(t, { neuroc: '#!/bin/sh\necho neuroc 1\n', next: '#!/bin/sh\necho neuroc 2\n' });
    // `persistent: false` lets the process exit, so something else has to keep it alive.
    const alive = setInterval(() => {}, 1000);
    const seen = [];
    await new Promise((resolve) => {
        const watch = new CompilerWatch((version) => {
            seen.push(version);
            if (seen.length === 1) {
                // Wait for the first poll, so the watcher has the old file to compare with.
                setTimeout(() => {
                    fs.utimesSync(path.join(dir, 'next'), 1, 1);
                    fs.renameSync(path.join(dir, 'next'), compilerPath);
                }, 200);
            } else resolve();
        });
        t.after(() => { watch.dispose(); clearInterval(alive); });
        watch.start();
    });
    assert.deepEqual(seen, ['neuroc 1', 'neuroc 2']);
});
