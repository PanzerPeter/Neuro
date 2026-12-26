// Editor features for Neuro that need no language server: diagnostics from `neuroc check`,
// an outline of the file's declarations, keyword and type completion, and commands that
// run, test or check the active file. Plain CommonJS with no dependencies, so the
// extension ships without a build step. Anything that needs name resolution (member
// completion, go to definition, hover) waits for the language server.

'use strict';

const vscode = require('vscode');
const { execFile } = require('child_process');
const fs = require('fs');
const path = require('path');

const LANGUAGE = 'neuro';
const STD_SOURCE = /[\\/]compiler[\\/]neuroc[\\/]std[\\/][^\\/]+$/;

// The attribute set the type checker accepts (`IMPLEMENTED_ATTRIBUTES` in
// compiler/semantic-analysis), plus the module-level `@no_prelude`. An unknown name is a
// compile error, so this list only ever suggests names the compiler takes.
const ATTRIBUTES = [
    'derive', 'grad', 'no_grad', 'checkpoint', 'gpu', 'kernel', 'test', 'track_caller', 'allow',
    'no_prelude',
];

/** @param {vscode.ExtensionContext} context */
function activate(context) {
    const diagnostics = vscode.languages.createDiagnosticCollection(LANGUAGE);
    const checker = new Checker(diagnostics);
    const selector = { language: LANGUAGE };

    const autoCheck = (doc) => {
        // The compiler's own library calls reserved `__` builtins that only the driver may use,
        // so checking one of its files alone reports errors that are not there.
        if (STD_SOURCE.test(doc.uri.fsPath)) return;
        if (doc.languageId === LANGUAGE && setting('checkOnSave')) checker.check(doc);
    };
    const checkAllOpen = () => vscode.workspace.textDocuments.forEach(autoCheck);
    const compiler = new CompilerWatch((version) => {
        checker.source = version;
        checkAllOpen();
    });

    context.subscriptions.push(
        diagnostics,
        compiler,
        vscode.workspace.onDidSaveTextDocument(autoCheck),
        vscode.workspace.onDidOpenTextDocument(autoCheck),
        vscode.workspace.onDidCloseTextDocument((doc) => checker.forget(doc.uri)),
        vscode.workspace.onDidGrantWorkspaceTrust(() => compiler.start()),
        vscode.workspace.onDidChangeConfiguration((change) => {
            if (change.affectsConfiguration('neuro.compilerPath')) compiler.start();
        }),
        vscode.commands.registerCommand('neuro.checkFile', () => withActiveFile((doc) => checker.check(doc, true))),
        vscode.commands.registerCommand('neuro.runFile', () => withActiveFile((doc) => runTask('run', doc))),
        vscode.commands.registerCommand('neuro.testFile', () => withActiveFile((doc) => runTask('test', doc))),
        vscode.languages.registerDocumentSymbolProvider(selector, { provideDocumentSymbols: documentSymbols }),
        vscode.languages.registerCompletionItemProvider(selector, completionProvider(context), '@'),
        vscode.languages.registerCodeLensProvider(selector, { provideCodeLenses: codeLenses }),
    );
    compiler.start();
}

function deactivate() {}

function setting(name) {
    return vscode.workspace.getConfiguration(LANGUAGE).get(name);
}

function compilerPath() {
    return setting('compilerPath') || 'neuroc';
}

async function withActiveFile(action) {
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.document.languageId !== LANGUAGE) {
        vscode.window.showWarningMessage('Open a Neuro file first.');
        return;
    }
    const doc = editor.document;
    if (doc.isUntitled) {
        vscode.window.showWarningMessage('Save the file first: neuroc reads it from disk.');
        return;
    }
    if (doc.isDirty) await doc.save();
    action(doc);
}

/** The file `neuro.compilerPath` names, looked up on PATH when it is a bare name. */
function compilerFile() {
    const name = compilerPath();
    if (path.basename(name) !== name) return name;
    const names = process.platform === 'win32' ? [`${name}.exe`, name] : [name];
    return (process.env.PATH ?? '')
        .split(path.delimiter)
        .flatMap((dir) => names.map((n) => path.join(dir, n)))
        .find((file) => fs.existsSync(file));
}

/**
 * Reports the compiler's version at start and again whenever its binary is replaced. Without
 * this, errors from an old compiler stay on screen after an upgrade until each file is saved.
 */
class CompilerWatch {
    /** @param {(version: string) => void} onChange */
    constructor(onChange) {
        this.onChange = onChange;
        this.file = undefined;
        this.listener = (now, before) => {
            if (now.mtimeMs && now.mtimeMs !== before.mtimeMs) this.report();
        };
    }

    start() {
        this.dispose();
        if (!vscode.workspace.isTrusted) return;
        this.file = compilerFile();
        if (this.file) fs.watchFile(this.file, { interval: 2000, persistent: false }, this.listener);
        this.report();
    }

    report() {
        execFile(compilerPath(), ['--version'], { timeout: 10_000 }, (error, stdout) => {
            this.onChange(error ? 'neuroc' : stdout.trim());
        });
    }

    dispose() {
        if (this.file) fs.unwatchFile(this.file, this.listener);
        this.file = undefined;
    }
}

// ---------------------------------------------------------------------------------------
// Diagnostics

/**
 * The `main.nr` of the program a directory module's file belongs to. Module paths start at
 * the program's root directory, so `import model` in `optim/mod.nr` resolves only from there.
 */
function programMain(file) {
    let dir = path.dirname(file);
    if (!fs.existsSync(path.join(dir, 'mod.nr'))) return undefined;
    while (fs.existsSync(path.join(dir, 'mod.nr'))) dir = path.dirname(dir);
    const main = path.join(dir, 'main.nr');
    return fs.existsSync(main) ? main : undefined;
}

class Checker {
    /** @param {vscode.DiagnosticCollection} collection */
    constructor(collection) {
        this.collection = collection;
        // Root file -> the files its last check reported on, so a new check of one root
        // clears what that root put on its imported modules and nothing else.
        this.reported = new Map();
        this.running = new Map();
        this.warnedMissing = false;
        this.source = 'neuroc'; // with its version, once known
    }

    /**
     * @param {vscode.TextDocument} doc
     * @param {string} root the file handed to neuroc: the document, or its program's `main.nr`
     */
    check(doc, announce = false, root = doc.uri.fsPath) {
        // An untrusted workspace could point neuro.compilerPath at anything.
        if (!vscode.workspace.isTrusted || doc.uri.scheme !== 'file') return;
        const file = doc.uri.fsPath;
        this.running.get(file)?.kill();
        const cwd = path.dirname(root);
        const child = execFile(
            compilerPath(),
            ['check', path.basename(root)],
            { cwd, timeout: 60_000, maxBuffer: 16 << 20 },
            (error, stdout, stderr) => {
                if (this.running.get(file) !== child) return; // superseded by a newer run
                this.running.delete(file);
                if (error && error.code === 'ENOENT') return this.missingCompiler();
                if (error && error.killed) return;
                const found = parseDiagnostics(stderr, cwd, this.source);
                const located = [...found.values()].flat().some((d) => d.severity === vscode.DiagnosticSeverity.Error);
                if (error && !located) {
                    const message = lastErrorLine(stderr) || `neuroc check exited with code ${error.code}`;
                    const main = root === file && message.startsWith('Module error:') && programMain(file);
                    if (main) return this.check(doc, announce, main);
                    // A failure with no located error (a module that cannot be found, a crash)
                    // still belongs on the file, or the user sees at most its warnings.
                    const failure = new vscode.Diagnostic(
                        new vscode.Range(0, 0, 0, 0), message, vscode.DiagnosticSeverity.Error,
                    );
                    failure.source = this.source;
                    found.set(root, [...(found.get(root) ?? []), failure]);
                }
                this.publish(file, found);
                if (announce && !error) {
                    vscode.window.setStatusBarMessage(`$(check) neuroc check: ${path.basename(file)} passed`, 4000);
                }
            },
        );
        this.running.set(file, child);
    }

    publish(root, found) {
        for (const stale of this.reported.get(root) ?? []) {
            if (!found.has(stale)) this.collection.delete(vscode.Uri.file(stale));
        }
        for (const [file, list] of found) this.collection.set(vscode.Uri.file(file), list);
        this.reported.set(root, [...found.keys()]);
    }

    forget(uri) {
        const root = uri.fsPath;
        this.running.get(root)?.kill();
        this.running.delete(root);
        for (const file of this.reported.get(root) ?? []) this.collection.delete(vscode.Uri.file(file));
        this.reported.delete(root);
    }

    missingCompiler() {
        if (this.warnedMissing) return;
        this.warnedMissing = true;
        vscode.window
            .showWarningMessage(
                `Neuro: could not start '${compilerPath()}'. Put neuroc on PATH or set neuro.compilerPath.`,
                'Open Settings',
            )
            .then((choice) => {
                if (choice) vscode.commands.executeCommand('workbench.action.openSettings', 'neuro.compilerPath');
            });
    }
}

const HEADER = /^(error|warning(?:\[([\w-]+)\])?|note): (.*)$/;
const LOCATION = /^\s*--> (.+):(\d+):(\d+)$/;
const CARETS = /^\s*\|\s*?( *)(\^+)\s*$/;

/**
 * Read `neuroc check`'s rendered diagnostics back into editor diagnostics.
 *
 *     error: type mismatch: expected i32, found string
 *      --> main.nr:2:5
 *       |
 *     2 |     val x: i32 = "a"
 *       |     ^^^^^^^^^^^^^^^^
 *
 * A `note:` belongs to the diagnostic above it and becomes its related information.
 * Columns are characters, the unit the compiler counts in.
 * ponytail: scrapes the human rendering; a `--message-format json` flag on neuroc removes the parser.
 *
 * @returns {Map<string, vscode.Diagnostic[]>} absolute file path -> its diagnostics
 */
function parseDiagnostics(text, cwd, source = 'neuroc') {
    const lines = text.split(/\r?\n/);
    const byFile = new Map();
    let previous = null;
    for (let i = 0; i < lines.length; i++) {
        const header = HEADER.exec(lines[i]);
        if (!header) continue;
        const at = LOCATION.exec(lines[i + 1] ?? '');
        if (!at) continue;
        const [, label, code, message] = header;
        const file = path.resolve(cwd, at[1]);
        const line = Number(at[2]) - 1;
        const column = Number(at[3]) - 1;
        // Below the location: the gutter, the source line, then the carets.
        const carets = CARETS.exec(lines[i + 4] ?? '');
        const width = carets ? carets[2].length : 1;
        const range = new vscode.Range(line, column, line, column + width);

        if (label === 'note' && previous) {
            const related = new vscode.DiagnosticRelatedInformation(
                new vscode.Location(vscode.Uri.file(file), range),
                message,
            );
            previous.relatedInformation = [...(previous.relatedInformation ?? []), related];
            continue;
        }
        const severity = label === 'error'
            ? vscode.DiagnosticSeverity.Error
            : label === 'note' ? vscode.DiagnosticSeverity.Information : vscode.DiagnosticSeverity.Warning;
        const diagnostic = new vscode.Diagnostic(range, message, severity);
        diagnostic.source = source;
        if (code) diagnostic.code = code;
        if (!byFile.has(file)) byFile.set(file, []);
        byFile.get(file).push(diagnostic);
        previous = diagnostic;
    }
    return byFile;
}

function lastErrorLine(text) {
    const lines = text.split(/\r?\n/).filter((l) => l.trim());
    const last = lines.reverse().find((l) => l.startsWith('Error:') || l.startsWith('error:'));
    return last ? last.replace(/^[Ee]rror: /, '') : undefined;
}

// ---------------------------------------------------------------------------------------
// Run and test

function runTask(command, doc) {
    const file = doc.uri.fsPath;
    // From the workspace folder, like `cargo run`: a program that opens files by relative
    // path finds them where the project keeps them, and `$neuroc` resolves paths there.
    const folder = vscode.workspace.getWorkspaceFolder(doc.uri);
    const cwd = folder ? folder.uri.fsPath : path.dirname(file);
    const extra = setting(command === 'run' ? 'runArgs' : 'testArgs') ?? [];
    const args = [command, ...extra, folder ? path.relative(cwd, file) : file];
    const task = new vscode.Task(
        { type: LANGUAGE, command, file },
        folder ?? vscode.TaskScope.Workspace,
        `${command} ${path.basename(file)}`,
        'neuroc',
        new vscode.ProcessExecution(compilerPath(), args, { cwd }),
        '$neuroc',
    );
    task.presentationOptions = { reveal: vscode.TaskRevealKind.Always, clear: true };
    vscode.tasks.executeTask(task);
}

function codeLenses(doc) {
    if (doc.isUntitled) return [];
    const lenses = [];
    let testLensPlaced = false;
    for (let i = 0; i < doc.lineCount; i++) {
        const text = doc.lineAt(i).text;
        if (/^func\s+main\s*\(/.test(text)) {
            lenses.push(new vscode.CodeLens(new vscode.Range(i, 0, i, 0), { title: '$(play) Run', command: 'neuro.runFile' }));
        } else if (!testLensPlaced && /^\s*@test\b/.test(text)) {
            // `neuroc test` runs every `@test` in the file, so one lens says so once.
            lenses.push(new vscode.CodeLens(new vscode.Range(i, 0, i, 0), { title: '$(beaker) Run tests in file', command: 'neuro.testFile' }));
            testLensPlaced = true;
        }
    }
    return lenses;
}

// ---------------------------------------------------------------------------------------
// Outline

// Generic lists nest one level deep (`impl<S: Iterator<Item = i32>> ...`).
const GENERICS = String.raw`<(?:[^<>]|<[^<>]*>)*>`;
const IDENT = String.raw`[_\p{L}][\p{L}\p{N}_]*`;
const DECLARATION = new RegExp(
    String.raw`^\s*(?:export\s+)?(func|struct|enum|trait|impl|type|newtype|const|module)\b\s*(?:${GENERICS}\s*)?(${IDENT})?(?:\s*${GENERICS})?(?:\s+for\s+(${IDENT}))?`,
    'u',
);

const SYMBOL_KIND = {
    func: vscode.SymbolKind.Function,
    struct: vscode.SymbolKind.Struct,
    enum: vscode.SymbolKind.Enum,
    trait: vscode.SymbolKind.Interface,
    impl: vscode.SymbolKind.Namespace,
    type: vscode.SymbolKind.TypeParameter,
    newtype: vscode.SymbolKind.Class,
    const: vscode.SymbolKind.Constant,
    module: vscode.SymbolKind.Module,
};

/**
 * Declarations nested by braces: an `impl`, `trait` or `module` holds the items inside it,
 * and anything declared inside a function body is local and left out. Braces inside
 * strings, chars and comments are skipped. A declaration with no body (`type`, `const`, a
 * trait method signature) spans its own line.
 * ponytail: a line scanner, not a parser; the language server replaces it.
 *
 * @param {vscode.TextDocument} doc
 */
function documentSymbols(doc) {
    const roots = [];
    const open = []; // { symbol, depth, container } for every declaration whose body is open
    let depth = 0;
    let commentDepth = 0; // block comments nest
    let pending = null; // the last declaration whose `{` has not been seen yet

    for (let i = 0; i < doc.lineCount; i++) {
        const text = doc.lineAt(i).text;
        const top = open[open.length - 1];
        const match = commentDepth > 0 || (top && !top.container) ? null : DECLARATION.exec(text);
        if (match && match[2]) {
            const [, keyword, name, forType] = match;
            const label = keyword !== 'impl' ? name : forType ? `impl ${name} for ${forType}` : `impl ${name}`;
            const nameAt = text.indexOf(name, text.indexOf(keyword) + keyword.length);
            const selection = new vscode.Range(i, nameAt, i, nameAt + name.length);
            const symbol = new vscode.DocumentSymbol(label, keyword, SYMBOL_KIND[keyword], doc.lineAt(i).range, selection);
            (top ? top.symbol.children : roots).push(symbol);
            pending = { symbol, container: ['impl', 'trait', 'module'].includes(keyword) };
        }

        let inString = false;
        for (let c = 0; c < text.length; c++) {
            const ch = text[c];
            const next = text[c + 1];
            if (commentDepth > 0) {
                if (ch === '*' && next === '/') { commentDepth--; c++; }
                else if (ch === '/' && next === '*') { commentDepth++; c++; }
            } else if (inString) {
                if (ch === '\\') c++;
                else if (ch === '"') inString = false;
            } else if (ch === '/' && next === '/') {
                break;
            } else if (ch === '/' && next === '*') {
                commentDepth = 1; c++;
            } else if (ch === '"') {
                inString = true;
            } else if (ch === "'" && text[c + 2] === "'") {
                c += 2; // a char literal such as '{'
            } else if (ch === '{') {
                depth++;
                if (pending) open.push({ ...pending, depth });
                pending = null;
            } else if (ch === '}') {
                const last = open[open.length - 1];
                if (last && last.depth === depth) {
                    last.symbol.range = new vscode.Range(last.symbol.range.start, new vscode.Position(i, c + 1));
                    open.pop();
                }
                depth = Math.max(0, depth - 1);
                pending = null;
            }
        }
        // A body-less declaration ends here unless its signature runs on to the next line.
        const following = i + 1 < doc.lineCount ? doc.lineAt(i + 1).text.trim() : '';
        if (pending && !/[{(,>+-]\s*$/.test(text) && !/^(where\b|\{|\)|->)/.test(following)) pending = null;
    }
    return roots;
}

// ---------------------------------------------------------------------------------------
// Completion

/**
 * Keywords, primitive and library types, builtins and prelude constants, read from the
 * grammar so the list cannot drift from the highlighting (which `tmlanguage_sync.rs` keeps
 * in step with the lexer). Member completion after `.` and `::` needs the language server.
 *
 * @param {vscode.ExtensionContext} context
 */
function completionProvider(context) {
    const grammar = JSON.parse(fs.readFileSync(context.asAbsolutePath('syntaxes/neuro.tmLanguage.json'), 'utf8'));
    const words = new Map(); // word -> CompletionItemKind
    const collect = (rule, kind) => {
        for (const pattern of grammar.repository[rule]?.patterns ?? []) {
            if (pattern.name?.includes('reserved')) continue; // reserved words are not usable
            const alternation = /\\b\(([\w|]+)\)\\b/.exec(pattern.match ?? '');
            if (!alternation) continue;
            for (const word of alternation[1].split('|')) if (!words.has(word)) words.set(word, kind(pattern.name ?? ''));
        }
    };
    const K = vscode.CompletionItemKind;
    collect('keywords', () => K.Keyword);
    collect('types', (scope) => (scope.includes('trait') ? K.Interface : scope.includes('primitive') ? K.TypeParameter : K.Class));
    collect('constants', () => K.Constant);
    collect('builtin_functions', () => K.Function);

    const items = [...words].map(([word, kind]) => {
        const item = new vscode.CompletionItem(word, kind);
        if (kind === K.Function) item.insertText = new vscode.SnippetString(`${word}($0)`);
        return item;
    });
    const attributes = ATTRIBUTES.map((name) => {
        const item = new vscode.CompletionItem(name, K.Property);
        item.detail = 'attribute';
        if (name === 'derive' || name === 'allow') item.insertText = new vscode.SnippetString(`${name}($0)`);
        return item;
    });

    return {
        provideCompletionItems(doc, position) {
            const before = doc.lineAt(position.line).text.slice(0, position.character);
            if (/@[\p{L}\p{N}_]*$/u.test(before)) return attributes;
            // After `.` or `::` a static word list is noise; leave it to word-based completion.
            if (/(\.|::)[\p{L}\p{N}_]*$/u.test(before)) return undefined;
            if (/\/\/.*$/.test(before)) return undefined;
            return items;
        },
    };
}

module.exports = { activate, deactivate, Checker, CompilerWatch, parseDiagnostics, documentSymbols, completionProvider };
