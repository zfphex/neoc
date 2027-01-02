const vscode = require('vscode');
const cp = require('node:child_process');
const path = require('node:path');
const fs = require('node:fs');
const os = require('node:os');

let lspProcess = null;
let rpc = null;
let serverReady = Promise.resolve();
let diagnosticCollection = null;
let outputChannel = null;
let runnerChannel = null;
let runnerResults = new Map();
let syncedVersions = new Map();
let perfMarkersCache = new Map();
let statusBarItem = null;
let inspectTarget = process.arch === 'arm64' ? 'aarch64-neon' : 'x86_64-avx2';
let inspectProfile = 'native-debug';
let inspectPanel = null;
let inspectState = { uri: null, fnName: null, headerLine: -1, line: 0, ch: 0 };
let inspectFollowCursor = true;
let perfLensEnabled = false;
let perfLensEmitter = null;
let decoSpill = null;
let decoCheck = null;
let decoSimd = null;
let decoRelated = null;

class RpcClient {
  constructor(proc) {
    this.proc = proc;
    this.buffer = Buffer.alloc(0);
    this.callbacks = new Map();
    this.handlers = new Map();
    this.nextId = 1;

    proc.stdout.on('data', chunk => this._onData(chunk));
    proc.stderr.on('data', chunk => {
      const text = chunk.toString();
      outputChannel?.appendLine(`[stderr] ${text}`);
      console.error('[neolang-lsp stderr]', text);
    });
  }

  _onData(chunk) {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    while (true) {
      const idx = this.buffer.indexOf('\r\n\r\n');
      if (idx === -1) break;
      const header = this.buffer.subarray(0, idx).toString('ascii');
      const match = header.match(/Content-Length:\s*(\d+)/i);
      if (!match) {
        this.buffer = this.buffer.subarray(idx + 4);
        continue;
      }
      const len = parseInt(match[1], 10);
      if (this.buffer.length < idx + 4 + len) break;

      const body = this.buffer.subarray(idx + 4, idx + 4 + len);
      this.buffer = this.buffer.subarray(idx + 4 + len);
      try {
        const msg = JSON.parse(body.toString('utf8'));
        if (msg.id !== undefined && this.callbacks.has(msg.id)) {
          const { resolve, reject } = this.callbacks.get(msg.id);
          this.callbacks.delete(msg.id);
          msg.error ? reject(msg.error) : resolve(msg.result);
        } else if (msg.method && this.handlers.has(msg.method)) {
          this.handlers.get(msg.method)(msg.params);
        }
      } catch (err) {
        outputChannel?.appendLine(`[json-parse-error] ${err.message}`);
      }
    }
  }

  request(method, params) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.callbacks.set(id, { resolve, reject });
      this.send({ jsonrpc: '2.0', id, method, params });
    });
  }

  notify(method, params) {
    this.send({ jsonrpc: '2.0', method, params });
  }

  send(msg) {
    const json = JSON.stringify(msg);
    const len = Buffer.byteLength(json, 'utf8');
    this.proc.stdin.write(`Content-Length: ${len}\r\n\r\n${json}`);
  }
}

function resolveBinary(workspaceRoot) {
  const configured = vscode.workspace.getConfiguration('neolang').get('lspPath');
  if (configured && fs.existsSync(configured)) {
    return configured;
  }

  const ext = process.platform === 'win32' ? '.exe' : '';
  const bin = `neoc${ext}`;
  const roots = [];
  if (workspaceRoot) roots.push(workspaceRoot);
  try {
    roots.push(path.resolve(fs.realpathSync(__dirname), '..', '..'));
  } catch (_) {}

  for (const root of roots) {
    const rel = path.join(root, 'target', 'release', bin);
    if (fs.existsSync(rel)) return rel;
    const dbg = path.join(root, 'target', 'debug', bin);
    if (fs.existsSync(dbg)) return dbg;
  }

  return bin;
}

function activate(context) {
  outputChannel = vscode.window.createOutputChannel('Neolang LSP');
  runnerChannel = vscode.window.createOutputChannel('Neolang Runner');
  outputChannel.appendLine('[Neolang] Activating extension...');

  diagnosticCollection = vscode.languages.createDiagnosticCollection('neolang');
  context.subscriptions.push(diagnosticCollection, outputChannel, runnerChannel);

  const workspaceRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;

  const docSelector = { language: 'neolang', scheme: 'file' };

  function syncDocument(doc) {
    if (doc.languageId === 'neolang' && doc.uri.scheme === 'file' && rpc) {
      const uri = doc.uri.toString();
      if (syncedVersions.get(uri) === doc.version) return;
      syncedVersions.set(uri, doc.version);
      rpc.notify('textDocument/didOpen', {
        textDocument: { uri, text: doc.getText(), version: doc.version }
      });
    }
  }

  function startServer() {
    syncedVersions.clear();
    perfMarkersCache.clear();
    if (lspProcess) {
      try {
        rpc?.notify('shutdown', {});
        lspProcess.kill();
      } catch (_) {}
      lspProcess = null;
      rpc = null;
    }

    const binaryPath = resolveBinary(workspaceRoot);
    let spawnPath = binaryPath;
    if (process.platform === 'win32' && fs.existsSync(binaryPath)) {
      const copyPath = path.join(os.tmpdir(), `neolang-lsp-${process.pid}-${Date.now()}.exe`);
      try {
        fs.copyFileSync(binaryPath, copyPath);
        spawnPath = copyPath;
      } catch (err) {
        outputChannel.appendLine(`[Neolang] Failed to shadow copy binary: ${err.message}`);
      }
    }
    outputChannel.appendLine(`[Neolang] Spawning binary: ${spawnPath}`);

    try {
      lspProcess = cp.spawn(spawnPath, ['lsp'], {
        cwd: workspaceRoot || process.cwd(),
        stdio: ['pipe', 'pipe', 'pipe']
      });
    } catch (err) {
      if (spawnPath !== binaryPath) {
        try { fs.unlinkSync(spawnPath); } catch (_) {}
      }
      vscode.window.showErrorMessage(`Neolang LSP could not start: ${err.message}`);
      outputChannel.appendLine(`[Neolang] Spawn failed: ${err.message}`);
      return;
    }

    lspProcess.on('error', err => {
      vscode.window.showErrorMessage(`Neolang LSP process error (${spawnPath}): ${err.message}`);
      outputChannel.appendLine(`[Neolang] Process error: ${err.message}`);
    });

    lspProcess.on('exit', (code, signal) => {
      if (spawnPath !== binaryPath) {
        try { fs.unlinkSync(spawnPath); } catch (_) {}
      }
      outputChannel.appendLine(`[Neolang] Process exited with code ${code}, signal ${signal}`);
    });

    rpc = new RpcClient(lspProcess);

    // Diagnostics handler
    rpc.handlers.set('textDocument/publishDiagnostics', ({ uri, diagnostics }) => {
      const targetUri = vscode.Uri.parse(uri);
      const diags = (diagnostics || []).map(d => {
        const range = new vscode.Range(
          d.range.start.line, d.range.start.character,
          d.range.end.line, d.range.end.character
        );
        const severity = d.severity === 1 ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning;
        const diag = new vscode.Diagnostic(range, d.message, severity);
        diag.source = d.source || 'neoc';
        if (d.code !== undefined && d.code !== null) {
          diag.code = d.code;
        }
        if (Array.isArray(d.relatedInformation) && d.relatedInformation.length > 0) {
          diag.relatedInformation = d.relatedInformation.map(ri => new vscode.DiagnosticRelatedInformation(
            new vscode.Location(
              vscode.Uri.parse(ri.location.uri),
              new vscode.Range(
                ri.location.range.start.line, ri.location.range.start.character,
                ri.location.range.end.line, ri.location.range.end.character
              )
            ),
            ri.message
          ));
        }
        return diag;
      });
      diagnosticCollection.set(targetUri, diags);
      const activeEd = vscode.window.activeTextEditor;
      if (activeEd && activeEd.document.uri.toString() === targetUri.toString()) {
        refreshRelatedDecorations(activeEd);
      }
    });

    // Initialize handshake
    serverReady = rpc.request('initialize', {
      rootUri: vscode.workspace.workspaceFolders?.[0]?.uri.toString() || null,
      capabilities: {}
    }).then(initRes => {
      outputChannel.appendLine('[Neolang] Initialize handshake completed successfully.');
      rpc.notify('initialized', {});
      rpc.notify('neolang/setInspectTarget', {
        target: inspectTarget,
        profile: inspectProfile
      });

      // Sync all currently opened documents immediately
      for (const doc of vscode.workspace.textDocuments) {
        syncDocument(doc);
      }
      if (perfLensEmitter) perfLensEmitter.fire();
    }).catch(err => {
      outputChannel.appendLine(`[Neolang] Initialize handshake failed: ${JSON.stringify(err)}`);
    });
  }

  startServer();

  statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusBarItem.command = 'neolang.selectTarget';
  statusBarItem.tooltip = 'Click to switch Neolang inspect ISA target & profile';
  function updateStatusBar() {
    statusBarItem.text = `$(cpu) ${inspectTarget} · ${inspectProfile}`;
  }
  updateStatusBar();
  statusBarItem.show();
  context.subscriptions.push(statusBarItem);

  // Register Restart Server & Target Switcher commands
  context.subscriptions.push(
    vscode.commands.registerCommand('neolang.restartServer', () => {
      startServer();
      vscode.window.showInformationMessage('Neolang Language Server restarted.');
    }),
    vscode.commands.registerCommand('neolang.selectTarget', async () => {
      const targetPick = await vscode.window.showQuickPick(
        [
          { label: 'aarch64-neon', description: 'AArch64 NEON (128-bit, 32 VEC regs)' },
          { label: 'x86_64-avx2', description: 'x86-64 AVX2 (256-bit, 16 VEC regs)' },
          { label: 'x86_64-sse', description: 'x86-64 SSE (128-bit, 16 VEC regs)' },
          { label: 'x86_64-avx512', description: 'x86-64 AVX-512 (512-bit)' }
        ],
        { placeHolder: `Select ISA target (current: ${inspectTarget})` }
      );
      if (!targetPick) return;
      const profilePick = await vscode.window.showQuickPick(
        [
          { label: 'native-release', description: 'Native profile, overflow checks off' },
          { label: 'native-debug', description: 'Native profile, overflow checks on' },
          { label: 'sandbox', description: 'Sandbox profile, overflow checks on' }
        ],
        { placeHolder: `Select build profile (current: ${inspectProfile})` }
      );
      if (!profilePick) return;
      inspectTarget = targetPick.label;
      inspectProfile = profilePick.label;
      updateStatusBar();
      if (rpc) {
        rpc.notify('neolang/setInspectTarget', {
          target: inspectTarget,
          profile: inspectProfile
        });
      }
      refreshInspectPanel();
      refreshPerfMarkers();
    })
  );

  function svgDotUri(color) {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12"><circle cx="6" cy="6" r="3.5" fill="${color}"/></svg>`;
    return vscode.Uri.parse(`data:image/svg+xml;utf8,${encodeURIComponent(svg)}`);
  }

  decoSpill = vscode.window.createTextEditorDecorationType({
    gutterIconPath: svgDotUri('#f97316'),
    gutterIconSize: 'contain'
  });
  decoCheck = vscode.window.createTextEditorDecorationType({
    gutterIconPath: svgDotUri('#eab308'),
    gutterIconSize: 'contain'
  });
  decoSimd = vscode.window.createTextEditorDecorationType({
    gutterIconPath: svgDotUri('#38bdf8'),
    gutterIconSize: 'contain'
  });
  decoRelated = vscode.window.createTextEditorDecorationType({
    borderWidth: '0 0 1.5px 0',
    borderStyle: 'dotted',
    borderColor: new vscode.ThemeColor('editorInfo.foreground'),
    overviewRulerColor: new vscode.ThemeColor('editorInfo.foreground'),
    overviewRulerLane: vscode.OverviewRulerLane.Right
  });
  context.subscriptions.push(decoSpill, decoCheck, decoSimd, decoRelated);

  function refreshRelatedDecorations(editor) {
    if (!decoRelated) return;
    if (!editor || editor.document.languageId !== 'neolang') {
      if (editor) editor.setDecorations(decoRelated, []);
      return;
    }
    const uri = editor.document.uri;
    const uriStr = uri.toString();
    const diags = diagnosticCollection?.get(uri) || [];
    const cursorLine = editor.selection?.active?.line ?? -1;
    const items = [];
    for (const d of diags) {
      if (cursorLine < d.range.start.line || cursorLine > d.range.end.line) continue;
      for (const ri of (d.relatedInformation || [])) {
        if (ri.location.uri.toString() === uriStr) {
          items.push({
            range: ri.location.range,
            hoverMessage: ri.message
          });
        }
      }
    }
    editor.setDecorations(decoRelated, items);
  }

  perfLensEmitter = new vscode.EventEmitter();
  context.subscriptions.push(perfLensEmitter);

  async function fetchPerfMarkers(doc) {
    if (!rpc) return null;
    syncDocument(doc);
    const uri = doc.uri.toString();
    const key = `${uri}|${doc.version}|${inspectTarget}|${inspectProfile}`;
    if (perfMarkersCache.has(key)) return perfMarkersCache.get(key);
    const p = rpc.request('neolang/perfMarkers', {
      textDocument: { uri }
    }).catch(() => null);
    perfMarkersCache.clear();
    perfMarkersCache.set(key, p);
    return p;
  }

  async function refreshPerfMarkers() {
    perfLensEmitter.fire();
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.document.languageId !== 'neolang' || !perfLensEnabled || !rpc) {
      if (editor) {
        editor.setDecorations(decoSpill, []);
        editor.setDecorations(decoCheck, []);
        editor.setDecorations(decoSimd, []);
      }
      return;
    }
    try {
      const res = await fetchPerfMarkers(editor.document);
      const spills = [];
      const checks = [];
      const simds = [];
      for (const m of (res?.markers || [])) {
        const range = new vscode.Range(m.line, 0, m.line, 0);
        const item = { range, hoverMessage: m.detail };
        if (m.kind === 'spill') spills.push(item);
        else if (m.kind === 'check') checks.push(item);
        else simds.push(item);
      }
      editor.setDecorations(decoSpill, spills);
      editor.setDecorations(decoCheck, checks);
      editor.setDecorations(decoSimd, simds);
    } catch (_) {}
  }

  context.subscriptions.push(
    vscode.languages.registerCodeLensProvider(docSelector, {
      onDidChangeCodeLenses: perfLensEmitter.event,
      async provideCodeLenses(doc) {
        await serverReady;
        if (!rpc) return [];
        syncDocument(doc);
        const uri = doc.uri.toString();
        const lenses = [];

        try {
          const runRes = await rpc.request('neolang/runnables', {
            textDocument: { uri }
          });
          for (const r of (runRes?.runnables || [])) {
            const key = `${uri}::${r.kind}::${r.fnName}`;
            const cached = runnerResults.get(key);
            const range = new vscode.Range(r.line, 0, r.line, 0);
            if (r.kind === 'bench') {
              const title = cached ? `▶ Run Bench  (${cached})` : '▶ Run Bench';
              lenses.push(new vscode.CodeLens(range, {
                title,
                command: 'neolang.runBench',
                arguments: [uri, r.fnName]
              }));
            } else if (r.kind === 'test') {
              const title = cached ? `▶ Run Test  (${cached})` : '▶ Run Test';
              lenses.push(new vscode.CodeLens(range, {
                title,
                command: 'neolang.runTest',
                arguments: [uri, r.label, r.fnName]
              }));
            }
          }
        } catch (err) {
          outputChannel?.appendLine(`[Neolang] runnables error: ${JSON.stringify(err)}`);
        }

        if (perfLensEnabled) {
          try {
            const res = await fetchPerfMarkers(doc);
            for (const l of (res?.lenses || [])) {
              lenses.push(new vscode.CodeLens(
                new vscode.Range(l.line, 0, l.line, 0),
                {
                  title: l.text,
                  command: 'neolang.inspectAssembly',
                  arguments: [uri, l.fnName]
                }
              ));
            }
          } catch (_) {}
        }

        return lenses;
      }
    }),
    vscode.commands.registerCommand('neolang.togglePerfLens', () => {
      perfLensEnabled = !perfLensEnabled;
      refreshPerfMarkers();
    }),
    vscode.commands.registerCommand('neolang.runBench', async (uriArg, fnNameArg) => {
      const editor = vscode.window.activeTextEditor;
      const uri = uriArg || editor?.document?.uri?.toString();
      if (!uri || !rpc) return;
      if (editor && editor.document.languageId === 'neolang') {
        syncDocument(editor.document);
      }
      runnerChannel.show(true);
      runnerChannel.appendLine(`[bench] running ${fnNameArg || 'first @bench'}...`);
      const res = await rpc.request('neolang/runBench', {
        textDocument: { uri },
        fnName: fnNameArg || undefined
      });
      if (!res || res.error) {
        runnerChannel.appendLine(`  FAIL  ${res?.error || 'unknown error'}`);
        if (fnNameArg) {
          runnerResults.set(`${uri}::bench::${fnNameArg}`, 'FAIL');
          perfLensEmitter.fire();
        }
        return;
      }
      const summary = `${res.nsPerIter.toFixed(1)} ns/iter · ${res.cycPerIter.toFixed(1)} cyc · ${res.numSpills} spills · ${res.codeBytes} B`;
      runnerChannel.appendLine(`  ok    ${res.name.padEnd(28)} ${summary} (${res.iters} iters)`);
      runnerResults.set(`${uri}::bench::${res.fnName || fnNameArg}`, summary);
      perfLensEmitter.fire();
    }),
    vscode.commands.registerCommand('neolang.runTest', async (uriArg, testNameArg, fnNameArg) => {
      const editor = vscode.window.activeTextEditor;
      const uri = uriArg || editor?.document?.uri?.toString();
      if (!uri || !rpc) return;
      if (editor && editor.document.languageId === 'neolang') {
        syncDocument(editor.document);
      }
      const cacheKey = fnNameArg ? `${uri}::test::${fnNameArg}` : null;
      runnerChannel.show(true);
      runnerChannel.appendLine(`[test] running ${testNameArg || 'first @test'}...`);
      const res = await rpc.request('neolang/runTest', {
        textDocument: { uri },
        fnName: testNameArg || undefined
      });
      if (!res || res.error) {
        runnerChannel.appendLine(`  FAIL  ${res?.error || 'unknown error'}`);
        if (cacheKey) {
          runnerResults.set(cacheKey, 'FAIL');
          perfLensEmitter.fire();
        }
        return;
      }
      const summary = res.passed
        ? `ok · ${res.elapsedMs.toFixed(2)} ms`
        : 'FAIL';
      runnerChannel.appendLine(`  ${res.passed ? 'ok  ' : 'FAIL'}  ${res.name.padEnd(28)} ${res.elapsedMs.toFixed(2)} ms`);
      if (cacheKey) {
        runnerResults.set(cacheKey, summary);
        perfLensEmitter.fire();
      }
    })
  );

  function buildInspectHtml() {
    return `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { font-family: var(--vscode-editor-font-family, monospace); font-size: 12px; color: var(--vscode-editor-foreground); background: var(--vscode-editor-background); margin: 0; padding: 10px; }
  .bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; }
  button { background: var(--vscode-button-secondaryBackground); color: var(--vscode-button-secondaryForeground); border: none; padding: 4px 8px; cursor: pointer; font-size: 11px; border-radius: 3px; }
  button:hover { background: var(--vscode-button-secondaryHoverBackground); }
  button.active { background: var(--vscode-button-background); color: var(--vscode-button-foreground); }
  .hdr { background: var(--vscode-editorWidget-background); border: 1px solid var(--vscode-editorWidget-border); padding: 8px 10px; border-radius: 4px; margin-bottom: 8px; line-height: 1.5; }
  .delta { background: var(--vscode-diffEditor-insertedTextBackground, rgba(35,134,54,0.18)); padding: 5px 8px; border-radius: 3px; margin-bottom: 8px; font-weight: 600; }
  .delta.worse { background: var(--vscode-diffEditor-removedTextBackground, rgba(248,81,73,0.18)); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  tr { cursor: pointer; }
  tr:hover { background: var(--vscode-list-hoverBackground); }
  tr.hl { background: var(--vscode-editor-selectionBackground); }
  tr.diff-add { background: rgba(46, 160, 67, 0.22); }
  tr.diff-del { background: rgba(248, 81, 73, 0.22); text-decoration: line-through; opacity: 0.75; }
  td { padding: 1px 6px; white-space: pre; vertical-align: top; }
  .off { color: var(--vscode-descriptionForeground); width: 42px; }
  .roll { color: #38bdf8; letter-spacing: 0.5px; }
  .roll-def { color: #fde047; font-weight: 700; }
  .roll-spill { color: #f87171; font-weight: 700; }
  .stale { color: #fbbf24; font-weight: 600; }
  .lbl { color: #a78bfa; font-weight: 600; }
  .isa-vec { color: #38bdf8; }
  .orig-spill { color: #fb923c; font-weight: 600; }
  .orig-check { color: #facc15; }
  .orig-set { color: #c084fc; }
  .orig-frame { color: var(--vscode-descriptionForeground); }
  .badge { font-size: 11px; opacity: 0.85; }
</style>
</head>
<body>
  <div class="bar">
    <button id="btnFollow" class="active">Follow Cursor</button>
    <button id="btnPin">Pin Baseline</button>
    <button id="btnDiff" style="display:none">Toggle Diff</button>
    <button id="btnRoll" class="active">Roll: VEC</button>
    <button id="btnCopy">Copy Asm</button>
    <button id="btnTarget">Switch Target</button>
  </div>
  <div id="hdr" class="hdr">Place cursor inside a Neolang function...</div>
  <div id="delta" class="delta" style="display:none"></div>
  <table id="tbl"></table>
<script>
  const vscode = acquireVsCodeApi();
  let cur = null;
  let isStale = false;
  let baseline = null;
  let showDiff = false;
  let rollMode = 'vec';
  let followCursor = true;
  let hlLine = -1;

  document.getElementById('btnFollow').onclick = () => {
    followCursor = !followCursor;
    document.getElementById('btnFollow').classList.toggle('active', followCursor);
    vscode.postMessage({ type: 'toggleFollow', enabled: followCursor });
  };

  document.getElementById('btnPin').onclick = () => {
    if (!cur) return;
    if (baseline && baseline.name === cur.name) {
      baseline = null;
      showDiff = false;
    } else {
      baseline = JSON.parse(JSON.stringify(cur));
    }
    render();
  };
  document.getElementById('btnDiff').onclick = () => {
    showDiff = !showDiff;
    render();
  };
  document.getElementById('btnRoll').onclick = () => {
    rollMode = rollMode === 'vec' ? 'gpr' : (rollMode === 'gpr' ? 'off' : 'vec');
    const btn = document.getElementById('btnRoll');
    btn.textContent = rollMode === 'vec' ? 'Roll: VEC' : (rollMode === 'gpr' ? 'Roll: GPR' : 'Roll: Off');
    btn.classList.toggle('active', rollMode !== 'off');
    render();
  };
  document.getElementById('btnTarget').onclick = () => vscode.postMessage({ type: 'selectTarget' });
  document.getElementById('btnCopy').onclick = () => {
    if (!cur) return;
    const lines = cur.insns.map(insn => insn.isa === 'label' ? insn.text : ('    ' + insn.text));
    vscode.postMessage({ type: 'copyText', text: lines.join('\\n') });
    const btn = document.getElementById('btnCopy');
    btn.textContent = 'Copied!';
    setTimeout(() => { btn.textContent = 'Copy Asm'; }, 1200);
  };

  function fmtDelta(label, a, b, suffix) {
    const d = b - a;
    const sign = d > 0 ? '+' : '';
    return label + ': ' + a + ' -> ' + b + ' (' + sign + d + (suffix || '') + ')';
  }
  function parseVecReg(text) {
    const t = text.trim();
    const sp = t.search(/\\s/);
    if (sp < 0) return { defReg: -1, anyReg: -1, isStore: false };
    const mnem = t.slice(0, sp).toLowerCase();
    const ops = t.slice(sp + 1).trim();
    const isStore = /^(str|st1|st2|st3|st4|stp|stur|vmov\\w*|mov\\w*)$/.test(mnem) && (mnem.startsWith('st') || ops.startsWith('['));
    const firstOp = ops.split(',')[0] || '';
    const firstMatch = firstOp.match(/\\b(?:[vsdq]|xmm|ymm|zmm)(\\d+)\\b/i);
    const anyMatch = ops.match(/\\b(?:[vsdq]|xmm|ymm|zmm)(\\d+)\\b/i);
    return {
      defReg: (!isStore && firstMatch) ? parseInt(firstMatch[1], 10) : -1,
      anyReg: anyMatch ? parseInt(anyMatch[1], 10) : -1,
      isStore
    };
  }
  const X64_GPR = {
    rax:0, eax:0, ax:0, al:0, rcx:1, ecx:1, cx:1, cl:1,
    rdx:2, edx:2, dx:2, dl:2, rbx:3, ebx:3, bx:3, bl:3,
    rsp:4, esp:4, rbp:5, ebp:5, rsi:6, esi:6, rdi:7, edi:7
  };
  function parseGpReg(text, isArm) {
    const t = text.trim();
    const sp = t.search(/\\s/);
    if (sp < 0) return { defReg: -1, anyReg: -1 };
    const mnem = t.slice(0, sp).toLowerCase();
    const ops = t.slice(sp + 1).trim();
    const isStore = mnem.startsWith('st') || ops.startsWith('[');
    const re = isArm ? /\\b[xw](\\d+)\\b/i : /\\b(r(?:1[0-5]|[89])[dwb]?|r[abcd]x|e[abcd]x|[abcd][xl]|r[sb]p|e[sb]p|r[sd]i|e[sd]i)\\b/i;
    const toNum = m => {
      if (!m) return -1;
      if (isArm) { const n = parseInt(m[1], 10); return n <= 28 ? n : -1; }
      const k = m[1].toLowerCase();
      if (k in X64_GPR) return X64_GPR[k];
      const rm = k.match(/^r(\\d+)/);
      return rm ? parseInt(rm[1], 10) : -1;
    };
    const firstOp = ops.split(',')[0] || '';
    const firstReg = toNum(firstOp.match(re));
    const anyReg = toNum(ops.match(re));
    return { defReg: isStore ? -1 : firstReg, anyReg };
  }
  function rollHtml(insn, vecW) {
    const isGpr = rollMode === 'gpr';
    const isArm = vecW === 32;
    const w = isGpr ? (isArm ? 29 : 16) : vecW;
    const mask = isGpr ? insn.liveGp : insn.liveFp;
    const isSpill = insn.origin === 'spill_store' || insn.origin === 'spill_reload';
    const { defReg, anyReg } = isGpr ? parseGpReg(insn.text, isArm) : parseVecReg(insn.text);
    const spillReg = isSpill ? anyReg : -1;
    let s = '';
    for (let i = 0; i < w; i++) {
      if (isSpill && i === spillReg) s += '<span class="roll-spill">!</span>';
      else if (i === defReg) s += '<span class="roll-def">*</span>';
      else s += ((mask >>> i) & 1) ? '|' : '.';
    }
    if (isSpill && spillReg < 0) s += '<span class="roll-spill">!</span>';
    return s;
  }
  function esc(s) {
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  function render() {
    const btnPin = document.getElementById('btnPin');
    const btnDiff = document.getElementById('btnDiff');
    const hdr = document.getElementById('hdr');
    const deltaEl = document.getElementById('delta');
    const tbl = document.getElementById('tbl');
    if (!cur) {
      hdr.textContent = 'No compiled function at cursor.';
      tbl.innerHTML = '';
      return;
    }
    const hasBase = baseline && baseline.name === cur.name;
    btnPin.textContent = hasBase ? 'Clear Baseline' : 'Pin Baseline';
    btnPin.classList.toggle('active', hasBase);
    btnDiff.style.display = hasBase ? '' : 'none';
    btnDiff.classList.toggle('active', showDiff);

    const cl = (cur.codeBytes / 64).toFixed(1);
    const spills = cur.numSpills > 0
      ? cur.numSpills + ' slots (' + cur.spillOps + ' ops: ' + cur.spilledVars.slice(0, 6).join(', ') + ')'
      : '0';
    const staleHtml = isStale ? ' <span class="stale">· compile error (showing last valid)</span>' : '';
    hdr.innerHTML =
      '<b>fn ' + esc(cur.name) + '</b> (' + esc(cur.target) + ' · ' + esc(cur.profile) + ')' + staleHtml + '<br>' +
      'Code: ' + cur.codeBytes + ' B (' + cl + ' cache lines) · ' + cur.totalInsns + ' insns (' + cur.simdInsns + ' SIMD)<br>' +
      'Regs: GPR ' + cur.peakGp + '/' + cur.availGp + ' · VEC ' + cur.peakFp + '/' + cur.availFp + ' · Stack: ' + cur.stackBytes + ' B · Spills: ' + esc(spills) + '<br>' +
      'Tags: ' + cur.boundsOps + ' bounds · ' + cur.overflowOps + ' overflow · ' + cur.setOps + ' set · ' + cur.dropOps + ' drop · ' + cur.tailOps + ' tail';

    if (isStale && tbl.rows.length > 0) {
      return;
    }

    if (hasBase) {
      deltaEl.style.display = '';
      const worse = cur.spillOps > baseline.spillOps ||
        cur.boundsOps > baseline.boundsOps ||
        (cur.simdInsns <= baseline.simdInsns && (cur.simdInsns < baseline.simdInsns || cur.totalInsns > baseline.totalInsns));
      deltaEl.classList.toggle('worse', worse);
      deltaEl.textContent =
        fmtDelta('Insns', baseline.totalInsns, cur.totalInsns) + '  |  ' +
        fmtDelta('SIMD', baseline.simdInsns, cur.simdInsns) + '  |  ' +
        fmtDelta('Bounds', baseline.boundsOps, cur.boundsOps) + '  |  ' +
        fmtDelta('Spills', baseline.numSpills, cur.numSpills) + '  |  ' +
        fmtDelta('Bytes', baseline.codeBytes, cur.codeBytes, ' B') + '  |  ' +
        fmtDelta('Stack', baseline.stackBytes, cur.stackBytes, ' B');
    } else {
      deltaEl.style.display = 'none';
    }

    const savedScroll = window.scrollY;
    let html = '';
    if (rollMode !== 'off') {
      const isArm = cur.vecWidth === 32;
      const hdrLabel = rollMode === 'gpr'
        ? ('gpr(' + (isArm ? '0123456789ABCDEF0123456789ABC' : '0123456789ABCDEF') + ')')
        : ('vec(' + (isArm ? '0123456789ABCDEF0123456789ABCDEF' : '0123456789ABCDEF') + ')');
      html += '<tr><td class="off">off</td><td class="off" title=". free  | live  * written  ! spill">' + hdrLabel + '</td><td class="off">insn</td><td class="off">tag</td></tr>';
    }
    const baseSet = (hasBase && showDiff) ? new Set(baseline.insns.map(i => i.text)) : null;
    for (const insn of cur.insns) {
      const off = insn.off.toString(16).padStart(4, '0');
      const isHl = hlLine >= 0 && insn.line === hlLine;
      let cls = '';
      if (insn.isa === 'label') cls = 'lbl';
      else if (insn.origin === 'spill_store' || insn.origin === 'spill_reload') cls = 'orig-spill';
      else if (insn.origin === 'bounds' || insn.origin === 'overflow') cls = 'orig-check';
      else if (insn.origin === 'set') cls = 'orig-set';
      else if (insn.origin === 'frame') cls = 'orig-frame';
      else if (insn.isa === 'avx2' || insn.isa === 'avx512' || insn.isa === 'sse' || insn.isa === 'neon') cls = 'isa-vec';
      const diffCls = (baseSet && insn.isa !== 'label' && !baseSet.has(insn.text)) ? ' diff-add' : '';
      const rowCls = (isHl ? 'hl' : '') + diffCls;
      const rollTd = rollMode !== 'off'
        ? '<td class="roll">' + (insn.isa === 'label' ? '' : rollHtml(insn, cur.vecWidth)) + '</td>'
        : '';
      const lineStr = insn.line >= 0 ? ('L' + (insn.line + 1)) : '';
      const tagStr = [insn.badge ? '[' + insn.badge + ']' : '', lineStr].filter(Boolean).join(' ');
      html += '<tr class="' + rowCls + '" data-line="' + insn.line + '">' +
        '<td class="off">' + off + '</td>' +
        rollTd +
        '<td class="' + cls + '">' + esc(insn.text) + '</td>' +
        '<td class="badge ' + cls + '">' + esc(tagStr) + '</td>' +
        '</tr>';
    }
    tbl.innerHTML = html;
    applyHighlight();
    if (!followCursor) {
      window.scrollTo(0, savedScroll);
    }
  }

  function applyHighlight() {
    const tbl = document.getElementById('tbl');
    let firstHl = null;
    for (const tr of tbl.rows) {
      const lnAttr = tr.getAttribute('data-line');
      const isHl = hlLine >= 0 && lnAttr !== null && parseInt(lnAttr, 10) === hlLine;
      tr.classList.toggle('hl', isHl);
      if (isHl && !firstHl) firstHl = tr;
    }
    if (followCursor && firstHl) firstHl.scrollIntoView({ block: 'nearest' });
  }

  document.getElementById('tbl').onclick = ev => {
    const tr = ev.target.closest('tr[data-line]');
    if (!tr) return;
    const ln = parseInt(tr.getAttribute('data-line'), 10);
    if (ln >= 0) vscode.postMessage({ type: 'jumpLine', line: ln });
  };

  window.addEventListener('message', ev => {
    const msg = ev.data;
    if (msg.type === 'report') {
      if (msg.report) {
        cur = msg.report;
        isStale = false;
      } else if (cur) {
        isStale = true;
      } else {
        cur = null;
        isStale = false;
      }
      render();
    } else if (msg.type === 'highlightLine') {
      if (hlLine !== msg.line) {
        hlLine = msg.line;
        applyHighlight();
      }
    }
  });
</script>
</body>
</html>`;
  }

  async function refreshInspectPanel() {
    if (!inspectPanel || !rpc || !inspectState.uri) return;
    const params = { textDocument: { uri: inspectState.uri } };
    if (inspectState.fnName) {
      params.fnName = inspectState.fnName;
    } else {
      params.position = { line: inspectState.line, character: inspectState.ch };
    }
    try {
      const report = await rpc.request('neolang/inspectFunction', params);
      if (report && report.name) {
        inspectState.fnName = report.name;
        inspectState.headerLine = report.headerLine ?? -1;
        inspectPanel.title = `Asm: ${report.name}`;
      }
      inspectPanel.webview.postMessage({ type: 'report', report });
    } catch (_) {}
  }

  context.subscriptions.push(
    vscode.commands.registerCommand('neolang.inspectAssembly', async (uriArg, fnNameArg) => {
      const editor = vscode.window.activeTextEditor;
      const uri = uriArg || editor?.document?.uri?.toString();
      if (!uri) return;
      if (editor && editor.document.languageId === 'neolang') {
        syncDocument(editor.document);
      }
      inspectState = {
        uri,
        fnName: fnNameArg || null,
        headerLine: -1,
        line: editor?.selection?.active?.line || 0,
        ch: editor?.selection?.active?.character || 0
      };
      if (!inspectPanel) {
        inspectFollowCursor = true;
        inspectPanel = vscode.window.createWebviewPanel(
          'neolangInspect',
          'Neolang Assembly',
          vscode.ViewColumn.Beside,
          { enableScripts: true, retainContextWhenHidden: true }
        );
        inspectPanel.webview.html = buildInspectHtml();
        inspectPanel.onDidDispose(() => { inspectPanel = null; });
        inspectPanel.webview.onDidReceiveMessage(msg => {
          if (msg.type === 'selectTarget') {
            vscode.commands.executeCommand('neolang.selectTarget');
          } else if (msg.type === 'copyText' && typeof msg.text === 'string') {
            vscode.env.clipboard.writeText(msg.text);
          } else if (msg.type === 'toggleFollow') {
            inspectFollowCursor = !!msg.enabled;
            if (inspectFollowCursor) {
              const ed = vscode.window.activeTextEditor;
              if (ed && ed.document.languageId === 'neolang') {
                followEditorCursor(ed);
              }
            }
          } else if (msg.type === 'jumpLine' && inspectState.uri) {
            const targetUri = vscode.Uri.parse(inspectState.uri);
            vscode.window.showTextDocument(targetUri, {
              viewColumn: vscode.ViewColumn.One,
              preserveFocus: false,
              selection: new vscode.Range(msg.line, 0, msg.line, 0)
            });
          }
        });
      } else {
        inspectPanel.reveal(vscode.ViewColumn.Beside, true);
      }
      await refreshInspectPanel();
    })
  );

  let editDebounce = null;
  let followDebounce = null;

  async function followEditorCursor(editor) {
    if (!inspectPanel || !rpc || !inspectFollowCursor) return;
    if (!editor || editor.document.languageId !== 'neolang') return;
    const uri = editor.document.uri.toString();
    const pos = editor.selection.active;
    syncDocument(editor.document);
    try {
      const report = await rpc.request('neolang/inspectFunction', {
        textDocument: { uri },
        position: { line: pos.line, character: pos.character }
      });
      if (!inspectPanel || !inspectFollowCursor) return;
      if (report && report.name) {
        const hdrLine = report.headerLine ?? -1;
        const changed =
          inspectState.uri !== uri ||
          inspectState.fnName !== report.name ||
          inspectState.headerLine !== hdrLine;
        inspectState = { uri, fnName: report.name, headerLine: hdrLine, line: pos.line, ch: pos.character };
        if (changed) {
          inspectPanel.title = `Asm: ${report.name}`;
          inspectPanel.webview.postMessage({ type: 'report', report });
        }
        inspectPanel.webview.postMessage({ type: 'highlightLine', line: pos.line });
      }
    } catch (_) {}
  }

  context.subscriptions.push(
    vscode.workspace.onDidChangeTextDocument(event => {
      if (event.document.languageId !== 'neolang') return;
      if (editDebounce) clearTimeout(editDebounce);
      editDebounce = setTimeout(() => {
        if (inspectPanel && inspectState.uri === event.document.uri.toString()) {
          refreshInspectPanel();
        }
        if (perfLensEnabled) {
          refreshPerfMarkers();
        } else {
          perfLensEmitter.fire();
        }
      }, 50);
    }),
    vscode.window.onDidChangeTextEditorSelection(event => {
      if (event.textEditor.document.languageId === 'neolang') {
        refreshRelatedDecorations(event.textEditor);
      }
      if (!inspectPanel || !inspectFollowCursor || event.textEditor.document.languageId !== 'neolang') return;
      const uri = event.textEditor.document.uri.toString();
      const line = event.selections[0]?.active?.line ?? -1;
      if (inspectState.uri === uri) {
        inspectPanel.webview.postMessage({ type: 'highlightLine', line });
      }
      if (followDebounce) clearTimeout(followDebounce);
      followDebounce = setTimeout(() => followEditorCursor(event.textEditor), 60);
    }),
    vscode.window.onDidChangeActiveTextEditor(editor => {
      if (perfLensEnabled) refreshPerfMarkers();
      refreshRelatedDecorations(editor);
      if (inspectPanel && inspectFollowCursor && editor && editor.document.languageId === 'neolang') {
        followEditorCursor(editor);
      }
    })
  );

  // Document synchronization events
  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument(doc => syncDocument(doc)),
    vscode.workspace.onDidChangeTextDocument(event => {
      if (event.document.languageId === 'neolang' && event.document.uri.scheme === 'file' && rpc) {
        const uri = event.document.uri.toString();
        syncedVersions.set(uri, event.document.version);
        rpc.notify('textDocument/didChange', {
          textDocument: { uri, version: event.document.version },
          contentChanges: [{ text: event.document.getText() }]
        });
      }
    }),
    vscode.workspace.onDidCloseTextDocument(doc => {
      if (doc.languageId === 'neolang' && doc.uri.scheme === 'file') {
        const uri = doc.uri.toString();
        syncedVersions.delete(uri);
        diagnosticCollection.delete(doc.uri);
        if (rpc) {
          rpc.notify('textDocument/didClose', {
            textDocument: { uri }
          });
        }
      }
    })
  );

  // Definition Provider (Cross-File)
  context.subscriptions.push(
    vscode.languages.registerDefinitionProvider(docSelector, {
      async provideDefinition(doc, pos) {
        syncDocument(doc);
        const res = await rpc.request('textDocument/definition', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!res?.uri || !res?.range) return null;
        return new vscode.Location(
          vscode.Uri.parse(res.uri),
          new vscode.Range(
            res.range.start.line, res.range.start.character,
            res.range.end.line, res.range.end.character
          )
        );
      }
    })
  );

  // Document Highlight Provider (Semantic Same-Symbol Highlights)
  context.subscriptions.push(
    vscode.languages.registerDocumentHighlightProvider(docSelector, {
      async provideDocumentHighlights(doc, pos) {
        if (!rpc) return null;
        syncDocument(doc);
        const res = await rpc.request('textDocument/documentHighlight', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!Array.isArray(res)) return null;
        return res
          .filter(h => h?.range)
          .map(h => new vscode.DocumentHighlight(
            new vscode.Range(
              h.range.start.line, h.range.start.character,
              h.range.end.line, h.range.end.character
            ),
            h.kind === 3
              ? vscode.DocumentHighlightKind.Write
              : (h.kind === 2 ? vscode.DocumentHighlightKind.Read : vscode.DocumentHighlightKind.Text)
          ));
      }
    })
  );

  // Reference Provider (Find All References)
  context.subscriptions.push(
    vscode.languages.registerReferenceProvider(docSelector, {
      async provideReferences(doc, pos, refContext) {
        syncDocument(doc);
        const res = await rpc.request('textDocument/references', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character },
          context: { includeDeclaration: refContext?.includeDeclaration ?? true }
        });
        if (!Array.isArray(res)) return null;
        return res
          .filter((loc) => loc?.uri && loc?.range)
          .map((loc) => new vscode.Location(
            vscode.Uri.parse(loc.uri),
            new vscode.Range(
              loc.range.start.line, loc.range.start.character,
              loc.range.end.line, loc.range.end.character
            )
          ));
      }
    })
  );

  // Completion Provider
  context.subscriptions.push(
    vscode.languages.registerCompletionItemProvider(docSelector, {
      async provideCompletionItems(doc, pos) {
        syncDocument(doc);
        const items = await rpc.request('textDocument/completion', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!Array.isArray(items)) return null;
        return items.map(item => {
          const ci = new vscode.CompletionItem(item.label, item.kind);
          ci.detail = item.detail;
          if (item.documentation) {
            ci.documentation = typeof item.documentation === 'string'
              ? item.documentation
              : new vscode.MarkdownString(item.documentation.value || '');
          }
          return ci;
        });
      }
    }, '.', ':', ' ', '@')
  );

  // Signature Help Provider
  context.subscriptions.push(
    vscode.languages.registerSignatureHelpProvider(docSelector, {
      async provideSignatureHelp(doc, pos) {
        syncDocument(doc);
        const res = await rpc.request('textDocument/signatureHelp', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!res || !Array.isArray(res.signatures) || res.signatures.length === 0) return null;
        const sh = new vscode.SignatureHelp();
        sh.activeSignature = res.activeSignature || 0;
        sh.activeParameter = res.activeParameter || 0;
        sh.signatures = res.signatures.map(sig => {
          const docMd = sig.documentation
            ? (typeof sig.documentation === 'string'
                ? sig.documentation
                : new vscode.MarkdownString(sig.documentation.value || ''))
            : undefined;
          const si = new vscode.SignatureInformation(sig.label, docMd);
          if (Array.isArray(sig.parameters)) {
            si.parameters = sig.parameters.map(p => new vscode.ParameterInformation(p.label));
          }
          return si;
        });
        return sh;
      }
    }, '(', ',')
  );

  // Hover Provider
  context.subscriptions.push(
    vscode.languages.registerHoverProvider(docSelector, {
      async provideHover(doc, pos) {
        syncDocument(doc);
        const res = await rpc.request('textDocument/hover', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!res?.contents?.value) return null;
        return new vscode.Hover(new vscode.MarkdownString(res.contents.value));
      }
    })
  );

  // Document Symbol Provider
  function convertDocSymbol(s) {
    const sym = new vscode.DocumentSymbol(
      s.name, s.detail || '', s.kind,
      new vscode.Range(s.range.start.line, s.range.start.character, s.range.end.line, s.range.end.character),
      new vscode.Range(s.selectionRange.start.line, s.selectionRange.start.character, s.selectionRange.end.line, s.selectionRange.end.character)
    );
    if (Array.isArray(s.children)) {
      sym.children = s.children.map(convertDocSymbol);
    }
    return sym;
  }

  context.subscriptions.push(
    vscode.languages.registerDocumentSymbolProvider(docSelector, {
      async provideDocumentSymbols(doc) {
        syncDocument(doc);
        const syms = await rpc.request('textDocument/documentSymbol', {
          textDocument: { uri: doc.uri.toString() }
        });
        if (!Array.isArray(syms)) return null;
        return syms.map(convertDocSymbol);
      }
    })
  );

  // Rename Provider (F2)
  context.subscriptions.push(
    vscode.languages.registerRenameProvider(docSelector, {
      async prepareRename(doc, pos) {
        if (!rpc) throw new Error('Neolang LSP is not running.');
        syncDocument(doc);
        const res = await rpc.request('textDocument/prepareRename', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!res?.range) {
          throw new Error('You cannot rename this element.');
        }
        return {
          range: new vscode.Range(
            res.range.start.line, res.range.start.character,
            res.range.end.line, res.range.end.character
          ),
          placeholder: res.placeholder || ''
        };
      },
      async provideRenameEdits(doc, pos, newName) {
        if (!rpc) return null;
        syncDocument(doc);
        const res = await rpc.request('textDocument/rename', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character },
          newName
        });
        if (!res?.changes) return null;
        const wsEdit = new vscode.WorkspaceEdit();
        for (const [uriStr, edits] of Object.entries(res.changes)) {
          const targetUri = vscode.Uri.parse(uriStr);
          for (const e of edits) {
            wsEdit.replace(
              targetUri,
              new vscode.Range(
                e.range.start.line, e.range.start.character,
                e.range.end.line, e.range.end.character
              ),
              e.newText
            );
          }
        }
        return wsEdit;
      }
    })
  );

  // Semantic Tokens Provider
  const legend = new vscode.SemanticTokensLegend([
    'keyword', 'type', 'function', 'struct', 'parameter', 'variable', 'property', 'string', 'number', 'operator'
  ], ['readonly', 'static', 'controlFlow']);

  context.subscriptions.push(
    vscode.languages.registerDocumentSemanticTokensProvider(docSelector, {
      async provideDocumentSemanticTokens(doc) {
        syncDocument(doc);
        const res = await rpc.request('textDocument/semanticTokens/full', {
          textDocument: { uri: doc.uri.toString() }
        });
        if (!res?.data) return null;
        const builder = new vscode.SemanticTokensBuilder(legend);
        const data = res.data;
        let line = 0;
        let char = 0;
        for (let i = 0; i < data.length; i += 5) {
          const deltaLine = data[i];
          const deltaChar = data[i + 1];
          const length = data[i + 2];
          const tokenType = data[i + 3];
          const tokenModifiers = data[i + 4];
          line += deltaLine;
          char = deltaLine === 0 ? char + deltaChar : deltaChar;
          builder.push(line, char, length, tokenType, tokenModifiers);
        }
        return builder.build();
      }
    }, legend)
  );
}

function deactivate() {
  if (rpc) rpc.notify('shutdown', {});
  if (lspProcess) lspProcess.kill();
}

module.exports = { activate, deactivate };
