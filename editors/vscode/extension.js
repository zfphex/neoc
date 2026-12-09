const vscode = require('vscode');
const cp = require('node:child_process');
const path = require('node:path');
const fs = require('node:fs');
const os = require('node:os');

let lspProcess = null;
let rpc = null;
let diagnosticCollection = null;
let outputChannel = null;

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
  outputChannel = vscode.window.createOutputChannel('NeoLang LSP');
  outputChannel.appendLine('[NeoLang] Activating extension...');

  diagnosticCollection = vscode.languages.createDiagnosticCollection('neolang');
  context.subscriptions.push(diagnosticCollection, outputChannel);

  const workspaceRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;

  const docSelector = { language: 'neolang', scheme: 'file' };

  // Helper to sync an open document
  function syncDocument(doc) {
    if (doc.languageId === 'neolang' && doc.uri.scheme === 'file' && rpc) {
      rpc.notify('textDocument/didOpen', {
        textDocument: { uri: doc.uri.toString(), text: doc.getText(), version: doc.version }
      });
    }
  }

  function startServer() {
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
        outputChannel.appendLine(`[NeoLang] Failed to shadow copy binary: ${err.message}`);
      }
    }
    outputChannel.appendLine(`[NeoLang] Spawning binary: ${spawnPath}`);

    try {
      lspProcess = cp.spawn(spawnPath, ['lsp'], {
        cwd: workspaceRoot || process.cwd(),
        stdio: ['pipe', 'pipe', 'pipe']
      });
    } catch (err) {
      if (spawnPath !== binaryPath) {
        try { fs.unlinkSync(spawnPath); } catch (_) {}
      }
      vscode.window.showErrorMessage(`NeoLang LSP could not start: ${err.message}`);
      outputChannel.appendLine(`[NeoLang] Spawn failed: ${err.message}`);
      return;
    }

    lspProcess.on('error', err => {
      vscode.window.showErrorMessage(`NeoLang LSP process error (${spawnPath}): ${err.message}`);
      outputChannel.appendLine(`[NeoLang] Process error: ${err.message}`);
    });

    lspProcess.on('exit', (code, signal) => {
      if (spawnPath !== binaryPath) {
        try { fs.unlinkSync(spawnPath); } catch (_) {}
      }
      outputChannel.appendLine(`[NeoLang] Process exited with code ${code}, signal ${signal}`);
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
    });

    // Initialize handshake
    rpc.request('initialize', {
      rootUri: vscode.workspace.workspaceFolders?.[0]?.uri.toString() || null,
      capabilities: {}
    }).then(initRes => {
      outputChannel.appendLine('[NeoLang] Initialize handshake completed successfully.');
      rpc.notify('initialized', {});

      // Sync all currently opened documents immediately
      for (const doc of vscode.workspace.textDocuments) {
        syncDocument(doc);
      }
    }).catch(err => {
      outputChannel.appendLine(`[NeoLang] Initialize handshake failed: ${JSON.stringify(err)}`);
    });
  }

  startServer();

  // Register Restart Server command
  context.subscriptions.push(
    vscode.commands.registerCommand('neolang.restartServer', () => {
      startServer();
      vscode.window.showInformationMessage('NeoLang Language Server restarted.');
    })
  );

  // Document synchronization events
  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument(doc => syncDocument(doc)),
    vscode.workspace.onDidChangeTextDocument(event => {
      if (event.document.languageId === 'neolang' && event.document.uri.scheme === 'file' && rpc) {
        rpc.notify('textDocument/didChange', {
          textDocument: { uri: event.document.uri.toString(), version: event.document.version },
          contentChanges: [{ text: event.document.getText() }]
        });
      }
    }),
    vscode.workspace.onDidCloseTextDocument(doc => {
      if (doc.languageId === 'neolang' && doc.uri.scheme === 'file') {
        diagnosticCollection.delete(doc.uri);
        if (rpc) {
          rpc.notify('textDocument/didClose', {
            textDocument: { uri: doc.uri.toString() }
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
          return ci;
        });
      }
    }, '.', ':', ' ')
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
        if (!rpc) throw new Error('NeoLang LSP is not running.');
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
  ], ['readonly', 'static']);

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
