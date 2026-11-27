/**
 * Content validator.
 *   node scripts/validate-content.mjs                    -> validate everything, report coverage
 *   node scripts/validate-content.mjs --partition NAME   -> only report problems for that partition's ids
 *   add --run-code to execute Python snippets (needs PYTHON env var pointing to a python with sklearn etc.)
 */
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import katex from 'katex';
import { GRAPH } from '../src/data/flow/graph.js';
import { idsOfPartition, PARTITIONS } from './partitions.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CONTENT_DIR = path.join(__dirname, '../src/data/content');
const args = process.argv.slice(2);
const partition = args.includes('--partition') ? args[args.indexOf('--partition') + 1] : null;
const runCode = args.includes('--run-code');
if (partition && !PARTITIONS[partition]) { console.error('Unknown partition'); process.exit(2); }
const scope = new Set(partition ? idsOfPartition(partition) : GRAPH.contentIds);

const errors = [];
const warnings = [];
const err = (id, m) => scope.has(id) && errors.push(`${id}: ${m}`);
const warn = (id, m) => scope.has(id) && warnings.push(`${id}: ${m}`);

// ---- load files ----
const content = {};
const files = fs.readdirSync(CONTENT_DIR).filter((f) => f.endsWith('.js'));
for (const f of files) {
  let mod;
  try {
    mod = (await import(pathToFileURL(path.join(CONTENT_DIR, f)).href + '?t=' + Date.now())).default;
  } catch (e) {
    errors.push(`FILE ${f}: failed to import — ${e.message}`);
    continue;
  }
  const stagePrefix = f.match(/^(s\d+)-/)?.[1];
  if (!stagePrefix) errors.push(`FILE ${f}: name must start with s<N>-`);
  for (const [id, entry] of Object.entries(mod || {})) {
    if (content[id]) errors.push(`${id}: defined twice (${content[id].__file} and ${f})`);
    const node = GRAPH.nodes[id];
    if (!node) { errors.push(`${id}: in ${f} but not a node in structure.js`); continue; }
    if (node.kind === 'ref') { errors.push(`${id}: is a reference node; write content for "${node.ref}" instead`); continue; }
    const expected = node.stage || 's1';
    if (stagePrefix && stagePrefix !== expected) err(id, `belongs to stage ${expected} but is in ${f}`);
    content[id] = { ...entry, __file: f };
  }
}

// ---- field checks ----
const isStr = (v) => typeof v === 'string' && v.trim().length > 0;
const isArr = (v, min = 1) => Array.isArray(v) && v.length >= min && v.every(isStr);
const REQ = {
  leaf: ['summary', 'simple', 'why', 'how', 'whenToUse', 'whenToAvoid', 'pros', 'cons', 'example', 'related', 'next'],
  decision: ['summary', 'simple', 'why', 'how', 'example', 'related', 'next'],
  group: ['summary', 'simple'],
  stage: ['summary', 'simple', 'why', 'how', 'next'],
  start: ['summary', 'simple', 'why', 'how', 'next'],
  output: ['summary', 'simple', 'next'],
};
const LEAF = ['topic', 'algorithm', 'metric', 'math', 'tool'];
const ARRAY_FIELDS = ['how', 'whenToUse', 'whenToAvoid', 'pros', 'cons', 'pitfalls'];
const ID_FIELDS = ['related', 'next', 'mathConcepts'];
const mathIds = new Set(GRAPH.contentIds.filter((id) => GRAPH.nodes[id].stage === 's7'));
const texList = []; // [id, tex, display]

function collectInlineMath(id, s) {
  if (typeof s !== 'string') return;
  const re = /\$([^$]+)\$/g; let m;
  while ((m = re.exec(s))) texList.push([id, m[1], false]);
  if ((s.match(/\$/g) || []).length % 2 === 1) err(id, `odd number of $ in text: "${s.slice(0, 60)}…"`);
  if (/[\f\v\b]/.test(s)) err(id, 'contains control characters — a backslash string was not wrapped in String.raw');
}

for (const id of GRAPH.contentIds) {
  const n = GRAPH.nodes[id];
  const c = content[id];
  if (!c) { err(id, 'MISSING content'); continue; }
  const req = LEAF.includes(n.kind) ? REQ.leaf : REQ[n.kind] || REQ.leaf;
  for (const f of req) {
    const v = c[f];
    const ok = ARRAY_FIELDS.includes(f) || ID_FIELDS.includes(f) ? isArr(v) : isStr(v);
    if (!ok) err(id, `missing/empty required field "${f}"`);
  }
  for (const f of ARRAY_FIELDS) if (c[f] !== undefined && !isArr(c[f], 0)) err(id, `"${f}" must be an array of strings`);
  if (isStr(c.summary) && c.summary.length > 220) warn(id, `summary is long (${c.summary.length} chars)`);
  for (const f of ID_FIELDS) for (const r of c[f] || []) {
    if (!GRAPH.nodes[r]) err(id, `${f} references unknown id "${r}"`);
    else if (f === 'mathConcepts' && !mathIds.has(r) && !mathIds.has(GRAPH.nodes[r].ref)) err(id, `mathConcepts "${r}" is not a stage-7 math node`);
  }
  if (c.related?.includes(id)) warn(id, 'related contains itself');
  if (n.kind === 'algorithm') {
    const a = c.algo;
    if (!a) err(id, 'algorithm missing "algo" profile');
    else {
      for (const f of ['tasks', 'family', 'principle', 'dataTypes', 'scaling', 'assumptions', 'hyperparams', 'complexity', 'overfitting', 'evaluation', 'trainSpeed', 'predictSpeed', 'interpretability'])
        if (a[f] === undefined || a[f] === '') err(id, `algo.${f} missing`);
      if (a.scaling && !['required', 'recommended', 'not-needed'].includes(a.scaling)) err(id, `algo.scaling invalid "${a.scaling}"`);
      for (const f of ['trainSpeed', 'predictSpeed', 'interpretability']) if (a[f] !== undefined && !(a[f] >= 1 && a[f] <= 5)) err(id, `algo.${f} must be 1-5`);
      if (a.hyperparams && !(Array.isArray(a.hyperparams) && a.hyperparams.every((h) => Array.isArray(h) && h.length === 2))) err(id, 'algo.hyperparams must be [[name, desc], ...]');
    }
    if (!isArr(c.mathConcepts)) err(id, 'algorithm missing mathConcepts');
  }
  if (n.kind === 'metric') {
    if (!c.metric || !isStr(c.metric.better) || !isStr(c.metric.misleading)) err(id, 'metric missing metric.{better,misleading}');
    if (!c.math?.formulas?.length && id !== 'confusion-matrix' && id !== 'roc-curve' && id !== 'pr-curve') warn(id, 'metric has no formula');
  }
  if (LEAF.includes(n.kind) && n.kind !== 'tool' && !c.code) warn(id, 'no code example');
  if (c.code && !isStr(c.output)) err(id, 'has code but no "output" description');
  if (c.math) {
    if (!Array.isArray(c.math.formulas)) err(id, 'math.formulas must be an array');
    for (const f of c.math.formulas || []) { if (!isStr(f.tex)) err(id, 'formula without tex'); else texList.push([id, f.tex, true]); }
    for (const s of c.math.symbols || []) { if (!Array.isArray(s) || s.length !== 2) err(id, 'math.symbols entries must be [tex, meaning]'); else texList.push([id, s[0], false]); }
  }
  // inline math & control chars in all text fields
  for (const [k, v] of Object.entries(c)) {
    if (['code', 'math', 'algo', '__file'].includes(k)) continue;
    if (typeof v === 'string') collectInlineMath(id, v);
    else if (Array.isArray(v)) v.forEach((s) => collectInlineMath(id, s));
  }
  if (c.math?.notes) collectInlineMath(id, c.math.notes);
  if (c.code && /[\f\v\b]/.test(c.code)) err(id, 'code contains control chars — use String.raw');
}

// ---- KaTeX ----
for (const [id, tex, display] of texList) {
  try { katex.renderToString(tex, { displayMode: display, throwOnError: true, strict: 'ignore' }); }
  catch (e) { err(id, `KaTeX error in "${tex.slice(0, 50)}": ${e.message.split('\n')[0]}`); }
}

// ---- Python ----
const snippets = {};
for (const id of scope) if (content[id]?.code && (!content[id].codeLang || content[id].codeLang === 'python')) snippets[id] = content[id].code;
if (Object.keys(snippets).length) {
  const tmp = path.join(os.tmpdir(), `snippets-${process.pid}.json`);
  fs.writeFileSync(tmp, JSON.stringify(snippets));
  const py = process.env.PYTHON || 'python3';
  try {
    const out = execFileSync(py, [path.join(__dirname, 'check_python.py'), tmp, ...(runCode ? ['--run'] : [])], { encoding: 'utf8', maxBuffer: 1 << 26 });
    const rep = JSON.parse(out);
    for (const [id, m] of Object.entries(rep.syntax)) err(id, `Python syntax error: ${m}`);
    for (const [id, m] of Object.entries(rep.runtime)) err(id, `Python runtime error: ${m}`);
    if (runCode) console.log(`Python: executed ${rep.ran} snippets, skipped ${rep.skipped.length} (missing libs / servers): ${rep.skipped.join(', ')}`);
  } catch (e) { warnings.push('Python check failed to run: ' + e.message.split('\n')[0]); }
  fs.unlinkSync(tmp);
}

// ---- report ----
const have = [...scope].filter((id) => content[id]).length;
console.log(`Scope: ${partition || 'ALL'} — content for ${have}/${scope.size} nodes (${files.length} files)`);
if (warnings.length) console.log(`\nWarnings (${warnings.length}):\n  ` + warnings.join('\n  '));
if (errors.length) { console.log(`\nErrors (${errors.length}):\n  ` + errors.join('\n  ')); process.exit(1); }
console.log('\n✔ No errors');
