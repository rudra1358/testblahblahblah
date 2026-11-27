/**
 * Lightweight client-side search over node titles, paths and (once loaded) summaries,
 * plus glossary terms. Scoring: exact > prefix > word-prefix > substring > fuzzy.
 */
import { GRAPH } from '../data/flow/graph.js';
import { allTopics } from './contentLoader.js';
import GLOSSARY from '../data/glossary.js';

const norm = (s) => s.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9²+#\s.-]/g, ' ').replace(/\s+/g, ' ').trim();

const pathOf = (id) => {
  const out = [];
  let p = GRAPH.nodes[id].parent;
  while (p) {
    out.unshift(GRAPH.nodes[p].title);
    p = GRAPH.nodes[p].parent;
  }
  return out;
};

const NODE_ENTRIES = GRAPH.contentIds.map((id) => {
  const n = GRAPH.nodes[id];
  const path = pathOf(id);
  return { type: 'node', id, title: n.title, kind: n.kind, stage: n.stage, adv: n.adv, path, key: norm(n.title), pathKey: norm(path.join(' ')) };
});

const GLOSSARY_ENTRIES = GLOSSARY.map((g) => ({ type: 'glossary', id: g.topic || null, title: g.term, short: g.short, category: g.category, key: norm(g.term) }));

function fuzzy(q, s) {
  let i = 0;
  for (const ch of s) if (ch === q[i]) i++;
  return i === q.length;
}

function score(q, words, e, summaries) {
  const k = e.key;
  if (k === q) return 100;
  if (k.startsWith(q)) return 80;
  if (k.split(' ').some((w) => w.startsWith(q))) return 65;
  if (k.includes(q)) return 55;
  if (words.length > 1 && words.every((w) => k.includes(w))) return 50;
  if (e.pathKey && words.every((w) => (k + ' ' + e.pathKey).includes(w))) return 30;
  const sum = summaries && e.type === 'node' ? summaries[e.id] : null;
  if (sum && words.every((w) => sum.includes(w))) return 22;
  if (q.length >= 3 && fuzzy(q.replace(/\s/g, ''), k.replace(/\s/g, ''))) return 12;
  return 0;
}

let summaryCache = null;
let summaryCount = -1;
function summaries() {
  const all = allTopics();
  const count = Object.keys(all).length;
  if (count !== summaryCount) {
    summaryCache = {};
    for (const [id, t] of Object.entries(all)) summaryCache[id] = norm(`${t.summary || ''} ${t.simple || ''}`);
    summaryCount = count;
  }
  return summaryCache;
}

/**
 * @returns Array<{type,id,title,kind,stage,path,score}>
 */
export function search(query, { limit = 30, includeGlossary = true } = {}) {
  const q = norm(query);
  if (!q) return [];
  const words = q.split(' ');
  const sums = summaries();
  const results = [];
  for (const e of NODE_ENTRIES) {
    const s = score(q, words, e, sums);
    if (s) results.push({ ...e, score: s + (e.kind === 'ref' ? -5 : 0) + (e.kind === 'stage' ? 3 : 0) });
  }
  if (includeGlossary) {
    for (const e of GLOSSARY_ENTRIES) {
      const s = score(q, words, e, null);
      // skip glossary hits that duplicate a node title
      if (s && !(e.id && results.some((r) => r.id === e.id && r.score >= s))) results.push({ ...e, score: s - 4 });
    }
  }
  return results.sort((a, b) => b.score - a.score || a.title.length - b.title.length).slice(0, limit);
}

export { pathOf };
