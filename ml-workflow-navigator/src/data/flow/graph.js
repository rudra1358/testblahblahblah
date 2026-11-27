/**
 * Flattens the nested structure (structure.js) into lookup tables used by
 * the UI, the search index, the recommendation engine and the validation scripts.
 *
 * Pure JavaScript (no React / Vite APIs) so Node scripts can import it too.
 */
import { TREE, START_NODE, SPINE_FEEDBACK, STAGES } from './structure.js';

export const CONTENT_KINDS = ['stage', 'start', 'group', 'decision', 'topic', 'algorithm', 'metric', 'math', 'tool', 'output'];

function build() {
  /** id -> flattened node */
  const nodes = {};
  /** decision jump links: { from, to, label, reason } */
  const jumps = [];
  /** canonical topic id -> [ref node ids that point to it] */
  const refsTo = {};
  /** depth-first order of canonical (non-ref) node ids — used for Learning Mode */
  const order = [];

  const add = (n) => {
    if (nodes[n.id]) throw new Error(`Duplicate node id in structure: ${n.id}`);
    nodes[n.id] = n;
  };

  add({ ...START_NODE, parent: null, stage: null, children: [], depth: 0 });
  order.push(START_NODE.id);

  function visit(raw, parentId, stageId, depth, branch) {
    let id = raw.id;
    let isRef = false;
    if (raw.ref) {
      isRef = true;
      id = `${parentId}~${raw.ref}`;
      let i = 2;
      while (nodes[id]) id = `${parentId}~${raw.ref}~${i++}`;
    }
    const n = {
      id,
      title: raw.title,
      kind: isRef ? 'ref' : raw.kind,
      ref: isRef ? raw.ref : undefined,
      adv: !!raw.adv,
      parent: parentId,
      stage: stageId,
      depth,
      children: [],
      branchLabel: branch?.label,
      branchReason: branch?.reason,
    };
    if (raw.kind === 'stage') {
      Object.assign(n, { num: raw.num, color: raw.color, icon: raw.icon, short: raw.short });
    }
    add(n);
    if (isRef) {
      (refsTo[raw.ref] ||= []).push(id);
    } else {
      order.push(id);
    }

    if (raw.kind === 'decision') {
      n.options = [];
      for (const b of raw.branches) {
        if (typeof b.target === 'string') {
          jumps.push({ from: id, to: b.target, label: b.label, reason: b.reason });
          n.options.push({ label: b.label, to: b.target, reason: b.reason, jump: true });
        } else {
          const childId = visit(b.target, id, stageId, depth + 1, b);
          n.children.push(childId);
          n.options.push({ label: b.label, to: b.target.ref || childId, node: childId, reason: b.reason });
        }
      }
    } else if (raw.children) {
      for (const c of raw.children) n.children.push(visit(c, id, stageId, depth + 1));
    }
    return id;
  }

  for (const s of TREE) visit(s, null, s.id, 1);

  // validate jump targets & refs
  const problems = [];
  for (const j of jumps) if (!nodes[j.to]) problems.push(`Jump target "${j.to}" (from ${j.from}) does not exist`);
  for (const [target, list] of Object.entries(refsTo)) {
    if (!nodes[target] || nodes[target].kind === 'ref') problems.push(`Ref target "${target}" (from ${list[0]}) has no canonical node`);
  }
  for (const f of SPINE_FEEDBACK) if (!nodes[f.to] || !nodes[f.from]) problems.push(`Feedback edge ${f.from}->${f.to} broken`);
  if (problems.length) throw new Error('Structure errors:\n' + problems.join('\n'));

  /** ids that need content (everything except refs) */
  const contentIds = Object.values(nodes).filter((n) => n.kind !== 'ref').map((n) => n.id);

  return { nodes, jumps, refsTo, order, contentIds, stages: STAGES };
}

export const GRAPH = build();

/** Resolve a node id to the id that holds its content (refs point to canonical). */
export const contentIdOf = (id) => GRAPH.nodes[id]?.ref || id;

/** Ancestors from root to the node (excluding the node itself). */
export function ancestorsOf(id) {
  const out = [];
  let p = GRAPH.nodes[id]?.parent;
  while (p) {
    out.unshift(p);
    p = GRAPH.nodes[p].parent;
  }
  return out;
}

export const stageOf = (id) => GRAPH.nodes[contentIdOf(id)]?.stage || null;
