/**
 * Deterministic tree layout for the workflow flowchart.
 *
 * Why custom instead of a generic graph layout (dagre/elk)?
 *  - The workflow is a tree (stages -> groups/decisions -> topics) plus a few cross links.
 *  - A tree layout guarantees zero overlapping nodes and is stable: expanding one
 *    branch never reshuffles unrelated parts of the chart.
 *
 * Rules:
 *  - Stages are laid out left-to-right on a "spine".
 *  - A container whose visible children are all leaves is drawn as an indented COLUMN
 *    (compact list, like a file tree).
 *  - Otherwise children are drawn as a ROW under the parent (fan-out). Decision nodes
 *    always fan out so each branch label is visible.
 */
import { GRAPH } from '../data/flow/graph.js';

export const NODE_W = {
  start: 230,
  stage: 270,
  decision: 260,
  group: 240,
  default: 230,
};

const CHAR_W = 7.1; // approx px per character at 13px Inter
const LINE_H = 18;

export function nodeSize(n) {
  const w = NODE_W[n.kind] || NODE_W.default;
  const textW = w - (n.kind === 'stage' ? 70 : 58);
  const lines = Math.max(1, Math.ceil((n.title.length * CHAR_W) / textW));
  let h = 22 + lines * LINE_H;
  if (n.kind === 'stage') h = Math.max(74, 40 + lines * 20);
  if (n.kind === 'decision') h += 18; // "DECISION" caption
  if (n.kind === 'group') h += 0;
  return { w, h: Math.max(h, 42) };
}

const COLUMN_INDENT = 30;
const COLUMN_GAP = 10;
const ROW_GAP = 34;
const ROW_GAP_DECISION = 46;
const V_GAP = 56;
const V_GAP_DECISION = 92; // room for branch labels
const STAGE_GAP = 120;

/**
 * @param {(id:string)=>boolean} isVisible  node passes mode filter
 * @param {Set<string>} expanded            expanded container ids
 * @returns {{ positions: Record<string,{x:number,y:number,w:number,h:number}>, treeEdges: Array, layoutMode: Record<string,'row'|'column'> }}
 */
export function computeLayout(isVisible, expanded) {
  const positions = {};
  const treeEdges = [];
  const layoutMode = {};

  const visibleChildren = (id) =>
    expanded.has(id) ? GRAPH.nodes[id].children.filter((c) => isVisible(c)) : [];

  /** Returns a layout box for the subtree: { w, h, place(x, y) } */
  function measure(id) {
    const n = GRAPH.nodes[id];
    const size = nodeSize(n);
    const kids = visibleChildren(id);
    if (!kids.length) {
      return { w: size.w, h: size.h, place: (x, y) => (positions[id] = { x, y, ...size }) };
    }
    const boxes = kids.map(measure);
    const allLeaves = kids.every((k) => visibleChildren(k).length === 0);
    const column = allLeaves && n.kind !== 'decision' && n.kind !== 'stage';
    layoutMode[id] = column ? 'column' : 'row';

    if (column) {
      const w = Math.max(size.w, COLUMN_INDENT + Math.max(...boxes.map((b) => b.w)));
      const h = size.h + COLUMN_GAP + boxes.reduce((s, b) => s + b.h + COLUMN_GAP, 0) - COLUMN_GAP;
      return {
        w,
        h,
        place: (x, y) => {
          positions[id] = { x, y, ...size };
          let cy = y + size.h + COLUMN_GAP + 4;
          kids.forEach((k, i) => {
            boxes[i].place(x + COLUMN_INDENT, cy);
            treeEdges.push({ source: id, target: k, mode: 'column' });
            cy += boxes[i].h + COLUMN_GAP;
          });
        },
      };
    }

    const gap = n.kind === 'decision' ? ROW_GAP_DECISION : ROW_GAP;
    const vgap = n.kind === 'decision' ? V_GAP_DECISION : V_GAP;
    const kidsW = boxes.reduce((s, b) => s + b.w, 0) + gap * (boxes.length - 1);
    const w = Math.max(size.w, kidsW);
    const h = size.h + vgap + Math.max(...boxes.map((b) => b.h));
    return {
      w,
      h,
      place: (x, y) => {
        positions[id] = { x: x + (w - size.w) / 2, y, ...size };
        let cx = x + (w - kidsW) / 2;
        kids.forEach((k, i) => {
          boxes[i].place(cx, y + size.h + vgap);
          treeEdges.push({ source: id, target: k, mode: 'row' });
          cx += boxes[i].w + gap;
        });
      },
    };
  }

  // spine: start node, then stages left to right
  const startSize = nodeSize(GRAPH.nodes.start);
  positions.start = { x: 0, y: 8, ...startSize };
  let x = startSize.w + STAGE_GAP;
  let prev = 'start';
  for (const s of GRAPH.stages) {
    const box = measure(s.id);
    box.place(x, 0);
    // align stage nodes on the spine: stage node sits at the top-centre of its column
    treeEdges.push({ source: prev, target: s.id, mode: 'spine' });
    prev = s.id;
    x += box.w + STAGE_GAP;
  }
  return { positions, treeEdges, layoutMode };
}
