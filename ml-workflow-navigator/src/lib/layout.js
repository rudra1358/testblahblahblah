/**
 * Deterministic tree layout for the workflow flowchart.
 *
 * Why custom instead of a generic graph layout (dagre/elk)?
 *  - The workflow is a tree (stages -> groups/decisions -> topics) plus a few cross links.
 *  - A tree layout guarantees zero overlapping nodes and is stable: expanding one
 *    branch never reshuffles unrelated parts of the chart.
 *
 * Rules:
 *  - Stages are stacked top-to-bottom on a vertical "spine" (a trunk), each stage's
 *    subtree hanging below it, all centred on the same axis (x = 0) like a tree.
 *  - Spine edges between expanded stages are routed through a "lane" left of the
 *    subtree so they never cut across child nodes.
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
const STAGE_GAP = 90;   // vertical gap between one stage's subtree and the next stage
const LANE_PAD = 48;    // distance of the spine/feedback lanes from the widest node

/**
 * @param {(id:string)=>boolean} isVisible  node passes mode filter
 * @param {Set<string>} expanded            expanded container ids
 * @returns {{ positions: Record<string,{x:number,y:number,w:number,h:number}>, treeEdges: Array, layoutMode: Record<string,'row'|'column'>, rightLaneX: number }}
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

  // spine: start node on top, then stages stacked downward, centred on x = 0
  const startSize = nodeSize(GRAPH.nodes.start);
  positions.start = { x: -startSize.w / 2, y: 0, ...startSize };
  let y = startSize.h + STAGE_GAP * 0.6;
  let prev = 'start';
  let prevLeft = -startSize.w / 2; // left edge of the previous stage's subtree
  let prevExpanded = false;
  for (const s of GRAPH.stages) {
    const box = measure(s.id);
    box.place(-box.w / 2, y);
    const stageW = positions[s.id].w;
    if (prevExpanded) {
      // go around the previous subtree on its left side
      const laneX = Math.min(prevLeft, -stageW / 2) - LANE_PAD;
      treeEdges.push({ source: prev, target: s.id, mode: 'spine', laneX, side: 'left' });
    } else {
      treeEdges.push({ source: prev, target: s.id, mode: 'spine' }); // straight down
    }
    prev = s.id;
    prevLeft = -box.w / 2;
    prevExpanded = visibleChildren(s.id).length > 0;
    y += box.h + STAGE_GAP;
  }
  // lane for back-edges (feedback loop) on the right of everything
  const rightLaneX = Math.max(...Object.values(positions).map((p) => p.x + p.w)) + LANE_PAD;
  return { positions, treeEdges, layoutMode, rightLaneX };
}
