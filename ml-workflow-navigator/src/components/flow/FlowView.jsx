/**
 * The interactive workflow flowchart.
 *
 * Data flow:
 *   structure.js --(graph.js)--> GRAPH --(layout.js: visible + expanded)--> positions
 *   positions + selection --> React Flow nodes/edges (with highlight classes)
 */
import { useCallback, useEffect, useMemo, useRef } from 'react';
import { ReactFlow, Background, MiniMap, Controls, ControlButton, useReactFlow, MarkerType } from '@xyflow/react';
import { Maximize2, Minimize2, LocateFixed, ScanSearch } from 'lucide-react';
import FlowNode from './FlowNode.jsx';
import BranchEdge from './BranchEdge.jsx';
import LaneEdge from './LaneEdge.jsx';
import WelcomeCard from './WelcomeCard.jsx';
import { GRAPH, ancestorsOf, contentIdOf } from '../../data/flow/graph.js';
import { SPINE_FEEDBACK } from '../../data/flow/structure.js';
import { computeLayout } from '../../lib/layout.js';
import { useApp } from '../../state/AppState.jsx';

const nodeTypes = { flow: FlowNode };
const edgeTypes = { branch: BranchEdge, lane: LaneEdge };
const stageColor = (stageId) => GRAPH.stages.find((s) => s.id === stageId)?.color || '#94a3b8';
const CONTAINER_IDS = Object.values(GRAPH.nodes).filter((n) => n.children.length).map((n) => n.id);
const shorten = (s, n = 36) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

export default function FlowView() {
  const app = useApp();
  const { selected, expanded, mode, focusTick, select, toggleExpanded, setExpanded, understood } = app;
  const rf = useReactFlow();
  const anchor = useRef(null); // keeps a clicked node visually still when the layout shifts

  // nodes that must be visible even in beginner mode (the selected node's path)
  const revealed = useMemo(() => {
    if (!selected) return new Set();
    return new Set([...ancestorsOf(selected), selected]);
  }, [selected]);

  const isVisible = useCallback(
    (id) => mode === 'advanced' || !GRAPH.nodes[id].adv || revealed.has(id),
    [mode, revealed],
  );

  const { positions, treeEdges, rightLaneX } = useMemo(() => computeLayout(isVisible, expanded), [isVisible, expanded]);

  /** nearest visible ancestor-or-self (so links to collapsed parts still point somewhere) */
  const visibleProxy = useCallback((id) => {
    let cur = id;
    while (cur && !positions[cur]) cur = GRAPH.nodes[cur]?.parent;
    return cur || null;
  }, [positions]);

  // ---------- highlight sets ----------
  const hl = useMemo(() => {
    if (!selected || !GRAPH.nodes[selected]) return null;
    const path = new Set([...ancestorsOf(selected), selected]);
    const near = new Set(GRAPH.nodes[selected].children);
    const cid = contentIdOf(selected);
    for (const r of GRAPH.refsTo[cid] || []) near.add(r);
    if (cid !== selected) near.add(cid);
    const jumps = GRAPH.jumps.filter((j) => j.from === selected || j.to === cid || j.to === selected);
    for (const j of jumps) { near.add(j.from); near.add(j.to); }
    return { path, near, jumps };
  }, [selected]);

  // ---------- React Flow nodes ----------
  const nodes = useMemo(() => Object.entries(positions).map(([id, p]) => {
    const n = GRAPH.nodes[id];
    const childCount = n.children.filter(isVisible).length;
    let state = null;
    if (hl) state = id === selected ? 'selected' : hl.path.has(id) ? 'path' : hl.near.has(id) ? 'near' : 'dim';
    return {
      id,
      type: 'flow',
      position: { x: p.x, y: p.y },
      data: {
        node: n, w: p.w, h: p.h,
        color: stageColor(n.stage),
        expanded: expanded.has(id), childCount,
        state, done: understood.has(contentIdOf(id)),
        onToggle: (nid) => { anchor.current = { id: nid, pos: positions[nid] }; toggleExpanded(nid); },
      },
      draggable: false,
      connectable: false,
      width: p.w,
      height: p.h,
    };
  }), [positions, expanded, hl, selected, isVisible, understood, toggleExpanded]);

  // ---------- React Flow edges ----------
  const edges = useMemo(() => {
    const out = [];
    for (const e of treeEdges) {
      const t = GRAPH.nodes[e.target];
      const onPath = hl && hl.path.has(e.source) && (hl.path.has(e.target) || e.source === selected);
      const dim = hl && !onPath;
      const base = {
        id: `${e.source}->${e.target}`,
        source: e.source,
        target: e.target,
        type: e.mode === 'spine' ? 'smoothstep' : 'smoothstep',
        className: ['edge', `edge-${e.mode}`, onPath && 'edge-hl', dim && 'edge-dim'].filter(Boolean).join(' '),
        style: { stroke: e.mode === 'spine' ? 'var(--spine)' : stageColor(t.stage) },
        markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14, color: e.mode === 'spine' ? 'var(--spine)' : stageColor(t.stage) },
      };
      if (e.mode === 'spine' && e.laneX != null) Object.assign(base, { type: 'lane', sourceHandle: 'ls', targetHandle: 'l', data: { laneX: e.laneX } });
      else if (e.mode === 'spine') Object.assign(base, { sourceHandle: 'b', targetHandle: 't' });
      else if (e.mode === 'column') Object.assign(base, { sourceHandle: 'bl', targetHandle: 'l', pathOptions: { borderRadius: 8 } });
      else Object.assign(base, { sourceHandle: 'b', targetHandle: 't' });
      if (t.branchLabel && GRAPH.nodes[e.source].kind === 'decision') {
        base.type = 'branch';
        base.data = { label: shorten(t.branchLabel, 64), full: t.branchLabel, maxWidth: positions[e.target]?.w, dim, hl: onPath };
        base.className += ' edge-labelled';
      }
      out.push(base);
    }
    // feedback loop (always visible): monitoring -> back to data
    for (const f of SPINE_FEEDBACK) {
      if (positions[f.from] && positions[f.to]) {
        out.push({
          id: `fb-${f.from}-${f.to}`, source: f.from, target: f.to, sourceHandle: 'r', targetHandle: 'rt',
          type: 'lane', className: 'edge edge-feedback', animated: true,
          data: { laneX: rightLaneX, label: f.label },
          markerEnd: { type: MarkerType.ArrowClosed, color: 'var(--accent)' },
        });
      }
    }
    // decision jumps for the selected node
    if (hl) {
      for (const j of hl.jumps) {
        const s = visibleProxy(j.from);
        const t = visibleProxy(j.to);
        if (!s || !t || s === t) continue;
        out.push({
          id: `jump-${j.from}-${j.to}`, source: s, target: t, sourceHandle: 'r', targetHandle: 'tt',
          type: 'default', label: shorten(j.label, 30), animated: true, className: 'edge edge-jump',
          labelBgPadding: [6, 3], labelBgBorderRadius: 6,
          markerEnd: { type: MarkerType.ArrowClosed, color: 'var(--warn)' },
          zIndex: 10,
        });
      }
    }
    return out;
  }, [treeEdges, hl, selected, positions, visibleProxy, rightLaneX]);

  // ---------- keep clicked node still after expand/collapse ----------
  useEffect(() => {
    const a = anchor.current;
    if (!a || !a.pos) return;
    anchor.current = null;
    const np = positions[a.id];
    if (!np) return;
    const vp = rf.getViewport();
    const dx = (np.x - a.pos.x) * vp.zoom;
    const dy = (np.y - a.pos.y) * vp.zoom;
    if (dx || dy) rf.setViewport({ x: vp.x - dx, y: vp.y - dy, zoom: vp.zoom });
  }, [positions, rf]);

  // ---------- centre on selection when requested (search, panel links, history) ----------
  const lastFocus = useRef(0);
  useEffect(() => {
    if (!selected || focusTick === lastFocus.current) return;
    const p = positions[selected];
    if (!p) return; // layout not updated yet; effect re-runs when positions change
    lastFocus.current = focusTick;
    const zoom = Math.max(rf.getZoom(), 0.85);
    // shift right a little so the node is not hidden under the side panel
    rf.setCenter(p.x + p.w / 2 + 160 / zoom, p.y + p.h / 2 + 60 / zoom, { zoom, duration: 450 });
  }, [focusTick, positions, selected, rf]);

  const resetView = useCallback(() => {
    rf.fitView({ nodes: [{ id: 'start' }, { id: 's1' }, ...GRAPH.nodes.s1.children.map((id) => ({ id }))], padding: 0.12, maxZoom: 1, duration: 400 });
  }, [rf]);

  const onNodeClick = useCallback((_, node) => {
    const n = GRAPH.nodes[node.id];
    anchor.current = { id: node.id, pos: positions[node.id] };
    select(node.id, { focus: false, expand: true });
    if (n.kind === 'ref') return;
  }, [select, positions]);

  const expandAll = () => setExpanded(CONTAINER_IDS);
  const collapseAll = () => setExpanded([]);

  return (
    <div className="flow-wrap">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodeClick={onNodeClick}
        onPaneClick={() => {}}
        onInit={() => setTimeout(resetView, 50)}
        minZoom={0.08}
        maxZoom={2}
        onlyRenderVisibleElements
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        proOptions={{ hideAttribution: true }}
      >
        <Background gap={28} size={1} color="var(--grid)" />
        <MiniMap
          pannable
          zoomable
          nodeColor={(n) => (n.data.state === 'selected' ? 'var(--text)' : n.data.color)}
          nodeStrokeWidth={0}
          maskColor="var(--minimap-mask)"
          style={{ background: 'var(--surface)' }}
        />
        <Controls showInteractive={false} position="bottom-left">
          <ControlButton onClick={resetView} title="Reset view (start of workflow)" aria-label="Reset view"><LocateFixed size={14} /></ControlButton>
          <ControlButton onClick={() => rf.fitView({ padding: 0.05, duration: 400 })} title="Fit whole chart" aria-label="Fit whole chart"><ScanSearch size={14} /></ControlButton>
          <ControlButton onClick={expandAll} title="Expand all branches" aria-label="Expand all"><Maximize2 size={14} /></ControlButton>
          <ControlButton onClick={collapseAll} title="Collapse all branches" aria-label="Collapse all"><Minimize2 size={14} /></ControlButton>
        </Controls>
      </ReactFlow>
      <WelcomeCard />
      <div className="flow-legend" aria-label="Legend">
        <span className="lg lg-stage">Stage</span>
        <span className="lg lg-decision">Decision</span>
        <span className="lg lg-group">Group</span>
        <span className="lg lg-topic">Concept</span>
        <span className="lg lg-algorithm">Algorithm</span>
        <span className="lg lg-metric">Metric</span>
        <span className="lg lg-math">Math</span>
        <span className="lg lg-tool">Tool</span>
        <span className="lg lg-ref">Link</span>
      </div>
    </div>
  );
}
