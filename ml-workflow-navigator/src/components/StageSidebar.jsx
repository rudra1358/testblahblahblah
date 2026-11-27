/** Left sidebar: the 12 stages with per-stage progress; clicking focuses the stage. */
import { useMemo } from 'react';
import { PanelLeftClose, PanelLeftOpen, Flag } from 'lucide-react';
import { GRAPH } from '../data/flow/graph.js';
import { useApp } from '../state/AppState.jsx';
import { STAGE_ICONS } from './icons.js';
import { usePersistentState } from '../lib/storage.js';

const LEAF = new Set(['topic', 'algorithm', 'metric', 'math', 'tool']);
export const STAGE_TOPICS = Object.fromEntries(GRAPH.stages.map((s) => [s.id, GRAPH.contentIds.filter((id) => GRAPH.nodes[id].stage === s.id && LEAF.has(GRAPH.nodes[id].kind))]));

export default function StageSidebar() {
  const { select, selected, understood } = useApp();
  const [collapsed, setCollapsed] = usePersistentState('sidebarCollapsed', window.innerWidth < 1100);
  const current = selected ? GRAPH.nodes[selected]?.stage : null;
  const progress = useMemo(() => Object.fromEntries(GRAPH.stages.map((s) => {
    const ids = STAGE_TOPICS[s.id];
    return [s.id, ids.length ? ids.filter((i) => understood.has(i)).length / ids.length : 0];
  })), [understood]);

  return (
    <aside className={`stage-sidebar ${collapsed ? 'collapsed' : ''}`} aria-label="Workflow stages">
      <button type="button" className="icon-btn sb-toggle" onClick={() => setCollapsed(!collapsed)} aria-label={collapsed ? 'Expand stage list' : 'Collapse stage list'}>
        {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
      </button>
      {!collapsed && <div className="sb-title">Workflow stages</div>}
      <button type="button" className="sb-stage" onClick={() => select('start')} title="Start">
        <span className="sb-icon" style={{ '--c': 'var(--accent)' }}><Flag size={14} /></span>
        {!collapsed && <span className="sb-label">Start a new project</span>}
      </button>
      {GRAPH.stages.map((s) => {
        const Icon = STAGE_ICONS[s.icon];
        const pct = Math.round(progress[s.id] * 100);
        return (
          <button type="button" key={s.id} className={`sb-stage ${current === s.id ? 'active' : ''}`} style={{ '--c': s.color }} onClick={() => select(s.id)} title={`${s.num}. ${s.title} — ${pct}% understood`}>
            <span className="sb-icon"><Icon size={14} /></span>
            {!collapsed && (
              <span className="sb-label">
                <span><b>{s.num}</b> {s.short}</span>
                <span className="sb-bar"><i style={{ width: `${pct}%` }} /></span>
              </span>
            )}
          </button>
        );
      })}
    </aside>
  );
}
