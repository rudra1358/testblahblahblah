/**
 * Learning Mode: walk through the whole workflow one concept at a time, in order.
 * Beginner mode skips advanced topics.
 */
import { useEffect, useMemo } from 'react';
import { ArrowLeft, ArrowRight, CheckCircle2, Circle, GraduationCap, Crosshair } from 'lucide-react';
import { GRAPH, ancestorsOf } from '../data/flow/graph.js';
import { useApp } from '../state/AppState.jsx';
import { usePersistentState } from '../lib/storage.js';
import { TopicBody } from '../components/panel/TopicPanel.jsx';
import { KIND_META } from '../components/icons.js';

export default function LearnView() {
  const { mode, understood, toggleUnderstood, showInFlow } = useApp();
  const path = useMemo(() => GRAPH.order.filter((id) => {
    const n = GRAPH.nodes[id];
    if (n.kind === 'group') return false;
    if (mode === 'beginner' && (n.adv || ancestorsOf(id).some((a) => GRAPH.nodes[a].adv))) return false;
    return true;
  }), [mode]);
  const [pos, setPos] = usePersistentState('learnPos', 'start');
  const i = Math.max(0, path.indexOf(pos));
  const id = path[i];
  const n = GRAPH.nodes[id];
  const st = GRAPH.stages.find((s) => s.id === n.stage);
  const Meta = KIND_META[n.kind] || KIND_META.topic;
  const go = (d) => setPos(path[Math.min(path.length - 1, Math.max(0, i + d))]);
  const done = path.filter((p) => understood.has(p)).length;

  useEffect(() => {
    const onKey = (e) => {
      if (/input|textarea|select/i.test(document.activeElement?.tagName || '')) return;
      if (e.key === 'ArrowRight' && !e.altKey) go(1);
      if (e.key === 'ArrowLeft' && !e.altKey) go(-1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });
  useEffect(() => { document.querySelector('.learn-card')?.scrollTo?.(0, 0); window.scrollTo(0, 0); }, [id]);

  return (
    <div className="page learn">
      <header className="page-head">
        <h1><GraduationCap size={22} /> Learning mode</h1>
        <p>{path.length} concepts in workflow order — {done} marked as understood. Use ← → keys to move.</p>
        <div className="progress"><i style={{ width: `${(done / path.length) * 100}%` }} /></div>
      </header>
      <div className="learn-nav">
        <button type="button" className="btn" onClick={() => go(-1)} disabled={i === 0}><ArrowLeft size={14} /> Previous</button>
        <select className="input" value={st?.id || 'start'} onChange={(e) => setPos(e.target.value)} aria-label="Jump to stage">
          <option value="start">Start</option>
          {GRAPH.stages.map((s) => <option key={s.id} value={s.id}>{s.num}. {s.title}</option>)}
        </select>
        <span className="muted">{i + 1} / {path.length}</span>
        <button type="button" className="btn primary" onClick={() => go(1)} disabled={i === path.length - 1}>Next <ArrowRight size={14} /></button>
      </div>
      <article className="learn-card card" style={{ '--c': st?.color || 'var(--accent)' }}>
        <div className="tp-badges">
          <span className="badge kind"><Meta.icon size={12} /> {Meta.label}</span>
          {st && <span className="badge stage">Stage {st.num} · {st.short}</span>}
        </div>
        <h2>{n.title}</h2>
        <div className="learn-actions">
          <button type="button" className={`btn sm ${understood.has(id) ? 'done' : 'ghost'}`} onClick={() => toggleUnderstood(id)}>
            {understood.has(id) ? <CheckCircle2 size={14} /> : <Circle size={14} />} {understood.has(id) ? 'Understood' : 'Mark as understood'}
          </button>
          <button type="button" className="btn sm ghost" onClick={() => showInFlow(id)}><Crosshair size={14} /> Show in flowchart</button>
        </div>
        <TopicBody id={id} compact />
      </article>
    </div>
  );
}
