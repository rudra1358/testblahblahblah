/** Browsable library of every algorithm with filters and quick facts. */
import { useMemo, useState } from 'react';
import { Library, Columns3, Loader2 } from 'lucide-react';
import { GRAPH } from '../data/flow/graph.js';
import { getTopic, useStages } from '../lib/contentLoader.js';
import { useApp } from '../state/AppState.jsx';

export const ALGO_IDS = GRAPH.contentIds.filter((id) => GRAPH.nodes[id].kind === 'algorithm');
const groupTitle = (id) => GRAPH.nodes[GRAPH.nodes[id].parent]?.title;

export default function AlgorithmLibrary() {
  const ready = useStages(['s6']);
  const { select, compareIds, setCompareIds, setView, mode } = useApp();
  const [q, setQ] = useState('');
  const [task, setTask] = useState('all');
  const [scaling, setScaling] = useState('all');

  const algos = useMemo(() => ALGO_IDS.map((id) => ({ id, node: GRAPH.nodes[id], t: getTopic(id) })), [ready]); // eslint-disable-line react-hooks/exhaustive-deps
  const tasks = useMemo(() => [...new Set(algos.flatMap((a) => a.t?.algo?.tasks || []))].sort(), [algos]);
  const list = algos.filter((a) =>
    (mode === 'advanced' || !a.node.adv) &&
    (task === 'all' || a.t?.algo?.tasks?.includes(task)) &&
    (scaling === 'all' || a.t?.algo?.scaling === scaling) &&
    (!q || (a.node.title + ' ' + (a.t?.summary || '')).toLowerCase().includes(q.toLowerCase())));

  const toggleCompare = (id) => setCompareIds(compareIds.includes(id) ? compareIds.filter((x) => x !== id) : [...compareIds, id].slice(-4));

  return (
    <div className="page">
      <header className="page-head">
        <h1><Library size={22} /> Algorithm library</h1>
        <p>{ALGO_IDS.length} algorithms with when-to-use guidance, assumptions, scaling needs and runnable code. {mode === 'beginner' && 'Advanced algorithms are hidden in Beginner mode.'}</p>
      </header>
      <div className="toolbar">
        <input className="input" placeholder="Filter algorithms…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter algorithms" />
        <select className="input" value={task} onChange={(e) => setTask(e.target.value)} aria-label="Task">
          <option value="all">All tasks</option>
          {tasks.map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
        <select className="input" value={scaling} onChange={(e) => setScaling(e.target.value)} aria-label="Scaling">
          <option value="all">Any scaling need</option>
          <option value="required">Scaling required</option>
          <option value="recommended">Scaling recommended</option>
          <option value="not-needed">No scaling needed</option>
        </select>
        <button type="button" className="btn" onClick={() => setView('compare')} disabled={compareIds.length < 2}><Columns3 size={14} /> Compare ({compareIds.length})</button>
      </div>
      {!ready && <div className="tp-empty"><Loader2 className="spin" size={18} /> Loading algorithms…</div>}
      <div className="card-grid">
        {list.map(({ id, node, t }) => {
          const a = t?.algo;
          return (
            <article key={id} className="algo-card">
              <button type="button" className="algo-main" onClick={() => select(id, { focus: false })}>
                <span className="algo-group">{groupTitle(id)}</span>
                <h3>{node.title} {node.adv && <span className="pill">advanced</span>}</h3>
                <p>{t?.summary || '—'}</p>
                {a && (
                  <div className="algo-meta">
                    {a.tasks?.map((x) => <span key={x} className="tag">{x}</span>)}
                    <span className={`tag scale-${a.scaling}`}>scaling: {a.scaling}</span>
                  </div>
                )}
                {a && (
                  <div className="mini-ratings">
                    <span title="Training speed">Train {'●'.repeat(a.trainSpeed)}{'○'.repeat(5 - a.trainSpeed)}</span>
                    <span title="Interpretability">Explain {'●'.repeat(a.interpretability)}{'○'.repeat(5 - a.interpretability)}</span>
                  </div>
                )}
              </button>
              <label className="compare-toggle">
                <input type="checkbox" checked={compareIds.includes(id)} onChange={() => toggleCompare(id)} /> Compare
              </label>
            </article>
          );
        })}
        {ready && !list.length && <p className="muted">No algorithm matches these filters.</p>}
      </div>
    </div>
  );
}
