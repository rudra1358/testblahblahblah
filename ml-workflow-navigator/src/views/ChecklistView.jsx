/** Project checklist + progress tracking (checklist and understood concepts per stage). */
import { ListChecks, RotateCcw } from 'lucide-react';
import { CHECKLIST } from '../data/checklist.js';
import { GRAPH } from '../data/flow/graph.js';
import { useApp } from '../state/AppState.jsx';
import { STAGE_TOPICS } from '../components/StageSidebar.jsx';

export default function ChecklistView() {
  const { checklist, toggleChecklist, setChecklist, understood, setUnderstood, select } = useApp();
  const total = CHECKLIST.reduce((s, g) => s + g.items.length, 0);
  const doneCount = CHECKLIST.reduce((s, g) => s + g.items.filter(([id]) => checklist.has(id)).length, 0);
  const allTopics = Object.values(STAGE_TOPICS).flat();
  const understoodCount = allTopics.filter((id) => understood.has(id)).length;

  return (
    <div className="page">
      <header className="page-head">
        <h1><ListChecks size={22} /> Project checklist & progress</h1>
        <p>Tick tasks as you complete them in your real project. Progress is saved in this browser.</p>
      </header>
      <div className="progress-cards">
        <div className="card stat"><span>Project checklist</span><b>{Math.round((doneCount / total) * 100)}%</b><small>{doneCount} of {total} tasks</small><div className="progress"><i style={{ width: `${(doneCount / total) * 100}%` }} /></div></div>
        <div className="card stat"><span>Concepts understood</span><b>{Math.round((understoodCount / allTopics.length) * 100)}%</b><small>{understoodCount} of {allTopics.length} concepts</small><div className="progress"><i style={{ width: `${(understoodCount / allTopics.length) * 100}%` }} /></div></div>
        <div className="card stat stage-bars">
          {GRAPH.stages.map((s) => {
            const ids = STAGE_TOPICS[s.id];
            const p = ids.length ? ids.filter((i) => understood.has(i)).length / ids.length : 0;
            return <div key={s.id} className="stage-bar" title={`${s.title}: ${Math.round(p * 100)}% understood`}><span>{s.num}</span><div className="progress" style={{ '--c': s.color }}><i style={{ width: `${p * 100}%` }} /></div></div>;
          })}
        </div>
      </div>
      <div className="checklist">
        {CHECKLIST.map((g) => {
          const st = GRAPH.stages.find((s) => s.id === g.stage);
          const d = g.items.filter(([id]) => checklist.has(id)).length;
          return (
            <section key={g.stage} className="card check-group" style={{ '--c': st.color }}>
              <h2><span className="dot" />Stage {st.num} · {st.title}<small>{d}/{g.items.length}</small></h2>
              {g.items.map(([id, label, topic]) => (
                <div key={id} className={`check-item ${checklist.has(id) ? 'done' : ''}`}>
                  <label><input type="checkbox" checked={checklist.has(id)} onChange={() => toggleChecklist(id)} /> <span>{label}</span></label>
                  <button type="button" className="inline-link" onClick={() => select(topic, { focus: false })}>How? →</button>
                </div>
              ))}
            </section>
          );
        })}
      </div>
      <div className="toolbar">
        <button type="button" className="btn ghost" onClick={() => { if (window.confirm('Clear all checklist ticks?')) setChecklist([]); }}><RotateCcw size={14} /> Reset checklist</button>
        <button type="button" className="btn ghost" onClick={() => { if (window.confirm('Clear all “understood” marks?')) setUnderstood([]); }}><RotateCcw size={14} /> Reset learning progress</button>
      </div>
    </div>
  );
}
