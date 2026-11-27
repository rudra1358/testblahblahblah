/** "Build Your ML Project Step by Step": questionnaire -> conditional workflow. */
import { useMemo } from 'react';
import { AlertTriangle, RotateCcw, Hammer } from 'lucide-react';
import { QUESTIONS, DEFAULT_ANSWERS, recommend } from '../lib/recommend.js';
import { usePersistentState } from '../lib/storage.js';
import { useApp } from '../state/AppState.jsx';
import { TopicChip } from '../components/panel/TopicPanel.jsx';
import { GRAPH } from '../data/flow/graph.js';

export default function ProjectBuilder() {
  const { select } = useApp();
  const [answers, setAnswers] = usePersistentState('builder', DEFAULT_ANSWERS);
  const a = { ...DEFAULT_ANSWERS, ...answers };
  const { steps, warnings } = useMemo(() => recommend(a), [JSON.stringify(a)]); // eslint-disable-line react-hooks/exhaustive-deps
  const set = (k, v) => setAnswers({ ...a, [k]: v });
  let lastStage = null;

  return (
    <div className="page builder">
      <header className="page-head">
        <h1><Hammer size={22} /> Build your ML project step by step</h1>
        <p>Describe your project. The workflow on the right is generated from explicit rules — every step explains <em>why</em> it applies to your answers. It is a starting point, not a universal recipe: always validate choices on your own data.</p>
      </header>
      <div className="builder-grid">
        <form className="card questions" onSubmit={(e) => e.preventDefault()}>
          {QUESTIONS.filter((q) => !q.showIf || q.showIf(a)).map((q) => (
            <fieldset key={q.id}>
              <legend>{q.label}</legend>
              <div className="q-options">
                {q.options.map(([v, label]) => (
                  <label key={v} className={a[q.id] === v ? 'on' : ''}>
                    <input type="radio" name={q.id} value={v} checked={a[q.id] === v} onChange={() => set(q.id, v)} />
                    {label}
                  </label>
                ))}
              </div>
            </fieldset>
          ))}
          <button type="button" className="btn ghost" onClick={() => setAnswers(DEFAULT_ANSWERS)}><RotateCcw size={14} /> Reset answers</button>
        </form>
        <div className="plan">
          {warnings.map((w, i) => (
            <div key={i} className="warn-box"><AlertTriangle size={16} /><div><p>{w.text}</p><div className="chips">{w.topics.map((t) => <TopicChip key={t} id={t} onClick={select} />)}</div></div></div>
          ))}
          <ol className="plan-steps">
            {steps.map((s, i) => {
              const st = GRAPH.stages.find((x) => x.id === s.stage);
              const header = s.stage !== lastStage;
              lastStage = s.stage;
              return (
                <li key={i} style={{ '--c': st.color }}>
                  {header && <div className="plan-stage">Stage {st.num} · {st.title}</div>}
                  <div className="plan-step">
                    <span className="plan-num">{i + 1}</span>
                    <div>
                      <h3>{s.title} {s.conditional && <span className="pill">check first</span>}</h3>
                      <p>{s.why}</p>
                      <div className="chips">{s.topics.map((t) => <TopicChip key={t} id={t} onClick={select} />)}</div>
                    </div>
                  </div>
                </li>
              );
            })}
          </ol>
        </div>
      </div>
    </div>
  );
}
