/** Side-by-side comparison of 2–4 algorithms. */
import { Columns3, X, Loader2 } from 'lucide-react';
import { GRAPH } from '../data/flow/graph.js';
import { getTopic, useStages } from '../lib/contentLoader.js';
import { useApp } from '../state/AppState.jsx';
import { ALGO_IDS } from './AlgorithmLibrary.jsx';
import { RichText } from '../components/RichText.jsx';

const dots = (n) => <span className="rating-dots">{[1, 2, 3, 4, 5].map((i) => <i key={i} className={i <= n ? 'on' : ''} />)}</span>;
const list = (xs) => (xs?.length ? <ul className="tp-list">{xs.map((x, i) => <RichText key={i} as="li" text={x} />)}</ul> : '—');

const ROWS = [
  ['Working principle', (t) => <RichText text={t.algo?.principle} />],
  ['Suitable problems', (t) => t.algo?.tasks?.join(', ')],
  ['Data types', (t) => <RichText text={t.algo?.dataTypes} />],
  ['Data requirements', (t) => <RichText text={t.algo?.dataRequirements || '—'} />],
  ['Advantages', (t) => list(t.pros)],
  ['Disadvantages', (t) => list(t.cons)],
  ['Training speed', (t) => dots(t.algo?.trainSpeed)],
  ['Prediction speed', (t) => dots(t.algo?.predictSpeed)],
  ['Interpretability', (t) => dots(t.algo?.interpretability)],
  ['Feature scaling', (t) => <><span className={`pill scale-${t.algo?.scaling}`}>{t.algo?.scaling}</span> <RichText text={t.algo?.scalingNote} /></>],
  ['Key hyperparameters', (t) => (t.algo?.hyperparams?.length ? <ul className="tp-list">{t.algo.hyperparams.map(([k, v]) => <li key={k}><code>{k}</code> — <RichText text={v} /></li>)}</ul> : '—')],
  ['Assumptions', (t) => list(t.algo?.assumptions)],
  ['Complexity', (t) => <RichText text={t.algo?.complexity} />],
  ['Overfitting risk', (t) => <RichText text={t.algo?.overfitting} />],
  ['When to use', (t) => list(t.whenToUse)],
  ['When to avoid', (t) => list(t.whenToAvoid)],
];

export default function CompareView() {
  const ready = useStages(['s6']);
  const { compareIds, setCompareIds, select } = useApp();
  const ids = compareIds.filter((id) => GRAPH.nodes[id]);
  const add = (id) => id && !ids.includes(id) && setCompareIds([...ids, id].slice(-4));

  return (
    <div className="page">
      <header className="page-head">
        <h1><Columns3 size={22} /> Compare algorithms</h1>
        <p>Pick 2–4 algorithms. Ratings are relative guidance (1 = slow / opaque, 5 = fast / transparent), not benchmarks — real speed depends on data size and implementation.</p>
      </header>
      <div className="toolbar">
        <select className="input" value="" onChange={(e) => add(e.target.value)} aria-label="Add algorithm">
          <option value="">+ Add an algorithm…</option>
          {ALGO_IDS.filter((id) => !ids.includes(id)).map((id) => <option key={id} value={id}>{GRAPH.nodes[id].title}</option>)}
        </select>
        {ids.length > 0 && <button type="button" className="btn ghost" onClick={() => setCompareIds([])}>Clear</button>}
      </div>
      {!ready && <div className="tp-empty"><Loader2 className="spin" size={18} /> Loading…</div>}
      {ready && ids.length < 2 && <p className="muted">Add at least two algorithms to compare.</p>}
      {ready && ids.length > 0 && (
        <div className="compare-scroll">
          <table className="compare-table" style={{ '--cols': ids.length }}>
            <thead>
              <tr>
                <th />
                {ids.map((id) => (
                  <th key={id}>
                    <button type="button" className="inline-link" onClick={() => select(id, { focus: false })}>{GRAPH.nodes[id].title}</button>
                    <button type="button" className="icon-btn sm" onClick={() => setCompareIds(ids.filter((x) => x !== id))} aria-label={`Remove ${GRAPH.nodes[id].title}`}><X size={13} /></button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ROWS.map(([label, render]) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  {ids.map((id) => { const t = getTopic(id); return <td key={id}>{t ? render(t) : '—'}</td>; })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
