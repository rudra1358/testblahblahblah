/** Searchable ML glossary; terms with a full topic link to it. */
import { useMemo, useState } from 'react';
import { BookA } from 'lucide-react';
import GLOSSARY from '../data/glossary.js';
import { useApp } from '../state/AppState.jsx';

const CATS = ['All', ...[...new Set(GLOSSARY.map((g) => g.category))].sort()];

export default function GlossaryView() {
  const { select } = useApp();
  const [q, setQ] = useState('');
  const [cat, setCat] = useState('All');
  const list = useMemo(() => GLOSSARY.filter((g) => (cat === 'All' || g.category === cat) && (!q || (g.term + ' ' + g.short).toLowerCase().includes(q.toLowerCase()))), [q, cat]);
  const byLetter = useMemo(() => {
    const m = {};
    for (const g of list) (m[g.term[0].toUpperCase()] ||= []).push(g);
    return Object.entries(m).sort(([a], [b]) => a.localeCompare(b));
  }, [list]);

  return (
    <div className="page">
      <header className="page-head">
        <h1><BookA size={22} /> Glossary</h1>
        <p>{GLOSSARY.length} machine-learning terms in plain English. Terms marked “Open topic” have a full explanation in the workflow.</p>
      </header>
      <div className="toolbar">
        <input className="input" placeholder="Search terms…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search glossary" autoFocus />
        <div className="cat-chips">{CATS.map((c) => <button type="button" key={c} className={`tag ${cat === c ? 'on' : ''}`} onClick={() => setCat(c)}>{c}</button>)}</div>
      </div>
      {byLetter.map(([letter, items]) => (
        <section key={letter} className="gloss-letter">
          <h2>{letter}</h2>
          <dl className="gloss-list">
            {items.map((g) => (
              <div key={g.term} className="gloss-item">
                <dt>{g.term} <span className="tag">{g.category}</span></dt>
                <dd>{g.short} {g.topic && <button type="button" className="inline-link" onClick={() => select(g.topic, { focus: false })}>Open topic →</button>}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
      {!list.length && <p className="muted">No term matches “{q}”.</p>}
    </div>
  );
}
