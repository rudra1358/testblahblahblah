/** Mathematics hub: every math concept with its key formula and the algorithms that use it. */
import { useMemo } from 'react';
import { Sigma, Loader2 } from 'lucide-react';
import { GRAPH } from '../data/flow/graph.js';
import { getTopic, useStages, allTopics, ALL_STAGES } from '../lib/contentLoader.js';
import { useApp } from '../state/AppState.jsx';
import { Tex } from '../components/Tex.jsx';
import { TopicChip } from '../components/panel/TopicPanel.jsx';

const GROUPS = GRAPH.nodes.s7.children.filter((c) => GRAPH.nodes[c].kind === 'group');

export default function MathView() {
  const ready = useStages(ALL_STAGES);
  const { select, mode } = useApp();
  const usedBy = useMemo(() => {
    const map = {};
    for (const [id, t] of Object.entries(allTopics())) {
      for (const m of new Set([...(t.mathConcepts || []), ...(GRAPH.nodes[id]?.kind === 'algorithm' ? [] : [])])) (map[m] ||= []).push(id);
    }
    return map;
  }, [ready]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="page">
      <header className="page-head">
        <h1><Sigma size={22} /> Mathematics behind machine learning</h1>
        <p>Each concept links to the algorithms that rely on it. Start with descriptive statistics and linear algebra, then calculus and gradient descent.</p>
      </header>
      {!ready && <div className="tp-empty"><Loader2 className="spin" size={18} /> Loading…</div>}
      {GROUPS.map((g) => (
        <section key={g} className="math-group">
          <h2>{GRAPH.nodes[g].title}</h2>
          <div className="card-grid">
            {GRAPH.nodes[g].children.filter((c) => GRAPH.nodes[c].kind !== 'ref' && GRAPH.nodes[c].kind !== 'decision' && (mode === 'advanced' || !GRAPH.nodes[c].adv)).map((id) => {
              const t = getTopic(id);
              const f = t?.math?.formulas?.[0];
              const users = (usedBy[id] || []).filter((u) => GRAPH.nodes[u].kind === 'algorithm');
              return (
                <article key={id} className="math-card">
                  <button type="button" className="algo-main" onClick={() => select(id, { focus: false })}>
                    <h3>{GRAPH.nodes[id].title} {GRAPH.nodes[id].adv && <span className="pill">advanced</span>}</h3>
                    <p>{t?.summary}</p>
                    {f && <div className="math-preview"><Tex tex={f.tex} block /></div>}
                  </button>
                  {users.length > 0 && (
                    <div className="used-by"><span>Used by</span><div className="chips">{users.slice(0, 8).map((u) => <TopicChip key={u} id={u} onClick={(x) => select(x, { focus: false })} />)}</div></div>
                  )}
                </article>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}
