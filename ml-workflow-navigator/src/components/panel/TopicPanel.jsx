/**
 * Right-hand information panel: renders any topic with the same 13-part structure
 * (simple explanation → why → how → when → pros/cons → math → example → code → output
 *  → related → next step), plus decision options, algorithm profiles and metric facts.
 */
import { useMemo, useState } from 'react';
import {
  ArrowLeft, ArrowRight, X, Crosshair, CheckCircle2, Circle, ChevronRight, AlertTriangle, Loader2, RefreshCw,
} from 'lucide-react';
import { GRAPH, ancestorsOf, contentIdOf } from '../../data/flow/graph.js';
import { useTopic, allTopics, useContentVersion } from '../../lib/contentLoader.js';
import { useApp } from '../../state/AppState.jsx';
import { RichText } from '../RichText.jsx';
import { Tex } from '../Tex.jsx';
import { CodeBlock } from '../CodeBlock.jsx';
import { KIND_META } from '../icons.js';

const stageOfId = (id) => GRAPH.stages.find((s) => s.id === GRAPH.nodes[id]?.stage);

export function TopicChip({ id, onClick }) {
  const n = GRAPH.nodes[id];
  if (!n) return null;
  const st = stageOfId(id);
  const Icon = (KIND_META[n.kind] || KIND_META.topic).icon;
  return (
    <button type="button" className="chip" style={{ '--c': st?.color }} onClick={() => onClick(id)} title={st ? `Stage ${st.num}: ${st.short}` : ''}>
      <Icon size={12} /> {n.title}
    </button>
  );
}

function Section({ num, title, children, tone }) {
  return (
    <section className={`tp-section ${tone ? 'tone-' + tone : ''}`}>
      <h3>{num ? <span className="sec-num">{num}</span> : null}{title}</h3>
      {children}
    </section>
  );
}

const List = ({ items, ordered }) => {
  if (!items?.length) return null;
  const Tag = ordered ? 'ol' : 'ul';
  return <Tag className="tp-list">{items.map((s, i) => <RichText key={i} as="li" text={s} />)}</Tag>;
};

const Rating = ({ value, label }) => (
  <div className="rating" title={`${label}: ${value}/5`}>
    <span>{label}</span>
    <span className="rating-dots">{[1, 2, 3, 4, 5].map((i) => <i key={i} className={i <= value ? 'on' : ''} />)}</span>
  </div>
);

function MathBlock({ math }) {
  return (
    <div className="math-box">
      {math.formulas?.map((f, i) => (
        <div key={i} className="formula">
          {f.label && <div className="formula-label">{f.label}</div>}
          <Tex tex={f.tex} block />
        </div>
      ))}
      {math.symbols?.length > 0 && (
        <table className="symbols">
          <tbody>
            {math.symbols.map(([s, m], i) => (
              <tr key={i}><td><Tex tex={s} /></td><td><RichText text={m} /></td></tr>
            ))}
          </tbody>
        </table>
      )}
      {math.notes && <RichText as="p" className="muted" text={math.notes} />}
    </div>
  );
}

function AlgoProfile({ algo }) {
  const scalingLabel = { required: 'Required', recommended: 'Recommended', 'not-needed': 'Not needed' }[algo.scaling] || algo.scaling;
  return (
    <div className="algo-profile">
      <div className="ratings">
        <Rating value={algo.trainSpeed} label="Training speed" />
        <Rating value={algo.predictSpeed} label="Prediction speed" />
        <Rating value={algo.interpretability} label="Interpretability" />
      </div>
      <dl className="facts">
        {algo.principle && <><dt>Working principle</dt><dd><RichText text={algo.principle} /></dd></>}
        <dt>Tasks</dt><dd>{algo.tasks?.join(', ')}</dd>
        <dt>Family</dt><dd>{algo.family}</dd>
        <dt>Suitable data</dt><dd><RichText text={algo.dataTypes} /></dd>
        {algo.dataRequirements && <><dt>Data requirements</dt><dd><RichText text={algo.dataRequirements} /></dd></>}
        <dt>Feature scaling</dt><dd><span className={`pill scale-${algo.scaling}`}>{scalingLabel}</span> <RichText text={algo.scalingNote} /></dd>
        <dt>Complexity</dt><dd><RichText text={algo.complexity} /></dd>
        <dt>Overfitting risk</dt><dd><RichText text={algo.overfitting} /></dd>
        <dt>How to evaluate</dt><dd><RichText text={algo.evaluation} /></dd>
        {algo.library && <><dt>Library</dt><dd><code>{algo.library}</code></dd></>}
      </dl>
      {algo.assumptions?.length > 0 && (<><h4>Important assumptions</h4><List items={algo.assumptions} /></>)}
      {algo.hyperparams?.length > 0 && (
        <>
          <h4>Important hyperparameters</h4>
          <table className="hp-table"><tbody>
            {algo.hyperparams.map(([k, v]) => <tr key={k}><td><code>{k}</code></td><td><RichText text={v} /></td></tr>)}
          </tbody></table>
        </>
      )}
    </div>
  );
}

/** Inverse links: which topics reference this one (e.g. math concept -> algorithms using it). */
function useUsedBy(cid) {
  const v = useContentVersion();
  return useMemo(() => {
    const out = [];
    for (const [id, t] of Object.entries(allTopics())) {
      if (id === cid) continue;
      if (t.mathConcepts?.includes(cid) || t.related?.includes(cid)) out.push(id);
    }
    const rank = (id) => ({ algorithm: 0, metric: 1, topic: 2, math: 3 }[GRAPH.nodes[id]?.kind] ?? 4);
    return out.sort((a, b) => rank(a) - rank(b)).slice(0, 24);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cid, v]);
}

export function TopicBody({ id, compact = false }) {
  const app = useApp();
  const { mode, select } = app;
  const cid = contentIdOf(id);
  const node = GRAPH.nodes[cid];
  const tree = GRAPH.nodes[id];
  const { topic: t, loading, error, retry } = useTopic(id);
  const [showMath, setShowMath] = useState(false);
  const usedBy = useUsedBy(cid);
  const adv = mode === 'advanced';

  if (error) {
    return (
      <div className="tp-empty">
        <AlertTriangle size={18} /> Could not load this topic. <button className="btn sm" onClick={retry}><RefreshCw size={13} /> Retry</button>
      </div>
    );
  }
  if (loading || (!t && !error && !node)) return <div className="tp-empty"><Loader2 className="spin" size={18} /> Loading…</div>;
  if (!t) {
    return <div className="tp-empty"><AlertTriangle size={18} /> No explanation has been written for this node yet. It is listed in the coverage report (`npm run coverage`).</div>;
  }

  const go = (to) => select(to);
  const decisionNode = node.kind === 'decision' ? node : null;
  const contents = (node.kind === 'group' || node.kind === 'stage') ? node.children : [];
  const appearsIn = [...new Set((GRAPH.refsTo[cid] || []).map((r) => GRAPH.nodes[r].parent).filter(Boolean))];
  const uniq = (xs) => [...new Set(xs || [])];

  return (
    <div className="tp-body">
      <RichText as="p" className="tp-summary" text={t.summary} />

      {decisionNode && (
        <Section title="Choose a branch" tone="decision">
          <div className="options">
            {decisionNode.options.map((o) => (
              <button type="button" key={o.label} className="option" onClick={() => go(o.node || o.to)}>
                <span className="option-label"><RichText text={o.label} /></span>
                {o.reason && <span className="option-reason"><RichText text={o.reason} /></span>}
                <span className="option-to">→ {GRAPH.nodes[o.to]?.title}{o.jump ? ' (elsewhere in the workflow)' : ''}<ChevronRight size={14} /></span>
              </button>
            ))}
          </div>
        </Section>
      )}

      <Section num={2} title="Simple explanation"><RichText as="p" text={t.simple} /></Section>
      {t.why && <Section num={3} title="Why does it exist?"><RichText as="p" text={t.why} /></Section>}
      {t.how?.length > 0 && <Section num={4} title={decisionNode ? 'How to decide' : node.kind === 'stage' ? 'Steps in this stage' : 'How does it work?'}><List items={t.how} ordered /></Section>}

      {(t.whenToUse?.length > 0 || t.whenToAvoid?.length > 0) && (
        <div className="two-col">
          {t.whenToUse?.length > 0 && <Section num={5} title={node.kind === 'math' ? 'Where you meet it in ML' : 'When should I use it?'} tone="good"><List items={t.whenToUse} /></Section>}
          {t.whenToAvoid?.length > 0 && <Section num={6} title={node.kind === 'math' ? 'Limitations & misreadings' : 'When should I avoid it?'} tone="bad"><List items={t.whenToAvoid} /></Section>}
        </div>
      )}

      {(t.pros?.length > 0 || t.cons?.length > 0) && (
        <Section num={7} title="Advantages & disadvantages">
          <div className="two-col tight">
            <div className="pc pros"><h4>Advantages</h4><List items={t.pros} /></div>
            <div className="pc cons"><h4>Disadvantages</h4><List items={t.cons} /></div>
          </div>
        </Section>
      )}

      {t.algo && <Section title="Algorithm profile" tone="algo"><AlgoProfile algo={t.algo} /></Section>}

      {t.metric && (
        <Section title="Metric facts" tone="algo">
          <dl className="facts">
            <dt>Better when</dt><dd><span className="pill">{t.metric.better} is better</span></dd>
            {t.metric.range && <><dt>Range</dt><dd><RichText text={t.metric.range} /></dd></>}
            <dt>Can be misleading when</dt><dd><RichText text={t.metric.misleading} /></dd>
          </dl>
        </Section>
      )}

      {t.math && (
        <Section num={8} title="Mathematical explanation">
          {adv || showMath ? <MathBlock math={t.math} /> : (
            <button type="button" className="btn ghost" onClick={() => setShowMath(true)}>Show the math (Beginner mode hides it by default)</button>
          )}
        </Section>
      )}

      {t.example && <Section num={9} title="Practical example"><RichText as="p" text={t.example} /></Section>}
      {t.code && (
        <Section num={10} title="Implementation">
          <CodeBlock code={t.code} lang={t.codeLang || 'python'} />
        </Section>
      )}
      {t.output && <Section num={11} title="Expected output"><RichText as="p" text={t.output} /></Section>}

      {t.pitfalls?.length > 0 && <Section title="Common mistakes" tone="bad"><List items={t.pitfalls} /></Section>}
      {t.advanced && (adv ? (
        <Section title="Advanced notes" tone="algo"><RichText as="p" text={t.advanced} /></Section>
      ) : null)}

      {contents.length > 0 && !compact && (
        <Section title={node.kind === 'stage' ? 'What this stage contains' : 'Inside this group'}>
          <div className="chips">{contents.map((c) => <TopicChip key={c} id={c} onClick={go} />)}</div>
        </Section>
      )}

      <Section num={12} title="Related concepts">
        <div className="chips">{uniq(t.related).map((r) => <TopicChip key={r} id={r} onClick={go} />)}</div>
        {t.mathConcepts?.length > 0 && (<><h4>Mathematics used</h4><div className="chips">{uniq(t.mathConcepts).map((r) => <TopicChip key={r} id={r} onClick={go} />)}</div></>)}
        {usedBy.length > 0 && (<><h4>{node.kind === 'math' ? 'Used by' : 'Referenced by'}</h4><div className="chips">{usedBy.map((r) => <TopicChip key={r} id={r} onClick={go} />)}</div></>)}
        {appearsIn.length > 0 && (<><h4>Also appears in</h4><div className="chips">{appearsIn.map((r) => <TopicChip key={r} id={r} onClick={go} />)}</div></>)}
        {tree?.kind === 'ref' && <p className="muted small">You opened a shortcut. The full topic lives in <button className="inline-link" onClick={() => go(cid)}>{GRAPH.nodes[ancestorsOf(cid).at(-1)]?.title}</button>.</p>}
      </Section>

      {(t.next?.length > 0 || t.nextText) && (
        <Section num={13} title="Next step" tone="next">
          {t.nextText && <RichText as="p" text={t.nextText} />}
          <div className="chips">{uniq(t.next).map((r) => <TopicChip key={r} id={r} onClick={go} />)}</div>
        </Section>
      )}
    </div>
  );
}

export default function TopicPanel() {
  const app = useApp();
  const { selected, setPanelOpen, back, forward, canBack, canForward, showInFlow, view, understood, toggleUnderstood, select } = app;
  if (!selected) return null;
  const cid = contentIdOf(selected);
  const node = GRAPH.nodes[cid];
  const st = stageOfId(cid);
  const meta = KIND_META[node.kind] || KIND_META.topic;
  const path = ancestorsOf(cid);
  const done = understood.has(cid);

  return (
    <aside className="topic-panel" style={{ '--c': st?.color || 'var(--accent)' }} aria-label="Topic details">
      <div className="tp-toolbar">
        <button type="button" className="icon-btn" onClick={back} disabled={!canBack} title="Back (Alt+←)" aria-label="Back"><ArrowLeft size={16} /></button>
        <button type="button" className="icon-btn" onClick={forward} disabled={!canForward} title="Forward (Alt+→)" aria-label="Forward"><ArrowRight size={16} /></button>
        <div className="grow" />
        {view !== 'workflow' && <button type="button" className="btn sm ghost" onClick={() => showInFlow(cid)}><Crosshair size={14} /> Show in flowchart</button>}
        {view === 'workflow' && <button type="button" className="icon-btn" onClick={() => showInFlow(selected)} title="Centre in flowchart" aria-label="Centre in flowchart"><Crosshair size={16} /></button>}
        <button type="button" className="icon-btn" onClick={() => setPanelOpen(false)} title="Close (Esc)" aria-label="Close panel"><X size={16} /></button>
      </div>
      <div className="tp-scroll">
        <header className="tp-head">
          <nav className="crumbs" aria-label="Location in workflow">
            {path.map((p) => <button type="button" key={p} onClick={() => select(p)}>{GRAPH.nodes[p].kind === 'stage' ? `${GRAPH.nodes[p].num}. ${GRAPH.nodes[p].short}` : GRAPH.nodes[p].title}</button>)}
          </nav>
          <div className="tp-badges">
            <span className="badge kind"><meta.icon size={12} /> {meta.label}</span>
            {st && <span className="badge stage">Stage {st.num} · {st.short}</span>}
            {node.adv && <span className="badge adv">Advanced</span>}
          </div>
          <h2><span className="sec-num">1</span>{node.title}</h2>
          <button type="button" className={`btn sm ${done ? 'done' : 'ghost'}`} onClick={() => toggleUnderstood(cid)}>
            {done ? <CheckCircle2 size={14} /> : <Circle size={14} />} {done ? 'Understood' : 'Mark as understood'}
          </button>
        </header>
        <TopicBody id={selected} />
      </div>
    </aside>
  );
}
