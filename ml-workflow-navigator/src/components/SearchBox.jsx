/**
 * Global search (Ctrl/⌘+K or "/"): finds any stage, decision, algorithm, metric, math
 * concept, tool or glossary term and jumps to it in the flowchart.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Search, CornerDownLeft } from 'lucide-react';
import { search } from '../lib/search.js';
import { useApp } from '../state/AppState.jsx';
import { useContentVersion } from '../lib/contentLoader.js';
import { KIND_META } from './icons.js';
import { GRAPH } from '../data/flow/graph.js';

export default function SearchBox() {
  const { showInFlow } = useApp();
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const [gloss, setGloss] = useState(null);
  const inputRef = useRef(null);
  const v = useContentVersion();
  const results = useMemo(() => search(q, { limit: 14 }), [q, v]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (e) => {
      const typing = /input|textarea|select/i.test(document.activeElement?.tagName || '');
      if ((e.key === 'k' && (e.ctrlKey || e.metaKey)) || (e.key === '/' && !typing)) {
        e.preventDefault();
        inputRef.current?.focus();
        setOpen(true);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  useEffect(() => setActive(0), [q]);

  const choose = (r) => {
    if (!r) return;
    if (r.type === 'glossary' && !r.id) { setGloss(r); return; }
    showInFlow(r.id);
    setOpen(false);
    setQ('');
    setGloss(null);
    inputRef.current?.blur();
  };

  const onKeyDown = (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => Math.min(a + 1, results.length - 1)); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)); }
    else if (e.key === 'Enter') { e.preventDefault(); choose(results[active]); }
    else if (e.key === 'Escape') { setOpen(false); inputRef.current?.blur(); }
  };

  return (
    <div className="search" onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}>
      <Search size={15} className="search-icon" />
      <input
        ref={inputRef}
        value={q}
        onChange={(e) => { setQ(e.target.value); setOpen(true); setGloss(null); }}
        onFocus={() => setOpen(true)}
        onKeyDown={onKeyDown}
        placeholder="Search any ML concept…  (Ctrl+K)"
        aria-label="Search ML concepts"
        role="combobox"
        aria-expanded={open && results.length > 0}
      />
      {open && q && (
        <div className="search-results" role="listbox">
          {results.length === 0 && <div className="sr-empty">No match for “{q}”. Try a broader term (e.g. “encoding”, “boosting”, “drift”).</div>}
          {results.map((r, i) => {
            const meta = r.type === 'glossary' ? { icon: KIND_META.topic.icon, label: 'Glossary' } : KIND_META[r.kind] || KIND_META.topic;
            const st = GRAPH.stages.find((s) => s.id === (r.stage || GRAPH.nodes[r.id]?.stage));
            return (
              <button
                type="button"
                key={`${r.type}-${r.id}-${r.title}`}
                className={`sr-item ${i === active ? 'active' : ''}`}
                onMouseEnter={() => setActive(i)}
                onClick={() => choose(r)}
                role="option"
                aria-selected={i === active}
              >
                <span className="sr-icon" style={{ color: st?.color }}><meta.icon size={14} /></span>
                <span className="sr-text">
                  <span className="sr-title">{r.title}{r.adv && <em className="sr-adv">advanced</em>}</span>
                  <span className="sr-path">{r.type === 'glossary' ? `${meta.label} · ${r.short}` : `${meta.label}${st ? ` · Stage ${st.num} ${st.short}` : ''}${r.path?.length > 1 ? ' · ' + r.path.slice(1).join(' › ') : ''}`}</span>
                </span>
                {i === active && <CornerDownLeft size={13} className="sr-enter" />}
              </button>
            );
          })}
          {gloss && <div className="sr-gloss"><strong>{gloss.title}</strong><p>{gloss.short}</p></div>}
        </div>
      )}
    </div>
  );
}
