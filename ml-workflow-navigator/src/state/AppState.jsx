/**
 * Global UI state shared by every view:
 *  - current view (hash routing), theme, beginner/advanced mode
 *  - selected topic + back/forward history
 *  - expanded flowchart nodes
 *  - learning progress (understood topics, checklist)
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { GRAPH, ancestorsOf } from '../data/flow/graph.js';
import { usePersistentState } from '../lib/storage.js';

const AppState = createContext(null);

export const VIEWS = ['workflow', 'library', 'math', 'builder', 'compare', 'learn', 'checklist', 'glossary'];

function readHash() {
  const [view, id] = window.location.hash.replace(/^#\/?/, '').split('/');
  return { view: VIEWS.includes(view) ? view : 'workflow', id: id && GRAPH.nodes[decodeURIComponent(id)] ? decodeURIComponent(id) : null };
}

export function AppStateProvider({ children }) {
  const initial = readHash();
  const [view, setViewRaw] = useState(initial.view);
  const [theme, setTheme] = usePersistentState('theme', 'dark');
  const [mode, setMode] = usePersistentState('mode', 'beginner');
  const [expanded, setExpanded] = usePersistentState('expanded', ['s1']);
  const [understood, setUnderstood] = usePersistentState('understood', []);
  const [checklist, setChecklist] = usePersistentState('checklist', []);
  const [compareIds, setCompareIds] = usePersistentState('compare', ['logistic-regression', 'random-forest', 'xgboost']);

  // selection history (back / forward)
  const [nav, setNav] = useState(initial.id ? { list: [initial.id], i: 0 } : { list: [], i: -1 });
  const history = nav.list;
  const hIndex = nav.i;
  const selected = hIndex >= 0 ? history[hIndex] : null;
  // a counter that tells the flowchart to centre on the selection
  const [focusTick, setFocusTick] = useState(initial.id ? 1 : 0);
  const [panelOpen, setPanelOpen] = useState(!!initial.id);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  // keep URL in sync so a topic can be bookmarked / shared
  useEffect(() => {
    const hash = `#/${view}${selected && panelOpen ? '/' + encodeURIComponent(selected) : ''}`;
    if (window.location.hash !== hash) window.history.replaceState(null, '', hash);
  }, [view, selected, panelOpen]);

  useEffect(() => {
    const onHash = () => {
      const h = readHash();
      setViewRaw(h.view);
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const expandedSet = useMemo(() => new Set(expanded), [expanded]);

  const expandPath = useCallback((id) => {
    const node = GRAPH.nodes[id];
    if (!node) return;
    const need = [...ancestorsOf(id)];
    if (node.children.length) need.push(id);
    setExpanded((prev) => {
      const set = new Set(prev);
      let changed = false;
      for (const a of need) if (!set.has(a)) { set.add(a); changed = true; }
      return changed ? [...set] : prev;
    });
  }, [setExpanded]);

  /** Select a node: opens the panel, records history, optionally centres the chart. */
  const select = useCallback((id, { focus = true, expand = true } = {}) => {
    if (!id || !GRAPH.nodes[id]) return;
    if (expand) expandPath(id);
    setNav(({ list, i }) => {
      const base = list.slice(0, i + 1);
      if (base[base.length - 1] === id) return { list: base, i: base.length - 1 };
      const next = [...base, id].slice(-100);
      return { list: next, i: next.length - 1 };
    });
    setPanelOpen(true);
    if (focus) setFocusTick((t) => t + 1);
  }, [expandPath]);

  /** Jump to the workflow view and focus a node there. */
  const showInFlow = useCallback((id) => {
    setViewRaw('workflow');
    select(id, { focus: true });
  }, [select]);

  const back = useCallback(() => {
    if (hIndex > 0) { setNav({ list: history, i: hIndex - 1 }); expandPath(history[hIndex - 1]); setPanelOpen(true); setFocusTick((t) => t + 1); }
  }, [hIndex, history, expandPath]);
  const forward = useCallback(() => {
    if (hIndex < history.length - 1) { setNav({ list: history, i: hIndex + 1 }); expandPath(history[hIndex + 1]); setPanelOpen(true); setFocusTick((t) => t + 1); }
  }, [hIndex, history, expandPath]);

  const toggleExpanded = useCallback((id) => {
    setExpanded((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, [setExpanded]);

  const setView = useCallback((v) => setViewRaw(v), []);

  const toggleUnderstood = useCallback((id) => {
    setUnderstood((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, [setUnderstood]);

  const toggleChecklist = useCallback((id) => {
    setChecklist((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, [setChecklist]);

  // test hook (development builds only)
  if (import.meta.env.DEV) window.__mlwn = { select, setMode, setExpanded };

  const value = {
    view, setView,
    theme, setTheme,
    mode, setMode,
    expanded: expandedSet, setExpanded, toggleExpanded, expandPath,
    selected, select, showInFlow, panelOpen, setPanelOpen,
    back, forward, canBack: hIndex > 0, canForward: hIndex < history.length - 1,
    focusTick,
    understood: useMemo(() => new Set(understood), [understood]), toggleUnderstood, setUnderstood,
    checklist: useMemo(() => new Set(checklist), [checklist]), toggleChecklist, setChecklist,
    compareIds, setCompareIds,
  };
  return <AppState.Provider value={value}>{children}</AppState.Provider>;
}

export const useApp = () => useContext(AppState);
