/** First-visit guide shown over the flowchart (dismissible, remembered per browser). */
import { Flag, Hammer, X, MousePointerClick, ChevronRight, GitBranch } from 'lucide-react';
import { usePersistentState } from '../../lib/storage.js';
import { useApp } from '../../state/AppState.jsx';

export default function WelcomeCard() {
  const [dismissed, setDismissed] = usePersistentState('welcomeDismissed', false);
  const { select, setView } = useApp();
  if (dismissed) return null;
  return (
    <div className="welcome card" role="dialog" aria-label="How to use the navigator">
      <button type="button" className="icon-btn sm welcome-x" onClick={() => setDismissed(true)} aria-label="Dismiss"><X size={14} /></button>
      <h2>Got a new ML project? Start here.</h2>
      <ul>
        <li><MousePointerClick size={14} /> Click any node to read what it is, why, when and how — with maths and Python.</li>
        <li><ChevronRight size={14} /> The arrow button on a node expands or collapses its branch.</li>
        <li><GitBranch size={14} /> Dashed amber nodes are <b>decisions</b>: open one and pick the branch that matches your project.</li>
      </ul>
      <div className="welcome-actions">
        <button type="button" className="btn primary" onClick={() => { select('start'); setDismissed(true); }}><Flag size={14} /> Walk the workflow</button>
        <button type="button" className="btn" onClick={() => { setView('builder'); setDismissed(true); }}><Hammer size={14} /> Generate a plan for my project</button>
      </div>
    </div>
  );
}
