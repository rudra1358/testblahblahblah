import { useState } from 'react';
import { Workflow, Library, Sigma, Hammer, Columns3, GraduationCap, ListChecks, BookA, Sun, Moon, Menu, X } from 'lucide-react';
import { useApp } from '../state/AppState.jsx';
import SearchBox from './SearchBox.jsx';

export const NAV = [
  { id: 'workflow', label: 'Workflow', icon: Workflow },
  { id: 'library', label: 'Algorithm Library', icon: Library },
  { id: 'math', label: 'Mathematics', icon: Sigma },
  { id: 'builder', label: 'Project Builder', icon: Hammer },
  { id: 'compare', label: 'Comparison', icon: Columns3 },
  { id: 'learn', label: 'Learn', icon: GraduationCap },
  { id: 'checklist', label: 'Checklist', icon: ListChecks },
  { id: 'glossary', label: 'Glossary', icon: BookA },
];

export default function TopNav() {
  const { view, setView, theme, setTheme, mode, setMode } = useApp();
  const [menu, setMenu] = useState(false);
  return (
    <header className="topnav">
      <button type="button" className="brand" onClick={() => setView('workflow')} aria-label="ML Workflow Navigator home">
        <span className="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="20" height="20"><circle cx="5" cy="6" r="2.4" /><circle cx="19" cy="6" r="2.4" /><circle cx="12" cy="18" r="2.4" /><path d="M7 7.2l3.6 8.6M17 7.2l-3.6 8.6M7.4 6h9.2" fill="none" strokeWidth="1.6" /></svg>
        </span>
        <span className="brand-text">ML Workflow <b>Navigator</b></span>
      </button>
      <nav className={`nav-links ${menu ? 'open' : ''}`} aria-label="Main">
        {NAV.map((n) => (
          <button type="button" key={n.id} className={view === n.id ? 'active' : ''} onClick={() => { setView(n.id); setMenu(false); }} aria-current={view === n.id ? 'page' : undefined}>
            <n.icon size={15} /> <span>{n.label}</span>
          </button>
        ))}
      </nav>
      <div className="nav-right">
        <SearchBox />
        <div className="seg" role="group" aria-label="Detail level">
          <button type="button" className={mode === 'beginner' ? 'on' : ''} onClick={() => setMode('beginner')} title="Essential decisions, simple explanations">Beginner</button>
          <button type="button" className={mode === 'advanced' ? 'on' : ''} onClick={() => setMode('advanced')} title="Show advanced topics, maths and assumptions">Advanced</button>
        </div>
        <button type="button" className="icon-btn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="Toggle theme" title="Toggle light / dark">
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
        </button>
        <button type="button" className="icon-btn menu-btn" onClick={() => setMenu(!menu)} aria-label="Menu">{menu ? <X size={16} /> : <Menu size={16} />}</button>
      </div>
    </header>
  );
}
