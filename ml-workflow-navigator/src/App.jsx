import { lazy, Suspense, useEffect } from 'react';
import { ReactFlowProvider } from '@xyflow/react';
import { Loader2 } from 'lucide-react';
import TopNav from './components/TopNav.jsx';
import StageSidebar from './components/StageSidebar.jsx';
import TopicPanel from './components/panel/TopicPanel.jsx';
import FlowView from './components/flow/FlowView.jsx';
import ErrorBoundary from './components/ErrorBoundary.jsx';
import { useApp } from './state/AppState.jsx';
import { loadAll } from './lib/contentLoader.js';

// secondary views are code-split and only downloaded when opened
const AlgorithmLibrary = lazy(() => import('./views/AlgorithmLibrary.jsx'));
const MathView = lazy(() => import('./views/MathView.jsx'));
const ProjectBuilder = lazy(() => import('./views/ProjectBuilder.jsx'));
const CompareView = lazy(() => import('./views/CompareView.jsx'));
const LearnView = lazy(() => import('./views/LearnView.jsx'));
const ChecklistView = lazy(() => import('./views/ChecklistView.jsx'));
const GlossaryView = lazy(() => import('./views/GlossaryView.jsx'));

const VIEWS = { library: AlgorithmLibrary, math: MathView, builder: ProjectBuilder, compare: CompareView, learn: LearnView, checklist: ChecklistView, glossary: GlossaryView };

export default function App() {
  const { view, selected, panelOpen, setPanelOpen, back, forward } = useApp();

  useEffect(() => {
    // prefetch all content in the background after first paint (improves search & "used by" links)
    const idle = window.requestIdleCallback || ((cb) => setTimeout(cb, 1500));
    idle(() => loadAll());
  }, []);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape' && !/input|textarea|select/i.test(document.activeElement?.tagName || '')) setPanelOpen(false);
      if (e.altKey && e.key === 'ArrowLeft') { e.preventDefault(); back(); }
      if (e.altKey && e.key === 'ArrowRight') { e.preventDefault(); forward(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setPanelOpen, back, forward]);

  const Secondary = VIEWS[view];
  const showPanel = selected && panelOpen;

  return (
    <div className={`app view-${view} ${showPanel ? 'with-panel' : ''}`}>
      <TopNav />
      <div className="app-body">
        {view === 'workflow' ? (
          <>
            <StageSidebar />
            <main className="main flow-main">
              <ErrorBoundary resetKey={view}>
                <ReactFlowProvider><FlowView /></ReactFlowProvider>
              </ErrorBoundary>
            </main>
          </>
        ) : (
          <main className="main page-main">
            <ErrorBoundary resetKey={view}>
              <Suspense fallback={<div className="tp-empty"><Loader2 className="spin" size={18} /> Loading…</div>}>
                <Secondary />
              </Suspense>
            </ErrorBoundary>
          </main>
        )}
        {showPanel && <ErrorBoundary resetKey={selected}><TopicPanel /></ErrorBoundary>}
      </div>
    </div>
  );
}
