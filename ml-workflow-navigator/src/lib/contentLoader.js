/**
 * Lazy content loading.
 * Content files are split per stage (src/data/content/s<N>-*.js). Vite turns each
 * into its own chunk, so the explanations for a stage are only downloaded when the
 * user opens a topic from that stage (or a view that needs it).
 */
import { useEffect, useState, useSyncExternalStore } from 'react';
import { GRAPH, contentIdOf } from '../data/flow/graph.js';

const modules = import.meta.glob('../data/content/s*.js');

const filesByStage = {};
for (const path of Object.keys(modules)) {
  const stage = path.match(/\/(s\d+)-[^/]*\.js$/)?.[1];
  if (stage) (filesByStage[stage] ||= []).push(modules[path]);
}

const cache = {}; // contentId -> topic
const stageStatus = {}; // stage -> 'loading' | 'loaded' | 'error'
const stagePromises = {};
let version = 0;
const listeners = new Set();
const emit = () => {
  version++;
  listeners.forEach((l) => l());
};

export const ALL_STAGES = GRAPH.stages.map((s) => s.id);

/** Stage whose file holds the content for this node id. */
export const contentStageOf = (id) => GRAPH.nodes[contentIdOf(id)]?.stage || 's1';

export function loadStage(stage) {
  if (stagePromises[stage]) return stagePromises[stage];
  const loaders = filesByStage[stage] || [];
  stageStatus[stage] = 'loading';
  stagePromises[stage] = Promise.all(loaders.map((load) => load()))
    .then((mods) => {
      for (const m of mods) Object.assign(cache, m.default || {});
      stageStatus[stage] = 'loaded';
      emit();
    })
    .catch((err) => {
      console.error(`Failed to load content for ${stage}`, err);
      stageStatus[stage] = 'error';
      delete stagePromises[stage]; // allow retry
      emit();
      throw err;
    });
  return stagePromises[stage];
}

export const loadStages = (stages) => Promise.allSettled(stages.map(loadStage));
export const loadAll = () => loadStages(ALL_STAGES);

export const getTopic = (id) => cache[contentIdOf(id)];
export const isStageLoaded = (stage) => stageStatus[stage] === 'loaded';
export const allTopics = () => cache;

function subscribe(l) {
  listeners.add(l);
  return () => listeners.delete(l);
}

/** Re-render whenever any content finishes loading. Returns a version number. */
export const useContentVersion = () => useSyncExternalStore(subscribe, () => version);

/** Load (if needed) and return a topic's content. */
export function useTopic(id) {
  useContentVersion();
  const stage = id ? contentStageOf(id) : null;
  const [error, setError] = useState(null);
  useEffect(() => {
    if (!stage) return;
    setError(null);
    loadStage(stage).catch((e) => setError(e));
  }, [stage]);
  const topic = id ? getTopic(id) : null;
  const loading = !!stage && !topic && stageStatus[stage] === 'loading';
  return { topic, loading, error, retry: () => stage && loadStage(stage).catch(setError) };
}

/** Ensure a set of stages is loaded; returns true once they all are. */
export function useStages(stages) {
  useContentVersion();
  const key = stages.join(',');
  useEffect(() => {
    loadStages(stages);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return stages.every(isStageLoaded);
}
