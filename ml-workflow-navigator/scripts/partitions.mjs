/**
 * Content work partitions. A node belongs to the partition of its nearest
 * ancestor-or-self listed below. Used to split content authoring and to
 * report coverage per area.
 */
import { GRAPH } from '../src/data/flow/graph.js';

export const PARTITIONS = {
  'business-data': ['start', 's1', 's2', 'dec-data-source', 'dec-structured', 'dec-feature-types'],
  'eda-splitting': ['s2-eda', 's2-plots', 's2-health', 's5'],
  'prep-general-numeric': ['s3', 's3-general', 's3-num'],
  'prep-cat-date-text': ['s3-cat', 's3-datetime', 's3-text'],
  'features-explain': ['s4', 's10'],
  'algos-linear-kernel': ['s6', 's6-reg', 's6-clf', 's6-reg-linear', 's6-reg-robust', 's6-clf-linear', 's6-clf-nb', 's6-clf-kernel'],
  'algos-trees-clustering': ['s6-clf-trees', 's6-ens', 's6-clu'],
  'algos-dr-anomaly-recsys': ['s6-dr', 's6-other', 's6-anomaly', 's6-recsys', 's6-assoc', 's6-rank'],
  'algos-ts-paradigms': ['s6-ts', 's6-surv', 's6-prob', 's6-paradigms'],
  'math-foundations': ['s7', 's7-linalg', 's7-calculus', 's7-stats', 's7-prob', 's7-inference'],
  'math-optimization': ['s7-optim', 's7-regularization'],
  'training': ['s8'],
  'evaluation': ['s9'],
  'deployment': ['s11'],
  'mlops': ['s12'],
};

export function partitionOf(id) {
  let cur = id;
  while (cur) {
    for (const [name, roots] of Object.entries(PARTITIONS)) if (roots.includes(cur)) return name;
    cur = GRAPH.nodes[cur]?.parent;
  }
  return null;
}

export function idsOfPartition(name) {
  return GRAPH.contentIds.filter((id) => partitionOf(id) === name);
}
