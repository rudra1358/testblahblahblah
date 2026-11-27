/** Exhaustively checks the Project Builder rules: every combination of answers must
 *  produce a workflow whose topic links exist, covering stages 1→12 in order. */
import { QUESTIONS, recommend } from '../src/lib/recommend.js';
import { GRAPH } from '../src/data/flow/graph.js';

const combos = QUESTIONS.reduce((acc, q) => acc.flatMap((a) => q.options.map(([v]) => ({ ...a, [q.id]: v }))), [{}]);
let problems = 0;
for (const a of combos) {
  const { steps, warnings } = recommend(a);
  const ids = [...steps.flatMap((s) => s.topics), ...warnings.flatMap((w) => w.topics)];
  const bad = ids.filter((id) => !GRAPH.nodes[id]);
  const stages = steps.map((s) => Number(s.stage.slice(1)));
  const sorted = stages.every((v, i) => i === 0 || v >= stages[i - 1]);
  const hasModel = steps.some((s) => s.stage === 's6');
  const hasEval = steps.some((s) => s.stage === 's9');
  const supervisedTuning = steps.some((s) => s.title === 'Cross-validate and diagnose');
  const wrongTuning = supervisedTuning && !['classification', 'regression', 'forecasting'].includes(a.problem);
  const imbalanceStep = steps.some((s) => s.title === 'Handle class imbalance');
  const wrongImbalance = imbalanceStep && a.problem !== 'classification';
  const accuracyOnImbalanced = a.problem === 'classification' && a.imbalanced === 'yes' && steps.some((s) => s.topics.includes('accuracy'));
  if (bad.length || !sorted || !hasModel || !hasEval || wrongTuning || wrongImbalance || accuracyOnImbalanced) {
    if (problems++ < 10) console.log(JSON.stringify(a), { bad, sorted, hasModel, hasEval, wrongTuning, wrongImbalance, accuracyOnImbalanced });
  }
}
console.log(`${combos.length} answer combinations checked, ${problems} with problems`);
process.exit(problems ? 1 : 0);
