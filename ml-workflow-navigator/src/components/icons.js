/** Icon + label for every node kind and stage (single place to change visuals). */
import {
  Activity, Briefcase, Cpu, Database, Dumbbell, Eraser, Flag, FolderTree, Gauge, GitBranch,
  Lightbulb, Link2, CircleCheckBig, Rocket, Sigma, Split, Wand2, Wrench, BookOpen, FunctionSquare,
} from 'lucide-react';

export const STAGE_ICONS = { Briefcase, Database, Eraser, Wand2, Split, Cpu, Sigma, Dumbbell, Gauge, Lightbulb, Rocket, Activity };

export const KIND_META = {
  start: { icon: Flag, label: 'Start' },
  stage: { icon: Flag, label: 'Stage' },
  group: { icon: FolderTree, label: 'Group' },
  decision: { icon: GitBranch, label: 'Decision' },
  topic: { icon: BookOpen, label: 'Concept' },
  algorithm: { icon: Cpu, label: 'Algorithm' },
  metric: { icon: Gauge, label: 'Metric' },
  math: { icon: FunctionSquare, label: 'Math' },
  tool: { icon: Wrench, label: 'Tool' },
  output: { icon: CircleCheckBig, label: 'Milestone' },
  ref: { icon: Link2, label: 'Link' },
};
