---
name: mlc-knowledge-graph
description: >-
  Tracks concept mastery, prerequisites, syllabus coverage, and exam readiness for CSE 3967
  (Machine Learning Concepts 1) using knowledge-graph/knowledge_graph.json. Use when the
  user asks what to study next, wants to update mastery after learning/practicing a topic,
  asks for a dependency path or gap check, or wants targeted revision questions.
---

# MLC Knowledge Graph Tracker Skill

Use this skill whenever the user wants to track progress, decide what to study next, check readiness for Mid-Sem or End-Sem, or update concept mastery in **CSE 3967 (Machine Learning Concepts 1)**.

## Source of Truth
- **Graph data:** `knowledge-graph/knowledge_graph.json`
- **Human-readable map:** `knowledge-graph/KNOWLEDGE_GRAPH.md`
- **Interactive UI:** `knowledge-graph/graph_viewer.html`

## Workflow

1. **Inspect current state:**
   Read `knowledge-graph/knowledge_graph.json` to inspect `nodes` and `edges`.
   Each node contains:
   - `id`, `title`, `unit`, `exam_scope` (`mid_sem`, `end_sem_core`, `advanced_extra`)
   - `co` (`CO1`..`CO6`), `mastery` (`not_started` | `learning` | `practiced` | `mastered`)
   - `confidence` (`0`–`5`), `doc_link`, `prerequisites` (incoming `prerequisite_of` edges)

2. **Recommend what to study next (Topological + Exam-Priority Ordering):**
   - Prioritize `mid_sem` and `end_sem_core` nodes before `advanced_extra`.
   - Never recommend a node unless all of its `prerequisite_of` parents are at least `learning` (prefer `practiced` or `mastered`), OR explicitly teach the missing prerequisite first.

3. **Update mastery after a study or quiz session:**
   - Update `mastery` and `confidence` in `knowledge-graph/knowledge_graph.json`.
   - Regenerate or update the status badges in `knowledge-graph/KNOWLEDGE_GRAPH.md` so both files stay synchronized.

4. **Run targeted micro-quizzes:**
   - Filter nodes where `exam_scope` is `mid_sem` or `end_sem_core` and `mastery != "mastered"`.
   - Pick 1 concept numerical/code question from `07_Exam_Quiz_Assignment_Playbook.md` or `Study Material/01_Syllabi_and_Exam_Papers/`, evaluate the user's answer, and update the node's `confidence` and `mastery`.
