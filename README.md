# CSE 3967 — Machine Learning Concepts 1 (`0L - 4P`)

Welcome! Your entire **CSE 3967** workspace (WhatsApp files, textbook, syllabi, quizzes, assignments, concept documentation, and Knowledge Graph tracker) is now organized in one place.

> **Cross-Device Continuity:** Read **[HANDOFF_CONTEXT.md](HANDOFF_CONTEXT.md)** (`GEMINI.md` auto-loads it) when opening this repo on another device.
>
> **Exam-Focused Guides (Question Bank & Assignments):**
> * **[Complete Question Bank Mastery Guide (`Q1–Q46`)](Question_Bank_Complete_Solutions.md)** — Every CO1–CO6 question solved step-by-step (intuition, hand math, & code).
> * **[Complete Assignments & Lab Guide (`Lab 3` & `Assignments 4–6`)](Assignments_Complete_Guide.md)** — Verified metrics, anti-leakage code, & exam conclusions.
> * **[7-Day Deep Understanding & End-Sem Mastery Plan](STUDY_PLAN_7_DAYS.md)** — Structured weekly plan.

---

## 1. Concept Deep-Dive Documentation (Mid-Sem + End-Sem + Extra)

| Module | Scope | Topics Covered | Guide |
| :--- | :--- | :--- | :--- |
| **0. Prerequisites & Debugging** | Mid-Sem + End-Sem | Python, NumPy, Pandas, Matplotlib (Bar/Pie/Hist), Stats, Normal vs Uniform, Sampling, **ML Error Debugging** | [00_Prerequisites_Refresher.md](00_Prerequisites_Refresher.md) |
| **1. AIML & Regression** | Mid-Sem + End-Sem | ML vs Classical Programming, Paradigms, Simple/Multiple Linear Regression, OLS & Gradient Descent, MAE/MSE/RMSE/$R^2$ | [01_AIML_and_Regression.md](01_AIML_and_Regression.md) |
| **2. Non-Linear & Validation** | Mid-Sem + End-Sem | Polynomial Regression, Feature Engineering, Bias-Variance Tradeoff, Ridge/Lasso, Train-Test Split, CV & Data Leakage | [02_NonLinear_BiasVariance_Validation.md](02_NonLinear_BiasVariance_Validation.md) |
| **3. Classification, KNN & Scaling** | Mid + End-Sem Core | Logistic Regression (Sigmoid), Confusion Matrix (Precision, Recall, Specificity, F1, Balanced Acc, ROC), KNN & Variants, Feature Scaling | [03_Classification_Metrics_Distance_Scaling.md](03_Classification_Metrics_Distance_Scaling.md) |
| **4. SVM & Kernel Trick** | **End-Sem Core** (+Extra SVR) | Hyperplane, Margin, Support Vectors, Hard vs Soft Margin ($C$), Kernels (Linear, Poly, RBF/$\gamma$), SVR | [04_SVM_and_Kernels.md](04_SVM_and_Kernels.md) |
| **5. Trees, Ensembles & Random Forest** | **End-Sem Core** | Decision Tree (Gini, Entropy, Info Gain, Numerical Splits, Pruning), Bagging vs Boosting (AdaBoost/GBDT/XGBoost), Random Forest & OOB | [05_Trees_Ensembles_RandomForest.md](05_Trees_Ensembles_RandomForest.md) |
| **6. Unsupervised & Advanced** | **End-Sem Core** (+Extra) | **K-Means (WCSS, Elbow, Silhouette)**, CO6 Collaborative Filtering, + Extra: Hierarchical, DBSCAN, PCA, Isolation Forest, LOF | [06_Unsupervised_and_Advanced_Topics.md](06_Unsupervised_and_Advanced_Topics.md) |
| **7. Exam, Quiz & Lab Playbook** | **Exam Prep** | Worked walkthroughs of **Mid-Sem Oct 2026**, **Quiz-03 Dec 2026**, Confusion Matrix/Sigmoid numericals, & `ML-LAB` 8-step checklist | [07_Exam_Quiz_Assignment_Playbook.md](07_Exam_Quiz_Assignment_Playbook.md) |

---

## 2. Knowledge Graph & Mastery Tracking

* **Visual Graph & Matrix:** [knowledge-graph/KNOWLEDGE_GRAPH.md](knowledge-graph/KNOWLEDGE_GRAPH.md)
* **Interactive Explorer (open in browser):** [knowledge-graph/graph_viewer.html](knowledge-graph/graph_viewer.html)
* **JSON Data:** [knowledge-graph/knowledge_graph.json](knowledge-graph/knowledge_graph.json)
* **Workspace Agent Skill:** `.agents/skills/mlc-knowledge-graph/SKILL.md` — Ask me *"What should I study next?"*, *"Quiz me on weak End-Sem topics"*, or *"Mark SVM as mastered"*.

---

## 3. Organized `Study Material/` Folder Structure

See [Study Material/COMPLETE_CONTENT_CHECKLIST.md](Study%20Material/COMPLETE_CONTENT_CHECKLIST.md) for the **file-by-file verified content checklist** (every PDF, image slide, notebook, exam paper, and textbook chapter mapped to modules `00`–`07`), and [Study Material/INVENTORY_AND_GAP_REPORT.md](Study%20Material/INVENTORY_AND_GAP_REPORT.md) for the cleanup log (6 exact duplicates removed, cryptic WhatsApp filenames decoded, gaps identified):

* **`Study Material/01_Syllabi_and_Exam_Papers/`** — Mid-Sem & End-Sem syllabi, Oct 2026 Mid-Sem Exam (`Mid_Sem_Exam_Oct2026.pdf`), Quiz-03 (`QUIZ-03_MLC1_05_12_2026.pdf`), Question Bank (`MLC1_Question_Bank.docx`), Sample Questions (`MLC1_Sample_Questions.pdf`).
* **`Study Material/02_Textbook/`** — `Practical_Handbook_of_Machine_Learning_Bhattacharya.pdf`
* **`Study Material/03_Assignments_and_Labs/`** — Lab 3, Assignment 4 (extracted CSVs + solutions), Assignment 5 (questions + detailed solutions), Assignment 6 (`KMeans_Breast_Cancer` + `lab6.ipynb`).
* **`Study Material/04_Lecture_Notes_EndSem_Core/`** — Cleanly grouped subfolders for `KNN/`, `SVM/`, `Decision_Trees/`, `Ensemble_Techniques/`, and `Clustering_KMeans/`.
* **`Study Material/05_Extra_and_Advanced_Topics/`** — Topics from WhatsApp that go beyond `End_Sem_Syllabus.txt` (`SVM_Regression/`, `Clustering_Advanced/`, `Dimensionality_Reduction/`, `Anomaly_Detection/`).

---

## 4. Official Free Reference Books (Supplemental)
* **ISLP (Python Edition):** https://www.statlearning.com/
* **Python Data Science Handbook:** https://jakevdp.github.io/PythonDataScienceHandbook/
* **Mathematics for Machine Learning:** https://mml-book.com/
