# CSE 3967 Knowledge Graph & Mastery Tracker

This file visualizes **how every concept in CSE 3967 connects** so you study in the right dependency order rather than memorizing isolated algorithms.

* **Machine-readable state:** [knowledge_graph.json](knowledge_graph.json)
* **Interactive browser explorer:** Open [graph_viewer.html](graph_viewer.html) in any browser to filter by exam scope, inspect prerequisites, and check off mastered topics.
* **Agent skill installed:** `.agents/skills/mlc-knowledge-graph/SKILL.md` (ask me anytime: *"What should I study next?"*, *"Quiz me on my weak topics"*, or *"Mark Decision Trees as mastered"*).

---

## Visual Concept Dependency Graph

```mermaid
flowchart TD
    %% Foundations & Mid-Sem
    subgraph MID["Mid-Sem Foundations (Included in End-Sem)"]
        A1["ML vs Classical Programming"]
        A2["NumPy, Pandas & Debugging"]
        A3["Matplotlib, Stats, Sampling & Correlation"]
        R1["Linear Regression (OLS & GD)"]
        R2["Metrics: MAE, MSE, RMSE, R²"]
        R3["Non-Linear & Feature Engineering"]
        V1["Bias-Variance & Overfitting"]
        V2["Train-Test Split, CV & Leakage"]
        C1["Classification & Logistic Regression"]
        C2["Confusion Matrix, Precision, Recall, F1, ROC"]
    end

    %% End-Sem Core
    subgraph END["End-Sem Core Algorithms"]
        S1["Feature Scaling (Standard / MinMax / Robust)"]
        K1["k-NN & Distance Metrics"]
        SV1["SVM (Margin & Support Vectors)"]
        SV2["SVM Kernels (Linear, Poly, RBF)"]
        T1["Decision Trees (Gini & Entropy)"]
        E1["Ensembles (Bagging vs Boosting)"]
        E2["Random Forest Classifier"]
        U1["K-Means Clustering (Elbow & Silhouette)"]
    end

    %% Advanced / Extra
    subgraph ADV["Extra / Advanced (WhatsApp Bonus)"]
        X1["SVR (Support Vector Regression)"]
        X2["Hierarchical & DBSCAN"]
        X3["PCA (Dimensionality Reduction)"]
        X4["Anomaly Detection (IsoForest & LOF)"]
        X5["Collaborative Filtering (CO6 Ref)"]
    end

    A1 --> R1
    A2 --> A3 --> R1
    R1 --> R2
    R1 --> R3 --> V1
    V2 --> V1
    R1 --> C1 --> C2
    V2 --> S1
    S1 --> K1
    S1 --> SV1 --> SV2
    C1 -.-> SV1
    R3 -.-> SV2
    V1 --> T1 --> E1 --> E2
    S1 --> U1
    SV1 -.-> X1
    U1 -.-> X2
    S1 -.-> X3
    T1 -.-> X4
    K1 -.-> X4
```

---

## Syllabus Coverage & Mastery Matrix

| Concept ID | Topic | Scope | CO | Study Guide | Mastery |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `aiml_foundations` | ML vs Classical Programming | Mid-Sem + End-Sem | CO1 | [01_AIML_and_Regression.md](../01_AIML_and_Regression.md) | ⬜ Not Started |
| `python_numpy_pandas` | NumPy, Pandas & Missing Values | Mid-Sem + End-Sem | CO1 | [00_Prerequisites_Refresher.md](../00_Prerequisites_Refresher.md) | ⬜ Not Started |
| `viz_stats_prob` | Matplotlib, Stats, Distributions & Sampling | Mid-Sem + End-Sem | CO1 | [00_Prerequisites_Refresher.md](../00_Prerequisites_Refresher.md) | ⬜ Not Started |
| `error_debugging` | Python & ML Error Debugging | Mid-Sem + End-Sem | CO2 | [00_Prerequisites_Refresher.md](../00_Prerequisites_Refresher.md) | ⬜ Not Started |
| `linear_regression` | Linear Regression (Simple & Multiple) | Mid-Sem + End-Sem | CO2 | [01_AIML_and_Regression.md](../01_AIML_and_Regression.md) | ⬜ Not Started |
| `regression_metrics` | MAE, MSE, RMSE, $R^2$ | Mid-Sem + End-Sem | CO2 | [01_AIML_and_Regression.md](../01_AIML_and_Regression.md) | ⬜ Not Started |
| `nonlinear_feature_eng` | Polynomial & Feature Engineering | Mid-Sem + End-Sem | CO2 | [02_NonLinear_BiasVariance_Validation.md](../02_NonLinear_BiasVariance_Validation.md) | ⬜ Not Started |
| `bias_variance` | Bias-Variance, Over/Underfitting | Mid-Sem + End-Sem | CO3 | [02_NonLinear_BiasVariance_Validation.md](../02_NonLinear_BiasVariance_Validation.md) | ⬜ Not Started |
| `train_test_validation` | Train-Test Split, CV & Data Leakage | Mid-Sem + End-Sem | CO3 | [02_NonLinear_BiasVariance_Validation.md](../02_NonLinear_BiasVariance_Validation.md) | ⬜ Not Started |
| `logistic_classification` | Logistic Regression & Thresholds | Mid-Sem + End-Sem | CO4 | [03_Classification_Metrics_Distance_Scaling.md](../03_Classification_Metrics_Distance_Scaling.md) | ⬜ Not Started |
| `confusion_matrix_metrics` | Confusion Matrix, Precision, Recall, F1 | Mid-Sem + End-Sem | CO4 | [03_Classification_Metrics_Distance_Scaling.md](../03_Classification_Metrics_Distance_Scaling.md) | ⬜ Not Started |
| `feature_scaling` | Standard, MinMax & Robust Scaling | **End-Sem Core** | CO5 | [03_Classification_Metrics_Distance_Scaling.md](../03_Classification_Metrics_Distance_Scaling.md) | ⬜ Not Started |
| `knn` | k-Nearest Neighbors & Distances | **End-Sem Core** | CO5 | [03_Classification_Metrics_Distance_Scaling.md](../03_Classification_Metrics_Distance_Scaling.md) | ⬜ Not Started |
| `svm_classifier` | SVM (Hyperplane, Margin, Hard/Soft) | **End-Sem Core** | CO4 | [04_SVM_and_Kernels.md](../04_SVM_and_Kernels.md) | ⬜ Not Started |
| `svm_kernels` | SVM Kernels (Linear, Poly, RBF) | **End-Sem Core** | CO4 | [04_SVM_and_Kernels.md](../04_SVM_and_Kernels.md) | ⬜ Not Started |
| `decision_tree` | Decision Trees (Gini, Entropy, Pruning) | **End-Sem Core** | CO5 | [05_Trees_Ensembles_RandomForest.md](../05_Trees_Ensembles_RandomForest.md) | ⬜ Not Started |
| `ensemble_bagging_boosting` | Bagging vs Boosting (AdaBoost/GBDT/XGB) | **End-Sem Core** | CO5 | [05_Trees_Ensembles_RandomForest.md](../05_Trees_Ensembles_RandomForest.md) | ⬜ Not Started |
| `random_forest` | Random Forest Classifier & OOB | **End-Sem Core** | CO5 | [05_Trees_Ensembles_RandomForest.md](../05_Trees_Ensembles_RandomForest.md) | ⬜ Not Started |
| `kmeans_clustering` | K-Means, WCSS/Elbow & Silhouette | **End-Sem Core** | CO6 | [06_Unsupervised_and_Advanced_Topics.md](../06_Unsupervised_and_Advanced_Topics.md) | ⬜ Not Started |
| `svr` | Support Vector Regression | Advanced / Extra | Extra | [04_SVM_and_Kernels.md](../04_SVM_and_Kernels.md) | ⬜ Not Started |
| `hierarchical_dbscan` | Hierarchical Clustering & DBSCAN | Advanced / Extra | Extra | [06_Unsupervised_and_Advanced_Topics.md](../06_Unsupervised_and_Advanced_Topics.md) | ⬜ Not Started |
| `pca` | Principal Component Analysis (PCA) | Advanced / Extra | Extra | [06_Unsupervised_and_Advanced_Topics.md](../06_Unsupervised_and_Advanced_Topics.md) | ⬜ Not Started |
| `anomaly_detection` | Isolation Forest & LOF | Advanced / Extra | Extra | [06_Unsupervised_and_Advanced_Topics.md](../06_Unsupervised_and_Advanced_Topics.md) | ⬜ Not Started |
| `collaborative_filtering` | Collaborative Filtering (CO6 Header) | Reference | CO6 | [06_Unsupervised_and_Advanced_Topics.md](../06_Unsupervised_and_Advanced_Topics.md) | ⬜ Not Started |
