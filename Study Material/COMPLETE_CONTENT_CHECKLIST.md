# Complete `Study Material/` Content & Coverage Checklist (`CSE 3967`)

Every file inside `Study Material/` was inspected **directly inside** (including image/handwritten PDFs, scanned lab notes, `.ipynb` notebooks, `.docx` question banks, `.zip` datasets, and the textbook Table of Contents). Use this checklist to verify 100% syllabus coverage and track what you've studied.

---

## A. `01_Syllabi_and_Exam_Papers/` (6 Files — All Verified)

| File | Verified Contents Inside | Covered In | Scope | Done |
| :--- | :--- | :--- | :--- | :---: |
| [Mid_Sem_Syllabus.pdf](01_Syllabi_and_Exam_Papers/Mid_Sem_Syllabus.pdf) | Units 1–11: Classical vs ML, NumPy, Pandas, Matplotlib, Stats/Normal/Uniform/Sampling/Correlation, Regression & Metrics, Non-Linear & Feature Eng, Error Debugging, Overfitting/Underfitting, Train-Test Split, Classification/Logistic Reg/Confusion Matrix | [00](../00_Prerequisites_Refresher.md), [01](../01_AIML_and_Regression.md), [02](../02_NonLinear_BiasVariance_Validation.md), [03](../03_Classification_Metrics_Distance_Scaling.md) | Mid + End-Sem | [ ] |
| [End_Sem_Syllabus.txt](01_Syllabi_and_Exam_Papers/End_Sem_Syllabus.txt) | All Mid-Sem topics + **SVM, KNN, Decision Tree, Ensemble Technique, Random Forest, K-Means Clustering** + Confusion Matrix metric calculations | [03](../03_Classification_Metrics_Distance_Scaling.md), [04](../04_SVM_and_Kernels.md), [05](../05_Trees_Ensembles_RandomForest.md), [06](../06_Unsupervised_and_Advanced_Topics.md), [07](../07_Exam_Quiz_Assignment_Playbook.md) | **End-Sem Core** | [ ] |
| [Mid_Sem_Exam_Oct2026.pdf](01_Syllabi_and_Exam_Papers/Mid_Sem_Exam_Oct2026.pdf) | Actual Oct 2026 Mid-Sem paper (30M, Q1–Q5): ML vs Classical, NumPy broadcasting, Normal vs Uniform, Pandas/Bar/Pie, Poly Regression (pH vs Pollution) & negative correlation, `predict(y_test)` bug, Train vs Test MSE overfitting, 70:30 split, Classification vs Regression | [07](../07_Exam_Quiz_Assignment_Playbook.md#1-mid-sem-exam-oct-2026--fast-solution-walkthrough) | Mid + End-Sem | [ ] |
| [MLC1_Sample_Questions.pdf](01_Syllabi_and_Exam_Papers/MLC1_Sample_Questions.pdf) | Q1–Q18: NumPy mean/max/normal/uniform/seed, Pandas nulls/imputation/deletion, mean/median/mode/std, bar annotations & histograms, correlation & `1x2` subplots, shape `(n,1)` error, error sources & bias-variance models A/B/C, R² overfitting, Synthetic Anemia data, Sigmoid & threshold | [00](../00_Prerequisites_Refresher.md)–[03](../03_Classification_Metrics_Distance_Scaling.md) | Mid + End-Sem | [ ] |
| [MLC1_Question_Bank.docx](01_Syllabi_and_Exam_Papers/MLC1_Question_Bank.docx) | 46 structured CO1–CO6 questions: CO1 (Q1–7), CO2 (Q8–18), CO3 (Q19–23), CO4 (Q24–32: Sigmoid, SVC linear, Confusion Matrix, Balanced Acc), CO5 (Q33–44: Scaling, KNN, DT Gini/Entropy, Ensembles, RF `n_estimators`), CO6 (Q45–46: K-Means numerical) | [00](../00_Prerequisites_Refresher.md)–[07](../07_Exam_Quiz_Assignment_Playbook.md) | Mid + End-Sem | [ ] |
| [QUIZ-03_MLC1_05_12_2026.pdf](01_Syllabi_and_Exam_Papers/QUIZ-03_MLC1_05_12_2026.pdf) | Q1–Q7 (20M): KNN working & K value, Euclidean distance & K=3 voting for `Q=(4,5)`, Scaling & Euclidean vs Manhattan, SVM hyperplane/margin/support vectors, Kernel trick (Linear/Poly) & Hard vs Soft margin, DT structure & Entropy/Info Gain (`6 A, 4 B`) | [03](../03_Classification_Metrics_Distance_Scaling.md), [04](../04_SVM_and_Kernels.md), [05](../05_Trees_Ensembles_RandomForest.md), [07](../07_Exam_Quiz_Assignment_Playbook.md#2-quiz-03-05-dec-2026--key-worked-answers) | **End-Sem Core** | [ ] |

---

## B. `02_Textbook/` (242-Page Scanned Book — All TOC Chapters & Appendices Verified)

| Textbook Section (`Practical_Handbook_of_Machine_Learning_Bhattacharya.pdf`) | Covered In | Scope | Done |
| :--- | :--- | :--- | :---: |
| **Appendices A–E:** Python, NumPy, Matplotlib (`scatter`, `line`, `pie`, `bar`, `hist`), Pandas (`DataFrame`, summary, indexing, conditional access, nulls), Statistics & Probability (`outliers`, `Normal/Uniform`, `Random Sampling`, `Correlation`) | [00_Prerequisites_Refresher.md](../00_Prerequisites_Refresher.md) | Mid + End-Sem | [ ] |
| **Ch 1:** ML/AI Revolution (ML vs Classical Programming, Ability to Predict) | [01_AIML_and_Regression.md](../01_AIML_and_Regression.md) | Mid + End-Sem | [ ] |
| **Ch 2:** Prediction Problems Using Regression (Models, Linear Reg, Metrics, Insurance Cost) | [01_AIML_and_Regression.md](../01_AIML_and_Regression.md) | Mid + End-Sem | [ ] |
| **Ch 3:** Non-Linear Models & Feature Engineering | [02_NonLinear_BiasVariance_Validation.md](../02_NonLinear_BiasVariance_Validation.md) | Mid + End-Sem | [ ] |
| **Ch 4 & 5:** Sources of Model Error, Overfitting & Underfitting (Bias and Variance) | [02_NonLinear_BiasVariance_Validation.md](../02_NonLinear_BiasVariance_Validation.md) | Mid + End-Sem | [ ] |
| **Ch 6:** Model Validation (Train-Test Split, Insurance Problem) | [02_NonLinear_BiasVariance_Validation.md](../02_NonLinear_BiasVariance_Validation.md) | Mid + End-Sem | [ ] |
| **Ch 7 & 8:** Classification Problems (Logistic Regression + Sigmoid) & Confusion Matrix (Class-wise Accuracy) | [03_Classification_Metrics_Distance_Scaling.md](../03_Classification_Metrics_Distance_Scaling.md) | Mid + End-Sem | [ ] |
| **Ch 9 & 10:** Distance-Based ML Algorithms (KNN) & Feature Scaling | [03_Classification_Metrics_Distance_Scaling.md](../03_Classification_Metrics_Distance_Scaling.md) | **End-Sem Core** | [ ] |
| **Ch 11, 12, 13:** Decision Trees (Overfitting & Prevention), Ensemble Models & Random Forest Classifier (Bank Note Classification) | [05_Trees_Ensembles_RandomForest.md](../05_Trees_Ensembles_RandomForest.md) | **End-Sem Core** | [ ] |
| **Ch 14:** Unsupervised Learning — Clustering with K-Means + Collaborative Filtering & Recommender Systems | [06_Unsupervised_and_Advanced_Topics.md](../06_Unsupervised_and_Advanced_Topics.md) | **End-Sem Core** (+CO6 Ref) | [ ] |

---

## C. `03_Assignments_and_Labs/` (All Labs, Solutions & CSV Datasets Verified)

| File | Verified Contents Inside | Covered In | Done |
| :--- | :--- | :--- | :---: |
| [Lab3_Scanned_Notes.pdf](03_Assignments_and_Labs/Lab3_Scanned_Notes.pdf) (17 pp.) | Q1 (Linear Reg vs Logistic Reg thresholding), Q2 (`Food.csv` synthetic), Q3 (`breast_cancer.csv` scatter), Q4 (`80:20` vs `60:40` split), Q5 (`SVC(kernel='linear')` support vectors, `SVC(kernel='poly', degree=2/3)` with `StandardScaler` pipeline vs degree-2 `LogisticRegression`) | [07](../07_Exam_Quiz_Assignment_Playbook.md#4-assignments--labs-recap-lab-3-assignment-4-5-6-traps) | [ ] |
| [Lab3_Code_and_Output.pdf](03_Assignments_and_Labs/Lab3_Code_and_Output.pdf) (17 pp.) | Clean copyable code & output for Lab 3 (`Food.csv` + `breast_cancer.csv`) | [00](../00_Prerequisites_Refresher.md), [07](../07_Exam_Quiz_Assignment_Playbook.md) | [ ] |
| `Assignment-4.zip` + [Assignment_4_Files/](03_Assignments_and_Labs/Assignment_4_Files/Assignment-4/) & [Assignment_4_Solutions.pdf](03_Assignments_and_Labs/Assignment_4_Solutions.pdf) | `breast_cancer_data.csv` (569 rows), `Ionosphere.csv` (351 rows); Q1: `SVC(kernel='poly', degree=2)` + Confusion Matrix + Specificity; Q2 & Home Assignment: `KNN(k=5)` unscaled vs `MinMaxScaler` (fit on train only) | [03](../03_Classification_Metrics_Distance_Scaling.md), [04](../04_SVM_and_Kernels.md), [07](../07_Exam_Quiz_Assignment_Playbook.md) | [ ] |
| [Assignment_5_Questions.pdf](03_Assignments_and_Labs/Assignment_5_Questions.pdf), [Assignment_5_Solutions.pdf](03_Assignments_and_Labs/Assignment_5_Solutions.pdf) & [Assignment_5_Solutions_Detailed.pdf](03_Assignments_and_Labs/Assignment_5_Solutions_Detailed.pdf) | Q1: `DecisionTreeClassifier(max_depth=5)` + `plot_tree` + feature importances; Q2: `RandomForestClassifier(n_estimators=100, max_depth=5)`; Home Assignment: DT vs RF comparison on `Ionosphere.csv` | [05](../05_Trees_Ensembles_RandomForest.md), [07](../07_Exam_Quiz_Assignment_Playbook.md) | [ ] |
| [Assignment_6_Questions.pdf](03_Assignments_and_Labs/Assignment_6_Questions.pdf), [Assignment_6_KMeans_BreastCancer.pdf](03_Assignments_and_Labs/Assignment_6_KMeans_BreastCancer.pdf) & [Assignment_6_KMeans_Lab6.ipynb](03_Assignments_and_Labs/Assignment_6_KMeans_Lab6.ipynb) | K-Means clustering on Breast Cancer: `train_test_split`, `StandardScaler` (fit on train only), Elbow Method (WCSS/Inertia), `silhouette_score`, cluster scatter vs actual Benign/Malignant plot; `Lab6.ipynb` adds `SimpleImputer(most_frequent)` + `OneHotEncoder` for categorical `breast-cancer.data` | [06](../06_Unsupervised_and_Advanced_Topics.md), [07](../07_Exam_Quiz_Assignment_Playbook.md) | [ ] |

---

## D. `04_Lecture_Notes_EndSem_Core/` (All Slide PDFs & Notebooks Verified Page-by-Page)

| Subfolder & File | Verified Concepts Inside | Covered In | Done |
| :--- | :--- | :--- | :---: |
| `KNN/1.0-KNN Classification And Regression.pdf` (2 pp.) | KNN classification (`K=5` voting) & regression, Euclidean vs Manhattan distance | [03](../03_Classification_Metrics_Distance_Scaling.md#part-3-distance-based-ml-algorithms-k-nearest-neighbors) | [ ] |
| `KNN/2.0-Variants Of KNN.pdf` (2 pp.) | Time complexity vs Brute Search; **KD-Tree** (median splitting + backtracking) & **Ball Tree** (nested hyperspheres) | [03](../03_Classification_Metrics_Distance_Scaling.md#part-3-distance-based-ml-algorithms-k-nearest-neighbors) | [ ] |
| `SVM/1.0-Support Vector Classifier Indepth Intuition.pdf` (4 pp.) | SVC vs SVR, hyperplane & marginal planes ($d \ge d'$), Support Vectors, $\min \frac{\|\mathbf{w}\|}{2}$, Hard vs Soft Margin **Hinge Loss** ($C \sum \xi_i$, $C = \frac{1}{\lambda}$) | [04](../04_SVM_and_Kernels.md#part-1-support-vector-classifier-svc) | [ ] |
| `SVM/3.0-Support Vector Kernels.pdf` (1 p.) & `4.0-SVM Kernels Indepth Intuition.pdf` (2 pp.) | Non-linear circular/1D$\to$2D/2D$\to$3D transformations ($z=x^2$), **Polynomial**, **RBF**, and **Sigmoid** kernels | [04](../04_SVM_and_Kernels.md#part-2-the-kernel-trick-handling-non-linear-boundaries) | [ ] |
| `Decision_Trees/1.0-Decision Tree Classifier Intuition.pdf` (5 pp.) | Tree splitting, Entropy & Information Gain (`9Y/5N` example), Gini vs Entropy (small vs large dataset heuristic) | [05](../05_Trees_Ensembles_RandomForest.md#part-1-decision-trees) | [ ] |
| `Decision_Trees/2.0-Decision Tree For Numerical Split.pdf` (1 p.) | Play Tennis example, **sorting numerical features** to test split thresholds, time complexity on millions of rows | [05](../05_Trees_Ensembles_RandomForest.md#deep-dive-how-the-tree-picks-splits-gini-vs-entropy--numerical-splits) | [ ] |
| `Ensemble_Techniques/1.0-Bagging Technique.pdf` (2 pp.) | Overfitting in single DT (Low Bias/High Variance) $\to$ Random Forest (Low Bias/Low Variance) via parallel Bagging vs sequential Boosting ($f = \sum \alpha_i M_i$) | [05](../05_Trees_Ensembles_RandomForest.md#part-2-ensemble-models-bagging-vs-boosting) | [ ] |
| `Ensemble_Techniques/2.0-Adaboost Algorithm Indepth Intuition.pdf` (3 pp.) | Decision stumps, Total Error (TE), Stump Performance $\alpha_t = \frac{1}{2}\ln\frac{1-\text{TE}}{\text{TE}}$, weight updates ($w \cdot e^{\pm\alpha_t}$), normalized bin resampling & weighted prediction | [05](../05_Trees_Ensembles_RandomForest.md#how-the-boosting-variants-work-from-your-whatsapp-lecture-pdfs) | [ ] |
| `Ensemble_Techniques/3.0-Gradient Boosting Algorithms.pdf` (2 pp.) | Base average prediction $\to$ residuals $R_1 = y - \hat{y}$ $\to$ DT trained on $(X, R_1)$ $\to$ additive learning-rate update | [05](../05_Trees_Ensembles_RandomForest.md#how-the-boosting-variants-work-from-your-whatsapp-lecture-pdfs) | [ ] |
| `Ensemble_Techniques/4.0-Xgboost Classification Algorithms.pdf` (3 pp.) & `5.0-XgboostRegressor.pdf` (3 pp.) | Similarity Weight $\text{SW}_{\text{clf}} = \frac{(\sum \text{Res})^2}{\sum P_r(1-P_r)+\lambda}$ & $\text{SW}_{\text{reg}} = \frac{(\sum \text{Res})^2}{N+\lambda}$, Split Gain, regularization $\lambda$ | [05](../05_Trees_Ensembles_RandomForest.md#how-the-boosting-variants-work-from-your-whatsapp-lecture-pdfs) | [ ] |
| `Ensemble_Techniques/AdaboostGradientAnd_Xgboost.ipynb` | Scikit-learn + `xgboost` code for Classification & Regression (`AdaBoost`, `GradientBoosting`, `XGB`) | [05](../05_Trees_Ensembles_RandomForest.md) | [ ] |
| `Clustering_KMeans/1.0-KMeans Algorithm.pdf` (3 pp.) | Euclidean vs Manhattan, K-Means steps (centroid init, assign, move to mean), WCSS Elbow Method, **Random Initialization Trap** & **K-Means++** | [06](../06_Unsupervised_and_Advanced_Topics.md#part-1-k-means-clustering-end-sem-core) | [ ] |
| `Clustering_KMeans/5.0-Silhoutee Clustering.pdf` (2 pp.) & `K_Means_Clustering.ipynb` | Intra-cluster $a(i)$ vs nearest-cluster $b(i)$, Silhouette formula, `make_blobs` + `KneeLocator` + `silhouette_score` | [06](../06_Unsupervised_and_Advanced_Topics.md#part-1-k-means-clustering-end-sem-core) | [ ] |

---

## E. `05_Extra_and_Advanced_Topics/` (Beyond `End_Sem_Syllabus.txt` — All Verified)

| Subfolder & File | Verified Concepts Inside | Covered In | Scope | Done |
| :--- | :--- | :--- | :--- | :---: |
| `SVM_Regression/2.0-Support Vector Regressor Indepth Intuition.pdf` (5 pp.) | $\varepsilon$-insensitive tube ($\mathbf{w}^T\mathbf{x}+b\pm\varepsilon$), constraint $|y_i - \mathbf{w}^T\mathbf{x}_i| \le \varepsilon + \xi_i$, Hinge loss | [04](../04_SVM_and_Kernels.md#part-3-bonus--advanced--support-vector-regression-svr) | Extra / Advanced | [ ] |
| `Clustering_Advanced/2.0-Hierarichal Clustering.pdf` (2 pp.) & `Hierarichal_Clustering_Implementation.ipynb` | Agglomerative vs Divisive, Dendrogram longest-vertical-line threshold, Ward linkage, `scipy.cluster.hierarchy` + `AgglomerativeClustering` + Silhouette | [06](../06_Unsupervised_and_Advanced_Topics.md#1-hierarchical-clustering-20-hierarichal-clusteringpdf) | Extra / Advanced | [ ] |
| `Clustering_Advanced/DBSCAN_Implementation.ipynb` | `make_moons` non-spherical clustering with `StandardScaler` + `DBSCAN` | [06](../06_Unsupervised_and_Advanced_Topics.md#2-dbscan-dbscan_implementationipynb) | Extra / Advanced | [ ] |
| `Dimensionality_Reduction/PCA.pdf` (6 pp.) & `PCA_Implementation.ipynb` | Curse of Dimensionality, Max Variance, Covariance Matrix, Eigenvalue Decomposition ($A\mathbf{v} = \lambda\mathbf{v}$), Standardization before PCA, Iris 3D projection | [06](../06_Unsupervised_and_Advanced_Topics.md#3-principal-component-analysis--pca-pcapdf-pca_implementationipynb) | Extra / Advanced | [ ] |
| `Anomaly_Detection/1.0-Isolation Forest Anomaly Detection.pdf` (2 pp.) | Random isolation trees, short path = anomaly, Anomaly Score $s(x,m) = 2^{-E(h(x))/c(m)}$, threshold $> 0.5$ | [06](../06_Unsupervised_and_Advanced_Topics.md#4-anomaly-detection-10-isolation-forest-30-local-outlier-factor) | Extra / Advanced | [ ] |
| `Anomaly_Detection/3.0-Local Outlier Factor Anomaly Detection.pdf` (1 p.) | **Local Outlier** vs **Global Outlier** using $k$-NN local density | [06](../06_Unsupervised_and_Advanced_Topics.md#4-anomaly-detection-10-isolation-forest-30-local-outlier-factor) | Extra / Advanced | [ ] |
