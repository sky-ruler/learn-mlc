# Module 7: Exam, Quiz & `ML-LAB` Playbook (`CSE 3967`)

> **Use this as your final sprint guide:** Worked walkthroughs of your actual **Mid-Sem Exam (Oct 2026)**, **Quiz-03 (Dec 2026)**, high-yield **Question Bank** numericals, and the **`0L - 4P` Lab Blueprint**.

---

## 1. Mid-Sem Exam (Oct 2026) — Fast Solution Walkthrough

*(Source: [Mid_Sem_Exam_Oct2026.pdf](Study%20Material/01_Syllabi_and_Exam_Papers/Mid_Sem_Exam_Oct2026.pdf))*

* **Q1(a) Classical Programming vs ML:** Classical requires humans to hard-code explicit rules (`Rules + Data -> Output`), which breaks down for complex/noisy tasks (spam, medical imaging). ML learns rules/patterns automatically from historical `(Data + Labels) -> Model`, then generalizes to unseen inputs.
* **Q1(b) Traditional Array vs NumPy:** Correct option is **(ii)** — traditional loops iterate element-by-element, whereas NumPy supports **vectorized broadcasting** (`arr + 5`) in optimized C memory.
* **Q1(c) Normal vs Uniform:** List A (`10, 12, 14, 15, 15, 15, 16, 18, 20`) peaks in the middle around `15` $\to$ **approximately Normal**; List B (`2, 4, ..., 18`) has constant spacing/frequency $\to$ **Uniform** $\implies$ **Option (i)**.
* **Q2 Pandas + Matplotlib:**
  ```python
  df = pd.DataFrame(sales)
  df["Revenue"] = df["Units_Sold"] * df["Price"]
  print("Total units:", df["Units_Sold"].sum(), "| Avg returns:", df["Returns"].mean())
  print(df[df["Returns"] > 5])
  plt.bar(df["Product"], df["Revenue"]); plt.show()
  plt.pie(df["Revenue"], labels=df["Product"], autopct="%1.1f%%"); plt.show()
  ```
* **Q3(a) Polynomial Regression (pH vs Pollution Index):**
  * Linear: $\hat{y} = b_0 + b_1 x$. Degree-2 Polynomial: $\hat{y} = b_0 + b_1 x + b_2 x^2$ via `PolynomialFeatures(degree=2)` + `LinearRegression()`.
* **Q3(b) Negative Correlation:** Does $r < 0$ mean a feature is useless? **NO!** $r = -0.95$ means a **very strong inverse linear relationship** (as pH goes up, pollution goes down) — hugely useful for prediction! Only $r \approx 0$ indicates no *linear* correlation (and even then, non-linear relationships like $y=x^2$ can exist).
* **Q3(c) Suboptimal parameters:** Poor $(w, b)$ fail to capture the true trend (underfitting/high bias, high training and test error).
* **Q4(a) Bug Hunt:** `y_pred = model.predict(y_test)` is **WRONG** because `.predict()` takes input features **`X_test`**, not target labels `y_test`! Fix: `y_pred = model.predict(X_test)`.
* **Q4(b)-(c) Train vs Test MSE:**
  * `train_mse = mean_squared_error(y_train, model.predict(X_train))` and `test_mse = mean_squared_error(y_test, model.predict(X_test))`.
  * Train MSE = `4`, Test MSE = `64` (16× jump!) $\implies$ **Severe Overfitting (High Variance)**.
* **Q5(a)-(c):**
  * Model A (`Train MSE = 9`, `Test MSE = 81`) $\implies$ **Overfitting**.
  * 70:30 split: `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)`.
  * Regression predicts continuous numbers (`score out of 100`); Classification predicts discrete classes (`Pass/Fail`).

---

## 2. Quiz-03 (05 Dec 2026) — Key Worked Answers

*(Source: [QUIZ-03_MLC1_05_12_2026.pdf](Study%20Material/01_Syllabi_and_Exam_Papers/QUIZ-03_MLC1_05_12_2026.pdf))*

* **Q1 (KNN & $K$):** Lazy, non-parametric, distance-based algorithm. Small $K$ (e.g., $K=1$) $\to$ complex jagged boundary, **overfitting (high variance)**; huge $K$ $\to$ overly smooth, dominated by global majority, **underfitting (high bias)**.
* **Q2 (Euclidean Distance for $Q=(4,5)$, $K=3$):**
  * $d(Q, P_1(2,3)) = \sqrt{8} \approx 2.83$ (Class A)
  * $d(Q, P_2(3,4)) = \sqrt{2} \approx 1.41$ (Class A)
  * $d(Q, P_3(6,7)) = \sqrt{8} \approx 2.83$ (Class B)
  * $d(Q, P_4(7,8)) = \sqrt{18} \approx 4.24$ (Class B)
  * Top 3 nearest: $P_2(A), P_1(A), P_3(B)$ $\implies$ Majority vote (`2 A` vs `1 B`) $\implies$ **Class A**.
* **Q3 (Scaling & Distance):** Without scaling, large-range features (`Salary`) dominate Euclidean distance over small-range features (`Age`). Euclidean = $\sqrt{\sum (a_i-b_i)^2}$ ($L_2$); Manhattan = $\sum |a_i-b_i|$ ($L_1$ grid distance).
* **Q4–Q5 (SVM):** Hyperplane $\mathbf{w}^T\mathbf{x}+b=0$ maximizes margin $\frac{2}{\|\mathbf{w}\|}$ determined by closest points (**support vectors**). **Hard-margin** forbids any overlap/slack (fails on noisy data); **Soft-margin** allows violations controlled by penalty $C$. **Kernel trick** computes dot products in higher dimensions implicitly (`Linear`, `Poly`, `RBF`).
* **Q6–Q7 (Decision Tree & Entropy):** Root, internal decision nodes, branches, leaf nodes. For 10 records (`6 A`, `4 B`), $\text{Entropy} = -(0.6\log_2 0.6 + 0.4\log_2 0.4) \approx \mathbf{0.971}$ bits; **Information Gain** = Parent Entropy minus weighted average of children's entropies.

---

## 3. High-Yield Confusion Matrix & Sigmoid Numericals (End-Sem Must-Know!)

`End_Sem_Syllabus.txt` explicitly warns: *"Practice questions on calculation of accuracy, recall, precision and f1 score."*

### Worked Example (Question Bank Q28–Q30 Pattern)
Suppose: `TP = 54`, `FN = 6` (Actual Positive = 60), `FP = 12`, `TN = 78` (Actual Negative = 90), Total = `150`:
* **Accuracy** = $\frac{54 + 78}{150} = \frac{132}{150} = \mathbf{0.88}$ (**88%**)
* **Precision** = $\frac{54}{54 + 12} = \frac{54}{66} \approx \mathbf{0.818}$ (**81.8%**)
* **Recall (Sensitivity)** = $\frac{54}{54 + 6} = \frac{54}{60} = \mathbf{0.90}$ (**90.0%**)
* **Specificity** = $\frac{78}{78 + 12} = \frac{78}{90} \approx \mathbf{0.867}$ (**86.7%**)
* **F1-Score** = $\frac{2 \times 0.818 \times 0.90}{0.818 + 0.90} \approx \mathbf{0.857}$ (**85.7%**)
* **Balanced Accuracy** = $\frac{0.90 + 0.867}{2} \approx \mathbf{0.883}$ (**88.3%**)
* **Which error is FN?** Predicting a defective component as good (`6` cases = **Type II Error**). In medical diagnosis / defect safety, **Recall** is prioritized because missing a real positive (FN) is dangerous.

### Worked Sigmoid Example (Question Bank Q24)
Given $z = 0.8$ and $e^{-0.8} \approx 0.45$:
$$\hat{p} = \frac{1}{1 + e^{-0.8}} = \frac{1}{1 + 0.45} = \frac{1}{1.45} \approx \mathbf{0.6897}$$
Since $0.6897 \ge 0.5$, predicted class = **`1` (Pass)**.

---

## 4. Assignments & Labs Recap (Lab-3, Assignment-4, 5, 6 Traps)

* **Lab-3 (`Lab3_Scanned_Notes.pdf` & `Lab3_Code_and_Output.pdf`):**
  * Covers Q1 (why Linear Regression isn't ideal for classification vs Logistic Regression), Q2 (`Food.csv` synthetic `np.random.uniform`), Q3 (`breast_cancer.csv` scatter plot), Q4 (`80:20` vs `60:40` train-test split), and Q5 (`SVC(kernel='linear')` support vectors + `make_pipeline(StandardScaler(), SVC(kernel='poly', degree=2/3))` vs degree-2 `LogisticRegression`).
  * **Watch out in Lab-3 screenshot Q5(ii):** The screenshot contains a small bug where `poly_svm2.predict` was accidentally copied into the `degree=3` block (`poly_svm3` was trained, `poly_svm2` was predicted!). Always double-check variable names when comparing models!
* **Assignment-4 (`Assignment_4_Solutions.pdf` & `Ionosphere.csv`):**
  * Q1 runs `SVC(kernel='poly', degree=2)` on Breast Cancer and computes Confusion Matrix, Accuracy, Specificity, Precision, Recall, F1.
  * Q2 runs `KNeighborsClassifier(n_neighbors=5)` **without scaling** vs **with `MinMaxScaler`** (fitted ONLY on `X_train`, then `.transform(X_test)`). You'll observe scaling dramatically boosts KNN accuracy!
* **Assignment-5 (`Assignment_5_Solutions_Detailed.pdf`):**
  * Compares `DecisionTreeClassifier(max_depth=5)` vs `RandomForestClassifier(n_estimators=100, max_depth=5)` on Breast Cancer and Ionosphere, plotting `plot_tree` and `feature_importances_`.
* **Assignment-6 (`Assignment_6_KMeans_BreastCancer.pdf` & `Assignment_6_KMeans_Lab6.ipynb`):**
  * Runs `StandardScaler` (fitted on `X_train`) $\to$ Elbow Method (`kmeans.inertia_`) $\to$ `KMeans(n_clusters=2)` $\to$ `silhouette_score` & visual comparison with true Benign/Malignant labels. Notice `Lab6.ipynb` also uses `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder` for the categorical `breast-cancer.data` variant!

---

## 5. `ML-LAB` (`0L - 4P`) 8-Step Execution Blueprint

Follow this exact order in every lab practical or exam coding question:
1. **Frame the task:** Regression (`y` continuous), Classification (`y` discrete), or Clustering (no `y`).
2. **Inspect data:** `df.info()`, `df.isnull().sum()`, drop IDs (`id`, `Unnamed: 0`), check class balance (`y.value_counts()`).
3. **Split FIRST:** `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y_if_clf)`.
4. **Preprocess safely (NO Leakage!):** Fit `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` / `MinMaxScaler` **only on `X_train`** (or wrap in `Pipeline`), then `.transform(X_test)`.
   * *Remember:* Scale for **KNN, SVM, Logistic Regression, K-Means, PCA**. Trees (**Decision Tree, Random Forest**) don't need scaling.
5. **Fit baseline + target models:** Always compare simple baseline vs tuned model (e.g., DT vs RF, unscaled KNN vs scaled KNN).
6. **Evaluate with the right metrics:**
   * Regression $\to$ `MAE`, `MSE`, `RMSE`, `R²`.
   * Classification $\to$ `confusion_matrix`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score` + `classification_report`.
   * Clustering $\to$ Elbow WCSS (`kmeans.inertia_`) + `silhouette_score`.
7. **Visualize meaningfully:** Confusion matrix heatmap, Decision Tree (`plot_tree`), Feature Importances bar chart, Elbow curve, 2D cluster scatter vs true labels.
8. **Diagnose Train vs Test:** Spot underfitting (both poor) vs overfitting (train great, test poor) and state why.
