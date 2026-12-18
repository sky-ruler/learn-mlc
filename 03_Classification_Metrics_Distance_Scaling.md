# Module 3: Classification, Confusion Matrix, Distance Models & Feature Scaling

> **Syllabus:** *Classification Problems, Digging Deeper into Classifier Accuracy: The Confusion Matrix, Distance-Based ML Algorithms, Feature Scaling*

---

## Part 1: Classification Problems

### Simple Intuition
* **Regression** predicts *"how much?"* (a number: `72.5 kg`).
* **Classification** predicts *"which bucket?"* (a discrete category: `Spam` vs `Not Spam`, or `Cat` / `Dog` / `Bird`).

### Deep Dive: Why Linear Regression Fails for Classification — Enter Logistic Regression
Suppose we want to predict `y ∈ {0, 1}` (e.g., Pass = `1`, Fail = `0`) from `study_hours`.
If we fit a straight line $\hat{y} = wx + b$:
1. It predicts numbers like `1.7` or `-0.4` — impossible as probabilities!
2. One extreme outlier (a student who studied 50 hours) tilts the entire line and wrecks the 0.5 cutoff!

**Solution — Logistic Regression:**
Compute the linear score $z = \mathbf{w}^T \mathbf{x} + b$, then squash $z$ through the **Sigmoid function** so it ALWAYS lands strictly between `0` and `1`:
$$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

* When $z = 0$: $\hat{p} = 0.5$ (the **decision boundary**!).
* When $z \gg 0$: $\hat{p} \to 1$.
* When $z \ll 0$: $\hat{p} \to 0$.
* Default prediction rule: predict `1` if $\hat{p} \ge 0.5$, else `0` (and you can **tune that threshold**!).

#### Loss Function: Log-Loss (Binary Cross-Entropy)
If you plug Sigmoid into MSE, the loss surface becomes bumpy (non-convex), trapping Gradient Descent. Instead, Logistic Regression minimizes **Log-Loss**:
$$\mathcal{L} = -\frac{1}{n}\sum_{i=1}^n \Big[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \Big]$$
* If true $y=1$ and you confidently predict $\hat{p}=0.01$, $-\log(0.01) \approx 4.6$ — huge penalty!
* Multi-class generalization: **Softmax Regression** outputs probabilities across $K$ classes summing to `1.0`.

---

## Part 2: Digging Deeper into Classifier Accuracy — The Confusion Matrix

### Simple Intuition: The Accuracy Paradox
Suppose you build a fraud detector where **99.9% of transactions are legitimate** and **0.1% are fraud**.
A "dumb" model that ignores all features and **always predicts `Not Fraud`** achieves **99.9% accuracy** — yet catches **0%** of fraud!
Accuracy treats every mistake as equal. In the real world, mistakes have very different costs.

---

### Deep Dive: Anatomy of the Confusion Matrix

For a binary classifier (`Positive = 1`, `Negative = 0`):

| | **Predicted: Negative (0)** | **Predicted: Positive (1)** |
| :--- | :---: | :---: |
| **Actual: Negative (0)** | **TN** (True Negative) | **FP** (False Positive — *Type I Error / False Alarm*) |
| **Actual: Positive (1)** | **FN** (False Negative — *Type II Error / Missed Catch*) | **TP** (True Positive) |

From these four counts, we derive the metrics that actually tell the truth:

1. **Accuracy** — Overall fraction correct *(misleading on imbalanced data)*:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

2. **Precision** — *"Of everything I flagged Positive, how many were actually Positive?"*
   $$\text{Precision} = \frac{TP}{TP + FP}$$
   * **Care most about Precision when False Positives are expensive:**
     * Spam filter (marking a job offer as spam = FP!).
     * YouTube Kids safe-content filter.

3. **Recall (Sensitivity / True Positive Rate)** — *"Of all actual Positives out there, how many did I catch?"*
   $$\text{Recall} = \frac{TP}{TP + FN}$$
   * **Care most about Recall when False Negatives are catastrophic:**
     * Cancer screening (missing a sick patient = FN!).
     * Fraud / Intrusion detection.

4. **Specificity (True Negative Rate)** — *"Of all actual Negatives, how many did I correctly clear?"*
   $$\text{Specificity} = \frac{TN}{TN + FP}$$
   * **Balanced Accuracy** = $\frac{\text{Recall (Sensitivity)} + \text{Specificity}}{2}$ *(tested in Question Bank Q30! Crucial when classes are imbalanced).*

5. **F1-Score** — Harmonic mean of Precision and Recall:
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
   * *Why **harmonic** mean instead of regular average?* If Precision = `1.0` and Recall = `0.02`, regular average is `0.51` (looks okay), while Harmonic $F_1$ is `0.039` (exposes the failure!). $F_1$ is high **only when both Precision and Recall are high**.

5. **The Precision–Recall Tradeoff & Threshold Tuning:**
   Lowering the probability threshold (say from `0.5` to `0.2`) catches more Positives (**Recall goes UP**), at the cost of more false alarms (**Precision goes DOWN**).

6. **ROC Curve & AUC-ROC:**
   Plots **True Positive Rate (Recall)** vs **False Positive Rate ($\frac{FP}{FP+TN}$)** across *all* thresholds from `1.0` down to `0.0`.
   * **AUC = 0.5:** Random coin flip.
   * **AUC = 1.0:** Perfect ranking (every positive scored higher than every negative).
   * *Pro tip:* On severely imbalanced datasets, **Precision-Recall AUC** is often even more informative than ROC-AUC.

```python
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))  # prints Precision, Recall, F1 per class
y_probs = model.predict_proba(X_test)[:, 1]
print("ROC-AUC:", roc_auc_score(y_test, y_probs))
```

---

## Part 3: Distance-Based ML Algorithms ($k$-Nearest Neighbors)

### Simple Intuition
*"Tell me who your 5 closest neighbors are, and I'll tell you who you are."*
To classify a new house or patient, **$k$-NN** looks up the **$k$ most similar training points** and takes a majority vote (for classification) or average (for regression).

---

### Deep Dive: Mechanics, Distances & The Curse of Dimensionality

1. **Lazy Learning (Instance-Based):**
   * `fit(X_train, y_train)` does almost **zero math**—it just stores the training dataset in memory!
   * All the work happens at **`predict` time**, computing distances to training points ($O(n \cdot p)$ per query unless indexed with KD-Trees/Ball-Trees).

2. **Distance Metrics (Minkowski Family):**
   For two vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^p$:
   * **Euclidean Distance ($L_2$, $q=2$):** Straight-line "crow flies" distance:
     $$d_2(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{j=1}^p (a_j - b_j)^2}$$
   * **Manhattan Distance ($L_1$, $q=1$):** City-block grid distance (better in high dimensions or with axis-aligned outliers):
     $$d_1(\mathbf{a}, \mathbf{b}) = \sum_{j=1}^p |a_j - b_j|$$
   * **Cosine Distance ($1 - \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}$):** Measures **angle**, ignoring magnitude (gold standard for text/TF-IDF embeddings).

3. **Choosing $k$ (Bias–Variance in $k$-NN):**
   * **$k = 1$:** Jagged decision boundaries; memorizes every noisy point (**High Variance / Overfitting**, 100% train accuracy!).
   * **Very large $k$ (e.g., $k = n$):** Predicts the global majority class everywhere (**High Bias / Underfitting**).
   * **Rule of thumb:** Tune odd $k$ (to avoid binary ties) via Cross-Validation (e.g., $k \in \{3, 5, 7, 9, 11\}$).

4. **The Curse of Dimensionality:**
   In 2D, neighbors are genuinely close. In 500 dimensions, volume explodes exponentially so **every point is far away from every other point**, and the distance to the nearest neighbor approaches the distance to the farthest neighbor! $k$-NN degrades sharply with lots of noisy/irrelevant features.

5. **k-NN Variants & Speedups (from `2.0-Variants Of KNN.pdf`):**
   * **Brute Force (`algorithm='brute'`):** Checks distance to every point ($O(n \cdot p)$ per query).
   * **KD-Tree (`algorithm='kd_tree'`):** Splits space along axis-aligned medians like a binary tree—fast for low dimensions ($p < 20$), degrades in high dimensions.
   * **Ball-Tree (`algorithm='ball_tree'`):** Groups points into nested hyperspheres—handles higher dimensions better than KD-Tree.
   * **Distance-Weighted k-NN (`weights='distance'`):** Closer neighbors get a bigger vote ($1/d$) than farther neighbors, helping break ties and resist noisy distant neighbors.
   * **k-NN Regression:** Instead of majority vote, predicts the **mean** (or weighted mean) of the $k$ nearest neighbors' $y$ values.

### Worked k-NN Numerical (Quiz-03 Q2 Style)
Training points: $P_1(2,3)\to A$, $P_2(3,4)\to A$, $P_3(6,7)\to B$, $P_4(7,8)\to B$. Classify query $Q=(4,5)$ with $K=3$:
* $d(Q, P_1) = \sqrt{(4-2)^2 + (5-3)^2} = \sqrt{8} \approx 2.83$ (Class A)
* $d(Q, P_2) = \sqrt{(4-3)^2 + (5-4)^2} = \sqrt{2} \approx 1.41$ (Class A)
* $d(Q, P_3) = \sqrt{(4-6)^2 + (5-7)^2} = \sqrt{8} \approx 2.83$ (Class B)
* $d(Q, P_4) = \sqrt{(4-7)^2 + (5-8)^2} = \sqrt{18} \approx 4.24$ (Class B)
* **3 Nearest Neighbors:** $P_2 (A)$, $P_1 (A)$, $P_3 (B)$ $\implies$ **2 votes for A, 1 vote for B $\implies$ Predicted Class = A**!

---

## Part 4: Feature Scaling

### Simple Intuition
Suppose you predict `loan_approval` with $k$-NN using two features:
* `age`: ranges from `20` to `70` (difference between two people $\approx 10$).
* `annual_salary`: ranges from `300,000` to `2,500,000` (difference $\approx 500,000$).

Look at Euclidean distance:
$$d = \sqrt{(10)^2 + (500{,}000)^2} \approx 500{,}000.0001$$
**`age` was completely erased**—not because salary is more important, only because it was measured in Rupees/Dollars instead of Lakhs!

---

### Deep Dive: Scaling Methods & Which Models Need Them

| Scaler | Formula | Output Range / Properties | When to Use |
| :--- | :--- | :--- | :--- |
| **StandardScaler** (Z-score) | $x' = \frac{x - \mu}{\sigma}$ | Mean `0`, Std `1` (unbounded) | Default choice for Logistic Regression, SVM, PCA, $k$-NN, Neural Nets |
| **MinMaxScaler** (Normalization) | $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$ | Strictly `[0, 1]` | When bounded inputs are needed (image pixels, some Neural Nets); **sensitive to outliers!** |
| **RobustScaler** | $x' = \frac{x - \text{median}}{\text{IQR}}$ | Centered at median `0` | When dataset has **heavy outliers** that would wreck mean/std or min/max |

#### Which Algorithms Require Scaling?
* **YES (Distance or Gradient sensitive):** $k$-NN, $k$-Means, SVM, PCA, Logistic Regression / Linear Regression with Gradient Descent or Ridge/Lasso regularization, Neural Networks.
* **NO (Scale-invariant):** Decision Trees, Random Forests, XGBoost / Gradient Boosted Trees (because splits like `salary > 500000` vs `salary_in_lakhs > 5` produce the exact same split!).

#### The Golden Rule in Code (`Pipeline` prevents Leakage!)
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Safe: scaler fits ONLY on training folds inside CV or fit()
knn_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
knn_pipe.fit(X_train, y_train)
y_pred = knn_pipe.predict(X_test)
```

### Quick Self-Check
1. A medical test has 98% accuracy on a disease present in 2% of patients. Is it automatically a good model? Which metric should you inspect first?
2. Why does `k=1` in $k$-NN always get 100% training accuracy (assuming no duplicate $X$ with conflicting $y$)?
3. Does `RandomForestClassifier` change its predictions if you multiply one feature by `1000`? Why or why not?
