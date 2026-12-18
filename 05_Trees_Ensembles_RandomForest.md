# Module 5: Decision Trees, Ensemble Models & Random Forest

> **Syllabus:** *End-Sem Core: Decision Tree, Ensemble Technique, Random Forest*
> **WhatsApp Sources:** `04_Lecture_Notes_EndSem_Core/Decision_Trees/`, `04_Lecture_Notes_EndSem_Core/Ensemble_Techniques/`, `Assignment-5`, `QUIZ-03` (Q6–Q7), `Question Bank` (Q38–Q44)

---

## Part 1: Decision Trees

### Simple Intuition
Think of the game **20 Questions**:
* *"Is `worst_radius <= 16.8`?"* $\to$ Yes
* *"Is `worst_concave_points <= 0.14`?"* $\to$ Yes $\implies$ **Benign (0)**.

A **Decision Tree** learns a hierarchy of `if/else` questions that recursively chops the data into pure regions.

### Anatomy of a Decision Tree
* **Root Node:** Topmost question (the single feature + threshold that separates classes best).
* **Internal (Decision) Nodes:** Intermediate `if/else` split tests.
* **Branches:** Outcomes (`True` / `False`, or `<= threshold` / `> threshold`).
* **Leaf (Terminal) Nodes:** Final class label (majority class) or numeric average (in regression).

---

### Deep Dive: How the Tree Picks Splits (Gini vs Entropy & Numerical Splits)

At every node, CART tries every feature $j$ and candidate threshold $t$ (midpoints between sorted unique feature values—see `2.0-Decision Tree For Numerical Split.pdf`) and chooses the split with **maximum impurity reduction**.

#### 1. Gini Impurity (`criterion="gini"`, default)
$$\text{Gini} = 1 - \sum_{c=1}^{K} p_c^2$$
* **Pure node** (`100%` one class): $1 - 1^2 = \mathbf{0.0}$.
* **50/50 binary split:** $1 - (0.5^2 + 0.5^2) = \mathbf{0.5}$ (worst binary impurity).

#### 2. Entropy & Information Gain (`criterion="entropy"`)
$$\text{Entropy}(S) = -\sum_{c=1}^{K} p_c \log_2(p_c)$$
* **Pure node:** $\mathbf{0.0}$.
* **50/50 binary split:** $-(0.5 \log_2 0.5 + 0.5 \log_2 0.5) = \mathbf{1.0}$ bit.

**Information Gain (IG)** measures how much uncertainty disappeared after splitting parent $S$ into Left ($S_L$) and Right ($S_R$):
$$\text{IG} = \text{Entropy}(S) - \left( \frac{|S_L|}{|S|}\text{Entropy}(S_L) + \frac{|S_R|}{|S|}\text{Entropy}(S_R) \right)$$

> **Practical Note (from `1.0-Decision Tree Classifier Intuition.pdf` & `2.0-Decision Tree For Numerical Split.pdf`):**
> * **Gini vs Entropy:** Gini is faster (no $\log_2$ computation) so it's preferred for **large datasets**; Entropy is slightly more sensitive to class probability changes on **smaller datasets**.
> * **Numerical Splits:** For continuous features, the algorithm **sorts** the feature values first and tests consecutive split thresholds (e.g., `x <= 2.3`, `x <= 3.6`), choosing whichever threshold maximizes gain—which is why raw un-indexed sorting gets expensive on millions of rows.

#### 3. Worked Exam Numericals (Quiz-03 Q7 & Question Bank Q40!)
Suppose a parent node has **10 records: 6 Class A, 4 Class B**:
1. **Parent Entropy:**
   $$H = -\left(\frac{6}{10}\log_2\frac{6}{10} + \frac{4}{10}\log_2\frac{4}{10}\right) = -(0.6(-0.737) + 0.4(-1.322)) \approx \mathbf{0.971\text{ bits}}$$
2. **Parent Gini:**
   $$\text{Gini}_{\text{parent}} = 1 - (0.6^2 + 0.4^2) = 1 - (0.36 + 0.16) = \mathbf{0.48}$$
3. Suppose it splits into **Child 1 (4 pos, 1 neg; size 5)** and **Child 2 (2 pos, 3 neg; size 5)**:
   * $\text{Gini}(\text{Child 1}) = 1 - (0.8^2 + 0.2^2) = 1 - 0.68 = \mathbf{0.32}$
   * $\text{Gini}(\text{Child 2}) = 1 - (0.4^2 + 0.6^2) = 1 - 0.52 = \mathbf{0.48}$
   * **Weighted Gini after split** = $\frac{5}{10}(0.32) + \frac{5}{10}(0.48) = \mathbf{0.40}$ (reduced from `0.48` to `0.40`!).

#### 4. Controlling Overfitting (Pre-Pruning vs Post-Pruning)
Unconstrained trees (`max_depth=None`) memorize training noise (**100% train accuracy, ~78% test accuracy** — Question Bank Q38!).
* `max_depth`: Maximum tree depth (e.g., `5` in Assignment-5).
* `min_samples_split`: Minimum rows required to consider splitting a node.
* `min_samples_leaf`: Minimum rows that must end up in every leaf.
* **Trade-off if too restrictive** (e.g., `max_depth=1`): Tree becomes a stump and **underfits (High Bias)**!
* **Post-Pruning (`ccp_alpha`):** Grow a full tree first, then snip weak branches using Cost-Complexity Pruning.

> **Important Property:** Decision Trees **do NOT require Feature Scaling**, because `x <= 50000` vs `x_scaled <= 0.2` creates the exact same partition!

---

## Part 2: Ensemble Models (Bagging vs Boosting)

### Simple Intuition: Wisdom of the Crowd
One deep tree has **High Variance** (sensitive to training quirks). One shallow tree (a depth-1 stump) has **High Bias** (too simple). **Ensemble Learning** combines many base models to beat any single model!

### Deep Dive: Bagging vs Boosting (Exam Favorite Comparison)

| Dimension | **Bagging** (*Bootstrap Aggregating*) | **Boosting** |
| :--- | :--- | :--- |
| **How trees are trained** | **In parallel** (independently) | **Sequentially** (one after another) |
| **Training data per tree** | Random **bootstrap samples** (sampling *with replacement*, ~63.2% unique rows) | Full dataset, where each new tree focuses on **previous trees' errors** |
| **Base learners** | Deep, complex trees (low bias, high variance) | Shallow weak learners / stumps (high bias, low variance) |
| **Primary error reduced** | **Variance** (prevents overfitting) | **Bias** (drives down training & test error) |
| **Prediction aggregation** | Majority vote (classification) / Average (regression) | Weighted sum of all sequential learners |
| **Examples** | Bagged Trees, **Random Forest** | **AdaBoost**, **Gradient Boosting**, **XGBoost** |

### How the Boosting Variants Work (From Your WhatsApp Lecture PDFs)
1. **AdaBoost (`2.0-Adaboost...`):**
   * Trains depth-1 **decision stumps** sequentially on sample weights $w_i$ (initially $1/n$).
   * Computes **Stump Performance (vote weight):** $\alpha_t = \frac{1}{2}\ln\left(\frac{1 - \text{TE}}{\text{TE}}\right)$ where $\text{TE}$ is total error on misclassified samples.
   * **Updates weights:** Misclassified points get boosted ($w_i \cdot e^{+\alpha_t}$), correctly classified points shrink ($w_i \cdot e^{-\alpha_t}$), normalized and resampled via probability bins so the next stump focuses on hard cases!
2. **Gradient Boosting (`3.0-Gradient Boosting...`):**
   * Starts with a constant base prediction (mean $y$ for regression, log-odds for classification).
   * Each new tree is trained directly on the **pseudo-residuals** $R_1 = y - \hat{y}_{\text{prev}}$, updating predictions via a learning rate $\eta$: $\hat{y}_{\text{new}} = \hat{y}_{\text{prev}} + \eta \cdot \hat{R}$.
3. **XGBoost (`4.0`/`5.0-Xgboost...`):**
   * "Extreme Gradient Boosting" — computes **Similarity Weight** for each node:
     $$\text{SW}_{\text{clf}} = \frac{(\sum \text{Residuals})^2}{\sum P_r(1 - P_r) + \lambda}, \qquad \text{SW}_{\text{reg}} = \frac{(\sum \text{Residuals})^2}{N_{\text{residuals}} + \lambda}$$
   * Chooses splits maximizing $\text{Gain} = \text{SW}_{\text{left}} + \text{SW}_{\text{right}} - \text{SW}_{\text{root}}$, with regularization $\lambda$ shrinking leaf weights to prevent overfitting.

---

## Part 3: Random Forest Classifier

### Simple Intuition
Plain Bagging gives every tree all $p$ features—so if one feature is super strong, almost every tree puts it at the root, making all trees look similar (correlated).
**Random Forest** = **Bagging + Random Feature Subsampling at every split**!

### Deep Dive: Why Random Forest Generalizes So Well
1. **Bootstrap Sampling (Row Randomness):** Each tree sees a different random bootstrap dataset (~36.8% of rows are left out—called **Out-of-Bag / OOB** samples, usable as a free built-in validation check via `oob_score=True`).
2. **Feature Subsampling (Column Randomness):** At *each* split, the tree picks the best split from only a random subset of features (`max_features="sqrt"` $\approx \sqrt{p}$ for classification). This **decorrelates the trees**, making their averaged vote dramatically lower variance!
3. **Role of `n_estimators` (Question Bank Q44):** Increasing trees from `10` to `100` stabilizes predictions and improves test accuracy without causing overfitting (though beyond a plateau, compute grows for diminishing gains).

### Lab Code Blueprint (`Assignment-5` Pattern)
```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

dt = DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=42)
dt.fit(X_train, y_train)

rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)

print("DT Test Acc:", accuracy_score(y_test, dt.predict(X_test)))
print("RF Test Acc:", accuracy_score(y_test, rf.predict(X_test)))
```

---

## Quick Self-Check
1. A parent node has 6 positive and 4 negative examples. Compute its **Gini impurity** (`0.48`) and **Entropy** (`~0.971`).
2. Why does a single deep Decision Tree often score 100% on training data and drop sharply on test data, and how do `max_depth` and `min_samples_leaf` fix it?
3. What is the extra ingredient that separates **Random Forest** from ordinary **Bagging** of decision trees?
