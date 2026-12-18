# Module 0: Prerequisites Refresher

> **Syllabus:** *Python, NumPy, Matplotlib, Pandas, Statistics and Probability*

Before building ML models, you need to manipulate tables of numbers, plot relationships, and reason about uncertainty. Here is what actually matters for ML—without fluff.

---

## 1. Python for ML (What You Actually Use)

### Simple Intuition
ML code is mostly **data plumbing** (loading, cleaning, splitting) followed by **5 lines of model fitting**. You do not need advanced software patterns, but you must be fluent with lists, dictionaries, functions, list comprehensions, and unpacking.

### Key Patterns Used Everywhere in ML Labs
```python
# 1. List comprehension: transform features or filter columns quickly
numeric_cols = [col for col in df.columns if df[col].dtype != "object"]

# 2. Dictionary mapping: clean/encode categories or store model scores
results = {}
results["knn_acc"] = 0.87

# 3. Tuple unpacking: train_test_split returns 4 arrays
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

---

## 2. NumPy — Fast Math on Arrays

### Simple Intuition
Python lists are slow because every item is a separate boxed object in memory. A **NumPy `ndarray`** packs numbers side-by-side in memory so your CPU can multiply thousands of numbers in one shot (**vectorization**).

### Deep Dive: Shapes, Axes, and Broadcasting
1. **Shape matters more than anything else.**
   * `X` (features matrix) almost always has shape `(n_samples, n_features)` — rows are examples (e.g., houses), columns are attributes (e.g., area, bedrooms).
   * `y` (target vector) usually has shape `(n_samples,)` (1D).
   * A single row `X[0]` has shape `(n_features,)`. Many `scikit-learn` models crash if you pass a 1D array when they expect 2D—use `.reshape(-1, 1)` to turn `(n,)` into `(n, 1)`.
2. **Axis convention:**
   * `axis=0` collapses **down rows** (gives you one value per column, e.g., column means).
   * `axis=1` collapses **across columns** (gives you one value per row, e.g., row sums).
3. **Broadcasting:** NumPy automatically stretches smaller arrays to match larger ones when dimensions align from the right.
   * Example: `X - X.mean(axis=0)` subtracts each column's mean from every row in that column without writing a loop.
4. **Dot product (`@` or `np.dot`):**
   * The core operation of Linear Regression, Logistic Regression, and Neural Networks: $\hat{y} = X w + b$.

```python
import numpy as np

X = np.array([[1000, 2],
              [1500, 3],
              [2000, 4]])  # shape: (3, 2)

col_means = X.mean(axis=0)          # [1500., 3.] -> shape (2,)
centered = X - col_means            # broadcasting across all 3 rows!

weights = np.array([0.1, 10.0])     # shape: (2,)
predictions = X @ weights + 50      # shape: (3,)
```

---

## 3. Pandas — Tabular Data (`DataFrame`)

### Simple Intuition
Think of a Pandas `DataFrame` as an **in-memory Excel sheet on steroids** where every column has a name and a data type.

### Deep Dive: Essential Lab Operations
* **Inspecting data first (never skip in ML-LAB):**
  * `df.head()`, `df.info()` (shows nulls and dtypes), `df.describe()` (mean, std, min, quartiles, max — spot outliers & different feature scales immediately!).
* **`loc` vs `iloc`:**
  * `df.loc[rows, cols]` uses **labels** (column names / index labels).
  * `df.iloc[row_idx, col_idx]` uses **integer positions** (like NumPy slicing).
* **Handling missing data (`NaN`):**
  * Most ML algorithms crash on `NaN`. You either drop (`df.dropna()`) or impute (`SimpleImputer` inside a pipeline so you don't leak test statistics).
* **Separating `X` and `y`, Conditional Filtering & Sorting:**
  ```python
  X = df.drop(columns=["target"])
  y = df["target"]

  # Conditional filtering + sorting (classic exam question!)
  filtered = df[
      (df["Category"] == "Electronics") & (df["Price"] > 5000) & (df["Units_Sold"] >= 10)
  ].sort_values(by="Units_Sold", ascending=False)
  ```

---

## 4. Matplotlib — Seeing Before Modeling

### Simple Intuition
Numbers lie (look up *Anscombe's Quartet*: 4 wildly different datasets with identical means, variances, and correlations). **Plotting reveals linearity, outliers, clusters, and class imbalance in seconds.**

### Which Plot for Which Question?
| Question | Plot Type | Code |
| :--- | :--- | :--- |
| How is one numeric feature distributed? | Histogram | `plt.hist(df["age"], bins=20)` |
| Are there outliers? | Boxplot | `plt.boxplot(df["income"])` |
| Does feature $x$ relate to target $y$? | Scatter plot | `plt.scatter(df["area"], df["price"], alpha=0.6)` |
| Trend over time (e.g., Jan–Jun usage)? | Line plot | `plt.plot(months, values, marker="o")` |
| Compare discrete categories (with bar labels)? | Bar chart | `bars = plt.bar(cats, vals)` + `plt.bar_label(bars)` |
| Percentage share of total revenue? | Pie chart | `plt.pie(revenues, labels=products, autopct="%1.1f%%")` |
| How well did regression fit? | Residuals / Predicted vs Actual | `plt.scatter(y_test, y_pred)` |
| Is a model overfitting over epochs/depth? | Learning / Validation Curve | `plt.plot(depths, train_acc); plt.plot(depths, val_acc)` |

> **Exam Tip (Subplots):** To plot two charts side-by-side (`1×2` grid), use `fig, axes = plt.subplots(1, 2, figsize=(10, 4))` and call `axes[0].scatter(...)` and `axes[1].scatter(...)`.

---

## 5. Statistics, Probability Distributions & Sampling

### A. Descriptive Statistics (Center & Spread)
* **Mean ($\mu$ or $\bar{x}$):** Average. Sensitive to extreme outliers (one billionaire skews mean income).
* **Median:** Middle value when sorted. Robust to outliers.
* **Mode:** Most frequent value (used for categorical imputation via `SimpleImputer(strategy="most_frequent")`).
* **Variance ($\sigma^2$) & Standard Deviation ($\sigma$):**
  $$\sigma^2 = \frac{1}{N} \sum_{i=1}^N (x_i - \mu)^2, \qquad \sigma = \sqrt{\sigma^2}$$
  Variance is squared units; standard deviation is in the **original units** of $x$.
  * *Why ML cares:* Feature scaling divides by $\sigma$; regression error (MSE) is essentially variance of residuals.
* **Interquartile Range (IQR = $Q_3 - Q_1$):** Spread of the middle 50%. Used by `RobustScaler` and outlier detection ($< Q_1 - 1.5\cdot\text{IQR}$ or $> Q_3 + 1.5\cdot\text{IQR}$).

### B. Probability Distributions (Normal vs Uniform)
* **Normal (Gaussian) Distribution $\mathcal{N}(\mu, \sigma^2)$:** Bell-shaped curve clustered symmetrically around the mean ($\approx 68\%$ within $\pm 1\sigma$, $\approx 95\%$ within $\pm 2\sigma$). Most natural measurements (heights, exam scores, noise) follow this.
  ```python
  np.random.seed(42)  # guarantees identical random numbers every run!
  norm_samples = np.random.normal(loc=50, scale=10, size=50)  # mean=50, std=10
  ```
* **Uniform Distribution $\mathcal{U}(a, b)$:** Flat distribution where **every value between $a$ and $b$ is equally likely** (e.g., rolling a fair die, synthetic data ranges).
  ```python
  unif_samples = np.random.uniform(low=0, high=100, size=50)
  ```
  * *Classic Mid-Sem Question:* `[10, 12, 14, 15, 15, 15, 16, 18, 20]` clusters around `15` $\to$ **approximately Normal**. `[2, 4, 6, 8, 10, 12, 14, 16, 18]` steps evenly with constant spacing $\to$ **Uniform**.

### C. Sampling Techniques
1. **Simple Random Sampling:** Every record has an equal chance (`df.sample(n=100, random_state=42)`). Fails when minority classes are small.
2. **Stratified Sampling:** Split into groups (strata, e.g., Benign vs Malignant) and sample proportionally from each (`train_test_split(..., stratify=y)`).
3. **Systematic Sampling:** Pick every $k$-th item after a random start.
4. **Cluster Sampling:** Divide population into natural clusters (e.g., schools), randomly select whole clusters.

### B. Relationships Between Two Variables
* **Covariance:** Do $X$ and $Y$ move together? Depends on units (hard to compare meters vs dollars).
* **Pearson Correlation ($r \in [-1, +1]$):** Standardized covariance:
  $$r = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$$
  * $r \approx +1$: strong positive linear relationship.
  * $r \approx -1$: strong negative linear relationship.
  * $r \approx 0$: **no *linear* relationship** (careful! $y = x^2$ centered at 0 has $r = 0$ even though $y$ is 100% determined by $x$!).

### C. Probability Basics
* **Random Variable & Distribution:** A variable whose outcome is uncertain, paired with how likely each value is (e.g., Normal/Gaussian bell curve $\mathcal{N}(\mu, \sigma^2)$).
* **Conditional Probability $P(A \mid B)$:** Probability of $A$ *given* that $B$ already happened.
  * *ML connection:* Classification models literally estimate $P(y = 1 \mid X)$ — the probability of a label given the input features!
* **Bayes' Theorem:**
  $$P(A \mid B) = \frac{P(B \mid A) \, P(A)}{P(B)}$$
  * *Example (Why Confusion Matrix Precision matters):* If a disease affects only 1% of people ($P(\text{disease}) = 0.01$) and a test is 99% accurate, a positive test only means ~50% chance you actually have the disease because false positives from the healthy 99% match the true positives from the sick 1%!

---

## 6. Error Debugging in Python & ML (Mid-Sem Unit 7)

In `0L - 4P` labs and exams, four bugs show up repeatedly:

| Bug / Error | Why It Happens | Exact Fix |
| :--- | :--- | :--- |
| `ValueError: Expected 2D array, got 1D array instead` | Selected a single column as a Series `X = df["area"]` (shape `(n,)`) instead of a 2D matrix | Use double brackets `X = df[["area"]]` or `X.reshape(-1, 1)` so shape is `(n, 1)`. |
| `y_pred = model.predict(y_test)` *(Mid-Sem Q4a!)* | Passed **true labels `y_test`** (1D) instead of **test features `X_test`** (2D) to `predict()` | Always pass `X_test`: `y_pred = model.predict(X_test)`. |
| `ValueError: Input X contains NaN` | Forgot to handle missing values before calling `.fit()` | Inspect `df.isnull().sum()` and drop or `SimpleImputer` (inside a `Pipeline`). |
| `ValueError: could not convert string to float` | Passed raw text/categorical columns (`'Electronics'`) directly to `LinearRegression`/`KMeans` | Drop IDs/strings or encode them with `OneHotEncoder` / `OrdinalEncoder`. |

---

## Quick Self-Check
1. What is the difference between `axis=0` and `axis=1` in NumPy/Pandas?
2. If Pearson correlation $r = 0$ between `x` and `y`, does that guarantee `x` is useless for predicting `y`? Why or why not?
3. Why does `X = df["area"]` crash `LinearRegression().fit(X, y)` while `X = df[["area"]]` works?
