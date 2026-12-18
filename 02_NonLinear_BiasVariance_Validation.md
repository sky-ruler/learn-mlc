# Module 2: Non-Linear Models, Bias-Variance & Model Validation

> **Syllabus:** *Non-Linear Models and Feature Engineering, Sources of Model Error, Overfitting and Underfitting (Bias and Variance), Model Validation (Train-Test Split)*

---

## Part 1: Non-Linear Models and Feature Engineering

### Simple Intuition
Real life is rarely a straight line:
* Drug dosage helps up to a point, then becomes toxic (a curve).
* Pizza price depends on `radius²` (area), not just `radius`.
* House price depends on the *combination* of `rooms` AND `neighborhood`.

If you force a straight line onto curved data, it fails miserably. **Feature Engineering** is turning raw columns into smarter inputs so even simple algorithms can capture curved and combined patterns.

---

### Deep Dive: Polynomial Regression & Feature Engineering

#### 1. The Clever Trick Behind Polynomial Regression
Suppose $y \approx 2 + 3x + 5x^2$. A straight line $\hat{y} = w_1 x + b$ cannot bend.
So we **invent a new feature**: let $z_1 = x$ and $z_2 = x^2$. Now the model is:
$$\hat{y} = w_1 z_1 + w_2 z_2 + b$$

**Mind-bending fact:** Polynomial Regression is **non-linear in the input $x$**, yet **still linear in the parameters (weights) $w_1, w_2$**! That means you can still train it with ordinary `LinearRegression`!

With multiple features ($x_1, x_2$), `PolynomialFeatures(degree=2)` creates:
$$1, \quad x_1, \quad x_2, \quad x_1^2, \quad x_1 x_2, \quad x_2^2$$
Notice the **$x_1 x_2$ interaction term**! It lets the effect of $x_1$ depend on the value of $x_2$ (e.g., `study_hours × prior_knowledge`).

> **Danger:** With $p$ features and degree $d$, the number of polynomial features explodes combinatorially: $\binom{p+d}{d}$. For 100 features and degree 3, that's **176,851 columns**—instant overfitting!

#### 2. Essential Feature Engineering Techniques
1. **Domain Ratios & Interactions:** `price_per_sqft = price / area`, `bmi = weight / height**2`, `debt_to_income = debt / income`.
2. **Log Transform (`np.log1p(x)`):** When a feature is heavily right-skewed (income, website clicks, house prices), taking `log(1 + x)` compresses extreme values into a cleaner, near-normal scale.
3. **Encoding Categories:**
   * **One-Hot Encoding (`OneHotEncoder`):** For unordered categories (`city = Delhi, Mumbai, Pune`) $\to$ binary columns `[1,0,0]`, `[0,1,0]`, `[0,0,1]`. Never encode cities as `1, 2, 3` or the model will think `Pune (3) > Mumbai (2) > Delhi (1)`! *(Also watch out for `drop='first'` in linear models to avoid exact collinearity / the dummy variable trap.)*
   * **Ordinal Encoding (`OrdinalEncoder`):** Only when order is real (`Low < Medium < High` $\to$ `0, 1, 2`).
4. **Binning / Discretization:** Turning continuous `age` into buckets (`child`, `adult`, `senior`) when threshold jumps matter more than exact years.
5. **Datetime Decomposition:** Extracting `hour_of_day`, `day_of_week`, `is_weekend` from a timestamp string (models cannot learn from raw `"2026-12-18 03:39"`).

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

# Build a degree-3 polynomial regressor cleanly
poly_model = make_pipeline(
    PolynomialFeatures(degree=3, include_bias=False),
    LinearRegression()
)
poly_model.fit(X_train, y_train)
```

---

## Part 2: Sources of Model Error, Overfitting & Underfitting (Bias and Variance)

### Simple Intuition
Imagine studying for an exam:
* **Underfitting (High Bias):** You barely studied. You memorized one shallow rule ("always pick B"). You fail the practice quiz *and* fail the real exam.
* **Overfitting (High Variance):** You memorized the exact answers to the 20 practice questions ("Question 3 is C, Question 7 starts with 'The'"). You score **100% on practice**, and **45% on the real exam** because the new questions are worded differently.
* **Just Right:** You learned the underlying concepts. You score 90% on practice and 88% on the real exam.

---

### Deep Dive: The Mathematics of Model Error

Assume the true world generates data via:
$$y = f(x) + \varepsilon$$
where $f(x)$ is the true hidden pattern and $\varepsilon$ is random measurement noise with mean $0$ and variance $\sigma^2$.

If we train an estimator $\hat{f}(x)$ on different random samples of training data, what is its expected squared prediction error at a test point $x$? It decomposes cleanly into **three exact pieces**:

$$\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\big[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\big]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Irreducible Error}}$$

Let's unpack every single term:
1. **Bias² (Error from wrong/overly simple assumptions):**
   * How far off is the *average* prediction of your model from the true curve $f(x)$?
   * Example: Fitting a straight line (`degree=1`) to a sine wave. No matter how much data you give it, a straight line can never bend to match a sine wave.
2. **Variance (Error from sensitivity to training noise):**
   * How wildly does your model change if you swap out a few training points?
   * Example: Fitting a `degree=15` polynomial to 16 points. It wiggles violently to touch every noisy dot; drop 1 dot and the curve swings somewhere completely different.
3. **Irreducible Error ($\sigma^2$):**
   * Random noise in the real world (unmeasured factors, sensor jitter). **No model can beat $\sigma^2$**—anyone claiming 0% error on noisy real-world data is overfitting or leaking test data!

### The Bias–Variance Tradeoff Curve

```
Error
  ^
  | \                                  / Test Error (U-shape)
  |  \     Underfitting               /  Overfitting
  |   \    (High Bias)               /   (High Variance)
  |    \         \                 /
  |     \         \   Sweet Spot /
  |      \         `-----------'
  |       \___________________________ Train Error (keeps dropping!)
  +-------------------------------------> Model Complexity (degree, depth, 1/k)
```

### Diagnosing & Fixing Bias vs Variance in the Lab

| Symptom | Diagnosis | How to Fix It |
| :--- | :--- | :--- |
| **High Train Error** AND **High Test Error** | **Underfitting (High Bias)** | Increase model complexity (higher polynomial degree, deeper tree, non-linear model), engineer better features, reduce regularization. *(Note: getting more rows of data does NOT fix high bias!)* |
| **Very Low Train Error** BUT **High Test Error** (big gap!) | **Overfitting (High Variance)** | Get more training data, simplify model (lower degree, shallower `max_depth`), remove noisy features, apply **Regularization** (Ridge $L_2$ / Lasso $L_1$), or use Bagging/Random Forest. |

#### Bonus Deep Dive: Regularization (Taming Variance)
Instead of chopping features blindly, **Ridge ($L_2$)** and **Lasso ($L_1$)** add a penalty for huge weights to the loss function:
* **Ridge ($L_2$):** $\text{MSE} + \lambda \sum w_j^2$ — shrinks all weights smoothly toward 0 (prevents wild oscillations).
* **Lasso ($L_1$):** $\text{MSE} + \lambda \sum |w_j|$ — pushes useless feature weights **all the way to exact `0`** (automatic feature selection!).

---

## Part 3: Model Validation (Train-Test Split & Beyond)

### Simple Intuition
Never grade a student using the exact homework problems they already memorized. Keep a **locked exam folder** (`X_test, y_test`) that the model never sees until final evaluation.

---

### Deep Dive: Splitting Strategies & Data Leakage

#### 1. Train / Validation / Test Split
Why two splits isn't enough when tuning hyperparameters (like polynomial degree or `max_depth`):
* **Training set (~60–70%):** Model learns weights ($w, b$) here.
* **Validation set (~15–20%):** *You* tune hyperparameters (`degree=2` vs `3`, `k=3` vs `7`) here.
* **Test set (~15–20%):** Touched **once at the very end** to report unbiased real-world performance. *(If you tweak hyperparameters 50 times to improve test score, you just overfit to the test set!)*

#### 2. Stratified Split (Critical for Classification!)
If 95% of emails are "Not Spam" and 5% are "Spam", a random split might put *zero* spam emails in your test set if the dataset is small!
Always pass `stratify=y` in classification:
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

#### 3. $k$-Fold Cross-Validation (Better Than a Single Split)
What if your single 20% test split happened by pure luck to contain only "easy" examples?
In **$k$-Fold CV** (usually $k=5$ or $k=10$):
1. Split the training data into $k$ equal chunks (folds).
2. Train on $k-1$ folds, validate on the remaining 1 fold.
3. Repeat $k$ times so **every** sample serves as validation once, then average the $k$ scores (and check their standard deviation!).

```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
print(f"CV R2: {scores.mean():.3f} ± {scores.std():.3f}")
```

#### 4. Data Leakage — The #1 Silent Killer in ML Labs
**Data Leakage** happens whenever information from the validation/test set sneaks into training. Your CV/test accuracy looks like `99%`, then collapses in production.

**Classic Leakage Mistakes:**
1. **Scaling/Imputing BEFORE splitting:** Calling `scaler.fit_transform(X)` on the whole dataset leaks the test set's mean and min/max into training!
   * **Fix:** Split FIRST, then `fit_transform(X_train)` and `transform(X_test)` — or better, wrap everything in `sklearn.pipeline.Pipeline`!
2. **Target Leakage:** Including a feature in $X$ that is only known *after* the outcome happens (e.g., `hospital_discharge_bill` when predicting `patient_survival_at_admission`).
3. **Duplicates across train & test:** Identical or near-identical rows appearing in both splits.

### Quick Self-Check
1. Why is `PolynomialFeatures(degree=2)` still called a "linear model" in ML theory?
2. Your model gets 99.5% training accuracy and 64% validation accuracy. Should you add more polynomial features or add regularization / more data?
3. Why must `StandardScaler().fit(...)` NEVER see `X_test`?
