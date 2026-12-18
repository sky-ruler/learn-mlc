# Module 1: The AIML Revolution & Prediction Using Regression

> **Syllabus:** *AIML Revolution, Prediction Problems Using Regression*

---

## Part 1: The AIML Revolution

### Simple Intuition
In **traditional programming**, a human sits down, figures out all the rules, writes `if/else` logic, feeds in data, and gets answers.
In **Machine Learning (ML)**, you flip the arrow: you feed in **Data + Historical Answers**, and the computer *discovers the rules (model)* itself.

```
Traditional:   Rules + Data   ──▶  Program  ──▶  Answers
Machine Learn: Data + Answers ──▶  ML Algo  ──▶  Rules (Model) ──▶ Predict on New Data
```

### Deep Dive: AI vs ML vs Deep Learning
These three terms are nested Russian dolls, not synonyms:
1. **Artificial Intelligence (AI):** Any technique that enables computers to mimic human intelligence (includes old-school chess heuristics, rule-based expert systems, search algorithms, and ML).
2. **Machine Learning (ML):** A subset of AI where systems improve performance on a task from **experience (data)** without being explicitly programmed with hard-coded rules.
3. **Deep Learning (DL):** A subset of ML using multi-layered Artificial Neural Networks that automatically learn hierarchical representations (e.g., pixels $\to$ edges $\to$ shapes $\to$ faces).

### The Three Major Learning Paradigms
| Paradigm | Data Format | Goal | Example |
| :--- | :--- | :--- | :--- |
| **Supervised Learning** | Inputs $X$ + Known Labels $y$ | Learn mapping $f(X) \to y$ | Predicting house price; spam detection |
| **Unsupervised Learning** | Inputs $X$ only (no $y$) | Discover hidden structure or groupings | Customer segmentation; PCA compression |
| **Reinforcement Learning** | Agent, Environment, Rewards | Learn sequence of actions maximizing total reward | Game AI, robotics |

### Why Did the Revolution Happen Now? (Not in the 1980s)
Most core ML algorithms (Linear Regression, Decision Trees, Backpropagation) are decades old. Three things converged in the last 15–20 years:
1. **Data Explosion:** Smartphones, sensors, web logs, and digitized records generated massive labeled datasets.
2. **Compute (GPUs/TPUs):** Parallel matrix math became thousands of times faster and cheaper.
3. **Open-Source Ecosystem:** Libraries like `scikit-learn`, `PyTorch`, and `TensorFlow` turned research papers into 5 lines of Python.

---

## Part 2: Prediction Problems Using Regression

### Simple Intuition
**Regression** means predicting a **continuous number** (not a category):
* House price (`$345,000`)
* Tomorrow's temperature (`28.4°C`)
* Delivery time (`42 minutes`)

Imagine plotting house area ($x$) vs price ($y$) as dots on a graph. **Linear Regression** tries to draw the single straight line through those dots that comes as close as possible to all of them on average.

---

### Deep Dive: How Linear Regression Works

#### 1. The Hypothesis (Model Equation)
* **Simple Linear Regression** (1 feature $x$):
  $$\hat{y} = w x + b$$
  * $w$: **weight / slope** (how much $\hat{y}$ changes when $x$ increases by 1 unit).
  * $b$: **bias / intercept** (predicted value when $x = 0$).
* **Multiple Linear Regression** ($p$ features $x_1, x_2, \dots, x_p$):
  $$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b = \mathbf{w}^T \mathbf{x} + b$$

> **Crucial insight:** Each weight $w_j$ measures the effect of feature $x_j$ **holding all other features constant**.

#### 2. Measuring "How Wrong" the Line Is — Residuals & Loss Function
For any data point $i$, the **residual (error)** is:
$$e_i = y_i - \hat{y}_i$$

Why don't we just minimize the sum of raw errors $\sum (y_i - \hat{y}_i)$? Because positive errors (`+10`) and negative errors (`-10`) cancel out to `0`!
Instead, we square the errors (**Mean Squared Error / MSE**):
$$\text{MSE}(w, b) = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

**Why squared error instead of absolute error (`|y - ŷ|`)?**
1. Squaring penalizes big mistakes heavily (`10` error becomes `100`).
2. $(y - \hat{y})^2$ is smooth and differentiable everywhere (calculus loves parabolas!).
3. Under Gaussian noise assumptions, minimizing MSE equals **Maximum Likelihood Estimation (MLE)**.

#### 3. How Does the Computer Find the Best $(w, b)$?
There are two ways:

**Method A — Closed-Form Solution (Normal Equation / OLS):**
Using calculus, set the derivative of MSE with respect to weights $\mathbf{w}$ to zero:
$$\mathbf{w}^* = (X^T X)^{-1} X^T \mathbf{y}$$
* **Pros:** Exact global minimum in one shot; no learning rate to tune.
* **Cons:** Inverting $X^T X$ costs $O(p^3)$ time — terrible if you have 50,000 features, and fails if features are exact duplicates (multicollinearity makes $X^T X$ non-invertible).

**Method B — Gradient Descent (Iterative Optimization):**
Start with random $(w, b)$. Compute the slope (gradient) of the loss curve, and take a small step **downhill**:
$$w \leftarrow w - \alpha \frac{\partial \text{MSE}}{\partial w}, \qquad b \leftarrow b - \alpha \frac{\partial \text{MSE}}{\partial b}$$
where $\alpha$ is the **learning rate**:
* Too small $\alpha$: takes forever to reach the bottom.
* Too large $\alpha$: overshoots the valley and explodes!
* *Good news:* Linear Regression's MSE is **convex** (shaped like a single bowl), so Gradient Descent is guaranteed to reach the global minimum if $\alpha$ is reasonable.

### Types of Regression Models (Quick Overview)
1. **Simple Linear Regression:** 1 input feature ($\hat{y} = w x + b$).
2. **Multiple Linear Regression:** $p$ input features ($\hat{y} = w_1 x_1 + \dots + w_p x_p + b$).
3. **Polynomial Regression:** Fits curves by adding $x^2, x^3, \dots$ features (covered in Module 2).
4. **Ridge ($L_2$) & Lasso ($L_1$) Regression:** Regularized linear regression to stop overfitting (Module 2).
5. **Non-Linear / Tree-Based / SVR Regression:** Decision Tree Regressor, Random Forest Regressor, XGBoost Regressor, SVR.

---

### Deep Dive: Regression Evaluation Metrics

Never judge a regression model by just one number without understanding its units:

| Metric | Formula | Units | Intuition & When to Use |
| :--- | :--- | :--- | :--- |
| **MAE** (Mean Absolute Error) | $\frac{1}{n}\sum \|y_i - \hat{y}_i\|$ | Same as $y$ (e.g., `$`) | Average absolute miss. **Robust to outliers.** |
| **MSE** (Mean Squared Error) | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | Squared $y$ (`$²`) | Penalizes large errors strongly; great as training loss, hard to read directly. |
| **RMSE** (Root MSE) | $\sqrt{\text{MSE}}$ | Same as $y$ (e.g., `$`) | Most popular readable metric; punishes big misses more than MAE. |
| **$R^2$** (Coeff. of Determination) | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Unitless | Fraction of variance in $y$ explained by your model compared to just guessing the mean $\bar{y}$. |

#### Watch Out for the $R^2$ Trap!
* $R^2 = 1.0$: Perfect predictions.
* $R^2 = 0.0$: Your model is no better than just predicting the average $\bar{y}$ every time.
* $R^2 < 0.0$: Your model is **worse** than always predicting the average!
* **Trap:** Adding *random garbage columns* to Multiple Linear Regression **always increases (or keeps equal) training $R^2$**. That's why **Adjusted $R^2$** exists (it penalizes adding useless features) and why you must always compute $R^2$ on a **test set**.

### Worked Numerical Example (Question Bank Q13 Style)
Given actual house prices $Y = [10, 12, 14, 16]$ and predictions $\hat{Y} = [11, 12, 13, 19]$:
1. **Residuals ($y_i - \hat{y}_i$):** $[-1, 0, +1, -3]$
2. **Absolute errors:** $[1, 0, 1, 3] \implies \text{MAE} = \frac{1+0+1+3}{4} = \mathbf{1.25}$
3. **Squared errors:** $[1, 0, 1, 9] \implies \text{MSE} = \frac{1+0+1+9}{4} = \mathbf{2.75} \implies \text{RMSE} = \sqrt{2.75} \approx \mathbf{1.658}$
4. **$R^2$:** Mean $\bar{y} = \frac{10+12+14+16}{4} = 13$.
   * Total Sum of Squares $\text{TSS} = \sum (y_i - \bar{y})^2 = (-3)^2 + (-1)^2 + 1^2 + 3^2 = 20$.
   * Residual Sum of Squares $\text{RSS} = \sum (y_i - \hat{y}_i)^2 = 1 + 0 + 1 + 9 = 11$.
   * $R^2 = 1 - \frac{11}{20} = \mathbf{0.45}$ (the model explains 45% of price variance).

---

### Lab Code Blueprint (`scikit-learn`)

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Suppose X has shape (n_samples, n_features), y has shape (n_samples,)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("Weights (slopes):", model.coef_)
print("Bias (intercept):", model.intercept_)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.3f}")
```

### Quick Self-Check
1. Why is MSE squared instead of taking raw $(y_i - \hat{y}_i)$?
2. If you double the learning rate $\alpha$ in Gradient Descent and the loss shoots up to infinity (`NaN`), what happened?
3. If `RMSE` is much larger than `MAE` on your test set, what does that tell you about your errors? *(Hint: outliers/a few huge errors!)*
