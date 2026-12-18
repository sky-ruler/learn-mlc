# CSE 3967 — Complete Question Bank Full-Mark Solutions (`Q1–Q46`)

Every question from [MLC1_Question_Bank.docx](Study%20Material/01_Syllabi_and_Exam_Papers/MLC1_Question_Bank.docx) written in **simple, clear, well-structured exam language** so you both understand the concept deeply and can write complete answers that earn full marks.

---

## CO1: Foundations, Python Libraries, Visualization & Statistics (`Q1–Q7`)

### Q1. Differentiate classical programming from machine learning. Explain, with one suitable example, how a machine-learning model learns a relationship from data and uses it to make predictions.

**Comparison Between Classical Programming and Machine Learning:**

| Point of Difference | Classical Programming | Machine Learning |
| :--- | :--- | :--- |
| **Input & Output** | Takes **Rules + Data** and produces **Answers**. | Takes **Data + Known Answers (Labels)** and produces **Rules (a trained Model)**. |
| **How Logic Is Created** | A human programmer manually writes every `if/else` rule. | The computer automatically discovers patterns and mathematical relationships from historical data. |
| **Adaptability** | Hard to maintain when conditions change frequently or become very complex. | Adapts easily when retrained on fresh data. |
| **Best Suited For** | Fixed, well-defined problems (such as tax calculation or sorting numbers). | Complex, pattern-based tasks (such as spam detection, house price prediction, or disease diagnosis). |

**How an ML Model Learns and Predicts (With Example):**
Consider predicting a student's **Exam Marks ($Y$)** from their **Study Hours ($X$)**.
1. **Collecting Historical Data:** First, we gather past records containing both inputs (`study_hours`) and known outputs (`marks`).
2. **Choosing a Model & Learning Parameters:** We start with a general mathematical relationship such as $\hat{Y} = b_0 + b_1 X$. Initially, the model makes rough guesses for $b_0$ and $b_1$. It compares its predicted marks against the actual marks, calculates the error, and adjusts $b_0$ and $b_1$ so the overall prediction error becomes as small as possible.
3. **Making Predictions on New Data:** Once the best relationship is learned (for example, $\hat{Y} = 35 + 12X$), we can feed a new student's study hours (say $X = 4$) into the trained model and immediately predict their expected score ($\hat{Y} = 83$) without ever writing manual `if/else` conditions.

---

### Q2. Implement a simple rule-based Pass/Fail system and extend it using Linear Regression to predict marks from study hours.

**Explanation:**
A rule-based system checks a fixed threshold (`marks >= 40`) using an `if/else` statement. When we extend it using `LinearRegression`, the model first learns the numerical relationship between historical study hours and marks, predicts the expected score for a new student's study hours, and then passes that predicted score into the Pass/Fail rule.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

# Part 1: Simple rule-based prediction system
def predict_pass_fail(marks):
    if marks >= 40:
        return "Pass"
    else:
        return "Fail"

# Part 2: Extend using Simple Linear Regression
# Study hours must be a 2D array of shape (n_samples, 1)
study_hours = np.array([[1], [2], [3], [4], [5]])
exam_marks = np.array([25, 38, 52, 68, 82])

model = LinearRegression()
model.fit(study_hours, exam_marks)

# Predict marks for a new student who studied 3.5 hours
new_hours = np.array([[3.5]])
predicted_marks = model.predict(new_hours)[0]
result = predict_pass_fail(predicted_marks)

print(f"Predicted Marks: {predicted_marks:.2f}")
print(f"Final Result: {result}")
```

---

### Q3. Lab test marks `[42, 56, 61, 65, 68, 98]` — Mean, Median, Population Standard Deviation & Effect of Outlier

**(i) Python Statements and Calculations for Mean and Median:**
* Sorted data ($n = 6$): `42, 56, 61, 65, 68, 98`
* **Mean:**
  $$\bar{x} = \frac{42 + 56 + 61 + 65 + 68 + 98}{6} = \frac{390}{6} = \mathbf{65.0}$$
* **Median:** Since $n = 6$ is even, the median is the average of the 3rd (`61`) and 4th (`65`) values:
  $$\text{Median} = \frac{61 + 65}{2} = \frac{126}{2} = \mathbf{63.0}$$

**(ii) Population Standard Deviation:**
Using $\sigma = \sqrt{\frac{\sum (x_i - \bar{x})^2}{n}}$ with $\bar{x} = 65$:
$$\sum (x_i - 65)^2 = (-23)^2 + (-9)^2 + (-4)^2 + 0^2 + 3^2 + 33^2 = 529 + 81 + 16 + 0 + 9 + 1089 = 1724$$
$$\sigma = \sqrt{\frac{1724}{6}} = \sqrt{287.333} \approx \mathbf{16.9509}$$

```python
import numpy as np

marks = np.array([42, 56, 61, 65, 68, 98])
print("Mean:", np.mean(marks))
print("Median:", np.median(marks))
print("Population Standard Deviation:", np.std(marks, ddof=0))
```

**(iii) Effect of the High Value (`98`) and Why Median Is Better for Outliers:**
The unusually high mark `98` pulls the **mean** upward from `63.0` to `65.0` because the mean adds every single observation directly into the total sum before dividing. In contrast, the **median** only depends on the middle position(s) of the sorted data and completely ignores how extreme the highest or lowest value is. Therefore, when a dataset contains extreme values or outliers, the median gives a more honest and representative picture of a typical student's score.

---

### Q4. NumPy `scores` Array Operations

```python
import numpy as np

scores = np.array([[72, 81, 65],
                   [88, 76, 91],
                   [59, 67, 73]])

# (i) Average marks of each student (row-wise: axis=1)
student_avg = np.mean(scores, axis=1)
print("Student averages:", student_avg)   # [72.67, 85.00, 66.33]

# (ii) Average marks in each subject (column-wise: axis=0)
subject_avg = np.mean(scores, axis=0)
print("Subject averages:", subject_avg)   # [73.00, 74.67, 76.33]

# (iii) Maximum mark in the entire array
max_mark = np.max(scores)
print("Maximum mark:", max_mark)          # 91
```

---

### Q5. Pandas Conditional Filtering & Sorting on `products`

To filter with multiple conditions in Pandas, each condition must be enclosed in parentheses and joined with the `&` operator:

```python
# Filter rows meeting all three conditions
filtered_products = products[
    (products["Category"] == "Electronics") &
    (products["Price"] > 5000) &
    (products["Units_Sold"] >= 10)
]

# Sort the filtered rows by Units_Sold in descending order
sorted_products = filtered_products.sort_values(by="Units_Sold", ascending=False)
print(sorted_products)
```

---

### Q6. Choosing the Most Suitable Plot for Four Business Cases

1. **Monthly sales over one year — Line Plot (`plt.plot`):**
   Months follow a continuous chronological sequence. A line plot connects consecutive months clearly, making upward trends, seasonal dips, and growth patterns immediately visible.
2. **Contribution of different product categories to total sales — Pie Chart (`plt.pie`):**
   A pie chart divides a whole (`100%` of total sales) into proportional slices, making it ideal for showing each category's percentage share of the total. *(A bar chart is also helpful if exact category-to-category comparison is needed.)*
3. **Relationship between advertising expenditure and sales revenue — Scatter Plot (`plt.scatter`):**
   Both advertising spend and sales revenue are continuous numerical variables. Plotting them as $(x, y)$ points reveals whether they move together positively, negatively, linearly, or non-linearly, and exposes outliers.
4. **Distribution of marks obtained by students — Histogram (`plt.hist`):**
   A histogram groups continuous marks into score intervals (bins) and plots how many students fall into each bin. It shows the overall shape of performance—where most students scored (center), how spread out the marks are, whether the distribution is symmetric or skewed, and if there are multiple peaks or gaps.

---

### Q7. Correlation and Its Types

**Definition:**
Correlation is a statistical measure (most commonly the **Pearson correlation coefficient, $r$**, ranging from `-1` to `+1`) that tells us both the **strength** and the **direction** of a **linear relationship** between two numerical variables.

1. **Positive Correlation ($0 < r \le +1$):** Both variables move in the same direction—as one increases, the other also tends to increase. *Example:* Study hours and exam marks.
2. **Negative Correlation ($-1 \le r < 0$):** The variables move in opposite directions—as one increases, the other tends to decrease. *Example:* Vehicle speed vs time taken to cover a fixed distance (note: a strong negative correlation like $r = -0.9$ is still very useful for prediction!).
3. **Zero Correlation ($r \approx 0$):** There is no *linear* relationship between the two variables, meaning knowing one does not linearly predict the other. *Example:* A student's shoe size and their programming marks. *(However, $r = 0$ does not rule out a non-linear curved relationship like $y = x^2$.)*

---

## CO2: Regression, Metrics, Polynomial Models & Feature Engineering (`Q8–Q18`)

### Q8. Simple Linear Regression on Advertising ($X$) vs Sales ($Y$)

```python
import numpy as np
from sklearn.linear_model import LinearRegression

# (i) Create feature array (2D) and target array (1D), then fit the model
X = np.array([[1], [2], [3], [4]])
Y = np.array([2, 4, 5, 8])

model = LinearRegression()
model.fit(X, Y)

# (ii) Display learned coefficient (slope) and intercept
print("Coefficient (b1):", model.coef_[0])
print("Intercept (b0):", model.intercept_)
```

**(iii) Predicted Sales for $X = 5$ (given $b_0 = 0.5$ and $b_1 = 1.9$):**
Using the regression equation $\hat{Y} = b_0 + b_1 X$:
$$\hat{Y} = 0.5 + 1.9 \times 5 = 0.5 + 9.5 = \mathbf{10.0\text{ units}}$$
Therefore, when advertising expenditure is 5 thousand rupees, the predicted sales are **10 units**.

---

### Q9. Prediction and Slope Interpretation for $\hat{y} = 35 + 12x$

* **Predicted Score for $x = 5$ hours:**
  $$\hat{y} = 35 + 12(5) = 35 + 60 = \mathbf{95\text{ marks}}$$
* **Interpretation of the Slope ($12$):**
  The slope `12` tells us the rate of change in the exam score with respect to study hours. Specifically, **for every 1 additional hour a student studies, their predicted exam score increases by 12 marks** on average (while `35` is the baseline predicted score when study hours $x = 0$).

---

### Q10. Predictions and Mean Squared Error (MSE) for $\hat{y} = 3 + 2x$

**Step-by-Step Verification:**
For $X = [1, 2, 3, 4, 5]$, the predicted values $\hat{y} = 3 + 2x$ are `[5, 7, 9, 11, 13]`.
Comparing with actual $Y = [5, 8, 8, 12, 13]$:
* Errors $(y_i - \hat{y}_i) = [0,\; 1,\; -1,\; 1,\; 0]$
* Squared Errors $= [0,\; 1,\; 1,\; 1,\; 0]$
* $\text{MSE} = \frac{0 + 1 + 1 + 1 + 0}{5} = \frac{3}{5} = \mathbf{0.6}$

```python
import numpy as np

X = np.array([1, 2, 3, 4, 5])
Y = np.array([5, 8, 8, 12, 13])

y_pred = 3 + 2 * X
mse = np.mean((Y - y_pred) ** 2)

print("Predicted values:", y_pred)
print("Mean Squared Error (MSE):", mse)
```

---

### Q11. Multiple Linear Regression for House Price Prediction

In Multiple Linear Regression, the model predicts the target using several input features simultaneously: $\hat{y} = b_0 + b_1(\text{Area}) + b_2(\text{Bedrooms}) + b_3(\text{Age})$.

```python
import pandas as pd
from sklearn.linear_model import LinearRegression

# Training dataset
train_data = pd.DataFrame({
    "Area": [1000, 1400, 1800, 2200, 1600],
    "Bedrooms": [2, 3, 3, 4, 3],
    "Age": [12, 8, 5, 2, 10]
})
y_train = [42, 60, 78, 98, 66]   # Price in lakhs

model = LinearRegression()
model.fit(train_data, y_train)

# Test dataset with unseen houses
X_test = pd.DataFrame({
    "Area": [1500, 2000],
    "Bedrooms": [3, 4],
    "Age": [6, 3]
})

predicted_prices = model.predict(X_test)
print("Predicted House Prices (in lakhs):", predicted_prices)
```

---

### Q12. Calculate MAE, MSE, and RMSE (`Actual=[100,150,200,250]`, `Pred=[110,140,190,270]`)

**Intermediate Calculations:**
1. **Errors ($y_i - \hat{y}_i$):**
   `100 - 110 = -10`, `150 - 140 = 10`, `200 - 190 = 10`, `250 - 270 = -20`
2. **Absolute Errors ($|y_i - \hat{y}_i|$):** `[10, 10, 10, 20]`
   $$\text{MAE} = \frac{10 + 10 + 10 + 20}{4} = \frac{50}{4} = \mathbf{12.5}$$
3. **Squared Errors ($(y_i - \hat{y}_i)^2$):** `[100, 100, 100, 400]`
   $$\text{MSE} = \frac{100 + 100 + 100 + 400}{4} = \frac{700}{4} = \mathbf{175.0}$$
4. **RMSE:**
   $$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{175.0} \approx \mathbf{13.2288}$$

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

y_actual = np.array([100, 150, 200, 250])
y_pred = np.array([110, 140, 190, 270])

mae = mean_absolute_error(y_actual, y_pred)
mse = mean_squared_error(y_actual, y_pred)
rmse = np.sqrt(mse)

print(f"MAE = {mae}, MSE = {mse}, RMSE = {rmse:.4f}")
```

---

### Q13. House Price Metrics — MAE, RMSE, and $R^2$ (`Actual=[10,12,14,16]`, `Pred=[11,12,13,19]`)

**Step 1: Compute Residuals ($y_i - \hat{y}_i$), Absolute Errors, and Squared Errors**
* H1: $10 - 11 = -1 \implies |e_1| = 1,\; e_1^2 = 1$
* H2: $12 - 12 = 0 \implies |e_2| = 0,\; e_2^2 = 0$
* H3: $14 - 13 = +1 \implies |e_3| = 1,\; e_3^2 = 1$
* H4: $16 - 19 = -3 \implies |e_4| = 3,\; e_4^2 = 9$

**Step 2: MAE**
$$\text{MAE} = \frac{1 + 0 + 1 + 3}{4} = \frac{5}{4} = \mathbf{1.25\text{ lakh}}$$

**Step 3: RMSE**
$$\text{MSE} = \frac{1 + 0 + 1 + 9}{4} = \frac{11}{4} = 2.75 \implies \text{RMSE} = \sqrt{2.75} \approx \mathbf{1.6583\text{ lakh}}$$

**Step 4: $R^2$ Score (Coefficient of Determination)**
* Mean of actual prices: $\bar{y} = \frac{10 + 12 + 14 + 16}{4} = 13$.
* Total Sum of Squares ($\text{TSS}$):
  $$\text{TSS} = \sum (y_i - \bar{y})^2 = (10-13)^2 + (12-13)^2 + (14-13)^2 + (16-13)^2 = 9 + 1 + 1 + 9 = 20$$
* Residual Sum of Squares ($\text{RSS}$): $\text{RSS} = \sum (y_i - \hat{y}_i)^2 = 11$.
* $$R^2 = 1 - \frac{\text{RSS}}{\text{TSS}} = 1 - \frac{11}{20} = 1 - 0.55 = \mathbf{0.45}$$
Thus, the model explains **45%** of the variance in house selling prices.

---

### Q14. Residuals, MSE & Observation with Maximum Squared Error

```python
import numpy as np

y_actual = np.array([10, 20, 30, 40])
y_pred = np.array([12, 18, 35, 36])

residuals = y_actual - y_pred         # [-2, 2, -5, 4]
squared_errors = residuals ** 2       # [4, 4, 25, 16]
mse = np.mean(squared_errors)         # 12.25
max_idx = np.argmax(squared_errors)   # index 2 (3rd observation)

print("Residuals:", residuals)
print("Squared Errors:", squared_errors)
print("MSE:", mse)
print(f"Observation with max squared error: Index {max_idx} (Actual={y_actual[max_idx]}, Sq Error={squared_errors[max_idx]})")
```
The **3rd observation** (`Actual = 30`, `Predicted = 35`) contributes the maximum squared error of **`25`**, giving an overall MSE of **`12.25`**.

---

### Q15. Separate Input Features and Target & Drop Irrelevant Column

```python
# Remove an irrelevant column (such as ID) by name
df_cleaned = df.drop(columns=["Customer_ID"])

# Separate input features (X) and target variable (y)
X = df_cleaned.drop(columns=["Price"])
y = df_cleaned["Price"]
```

---

### Q16. Degree-2 Polynomial Regression Equation & How $X^2$ Captures Curves

**(i) Mathematical Equation:**
$$\hat{Y} = b_0 + b_1 X + b_2 X^2$$
where $b_0$ is the intercept and $b_1, b_2$ are learned coefficients.

**(ii) How Adding $X^2$ Captures a Curved Relationship:**
A simple linear equation $b_0 + b_1 X$ has a constant slope everywhere, so it can only draw a rigid straight line. When we create a new squared feature $X^2$, the rate at which $\hat{Y}$ changes depends on $X$ itself (the slope is $b_1 + 2 b_2 X$). This allows the line to bend smoothly upward or downward to match curved trends—such as diminishing returns in advertising—while remaining linear in the parameters $(b_0, b_1, b_2)$ so standard linear regression can still fit it easily.

---

### Q17. `PolynomialFeatures(degree=2)` on `[1, 2, 3, 4]`

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

X = np.array([[1], [2], [3], [4]])
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

print(X_poly)
```
**Resulting Matrix** (columns represent $[1,\; X,\; X^2]$):
$$\begin{bmatrix} 1 & 1 & 1 \\ 1 & 2 & 4 \\ 1 & 3 & 9 \\ 1 & 4 & 16 \end{bmatrix}$$

---

### Q18. Predict Using $Y = 3X + 2X^2 + 5$ for `X = [0.5, 2.5, 3.9]`

* For $X = 0.5$: $Y = 3(0.5) + 2(0.5)^2 + 5 = 1.5 + 0.5 + 5 = \mathbf{7.0}$
* For $X = 2.5$: $Y = 3(2.5) + 2(2.5)^2 + 5 = 7.5 + 12.5 + 5 = \mathbf{25.0}$
* For $X = 3.9$: $Y = 3(3.9) + 2(3.9)^2 + 5 = 11.7 + 30.42 + 5 = \mathbf{47.12}$

```python
import numpy as np

X = np.array([0.5, 2.5, 3.9])
X_squared = X ** 2
Y_pred = 3 * X + 2 * X_squared + 5

print("Predicted outputs:", Y_pred)   # [ 7.   25.   47.12]
```

---

## CO3: Bias-Variance, Over/Underfitting & Validation (`Q19–Q23`)

### Q19. Diagnosing Train $R^2 = 0.94$ vs Test $R^2 = 0.61$

* **Modelling Problem:** The model is suffering from **Overfitting (High Variance)**.
* **Why This Difference Occurs:** The model has become too complex for the training data—it has memorized noise and random fluctuations specific to the training records instead of learning only the true underlying pattern. Because unseen test data does not share that same noise, performance drops sharply from `0.94` to `0.61`.
* **Two Steps to Improve Generalization:**
  1. **Reduce Model Complexity / Apply Regularization:** Use a simpler model (e.g., lower polynomial degree or cap tree depth) or apply Ridge ($L_2$) / Lasso ($L_1$) regularization to penalize large weights.
  2. **Increase Training Data or Remove Irrelevant Features:** Feeding more diverse training samples helps the model ignore noise, and dropping noisy/redundant features prevents memorizing false patterns.

---

### Q20. Polynomial Degrees 2, 3 & 4 — Identifying Underfitting and Overfitting

Given Training MSE $= [0.23, 0.023, 0.0023]$ and Testing MSE $= [0.8, 0.025, 0.10]$:
* **Degree 2 (`Train = 0.23`, `Test = 0.80`) — Underfitting:** Both training and testing errors are high, showing the degree-2 curve is too simple to capture the true trend.
* **Degree 3 (`Train = 0.023`, `Test = 0.025`) — Well-Fitted / Best Model:** Training error is low and testing error is the lowest (`0.025`), meaning it generalizes best to unseen data.
* **Degree 4 (`Train = 0.0023`, `Test = 0.10`) — Overfitting:** Training error drops almost to zero, but testing error rises sharply compared to Degree 3, proving the model started memorizing training noise.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

for deg in [2, 3, 4]:
    model = make_pipeline(PolynomialFeatures(degree=deg), LinearRegression())
    model.fit(X_train, y_train)
    train_mse = mean_squared_error(y_train, model.predict(X_train))
    test_mse = mean_squared_error(y_test, model.predict(X_test))
    print(f"Degree {deg} -> Train MSE: {train_mse:.4f}, Test MSE: {test_mse:.4f}")
```

---

### Q21. Degree 1 vs Degree 5 — Complexity, Bias & Variance

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

model_deg1 = make_pipeline(PolynomialFeatures(degree=1), LinearRegression()).fit(X_train, y_train)
model_deg5 = make_pipeline(PolynomialFeatures(degree=5), LinearRegression()).fit(X_train, y_train)
```
* **Effect on Complexity, Bias, and Variance:** Increasing the degree from `1` to `5` increases **model complexity**.
  * At **Degree 1** (a straight line), the model makes strong simplifying assumptions, resulting in **High Bias** (cannot bend to fit curves $\to$ underfitting) and **Low Variance**.
  * At **Degree 5** (a highly flexible curve), **Bias decreases** because the model can bend tightly through the points, but **Variance increases**—the curve becomes overly sensitive to small fluctuations in the training set, leading to **overfitting**.

---

### Q22. Purpose of a Validation Set vs Training and Test Datasets

If we repeatedly adjust hyperparameters (such as polynomial degree or `K` in KNN) by looking at the test set score, we indirectly leak test information and overfit to the test set. Therefore, data is split into three distinct roles:
1. **Training Set (~60–70%):** Used to fit the model and learn its internal parameters (weights and intercepts).
2. **Validation Set (~15–20%):** Used during development to compare different models and tune hyperparameters (like `max_depth` or `C`) without touching the final test set.
3. **Test Set (~15–20%):** Kept strictly locked away until the final model is chosen, giving an unbiased measure of how well the model performs on completely unseen real-world data.

---

### Q23. Stratified `train_test_split` on `1,200` Records (`960` Class 0, `240` Class 1)

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
```
* **Purpose of `stratify=y`:** In this imbalanced dataset (`80%` Class 0, `20%` Class 1), `stratify=y` ensures that both the training set (`960` samples: `768` Class 0, `192` Class 1) and testing set (`240` samples: `192` Class 0, `48` Class 1) preserve the exact original class ratio.
* **Purpose of `random_state=42`:** Fixes the seed of the random number generator so the dataset is shuffled identically every time the code runs, ensuring reproducible results.

---

## CO4: Logistic Regression, SVM Intro & Confusion Matrix Metrics (`Q24–Q32`)

### Q24. Logistic Regression Sigmoid Calculation ($z = 0.8$, $e^{-0.8} \approx 0.45$)

**(i) Sigmoid Function & Why It Is Used:**
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$
Linear regression can output values below `0` or above `1`, which cannot be interpreted as probabilities. The sigmoid function smoothly maps any real-valued score $z \in (-\infty, +\infty)$ into the range $(0, 1)$, allowing us to treat the output directly as the probability of belonging to the positive class (`Pass`).

**(ii) Probability Calculation:**
$$\hat{p} = \frac{1}{1 + e^{-0.8}} = \frac{1}{1 + 0.45} = \frac{1}{1.45} \approx \mathbf{0.6897}\text{ (or }68.97\%)$$

**(iii) Class Prediction (Threshold = `0.5`):**
Since $0.6897 \ge 0.5$, the model predicts **Pass (Class 1)**.

---

### Q25. Effect of Changing Classification Threshold (`p = 0.48`)

* **Using threshold `0.5`:** Because $0.48 < 0.5$, the observation is classified as **Class 0 (Negative)**.
* **When threshold is reduced to `0.4`:** Because $0.48 \ge 0.4$, the exact same observation is now classified as **Class 1 (Positive)**. Lowering the threshold makes the classifier predict Positive more easily, which increases Recall (catches more positives) at the expense of potentially lower Precision (more false positives).

---

### Q26. Logistic Regression with Threshold `0.5` in Scikit-learn

```python
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Get predicted probability for the positive class (Class 1)
y_prob = clf.predict_proba(X_test)[:, 1]

# Convert probabilities into binary class labels using threshold 0.5
y_pred = (y_prob >= 0.5).astype(int)
print("Predicted probabilities:", y_prob[:5])
print("Predicted class labels:", y_pred[:5])
```

---

### Q27. Support Vector Machine (SVM) Principle, Margin & `SVC(kernel='linear')`

**(i) Basic Idea, Margin & Support Vectors:**
A Support Vector Machine (SVM) is a supervised algorithm that separates two classes by finding the **optimal decision boundary (hyperplane)** that maximizes the **margin**—the perpendicular distance between the hyperplane and the closest data points from each class.
* The closest training points sitting right on the edge of this margin are called **support vectors**.
* They are important because they alone anchor and define the position of the hyperplane; moving non-support points further away does not change the decision boundary at all.

**(ii) Why Maximizing Margin Improves Generalization + Python Code:**
A wider margin creates the largest possible safety buffer between classes. Even if new unseen test points contain slight noise near the boundary, they are much less likely to cross onto the wrong side, which directly reduces overfitting and improves generalization.

```python
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

svm_model = SVC(kernel="linear", random_state=42)
svm_model.fit(X_train, y_train)

y_pred = svm_model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
```

---

### Q28. Defective Component Confusion Matrix Calculations

From the table (where **Defective = Positive** and **Good = Negative**):
* `TP = 54`, `FN = 6`, `FP = 12`, `TN = 78`, Total $= 54 + 6 + 12 + 78 = 150$.

1. **Accuracy** (overall correct predictions):
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{54 + 78}{150} = \frac{132}{150} = \mathbf{0.88\text{ (88.00\%)}}$$
2. **Specificity** (True Negative Rate — proportion of Good items correctly cleared):
   $$\text{Specificity} = \frac{TN}{TN + FP} = \frac{78}{78 + 12} = \frac{78}{90} \approx \mathbf{0.8667\text{ (86.67\%)}}$$
3. **Precision** (of items flagged Defective, how many truly were Defective):
   $$\text{Precision} = \frac{TP}{TP + FP} = \frac{54}{54 + 12} = \frac{54}{66} \approx \mathbf{0.8182\text{ (81.82\%)}}$$
4. **Recall** (Sensitivity — of all truly Defective items, how many were caught):
   $$\text{Recall} = \frac{TP}{TP + FN} = \frac{54}{54 + 6} = \frac{54}{60} = \mathbf{0.90\text{ (90.00\%)}}$$

---

### Q29. Error Interpretation on Q28

* **(i) How many defective components were wrongly predicted as good?** **6** components.
* **(ii) What is this error called?** **False Negative (FN)**, also known as a **Type II Error**.
* **(iii) Precision vs Recall — Which is more important?** **Recall** is more important here. A False Negative means a faulty component slips past quality control to a customer, which can cause safety hazards, warranty claims, or product failure. A False Positive only means a good component gets re-checked, which is a much smaller cost.

---

### Q30. 100 Patients Confusion Matrix & Metrics (`40` Diseased, `60` Healthy; `TP=32`, `FP=12`)

First deduce the remaining counts:
* `TP = 32` (diseased predicted diseased) $\implies$ `FN = 40 - 32 = 8` (missed diseased patients)
* `FP = 12` (healthy predicted diseased) $\implies$ `TN = 60 - 12 = 48` (healthy predicted healthy)

**Calculations:**
* **Precision:** $\frac{32}{32 + 12} = \frac{32}{44} \approx \mathbf{0.7273}$ (**72.73%**)
* **Recall (Sensitivity):** $\frac{32}{32 + 8} = \frac{32}{40} = \mathbf{0.80}$ (**80.00%**)
* **Specificity:** $\frac{48}{48 + 12} = \frac{48}{60} = \mathbf{0.80}$ (**80.00%**)
* **F1-Score:** $\frac{2 \times 0.7273 \times 0.80}{0.7273 + 0.80} \approx \mathbf{0.7619}$ (**76.19%**)
* **Overall Accuracy:** $\frac{32 + 48}{100} = \mathbf{0.80}$ (**80.00%**)
* **Balanced Accuracy:** $\frac{\text{Recall} + \text{Specificity}}{2} = \frac{0.80 + 0.80}{2} = \mathbf{0.80}$ (**80.00%**)

```python
import numpy as np
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, accuracy_score, balanced_accuracy_score
)

# 40 diseased (1), 60 healthy (0)
y_true = np.array([1] * 40 + [0] * 60)
# 32 TP, 8 FN, 12 FP, 48 TN
y_pred = np.array([1] * 32 + [0] * 8 + [1] * 12 + [0] * 48)

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
specificity = tn / (tn + fp)
f1 = f1_score(y_true, y_pred)
acc = accuracy_score(y_true, y_pred)
bal_acc = balanced_accuracy_score(y_true, y_pred)

print("Confusion Matrix:\n", cm)
print(f"Precision={precision:.4f}, Recall={recall:.4f}, Specificity={specificity:.4f}")
print(f"F1={f1:.4f}, Accuracy={acc:.4f}, Balanced Accuracy={bal_acc:.4f}")
```

---

### Q31. Why 95% Accuracy Can Be Misleading (Accuracy Paradox) & Disease Prediction Priority

**Yes, a model with 95% accuracy can still be completely useless.**
* **Example (Imbalanced Dataset):** Suppose we screen 1,000 patients where 950 are healthy (95%) and 50 actually have a disease (5%). A trivial model that ignores all symptoms and **always predicts "Healthy"** will get 950 out of 1,000 correct—achieving **95% accuracy**—yet it detects **0 out of 50** sick patients (`Recall = 0%`).
* **Why Accuracy Alone Fails:** Accuracy treats all errors equally and gets dominated by the majority class, hiding complete failure on the minority class.
* **Precision vs Recall in Disease Prediction:** **Recall** is more important in medical screening because missing a diseased patient (`False Negative`) delays life-saving treatment, whereas a `False Positive` can simply be resolved with a follow-up test.

---

### Q32. Multiclass Confusion Matrix & Classification Report

```python
from sklearn.metrics import confusion_matrix, classification_report

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report (Class-wise Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred))
```

---

## CO5: Feature Scaling, KNN, Decision Trees, Ensembles & Random Forest (`Q33–Q44`)

### Q33. Why Feature Scaling Is Important in KNN (Age vs Annual Expenditure)

KNN classifies points by computing distances—most commonly Euclidean distance:
$$d(\mathbf{a}, \mathbf{b}) = \sqrt{(a_{\text{age}} - b_{\text{age}})^2 + (a_{\text{exp}} - b_{\text{exp}})^2}$$
Here, `Age` varies between `18` and `65` (a typical difference of `~10`, squared $= 100$), whereas `Annual Expenditure` varies between `₹1,00,000` and `₹15,00,000` (a typical difference of `~3,00,000`, squared $= 9 \times 10^{10}$). Because squared expenditure differences are hundreds of millions of times larger, **expenditure completely dominates the distance calculation** and `Age` has almost zero influence on which neighbors are chosen.
* **Suitable Scaling Technique:** **Standardization (`StandardScaler`)** or **Min-Max Scaling (`MinMaxScaler`)**.

---

### Q34. `StandardScaler` on Age & Annual Income

`StandardScaler` transforms every feature using $x' = \frac{x - \mu}{\sigma}$. After standardization, **each feature has a mean of `0` and a standard deviation of `1`**.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

data = np.array([[22, 300000],
                 [35, 650000],
                 [48, 1100000],
                 [60, 1400000]])

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

print("Standardized Values:\n", scaled_data)
print("Mean of each feature:", np.round(scaled_data.mean(axis=0), 4))  # [0., 0.]
print("Std of each feature:", np.round(scaled_data.std(axis=0), 4))    # [1., 1.]
```

---

### Q35. KNN Classification Without Scaling vs With `MinMaxScaler`

Notice that `MinMaxScaler` is **fitted only on `X_train`** and then applied to both `X_train` and `X_test` to avoid data leakage.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

# 1. KNN on original unscaled dataset
knn_raw = KNeighborsClassifier(n_neighbors=5)
knn_raw.fit(X_train, y_train)
acc_raw = accuracy_score(y_test, knn_raw.predict(X_test))

# 2. KNN after MinMaxScaler (fit on train only)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
acc_scaled = accuracy_score(y_test, knn_scaled.predict(X_test_scaled))

print(f"Test Accuracy without scaling: {acc_raw:.4f}")
print(f"Test Accuracy with MinMaxScaler: {acc_scaled:.4f}")
```
Scaling brings all features into `[0, 1]`, allowing every informative feature to contribute fairly and typically improving test accuracy noticeably.

---

### Q36. Manual + Python KNN Classification for `(3, 3.5)` with `K = 3`

Training points: $A(1,1)\to 0$, $B(2,2)\to 0$, $C(4,4)\to 1$, $D(5,5)\to 1$. Test point $Q = (3, 3.5)$.

**Step 1: Euclidean Distances from $Q(3, 3.5)$**
* $d(Q, A) = \sqrt{(3 - 1)^2 + (3.5 - 1)^2} = \sqrt{2^2 + 2.5^2} = \sqrt{4 + 6.25} = \sqrt{10.25} \approx \mathbf{3.2016}$ (Class 0)
* $d(Q, B) = \sqrt{(3 - 2)^2 + (3.5 - 2)^2} = \sqrt{1^2 + 1.5^2} = \sqrt{1 + 2.25} = \sqrt{3.25} \approx \mathbf{1.8028}$ (Class 0)
* $d(Q, C) = \sqrt{(3 - 4)^2 + (3.5 - 4)^2} = \sqrt{(-1)^2 + (-0.5)^2} = \sqrt{1 + 0.25} = \sqrt{1.25} \approx \mathbf{1.1180}$ (Class 1)
* $d(Q, D) = \sqrt{(3 - 5)^2 + (3.5 - 5)^2} = \sqrt{(-2)^2 + (-1.5)^2} = \sqrt{4 + 2.25} = \sqrt{6.25} = \mathbf{2.5000}$ (Class 1)

**Step 2: Pick $K = 3$ Nearest Neighbors & Majority Vote**
The 3 closest points are **$C$** (`1.1180`, Class `1`), **$B$** (`1.8028`, Class `0`), and **$D$** (`2.5000`, Class `1`).
Since **2 out of 3 neighbors belong to Class `1`** and only 1 belongs to Class `0`, the predicted class for $(3, 3.5)$ is **Class `1`**.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

X_train = np.array([[1, 1], [2, 2], [4, 4], [5, 5]])
y_train = np.array([0, 0, 1, 1])

knn = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
knn.fit(X_train, y_train)
print("Predicted Class:", knn.predict([[3, 3.5]])[0])   # Output: 1
```

---

### Q37. Testing Different Values of `K` (`1, 3, 5`) & Role of `K`

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

for k in [1, 3, 5]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_scaled))
    print(f"K = {k} -> Testing Accuracy: {acc:.4f}")
```
* **Optimal Value of `K`:** Given accuracies of `75%` ($K=1$), `85%` ($K=3$), and `80%` ($K=5$), the optimal value is **`K = 3`** because it achieves the highest testing accuracy (`85%`).
* **How `K` Affects Performance:**
  * **Very small `K` (e.g., `K = 1`):** The boundary follows every training sample closely, making it overly sensitive to noisy outliers (**Overfitting / High Variance**).
  * **Very large `K`:** The model averages over a large neighborhood including points from other classes, overly smoothing the decision boundary (**Underfitting / High Bias**). `K = 3` strikes the right balance.

---

### Q38. Decision Tree Overfitting (`100%` Train vs `78%` Test) & Pre-Pruning Hyperparameters

* **Why This Happens:** An unrestricted Decision Tree keeps splitting until every leaf node contains pure training samples (sometimes just 1 data point). As a result, it memorizes specific noise and quirks in the training data (`100%` training accuracy) that fail to generalize to unseen test samples (`78%` testing accuracy)—a classic case of **Overfitting (High Variance)**.
* **How Hyperparameters Control Complexity:**
  1. **`max_depth`:** Caps how many levels deep the tree can grow, stopping it from learning overly specific rules.
  2. **`min_samples_split`:** Requires a node to contain at least a minimum number of samples before it is allowed to split further.
  3. **`min_samples_leaf`:** Ensures every final leaf node contains at least a minimum number of samples, smoothing predictions and preventing single-point leaves.
* **Disadvantage of Too Strong Restrictions:** Setting `max_depth` too small or `min_samples_leaf` too large forces the tree to stop growing too early. It misses real patterns in the data, resulting in **Underfitting (High Bias)** where both training and testing accuracies drop.

---

### Q39. Decision Tree with `criterion='gini'` vs `criterion='entropy'`

**How Gini Impurity Chooses the Best Split:**
Gini impurity measures how mixed (impure) the classes in a node are: $\text{Gini} = 1 - \sum_{c=1}^{K} p_c^2$. A pure node has $\text{Gini} = 0$. At each node, the tree checks all features and split thresholds, computes the **weighted average Gini impurity** of the resulting child nodes, and chooses the feature/threshold that produces the **greatest reduction in Gini impurity** (lowest weighted child Gini).

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

dt_gini = DecisionTreeClassifier(criterion="gini", random_state=42).fit(X_train, y_train)
dt_entropy = DecisionTreeClassifier(criterion="entropy", random_state=42).fit(X_train, y_train)

print("Gini Test Accuracy:", accuracy_score(y_test, dt_gini.predict(X_test)))
print("Entropy Test Accuracy:", accuracy_score(y_test, dt_entropy.predict(X_test)))
```

---

### Q40. Gini Impurity Numerical (`10` Samples: `6+ / 4-` $\to$ `Child 1: 4+/1-`, `Child 2: 2+/3-`)

Using $\text{Gini} = 1 - (p_+^2 + p_-^2)$:
* **Parent Node (`6+`, `4-`, total `10`):**
  $$\text{Gini}_{\text{parent}} = 1 - \left[\left(\frac{6}{10}\right)^2 + \left(\frac{4}{10}\right)^2\right] = 1 - (0.36 + 0.16) = \mathbf{0.48}$$
* **Child 1 (`4+`, `1-`, total `5`):**
  $$\text{Gini}_1 = 1 - \left[\left(\frac{4}{5}\right)^2 + \left(\frac{1}{5}\right)^2\right] = 1 - (0.64 + 0.04) = \mathbf{0.32}$$
* **Child 2 (`2+`, `3-`, total `5`):**
  $$\text{Gini}_2 = 1 - \left[\left(\frac{2}{5}\right)^2 + \left(\frac{3}{5}\right)^2\right] = 1 - (0.16 + 0.36) = \mathbf{0.48}$$
* **Weighted Gini Impurity After Splitting:**
  $$\text{Gini}_{\text{weighted}} = \frac{5}{10}(0.32) + \frac{5}{10}(0.48) = 0.16 + 0.24 = \mathbf{0.40}$$
  *(Because weighted Gini dropped from `0.48` to `0.40`, this split yields an impurity reduction of `0.08`.)*

```python
def gini_impurity(pos, neg):
    total = pos + neg
    return 1.0 - ((pos / total) ** 2 + (neg / total) ** 2)

g_parent = gini_impurity(6, 4)
g_child1 = gini_impurity(4, 1)
g_child2 = gini_impurity(2, 3)
g_weighted = (5 / 10) * g_child1 + (5 / 10) * g_child2

print(f"Parent Gini: {g_parent:.2f}")
print(f"Child 1 Gini: {g_child1:.2f}, Child 2 Gini: {g_child2:.2f}")
print(f"Weighted Gini after split: {g_weighted:.2f}")
```

---

### Q41. What Is Ensemble Learning and Why Does It Improve Performance?

**Ensemble Learning** is a machine learning technique that trains and combines **multiple individual models** (often called base learners) to solve a single problem, rather than relying on just one model.
* **Why It Improves Predictions:** Just as consulting a panel of independent experts produces a more reliable decision than asking one person, combining multiple models allows individual errors and random mistakes to cancel each other out. Depending on the strategy (**Bagging** or **Boosting**), ensembles significantly reduce **variance** (overfitting) or **bias** (underfitting), leading to much stronger accuracy and stability on unseen data.

---

### Q42. Bagging and Random Forest Mechanics

* **(i) Bootstrap Aggregating (Bagging) in Random Forest:**
  Bagging creates multiple different training subsets by randomly sampling rows from the original dataset **with replacement** (bootstrap samples). Random Forest trains a separate, independent Decision Tree in parallel on each bootstrap sample.
* **(ii) How Random Forest Makes a Classification Prediction:**
  When a new test sample arrives, it is passed down every tree in the forest. Each tree predicts a class label (casts one vote), and the Random Forest outputs the class receiving the **majority vote** across all trees.
* **(iii) Why Random Forest Generalizes Better Than a Single Deep Tree:**
  A single deep Decision Tree has **high variance**—even small changes in training data can alter its top splits and cause overfitting. Random Forest combines **bootstrap sampling** with **random feature subsampling** (`max_features='sqrt'`) at every split, making the trees diverse and decorrelated. Averaging their predictions dramatically reduces variance and prevents overfitting.

---

### Q43. `RandomForestClassifier(n_estimators=100)` with 80:20 Stratified Split

```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
```

---

### Q44. Comparing `n_estimators = 10` (`98%/84%`) vs `n_estimators = 100` (`100%/90%`)

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

for n in [10, 100]:
    rf = RandomForestClassifier(n_estimators=n, random_state=42)
    rf.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, rf.predict(X_train))
    te_acc = accuracy_score(y_test, rf.predict(X_test))
    print(f"Trees={n} -> Train Acc={tr_acc:.4f}, Test Acc={te_acc:.4f}")
```
* **Comparison & Role of `n_estimators`:** With only `10` trees, the ensemble still suffers from noticeable variance (`98%` train vs `84%` test, a 14% drop). Increasing `n_estimators` to `100` averages predictions over ten times more decorrelated trees, stabilizing the decision boundary and **boosting testing accuracy from `84%` to `90%`** without overfitting. Generally, adding more trees reduces ensemble variance until accuracy plateaus.

---

## CO6: Unsupervised Learning & K-Means Clustering (`Q45–Q46`)

### Q45. Grouping Students Using K-Means Clustering

* **Why This Is Unsupervised Learning:** We only have descriptive student features (`attendance percentage`, `assignment score`, `library visits`) and **no predefined target labels** (such as "High Performer" or "At Risk"). Therefore, the algorithm must explore the feature space and discover natural student groupings on its own.
* **K-Means Clustering & Assignment:** K-Means is an unsupervised algorithm that partitions $n$ observations into $K$ distinct clusters. After placing $K$ initial cluster centers (**centroids**), it measures the **Euclidean distance** from each student to every centroid and assigns each student to the **closest centroid**, then iteratively updates centroids to the cluster mean until assignments stabilize.

---

### Q46. Centroid Definition & Manual K-Means Calculation

**(i) What Is a Centroid & How Is It Calculated?**
A **centroid** is the geometric center (representative point) of a cluster. It is calculated by taking the **component-wise arithmetic mean** of all data points currently assigned to that cluster:
$$\boldsymbol{\mu}_k = \left( \frac{1}{|C_k|}\sum_{\mathbf{x}_i \in C_k} x_{i1},\; \frac{1}{|C_k|}\sum_{\mathbf{x}_i \in C_k} x_{i2},\; \dots \right)$$

**(ii) Manual Assignment & Update Step:**
Given points $P_1(1, 2)$, $P_2(2, 3)$, $P_3(8, 7)$, $P_4(9, 8)$ and initial centroids $C_1 = (1, 2)$, $C_2 = (8, 7)$:

1. **Euclidean Distance Calculations** using $d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$:
   * **$P_1(1, 2)$:**
     $d(P_1, C_1) = \sqrt{(1-1)^2 + (2-2)^2} = \mathbf{0.00}$
     $d(P_1, C_2) = \sqrt{(1-8)^2 + (2-7)^2} = \sqrt{49 + 25} = \sqrt{74} \approx 8.60$
     $\implies$ Nearest centroid is **$C_1$**.
   * **$P_2(2, 3)$:**
     $d(P_2, C_1) = \sqrt{(2-1)^2 + (3-2)^2} = \sqrt{1 + 1} = \sqrt{2} \approx \mathbf{1.41}$
     $d(P_2, C_2) = \sqrt{(2-8)^2 + (3-7)^2} = \sqrt{36 + 16} = \sqrt{52} \approx 7.21$
     $\implies$ Nearest centroid is **$C_1$**.
   * **$P_3(8, 7)$:**
     $d(P_3, C_1) = \sqrt{(8-1)^2 + (7-2)^2} = \sqrt{74} \approx 8.60$
     $d(P_3, C_2) = \sqrt{(8-8)^2 + (7-7)^2} = \mathbf{0.00}$
     $\implies$ Nearest centroid is **$C_2$**.
   * **$P_4(9, 8)$:**
     $d(P_4, C_1) = \sqrt{(9-1)^2 + (8-2)^2} = \sqrt{64 + 36} = \sqrt{100} = 10.00$
     $d(P_4, C_2) = \sqrt{(9-8)^2 + (8-7)^2} = \sqrt{1 + 1} = \sqrt{2} \approx \mathbf{1.41}$
     $\implies$ Nearest centroid is **$C_2$**.

2. **Cluster Assignments:**
   * Cluster 1: $\{P_1(1, 2),\; P_2(2, 3)\}$
   * Cluster 2: $\{P_3(8, 7),\; P_4(9, 8)\}$

3. **Updated Centroids:**
   * **New $C_1$:** $\left(\frac{1 + 2}{2},\; \frac{2 + 3}{2}\right) = \mathbf{(1.5,\; 2.5)}$
   * **New $C_2$:** $\left(\frac{8 + 9}{2},\; \frac{7 + 8}{2}\right) = \mathbf{(8.5,\; 7.5)}$
