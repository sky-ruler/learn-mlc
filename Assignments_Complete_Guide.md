# CSE 3967 — Complete Assignments & Lab Guide (`Lab 3` & `Assignments 4–6`)

Every hands-on assignment and home assignment from [Study Material/03_Assignments_and_Labs/](Study%20Material/03_Assignments_and_Labs/) explained clearly—what the code does, the exact verified metrics, and **how to write the analytical conclusion** in exams/viva.

---

## Lab 3: Synthetic Data, Splits, Poly SVM vs Logistic Regression

*(Sources: [Lab3_Scanned_Notes.pdf](Study%20Material/03_Assignments_and_Labs/Lab3_Scanned_Notes.pdf), [Lab3_Code_and_Output.pdf](Study%20Material/03_Assignments_and_Labs/Lab3_Code_and_Output.pdf))*

### What Lab 3 Tests
1. **Q1 (Theory):** Linear Regression can classify via thresholding ($\ge 0.5$), **but is bad for classification** because outputs are unbounded ($<0$ or $>1$) and sensitive to outliers; Logistic Regression with Sigmoid is preferred.
2. **Q2 (`Food.csv`):** Generate 200 Healthy (`Calorie ~ U(0,30)`, `Sugar ~ U(0,50)`, `label=0`) and 200 Junk (`Calorie ~ U(50,200)`, `Sugar ~ U(80,200)`, `label=1`) using `np.random.seed(42)` + scatter plot.
3. **Q3 (`breast_cancer.csv` EDA):** Inspect `df.shape[0]` (`569` samples), feature count, and scatter `radius_mean` vs `texture_mean`.
4. **Q4 (`80:20` vs `60:40` Split):**
   * On `Food.csv` (cleanly separated): both `80:20` and `60:40` hit `100%` train/test accuracy.
   * On `breast_cancer.csv`: `80:20` gives `99.12%` train / `96.49%` test; `60:40` gives `98.24%` train / `98.25%` test.
5. **Q5 (Linear SVC Support Vectors + Poly SVM vs Logistic Regression):**
   * `SVC(kernel='linear', C=1)` on scaled `Food.csv` hits `1.0` accuracy with `n_support_ = [3, 3]`.
   * Comparing `make_pipeline(StandardScaler(), SVC(kernel='poly', degree=2/3))` vs `make_pipeline(PolynomialFeatures(degree=2), StandardScaler(), LogisticRegression(max_iter=5000))`.
   * **Bug Warning in Lab-3 Screenshot Q5(ii):** The screenshot mistakenly calls `poly_svm2.predict` inside the `degree=3` section (`poly_svm3` was trained, `poly_svm2` was predicted!). Make sure you call `poly_svm3.predict(...)`!

---

## Assignment 4: SVM (Poly Kernel) & KNN (Unscaled vs MinMax Scaling)

*(Sources: [Assignment_4_Files/](Study%20Material/03_Assignments_and_Labs/Assignment_4_Files/Assignment-4/), [Assignment_4_Solutions.pdf](Study%20Material/03_Assignments_and_Labs/Assignment_4_Solutions.pdf))*

### Task 1: `SVC(kernel='poly', degree=2)` on `breast_cancer_data.csv`
* **Setup:** Drop `id` & `Unnamed: 32`; map `diagnosis`: `B -> 0` (Negative), `M -> 1` (Positive). `80:20` split (`random_state=42`).
* **Verified Results (`114` test samples = `71` Benign, `43` Malignant):**
  * **`TN = 71, FP = 0, FN = 6, TP = 37`**
  * **Overall Accuracy:** `0.9474` (**94.74%**)
  * **Specificity (`TN / (TN + FP)`):** `1.0000` (**100.00%**) — zero Benign tumors falsely flagged!
  * **Malignant (`1`) Precision = `1.0000`, Recall = `0.8605`, F1 = `0.9250`.**
* **Exam Analysis:** Benign has `100%` recall (`0` false positives), while Malignant has `86.05%` recall (`6` malignant tumors missed = `FN`). In cancer detection, `6` False Negatives are clinically dangerous—scaling features (`StandardScaler` / `MinMaxScaler`) before SVM typically improves sensitivity even further.

### Task 2: `KNN (n_neighbors=5)` Without vs With `MinMaxScaler` (`breast_cancer_data.csv`)
* **Golden Anti-Leakage Rule:**
  ```python
  scaler = MinMaxScaler()
  X_train_sc = scaler.fit_transform(X_train)  # fit ONLY on train!
  X_test_sc = scaler.transform(X_test)        # transform test using train min/max
  ```
* **Verified Results Comparison:**
  * **Part A (Unscaled KNN):** `TN=71, FP=0, FN=5, TP=38` → Overall Acc = **`95.61%`**, Malignant Recall = **`88.37%`**.
  * **Part B (Min-Max Scaled KNN):** `TN=69, FP=2, FN=2, TP=41` → Overall Acc = **`96.49%`**, Malignant Recall = **`95.35%`**, Malignant F1 = **`95.35%`**.
* **Why Scaling Helped:** Features like `area_mean` (`~200–2500`) have huge numerical ranges compared to `smoothness_mean` (`~0.05–0.16`). Without scaling, Euclidean distance ignores small-range shape features; `MinMaxScaler` maps every feature equally into `[0, 1]`, cutting Malignant False Negatives from **5 down to 2**!

### Home Assignment 4: `KNN (n_neighbors=5)` on `Ionosphere.csv` (`351` rows, `34` features)
* **Setup:** Strip column whitespace, `Class`: `b -> 0`, `g -> 1`, `80:20` split (`random_state=42`).
* **Verified Results:**
  * **Without Scaling:** Accuracy = **`0.7746`**, Precision = `0.7944`, Recall = `0.7746`, F1 = `0.7560`.
  * **With Min-Max Scaling:** Accuracy = **`0.8028`**, Precision = `0.8175`, Recall = `0.8028`, F1 = `0.7905`.
* **Takeaway:** Scaling consistently improves distance-based KNN across every metric (`+2.82%` accuracy, `+3.45%` F1).

---

## Assignment 5: Decision Tree vs Random Forest (`Breast Cancer` & `Ionosphere`)

*(Sources: [Assignment_5_Questions.pdf](Study%20Material/03_Assignments_and_Labs/Assignment_5_Questions.pdf), [Assignment_5_Solutions_Detailed.pdf](Study%20Material/03_Assignments_and_Labs/Assignment_5_Solutions_Detailed.pdf))*

### Task 1 & 2: `DecisionTreeClassifier(max_depth=5)` vs `RandomForestClassifier(n_estimators=100, max_depth=5)` on `Breast Cancer`
* **Note:** No feature scaling is needed for Decision Trees or Random Forests!
* **Verified Results (`114` test samples):**
  * **Decision Tree:** `TP=40, TN=68, FP=3, FN=3` → Accuracy = **`94.74%`**.
    * Top feature (`feature_importances_`): **`mean concave points` (`0.7037`)** dominates almost `70%` of the tree!
  * **Random Forest (`100` trees):** `TP=40, TN=70, FP=1, FN=3` → Accuracy = **`96.49%`**.
    * `FP` drops from `3` to `1`; Benign Recall jumps `95.77% → 98.59%`, Malignant Precision jumps `93.02% → 97.56%`.
    * Feature importance is **distributed smoothly** across correlated size/shape features (`worst area: 0.1547`, `worst concave points: 0.1530`, `mean concave points: 0.1053`), making it far more stable!

### Home Assignment 5: DT vs RF on `Ionosphere.csv` (`71` test samples, `g=1`, `b=0`)
* **Verified Results:**
  * **Decision Tree:** `TP=42, TN=20, FP=8, FN=1` → Acc = **`87.32%`**, Prec = `0.8400`, Rec = `0.9767`, F1 = `0.9032`. Used only **`8` of `34`** features (`V5: 0.496`, `V27: 0.306`).
  * **Random Forest:** `TP=42, TN=24, FP=4, FN=1` → Acc = **`92.96%`**, Prec = `0.9130`, Rec = `0.9767`, F1 = `0.9438`. Used **`33` of `34`** features evenly.
* **Key Exam Conclusion:** Averaging `100` trees trained on **bootstrap samples** with **random feature subsets** reduces the high variance of a single tree—cutting false positives in half (`8 → 4`) and raising accuracy by `+5.64%` (trade-off: lower interpretability than a single `plot_tree` diagram).

---

## Assignment 6: K-Means Clustering (`Breast Cancer`)

*(Sources: [Assignment_6_Questions.pdf](Study%20Material/03_Assignments_and_Labs/Assignment_6_Questions.pdf), [Assignment_6_KMeans_BreastCancer.pdf](Study%20Material/03_Assignments_and_Labs/Assignment_6_KMeans_BreastCancer.pdf), [Assignment_6_KMeans_Lab6.ipynb](Study%20Material/03_Assignments_and_Labs/Assignment_6_KMeans_Lab6.ipynb))*

### Step-by-Step Pipeline
1. **Load & Split:** Separate `X` and `y` (never pass `y` to K-Means!), split `80:20` (`random_state=42`).
2. **Scale Safely:** `StandardScaler()` → `.fit_transform(X_train)` and `.transform(X_test)`. *(In `Lab6.ipynb` with categorical UCI `breast-cancer.data`, replace `'?'` with `np.nan`, then `SimpleImputer(strategy='most_frequent')` $\to$ `OneHotEncoder` $\to$ `StandardScaler`.)*
3. **Elbow Method (`K=1..10`):** Store `kmeans.inertia_` (WCSS) for each $K$ and pick the elbow bend (`K = 2`).
4. **Fit & Visualize:** `KMeans(n_clusters=2, random_state=42)` → plot 2D cluster scatter (with `kmeans.cluster_centers_` marked) alongside bar/pie cluster counts and actual Benign/Malignant scatter.

### Exam Comparison Analysis (Clusters vs Actual Classes)
* **Similarities:** Even without seeing labels `y`, K-Means with `K = 2` naturally recovers groups matching the Benign vs Malignant divide (**~90.11% train / 93.86% test agreement** after majority-mapping arbitrary cluster IDs; Adjusted Rand Index `0.6406`).
* **Differences:** K-Means draws a linear equidistant boundary assuming spherical clusters, whereas real tumors overlap near the border—and cluster IDs (`0`/`1`) are arbitrary (must be mapped to class names for comparison). Unsupervised clustering captures broad structure, though supervised classifiers still outperform it.
