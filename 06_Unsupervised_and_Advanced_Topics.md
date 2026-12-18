# Module 6: Unsupervised Learning (K-Means) & Advanced Topics

> **End-Sem Core:** *K-Means Clustering (Centroids, WCSS/Elbow, Silhouette)* | **CO6 Ref:** *Collaborative Filtering*
> **Extra / Advanced (from WhatsApp `05_Extra_and_Advanced_Topics/`):** *Hierarchical Clustering, DBSCAN, PCA, Isolation Forest, Local Outlier Factor*

---

## Part 1: K-Means Clustering (End-Sem Core)

### Simple Intuition
In Supervised Learning, you have labels (`Benign` / `Malignant`).
In **Unsupervised Learning**, there are **no labels $y$**—only raw features $X$ (e.g., student attendance, assignment scores, library visits). **Clustering** automatically groups similar points together so points inside a cluster are alike, and points in different clusters are distinct.

### Deep Dive: How K-Means Works Step-by-Step

1. Choose $K$ (number of clusters) and place $K$ initial **centroids** (**`K-Means++` Initialization** spreads initial centroids far apart to avoid the **Random Initialization Trap**, where bad random starts trap K-Means in suboptimal clusters).
2. **Assignment Step:** Compute Euclidean distance from every point $\mathbf{x}_i$ to every centroid $\boldsymbol{\mu}_k$, and assign $\mathbf{x}_i$ to the nearest centroid.
3. **Update Step:** Recompute each centroid $\boldsymbol{\mu}_k$ as the **mean** of all points currently in cluster $k$:
   $$\boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}_i \in C_k} \mathbf{x}_i$$
4. Repeat Steps 2–3 until assignments stop changing (minimizing **Inertia / WCSS** — Within-Cluster Sum of Squares):
   $$\text{WCSS} = \sum_{k=1}^K \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$$

> **Mandatory Rule:** Because K-Means uses Euclidean distance, **you MUST scale features (`StandardScaler`) first**, fitted only on training data (`Assignment-6`!).

#### Choosing Optimal $K$
1. **The Elbow Method:** Plot WCSS (Inertia) for $K = 1, 2, \dots, 10$. WCSS always drops as $K$ increases; pick the "elbow" where the drop bends sharply and flattens out.
2. **Silhouette Score (`5.0-Silhoutee Clustering.pdf`):** For each point $i$:
   $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, +1]$$
   where $a(i)$ = average distance to points in *same* cluster (cohesion), and $b(i)$ = average distance to points in *nearest neighboring* cluster (separation).
   * Near `+1`: well-clustered!
   * Near `0`: sitting on the boundary between two clusters.
   * Negative `< 0`: likely assigned to the wrong cluster!

#### Worked K-Means Numerical (Question Bank Q46!)
Points: $P_1(1,2)$, $P_2(2,3)$, $P_3(8,7)$, $P_4(9,8)$. Initial centroids: $C_1=(1,2)$, $C_2=(8,7)$.
1. **Distances & Assignments:**
   * $P_1(1,2)$: $d(C_1)=0$, $d(C_2)=\sqrt{49+25}\approx 8.60 \implies \mathbf{C_1}$
   * $P_2(2,3)$: $d(C_1)=\sqrt{1+1}\approx 1.41$, $d(C_2)=\sqrt{36+16}\approx 7.21 \implies \mathbf{C_1}$
   * $P_3(8,7)$: $d(C_1)\approx 8.60$, $d(C_2)=0 \implies \mathbf{C_2}$
   * $P_4(9,8)$: $d(C_1)=\sqrt{64+36}=10$, $d(C_2)=\sqrt{1+1}\approx 1.41 \implies \mathbf{C_2}$
2. **Updated Centroids:**
   * New $C_1 = \left(\frac{1+2}{2}, \frac{2+3}{2}\right) = \mathbf{(1.5,\; 2.5)}$
   * New $C_2 = \left(\frac{8+9}{2}, \frac{7+8}{2}\right) = \mathbf{(8.5,\; 7.5)}$

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)

kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
labels = kmeans.fit_predict(X_train_sc)
print("WCSS (Inertia):", kmeans.inertia_)
print("Silhouette:", silhouette_score(X_train_sc, labels))
```

---

## Part 2: CO6 Header Note — Collaborative Filtering (Recommender Systems)
*(Note: Mentioned in the CO6 description of your Question Bank/Mid-Sem header, though not in `End_Sem_Syllabus.txt`)*

* **What it is:** Recommending items (movies, songs, products) to a user based on **patterns across many users' ratings/interactions**, without needing item descriptions.
* **Two Main Flavors:**
  1. **User-Based Collaborative Filtering:** *"Find users with similar taste to Alice (cosine/Pearson similarity on ratings) and recommend what they liked that Alice hasn't seen."*
  2. **Item-Based Collaborative Filtering:** *"Users who liked Item A also liked Item B."* (Often combined with Matrix Factorization / SVD to handle sparse rating matrices.)

---

## Part 3: Extra / Advanced Topics From Your WhatsApp Folder
*(Located in `Study Material/05_Extra_and_Advanced_Topics/` — **beyond `End_Sem_Syllabus.txt`**, summarized simply so you understand every notebook you collected!)*

### 1. Hierarchical Clustering (`2.0-Hierarichal Clustering.pdf`)
* **Two Approaches:** **Agglomerative** (bottom-up: every point starts as its own cluster, repeatedly merges the 2 closest clusters until 1 remains) vs **Divisive** (top-down: starts with 1 cluster and splits recursively).
* **Dendrogram Threshold Rule:** Draw the **longest vertical line** not crossed by any horizontal merge line, and cut across it to choose optimal $K$.
* **Linkage criteria:** Single (min distance), Complete (max distance), Average, **Ward** (minimizes variance increase, `scikit-learn` default).

### 2. DBSCAN (`DBSCAN_Implementation.ipynb`)
* **Intuition:** *Density-Based Spatial Clustering of Applications with Noise.* Groups densely packed points together using two knobs: radius **`eps`** and minimum neighbors **`min_samples`**.
* **Why it beats K-Means on weird shapes:** Handles crescents/rings (`make_moons`) effortlessly, does **not** need $K$ upfront, and labels sparse isolated points as **noise (`-1`)**!

### 3. Principal Component Analysis — PCA (`PCA.pdf`, `PCA_Implementation.ipynb`)
* **Intuition:** Solves the **Curse of Dimensionality** by compressing $p$ correlated features down to $k < p$ uncorrelated axes (**Principal Components**) that preserve maximum **variance (spread)**.
* **Step-by-Step Math:**
  1. Standardize the dataset (`StandardScaler` is mandatory so large-scale units don't hijack PC1!).
  2. Compute the **Covariance Matrix** $\Sigma = \text{Cov}(X)$.
  3. Solve **Eigenvalue Decomposition** $A \mathbf{v} = \lambda \mathbf{v}$: eigenvectors $\mathbf{v}$ give the new orthogonal axes, and eigenvalues $\lambda$ tell how much variance each axis captures (PC1 has largest $\lambda$, PC2 next largest, etc.).
  4. Project onto the top-$k$ eigenvectors (`PCA(n_components=0.95)`).

### 4. Anomaly Detection (`1.0-Isolation Forest...`, `3.0-Local Outlier Factor...`)
* **Isolation Forest:** Builds random isolation trees with random splits. **Outliers are few and isolated far from dense clusters, so their average search path $E(h(x))$ is very short.**
  * **Anomaly Score:** $s(x, m) = 2^{-\frac{E(h(x))}{c(m)}}$, where $c(m)$ is average tree depth across $m$ points. Scores **`> 0.5`** (especially near `1.0`) indicate anomalies; near `0.5` = normal.
* **Local Outlier Factor (LOF):** Distinguishes **Local Outliers** (sparse relative to a neighboring dense cluster, missed by global thresholds) from **Global Outliers** by comparing a point's local $k$-nearest-neighbor density against its neighbors' densities.

---

## Quick Self-Check
1. Why is K-Means sensitive to feature scales, and why do we plot WCSS in the Elbow Method?
2. What does a Silhouette Score near `-0.4` mean vs `+0.8`?
3. When would **DBSCAN** succeed where **K-Means** fails?
