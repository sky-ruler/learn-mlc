# Study Material Inventory & Syllabus Gap Report (`CSE 3967`)

This report summarizes everything discovered in your WhatsApp dump, how it was cleaned and organized, **what was missing**, and **what goes beyond the End-Sem syllabus**.

---

## 1. Exact Duplicates Removed (Verified by SHA-256)
6 byte-for-byte duplicate files were removed while preserving every unique file:
1. `1.0-Support Vector Classifier Indepth Intuition (1).pdf` → kept `1.0-Support Vector Classifier Indepth Intuition.pdf`
2. `2.0-Support Vector Regressor Indepth Intuition (1).pdf` → kept `2.0-Support Vector Regressor Indepth Intuition.pdf`
3. `3.0-Support Vector Kernels (1).pdf` → kept `3.0-Support Vector Kernels.pdf`
4. `Assisgnment-6 (1).pdf` → kept `Assisgnment-6.pdf` (`Assignment_6_Questions.pdf`)
5. `MLC1_Sample_Questions (1).pdf` → kept `MLC1_Sample_Questions.pdf`
6. `Machine_Learning_Syllabus.pdf` → kept `Midd sem Syllabus.pdf` (`Mid_Sem_Syllabus.pdf`)

---

## 2. Cryptic WhatsApp Filenames Decoded & Organized

| Original Name | Actual Content | New Location |
| :--- | :--- | :--- |
| `Adobe Scan 15 Dec 2026.pdf` | **Mid-Semester Exam Paper (Oct 2026, 30 Marks)** | [01_Syllabi_and_Exam_Papers/Mid_Sem_Exam_Oct2026.pdf](01_Syllabi_and_Exam_Papers/Mid_Sem_Exam_Oct2026.pdf) |
| `DOC-20261207-WA0006.pdf` | **Assignment-5 Detailed Notebook Solutions** (DT & RF on Breast Cancer + Ionosphere) | [03_Assignments_and_Labs/Assignment_5_Solutions_Detailed.pdf](03_Assignments_and_Labs/Assignment_5_Solutions_Detailed.pdf) |
| `lab6.ipynb` | **Assignment-6 Lab Notebook** (K-Means on categorical `breast-cancer.data`) | [03_Assignments_and_Labs/Assignment_6_KMeans_Lab6.ipynb](03_Assignments_and_Labs/Assignment_6_KMeans_Lab6.ipynb) |
| `MLC_LAB3.pdf` | **Lab-3 Scanned Notes** (17-page scanned PDF) | [03_Assignments_and_Labs/Lab3_Scanned_Notes.pdf](03_Assignments_and_Labs/Lab3_Scanned_Notes.pdf) |
| `mlc output 3.pdf` | **Lab-3 Code & Output** (`Food.csv` synthetic generation + `breast_cancer.csv` EDA) | [03_Assignments_and_Labs/Lab3_Code_and_Output.pdf](03_Assignments_and_Labs/Lab3_Code_and_Output.pdf) |
| `Assignment-4.zip` | Contains `Assisgments-4.pdf`, `breast_cancer_data.csv`, `Ionosphere.csv` | Extracted to [03_Assignments_and_Labs/Assignment_4_Files/](03_Assignments_and_Labs/Assignment_4_Files/) |

---

## 3. Gap Analysis: What Was MISSING From Your WhatsApp Folder?

Your WhatsApp lecture PDFs were almost exclusively **post-Mid-Sem topics** (KNN, SVM, Decision Trees, Bagging/Boosting, Clustering, PCA, Anomaly Detection). For the **Mid-Sem topics** (which are explicitly **included in the End-Sem syllabus** per `End_Sem_Syllabus.txt`), your WhatsApp folder only had syllabi and unsolved questions—**no dedicated lecture PDFs or worked solutions** for:
* Classical Programming vs ML, NumPy/Pandas/Matplotlib code patterns
* Sampling Techniques & Probability Distributions (Normal vs Uniform)
* Simple/Multiple Linear Regression, Polynomial Regression, Feature Engineering, & Regression Metrics (MAE, MSE, RMSE, $R^2$)
* Bias-Variance Tradeoff, Overfitting/Underfitting, Train-Test Split (`stratify`, `random_state`), Data Leakage
* Error Debugging in Python/ML (shape errors, `model.predict(y_test)` traps)
* Logistic Regression (Sigmoid, Threshold tuning) & Confusion Matrix numericals (Accuracy, Precision, Recall, Specificity, F1, Balanced Accuracy)
* Worked solutions for **Mid-Sem Exam (Oct 2026)** and **Quiz-03 (Dec 2026)**

> **Fixed:** All of these missing concepts and worked exam/quiz walkthroughs are now documented in the root study guides (`00_Prerequisites_Refresher.md` through `07_Exam_Quiz_Assignment_Playbook.md`).

---

## 4. Extra / Advanced Material (Beyond `End_Sem_Syllabus.txt`)

Your WhatsApp dump included several advanced PDFs/notebooks in `05_Extra_and_Advanced_Topics/`. They are **valuable for interviews and deeper ML intuition**, though **not listed as End-Sem core** in `End_Sem_Syllabus.txt`:
* **Support Vector Regressor (SVR):** `05_Extra_and_Advanced_Topics/SVM_Regression/`
* **Hierarchical Clustering & DBSCAN:** `05_Extra_and_Advanced_Topics/Clustering_Advanced/`
* **PCA (Dimensionality Reduction):** `05_Extra_and_Advanced_Topics/Dimensionality_Reduction/`
* **Anomaly Detection (Isolation Forest & LOF):** `05_Extra_and_Advanced_Topics/Anomaly_Detection/`
* **Deep Boosting (AdaBoost, Gradient Boosting, XGBoost):** Stored in `04_Lecture_Notes_EndSem_Core/Ensemble_Techniques/` alongside Bagging—focus on **Bagging, Boosting concept, and Random Forest** first for End-Sem, then explore XGBoost.
* **CO6 Note (`Collaborative Filtering / Recommender Systems`):** Mentioned in the CO6 line of the Question Bank & Mid-Sem header, even though no lecture notes/questions for it appeared in the Question Bank or `End_Sem_Syllabus.txt`. Covered briefly in `06_Unsupervised_and_Advanced_Topics.md` so you aren't caught off guard.
