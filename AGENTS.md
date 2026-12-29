---
description: Simple, student-friendly Python and ML Lab coding style matching Sushmoy Nandi's practice repositories.
---

# Workspace Rules — CSE 4155: Introduction to Machine Learning Lab

These rules apply automatically across this repository and all its subdirectories on any device.

## Core Goal
When solving lab questions, assignments, or exam practice problems for **Sushmoy Nandi**, always write **simple, clean, easy-to-read, exam-friendly Python and Machine Learning code** that matches the exact way he learned and practiced.

- **Never over-engineer:** Avoid unnecessary OOP classes, clever one-liners, deeply nested comprehensions, custom frameworks, or production boilerplate unless the question explicitly asks for them.
- **Clarity first:** A student should be able to read, trace, remember, and rewrite the code easily in a timed lab exam.

---

## Reference Learning Repositories (Style Sources)
Sushmoy learned Python and ML from these repositories (and the solved notebooks already inside this repo):

1. **Python, NumPy, Pandas, Matplotlib, Seaborn:**
   https://github.com/Sushmoy-Nandi/AI-Programming-With-Python
2. **EDA, Feature Engineering, Manual Linear Regression & ML Pipelines:**
   https://github.com/Sushmoy-Nandi/Machine-Learning-From-Scratch
3. **Full ML Algorithms (Linear/Logistic, Ridge/Lasso, SVM, Naive Bayes, KNN, Decision Tree, Random Forest, Boosting, PCA, K-Means, Hierarchical, DBSCAN):**
   https://github.com/Sushmoy-Nandi/Complete-Data-Science-Machine-Learning-DL-NLP-Bootcamp
4. **Solved Examples in This Course Repo:**
   https://github.com/Sushmoy-Nandi/CSE-4155-Introduction-to-Machine-Learning-Lab
   (Local folders when cloned: `Section-1-Basic-Python/`, `Section-2-Pandas-Numpy-Matplotlib/`, and `Section-3-ML-Models-and-Evaluation/`.)

Follow the patterns documented below directly. Only inspect the external GitHub repositories if a new topic or algorithm arises that isn't covered here.

---

## 1. Basic Python Style
- Use straightforward `if / elif / else`, `for` / `while` loops, simple functions (`def ...`), and standard built-ins (`sum`, `len`, `max`, `min`, `sorted`, `set`).
- Use clear, descriptive variable names (`marks`, `numbers`, `student`, `fact`, `avg`, `normalized`).
- For questions that take user input: set a clean sample value so the notebook executes non-interactively, and include the `input(...)` line right above it as a comment (e.g., `# marks = int(input("Enter marks: "))`).
- Add short, plain comments explaining key steps.

## 2. NumPy, Pandas & Matplotlib Style
- Standard imports:
  ```python
  import numpy as np
  import pandas as pd
  import matplotlib.pyplot as plt
  import seaborn as sns
  ```
- **Standard EDA steps:** `df.head()`, `df.tail()`, `df.shape`, `df.info()`, `df.dtypes`, `df.isnull().sum()`, `df.duplicated().sum()`, `df.describe()`.
- **Data cleaning:** `df['col'] = df['col'].fillna(df['col'].mean())` (or `.median()` / `.mode()[0]`), `df.dropna(subset=[...])`, `df.drop_duplicates(inplace=True)`.
- **Grouping & sorting:** `df.groupby('col')[...].mean()`, `.transform('mean')`, `df.sort_values('col', ascending=False)`, `df.to_csv('output.csv', index=False)`.
- **Matplotlib plotting:** Prefer direct `plt` calls (`plt.figure(figsize=...)`, `plt.subplot(rows, cols, idx)`, `plt.plot`, `plt.scatter`, `plt.bar`, `plt.hist`, `plt.pie(..., autopct='%1.1f%%')`, `plt.title`, `plt.xlabel`, `plt.ylabel`, `plt.legend()`, `plt.grid(True)`, `plt.tight_layout()`, `plt.show()`).

## 3. Machine Learning Style

### Important Rule on `scikit-learn`
- **Default: Do NOT use `scikit-learn` (write from scratch with Python, NumPy, Pandas, and Matplotlib)** for core ML Lab algorithms such as Linear Regression (Gradient Descent), K-Means Clustering, KNN, train/test splitting, feature scaling (Z-score / Min-Max), confusion matrix, accuracy/precision/recall/F1, RMSE, and $R^2$.
- **Only use `scikit-learn`** when a question **explicitly** mentions `scikit-learn` or asks to build and compare multiple library classifiers/pipelines (e.g., Logistic Regression, Decision Tree, Random Forest, SVM as in Task 6).

### A. Linear Regression from Scratch (Gradient Descent — No `scikit-learn`)
Follow the exact 4-function pattern practiced in `Machine-Learning-From-Scratch`:
1. `make_prediction(X, W, b)` — computes `np.dot(X, W) + b`
2. `compute_cost(X, y, W, b)` — computes MSE divided by `2 * m`
3. `calculate_gradient(X, y, W, b)` — returns `dj_dw, dj_db`
4. `gradient_descent(X, y, w_input, b_input, max_iter, alpha)` — updates `w` and `b`, tracks `cost_memo` and `iter_list`, prints periodic progress, returns `w, b, cost_memo, iter_list`

Do train/test split (`np.random.permutation`), Z-score scaling (`(X - mean) / std` fit on train only), RMSE, and $R^2$ in pure NumPy. Always plot **Training Cost vs. Iteration** and evaluate on the test set.

### B. Step-by-Step Algorithms from Scratch (K-Means, KNN — No `scikit-learn`)
- Implement Euclidean distance (`np.sqrt(np.sum((p1 - p2) ** 2))`), K-Means iterations + centroid updates + per-iteration plots, KNN neighbor sorting + majority voting, decision boundary grids (`np.meshgrid`), confusion matrix, and classification report in pure NumPy, Pandas, and Matplotlib.

### C. Multi-Model Pipelines (Only When `scikit-learn` Is Explicitly Requested)
- Separate numerical (`num_cols = X.select_dtypes(exclude='object').columns.tolist()`) and categorical (`cat_cols = X.select_dtypes(include='object').columns.tolist()`) features.
- Drop pure ID columns (e.g., `Applicant_ID`, `CustomerID`) with a brief justification.
- Split using `train_test_split(X, y, test_size=0.2, random_state=42)` (add `stratify=y` for classification).
- Use `Pipeline` + `ColumnTransformer` with `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')`.
- **Always** call `fit_transform(X_train)` on train data and `transform(X_test)` only on test data.
- Use the clean dictionary-loop pattern practiced in the Bootcamp:
```python
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(random_state=42),
}
```
- Evaluate each model with `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`, and `ConfusionMatrixDisplay`, build a `comparison_df` DataFrame, plot confusion matrices + comparison bar chart, and answer all theory questions using the actual metrics.

---

## 4. Notebook Organization & Verification Rules
- Organize new work cleanly by section/task folder (e.g., `Section-X-.../` or `Task-X-.../`).
- Keep each section/task self-contained with its CSV files in a local `datasets/` subfolder so relative paths like `'datasets/file.csv'` always work from that notebook's directory.
- Structure notebooks with clear Markdown headings (`# Question 1`, `## Step 1: ...`) and one focused step per code cell.
- **Always execute** every created or modified notebook (`python -m jupyter nbconvert --to notebook --execute --inplace <notebook.ipynb>`) and verify **0 errors** and saved outputs/plots before finishing.

## 5. Communication
- The user may write in English, Bangla, or Banglish — understand naturally and reply concisely and clearly.
- If the user asks for Bangla or Banglish explanations, explain step by step in simple Bangla/Banglish.
