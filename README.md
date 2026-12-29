# CSE 4155 — Introduction to Machine Learning Lab

Complete, executed Jupyter Notebook solutions for **ML Sample Questions**, organized section-wise with self-contained datasets and plots.

## Repository Structure

### [Section 1: Basic Python Programming for Machine Learning](./Section-1-Basic-Python/)
- [Category_1_Basic_Python.ipynb](./Section-1-Basic-Python/Category_1_Basic_Python.ipynb) — 10 core Python problems (conditionals, factorial, second-largest element, palindrome, tuples, dictionaries, Min-Max normalization, mean/median/standard deviation, filtering above average).

### [Section 2: Pandas, NumPy & Matplotlib](./Section-2-Pandas-Numpy-Matplotlib/)
- [Category_2_Pandas_Numpy_Matplotlib.ipynb](./Section-2-Pandas-Numpy-Matplotlib/Category_2_Pandas_Numpy_Matplotlib.ipynb) — 4 problems covering `employees.csv` cleaning/grouping/plotting, 100x3 NumPy marks analysis & 3D reshaping, `student_data.csv` analysis, and multi-subplot company performance visualization (`company_performance.png`).

### [Section 3: Machine Learning Models & Evaluation](./Section-3-ML-Models-and-Evaluation/)
| Task | Folder | Notebook | Summary |
|---|---|---|---|
| **Task 1** | [Task-1-Linear-Regression](./Section-3-ML-Models-and-Evaluation/Task-1-Linear-Regression/) | [Category_3_Task_1_Linear_Regression.ipynb](./Section-3-ML-Models-and-Evaluation/Task-1-Linear-Regression/Category_3_Task_1_Linear_Regression.ipynb) | Multi-variable Linear Regression (Gradient Descent) on Indian Housing Prices (`Bangalore.csv`) |
| **Task 2** | [Task-2-KMeans-2D](./Section-3-ML-Models-and-Evaluation/Task-2-KMeans-2D/) | [Category_3_Task_2_KMeans_2D.ipynb](./Section-3-ML-Models-and-Evaluation/Task-2-KMeans-2D/Category_3_Task_2_KMeans_2D.ipynb) | 2D K-Means Clustering (`K = 2`, Euclidean Distance) with per-iteration cluster plots |
| **Task 3** | [Task-3-KMeans-3D](./Section-3-ML-Models-and-Evaluation/Task-3-KMeans-3D/) | [Category_3_Task_3_KMeans_3D.ipynb](./Section-3-ML-Models-and-Evaluation/Task-3-KMeans-3D/Category_3_Task_3_KMeans_3D.ipynb) | 3D K-Means Clustering (`K = 2`, Euclidean Distance) with per-iteration 3D plots |
| **Task 4** | [Task-4-KNN-2D](./Section-3-ML-Models-and-Evaluation/Task-4-KNN-2D/) | [Category_3_Task_4_KNN_2D.ipynb](./Section-3-ML-Models-and-Evaluation/Task-4-KNN-2D/Category_3_Task_4_KNN_2D.ipynb) | 2D KNN (`k = 3`, Euclidean Distance) with decision boundary, confusion matrix & report |
| **Task 5** | [Task-5-KNN-3D](./Section-3-ML-Models-and-Evaluation/Task-5-KNN-3D/) | [Category_3_Task_5_KNN_3D.ipynb](./Section-3-ML-Models-and-Evaluation/Task-5-KNN-3D/Category_3_Task_5_KNN_3D.ipynb) | 3D KNN Customer Response (`k = 3`, Euclidean Distance) with 3D + 2D boundary plots |
| **Task 6** | [Task-6-Loan-Approval-Classification](./Section-3-ML-Models-and-Evaluation/Task-6-Loan-Approval-Classification/) | [Category_3_Task_6_Loan_Approval_Classification.ipynb](./Section-3-ML-Models-and-Evaluation/Task-6-Loan-Approval-Classification/Category_3_Task_6_Loan_Approval_Classification.ipynb) | End-to-end Loan Approval pipeline comparing Logistic Regression, KNN, Decision Tree, Random Forest & SVM |

## Setup on a New Device
```bash
git clone https://github.com/Sushmoy-Nandi/CSE-4155-Introduction-to-Machine-Learning-Lab.git
cd CSE-4155-Introduction-to-Machine-Learning-Lab
pip install -r requirements.txt
```

## Question Bank & Agent Style Rules
- [ML Sample Questions.pdf](./ML%20Sample%20Questions.pdf)
- [AGENTS.md](./AGENTS.md) — Workspace rule file automatically loaded by Antigravity (and other coding agents) on any device so future lab solutions follow the same simple, student-friendly coding style.
