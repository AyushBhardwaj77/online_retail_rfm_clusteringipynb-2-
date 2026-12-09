# Customer Segmentation & Anomaly Detection with RFM, Clustering & Manifold Learning

An unsupervised machine learning project segmenting 5,843 e-commerce customers from the **Online Retail II** dataset using **RFM + AOV** feature engineering, multiple clustering algorithms (**K-Means**, **DBSCAN**, **OPTICS**, **Agglomerative Clustering**), **Isolation Forest** anomaly detection, and **PCA / t-SNE / UMAP** projections.

## Key Steps
- **Data Cleaning & Exploration:** Loaded `1,067,371` raw transactions (`8` columns across `43` countries), standardized column names, dropped `243,007` rows missing `CustomerID`, filtered out returns (`Quantity <= 0`), zero/negative prices, and cancelled invoices (`C`), computed `TotalPrice`, and capped `UnitPrice` at the 99th percentile (`798,381` clean rows across `5,843` customers). Visualized feature skewness, outliers, monthly order volume, and top countries.
- **RFM + AOV Feature Engineering:** Computed per-customer **Recency**, **Frequency**, **Monetary**, and **Average Order Value (AOV)** (`Monetary / Frequency`), applied `np.log1p` transformation to `Frequency`, `Monetary`, and `AOV`, and standardized all 4 features with `StandardScaler`.
- **Dimensionality Reduction & Visualization:** Applied **PCA** (`n_components=0.95`), retaining **3** components (`99.92%` total variance: `63.10%`, `23.02%`, `13.80%`), alongside 2D `PCA`, `IncrementalPCA`, **t-SNE** (`perplexity=30`), and optional **UMAP** on a 5,000-customer sample.
- **Clustering & Anomaly Detection:** Tuned **K-Means** (`k=2..10`) via Elbow (WCSS) and Silhouette scores (`best_k=2`), inspected 5-NN k-distance plots for **DBSCAN** (`eps=0.7`, `min_samples=5`) and **OPTICS** (`min_samples=5`), built a Ward-linkage dendrogram with **Agglomerative Clustering** (`n_clusters=2` on a 2,000-customer sample), and detected outlier customers with **Isolation Forest** (`contamination=0.02`).

## Results
- **K-Means (`best_k=2`):** Cluster 0: **3,024** customers | Cluster 1: **2,819** customers
- **DBSCAN (`eps=0.7`, `min_samples=5`):** Cluster 0: **5,784** customers | Cluster 1: **2** customers | Noise (`-1`): **57** outliers
- **OPTICS (`min_samples=5`):** Identified **330** fine-grained micro-clusters (`0–329`) and **3,236** noise points (`-1`)
- **Agglomerative Clustering (Ward, `k=2`, 2,000-sample):** Silhouette Score: **0.3114**
- **Isolation Forest (`contamination=0.02`):** Flagged **117** anomalous customers (`-1`) and **5,726** normal customers (`1`)

## Tech Stack
Python, NumPy, Pandas, Scikit-learn, SciPy, Matplotlib (Optional: UMAP)

## Run
Place `online_retail_II.csv` in the project directory (or `/content/online_retail_II.csv` in Google Colab), optionally install `umap-learn`, and run the notebook.
```[cite: 15]
