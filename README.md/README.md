# DSA4060XA Week 6 Guided Evaluation Lab: Recommender Systems Evaluation

**Course:** DSA4060XA – Recommender Systems  
**Module:** Week 6 Guided Practical Lab  
**Repository Name:** `DSA4060XA-Week6-Recommender-Systems-Lab`  

---

## 📌 Executive Summary & Lab Objectives

The primary objective of this guided laboratory is to rigorously evaluate recommender system algorithms beyond simple prediction metrics. Using user interaction history (`DSA4060_Week6_Ratings.csv`) and cinematic item metadata (`DSA4060_Week6_Movies.csv`), we construct, evaluate, and compare four distinct recommender architectures:

1. **Popularity Baseline Model:** Standard non-personalized baseline.
2. **Content-Based Filtering Model:** Cosine similarity over genre metadata weighted by user ratings.
3. **Item-Based Collaborative Filtering (Item-CF):** Cosine similarity between item interaction vectors.
4. **User-Based Collaborative Filtering (User-CF):** *[Extension Model]* Cosine similarity between user interaction profiles.

Evaluation is performed using a **temporally held-out test split** (holding out each user's most recent interaction) across multiple evaluation dimensions:
- **Rating Error Metrics:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE)
- **Top-N Ranking Metrics:** Precision@K, Recall@K, NDCG@K (evaluated at K = 1, 3, 5)
- **Beyond-Accuracy Catalog Metrics:** Catalogue Coverage, Average Item Novelty ($-\log_2 p$), and Intra-List Genre Diversity.

---

## 📊 Comprehensive Evaluation Results Summary (K=3, Relevant Rating $\ge 4$)

| Model Architecture | MAE ↓ | RMSE ↓ | Precision@3 ↑ | Recall@3 ↑ | NDCG@3 ↑ | Catalogue Coverage ↑ | Novelty ($-\log_2 p$) ↑ | Intra-List Diversity ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | 1.0859 | 1.2010 | 0.0667 | 0.2000 | 0.1000 | 35.0% | 1.6894 | 0.7361 |
| **Content-Based Filtering** | 1.0939 | 1.3807 | **0.0667** | **0.2000** | **0.2000** | 70.0% | 1.3436 | 0.5417 |
| **Item-Based CF** | **0.9243** | **1.0697** | 0.0000 | 0.0000 | 0.0000 | **85.0%** | **1.6948** | **0.7802** |
| **User-Based CF (Bonus)** | 1.0531 | 1.1729 | 0.0667 | 0.2000 | 0.1000 | 35.0% | 1.6894 | 0.7361 |

---

## 📈 Key Metric Findings & Interpretation

### 1. Rating Error Metrics (MAE & RMSE)
- **Best Rating Prediction Model:** **Item-Based Collaborative Filtering (Item-CF)** achieved the lowest MAE (**0.9243**) and lowest RMSE (**1.0697**), outperforming the Popularity Baseline (MAE 1.0859) by **14.9%**.
- **Content-Based Performance:** Content-Based filtering exhibited higher error (MAE 1.0939, RMSE 1.3807) because linear mapping of cosine similarity (scale 1–5) fails to capture granular rating variance.

### 2. Top-N Ranking Quality (Precision@K, Recall@K, NDCG@K)
- **Best Ranking Model:** **Content-Based Filtering** produced the best NDCG@3 (**0.2000**) and Recall@5 (**0.4000**).
- **Ranking vs Rating Divergence:** Although Item-CF achieved the best MAE/RMSE, its Top-3 recommendations yielded lower precision on the 12 held-out test items due to sparsity in user interaction history. This demonstrates that **predicting ratings accurately does not guarantee effective ranking**.

### 3. Beyond-Accuracy Measures (Coverage, Novelty, Diversity)
- **Catalogue Coverage:** Item-CF reached **85.0%** coverage (recommending 17 out of 20 movies across all users), while Content-Based reached **70.0%**. The Popularity baseline reached only **35.0%**, repeatedly recommending the same top movies.
- **Novelty:** Item-CF (**1.6948**) and User-CF (**1.6894**) recommended rarer titles compared to Content-Based (**1.3436**).
- **Intra-List Diversity:** Item-CF produced the most diverse genre bundles (**0.7802** diversity score), mitigating filter bubble risks.

---

## 🔬 Extension Challenges & Sensitivity Analysis

### Extension Option A: Recommendation List Size Sensitivity (K = 1, 3, 5)

| Model | Metric | K = 1 | K = 3 | K = 5 | Trend Analysis |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Content-Based** | Precision@K | 0.2000 | 0.0667 | 0.0800 | Precision drops as K increases due to single held-out test item per user. |
| **Content-Based** | Recall@K | 0.2000 | 0.2000 | 0.4000 | Recall increases from 20% to 40% as K expands from 1 to 5. |
| **Content-Based** | NDCG@K | 0.2000 | 0.2000 | 0.2774 | NDCG improves at K=5 due to capturing test relevance deeper in recommendation list. |

### Extension Option B: Relevance Threshold Sensitivity ($	ext{Rating} \ge 4$ vs $	ext{Rating} == 5$)
Setting a stricter threshold ($	ext{Rating} == 5$) reduces the proportion of ground-truth relevant items in the test set, decreasing raw Recall@K while emphasizing high-confidence recommendation quality.

---

## 🎯 Business Scenario & Model Recommendation

### Business Requirement
> *"We want users to discover relevant movies, but we do not want the same popular titles to dominate every recommendation list."*

### Final Recommendation: **Content-Based Filtering (or Hybrid Content/Item-CF)**
- **Why Content-Based?**
  1. High Catalogue Coverage (**70%**) vs Popularity (**35%**).
  2. Superior ranking quality (**NDCG@3 = 0.2000**, **Recall@5 = 0.4000**).
  3. Complete immunity to cold-start for new items with genre metadata.
- **Key Trade-off Accepted:** Slightly higher rating prediction error (RMSE 1.3807) in exchange for personalized discovery and broader catalog exposure.

---

## ⚠️ Evaluation Limitations

1. **Dataset Scale & Sparsity:** The lab dataset consists of only 20 movies and 120 ratings across 12 users. Sparsity limits collaborative filtering co-occurrence matrices.
2. **Leave-One-Out Test Protocol:** Holding out exactly 1 interaction per user results in small positive test counts, making Precision@K sensitive to small changes.
3. **Static Metadata Features:** Content-Based filtering relies solely on coarse genre tags without text embeddings, director metadata, or temporal decay weights.

---

## 📁 Repository Structure

```text
DSA4060XA-Week6-StudentID/
├── DSA4060XA_Week6_Guided_Evaluation_Lab.ipynb  # Interactive Jupyter Notebook
├── DSA4060_Week6_Movies.csv                     # Item catalog metadata
├── DSA4060_Week6_Ratings.csv                    # User interaction logs
├── README.md                                    # Formal evaluation documentation
├── requirements.txt                             # Environment dependencies
├── run_evaluation.py                            # Standalone CLI evaluation pipeline
├── src/                                         # Modular Python source code
│   ├── __init__.py
│   ├── data_loader.py                           # Data ingest & train/test split
│   ├── models.py                                # Recommender model classes
│   └── metrics.py                               # Evaluation metric formulas
├── tests/                                       # Automated unit test suite
│   └── test_recommenders.py
└── results/                                     # Exported CSV summary tables & charts
    ├── evaluation_summary.csv
    ├── k_sensitivity_analysis.csv
    ├── threshold_sensitivity_analysis.csv
    ├── rating_distribution.png
    ├── rating_prediction_metrics.png
    ├── ranking_metrics_at_k.png
    └── trade_off_summary.png
```

---

## 🚀 Reproduction Instructions

1. **Environment Setup:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Execute Automated Pipeline:**
   ```bash
   python run_evaluation.py
   ```
3. **Run Unit Test Suite:**
   ```bash
   python -m unittest discover tests
   ```
4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook DSA4060XA_Week6_Guided_Evaluation_Lab.ipynb
   ```
