import numpy as np

def calculate_mae(y_true, y_pred):
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

def calculate_rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))

def calculate_precision_at_k(recommended_items, relevant_items, k=3):
    rec_k = recommended_items[:k]
    if not rec_k:
        return 0.0
    hits = len(set(rec_k) & set(relevant_items))
    return float(hits / k)

def calculate_recall_at_k(recommended_items, relevant_items, k=3):
    if not relevant_items:
        return 0.0
    rec_k = recommended_items[:k]
    hits = len(set(rec_k) & set(relevant_items))
    return float(hits / len(relevant_items))

def calculate_ndcg_at_k(recommended_items, relevant_items, k=3):
    rec_k = recommended_items[:k]
    dcg = 0.0
    for i, item in enumerate(rec_k):
        if item in relevant_items:
            dcg += 1.0 / np.log2(i + 2)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_items), k)))
    return float(dcg / idcg) if idcg > 0 else 0.0

def calculate_catalog_coverage(all_recommendations, total_movies_count):
    unique_recommended = set()
    for recs in all_recommendations:
        unique_recommended.update(recs)
    return float(len(unique_recommended) / total_movies_count)

def calculate_novelty(all_recommendations, train_df, total_users_count):
    item_counts = train_df['movieId'].value_counts().to_dict()
    self_information = []
    for recs in all_recommendations:
        for item in recs:
            p_i = item_counts.get(item, 1) / total_users_count
            self_info = -np.log2(p_i)
            self_information.append(self_info)
    return float(np.mean(self_information)) if self_information else 0.0

def calculate_diversity(all_recommendations, movies_df):
    genres = movies_df['genres'].str.get_dummies(sep='|')
    movie_features = genres.set_index(movies_df['movieId'])
    
    diversities = []
    for recs in all_recommendations:
        if len(recs) < 2:
            continue
        sims = []
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                m1, m2 = recs[i], recs[j]
                if m1 in movie_features.index and m2 in movie_features.index:
                    v1, v2 = movie_features.loc[m1].values, movie_features.loc[m2].values
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    cos_sim = np.dot(v1, v2) / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0
                    sims.append(cos_sim)
        if sims:
            diversities.append(1.0 - np.mean(sims))
    return float(np.mean(diversities)) if diversities else 0.0
