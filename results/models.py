import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class PopularityBaseline:
    """Recommends items based on highest global average rating."""
    def fit(self, train_df):
        self.item_stats = train_df.groupby('movieId').agg(
            mean_rating=('rating', 'mean'),
            count=('rating', 'count')
        ).reset_index()
        self.global_mean = train_df['rating'].mean()
        
    def predict_rating(self, user_id, movie_id):
        match = self.item_stats[self.item_stats['movieId'] == movie_id]
        if not match.empty:
            return float(match['mean_rating'].values[0])
        return float(self.global_mean)

    def recommend(self, user_id, train_df, top_k=3):
        user_seen = set(train_df[train_df['userId'] == user_id]['movieId'])
        unseen = self.item_stats[~self.item_stats['movieId'].isin(user_seen)]
        sorted_unseen = unseen.sort_values(by=['mean_rating', 'count'], ascending=False)
        return sorted_unseen['movieId'].head(top_k).tolist()


class ContentBasedRecommender:
    """Recommends items based on cosine similarity of movie genre vectors and user preference profiles."""
    def fit(self, movies_df, train_df):
        genres = movies_df['genres'].str.get_dummies(sep='|')
        self.movie_features = pd.concat([movies_df[['movieId']], genres], axis=1).set_index('movieId')
        self.train_df = train_df
        self.global_mean = train_df['rating'].mean()

    def _get_user_profile(self, user_id):
        user_ratings = self.train_df[self.train_df['userId'] == user_id]
        if user_ratings.empty:
            return np.zeros(self.movie_features.shape[1])
        user_matrix = self.movie_features.loc[user_ratings['movieId']].values
        weights = user_ratings['rating'].values - 2.5
        profile = np.dot(weights, user_matrix)
        norm = np.linalg.norm(profile)
        return profile / norm if norm > 0 else profile

    def predict_rating(self, user_id, movie_id):
        profile = self._get_user_profile(user_id)
        if movie_id not in self.movie_features.index:
            return float(self.global_mean)
        movie_vec = self.movie_features.loc[movie_id].values
        sim = cosine_similarity([profile], [movie_vec])[0][0]
        return float(np.clip(1.0 + 4.0 * max(0.0, sim), 1.0, 5.0))

    def recommend(self, user_id, train_df, top_k=3):
        profile = self._get_user_profile(user_id)
        user_seen = set(train_df[train_df['userId'] == user_id]['movieId'])
        unseen_ids = [m for m in self.movie_features.index if m not in user_seen]
        if not unseen_ids:
            return []
        sims = cosine_similarity([profile], self.movie_features.loc[unseen_ids].values)[0]
        scored = sorted(zip(unseen_ids, sims), key=lambda x: x[1], reverse=True)
        return [m for m, _ in scored[:top_k]]


class ItemBasedCF:
    """Adjusted Cosine Similarity Item-Based Collaborative Filtering."""
    def fit(self, train_df):
        self.user_item = train_df.pivot(index='userId', columns='movieId', values='rating')
        self.global_mean = train_df['rating'].mean()
        self.user_means = self.user_item.mean(axis=1)
        centered = self.user_item.sub(self.user_means, axis=0).fillna(0)
        sim_matrix = cosine_similarity(centered.T)
        self.item_sim = pd.DataFrame(sim_matrix, index=centered.columns, columns=centered.columns)

    def predict_rating(self, user_id, movie_id):
        if user_id not in self.user_item.index or movie_id not in self.item_sim.columns:
            return float(self.global_mean)
        user_ratings = self.user_item.loc[user_id].dropna()
        if user_ratings.empty:
            return float(self.global_mean)
        sims = self.item_sim.loc[movie_id, user_ratings.index]
        pos_mask = sims > 0
        if not pos_mask.any():
            return float(self.global_mean)
        weighted_sum = np.dot(sims[pos_mask], user_ratings[pos_mask])
        sim_sum = sims[pos_mask].sum()
        pred = weighted_sum / sim_sum if sim_sum > 0 else self.global_mean
        return float(np.clip(pred, 1.0, 5.0))

    def recommend(self, user_id, train_df, top_k=3):
        user_seen = set(train_df[train_df['userId'] == user_id]['movieId'])
        unseen_ids = [m for m in self.item_sim.columns if m not in user_seen]
        preds = [(m, self.predict_rating(user_id, m)) for m in unseen_ids]
        preds.sort(key=lambda x: x[1], reverse=True)
        return [m for m, _ in preds[:top_k]]


class UserBasedCF:
    """User-Based Collaborative Filtering using Cosine Similarity."""
    def fit(self, train_df):
        self.user_item = train_df.pivot(index='userId', columns='movieId', values='rating')
        self.global_mean = train_df['rating'].mean()
        self.user_means = self.user_item.mean(axis=1)
        centered = self.user_item.sub(self.user_means, axis=0).fillna(0)
        sim_matrix = cosine_similarity(centered)
        self.user_sim = pd.DataFrame(sim_matrix, index=centered.index, columns=centered.index)

    def predict_rating(self, user_id, movie_id):
        if user_id not in self.user_item.index or movie_id not in self.user_item.columns:
            return float(self.global_mean)
        movie_ratings = self.user_item[movie_id].dropna()
        if movie_ratings.empty:
            return float(self.global_mean)
        sims = self.user_sim.loc[user_id, movie_ratings.index]
        pos_mask = sims > 0
        if not pos_mask.any():
            return float(self.global_mean)
        weighted_sum = np.dot(sims[pos_mask], movie_ratings[pos_mask])
        sim_sum = sims[pos_mask].sum()
        pred = weighted_sum / sim_sum if sim_sum > 0 else self.global_mean
        return float(np.clip(pred, 1.0, 5.0))

    def recommend(self, user_id, train_df, top_k=3):
        if user_id not in self.user_item.index:
            return []
        user_seen = set(train_df[train_df['userId'] == user_id]['movieId'])
        all_movies = self.user_item.columns
        unseen_ids = [m for m in all_movies if m not in user_seen]
        preds = [(m, self.predict_rating(user_id, m)) for m in unseen_ids]
        preds.sort(key=lambda x: x[1], reverse=True)
        return [m for m, _ in preds[:top_k]]
