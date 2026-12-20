import unittest
import pandas as pd
from data_loader import temporal_leave_one_out_split
from models import PopularityBaseline, ContentBasedRecommender, ItemBasedCF
from metrics import calculate_mae, calculate_rmse, calculate_precision_at_k, calculate_ndcg_at_k

class TestRecommenderPipeline(unittest.TestCase):
    def setUp(self):
        self.movies_df = pd.DataFrame({
            'movieId': [1, 2, 3, 4],
            'title': ['Movie A', 'Movie B', 'Movie C', 'Movie D'],
            'genres': ['Action|Sci-Fi', 'Action', 'Drama', 'Comedy']
        })
        self.ratings_df = pd.DataFrame({
            'userId': [1, 1, 1, 2, 2, 2],
            'movieId': [1, 2, 3, 1, 3, 4],
            'rating': [5.0, 4.0, 2.0, 4.5, 3.0, 5.0],
            'timestamp': [100, 200, 300, 150, 250, 350]
        })

    def test_leave_one_out_split(self):
        train, test = temporal_leave_one_out_split(self.ratings_df)
        self.assertEqual(len(test), 2)
        self.assertEqual(len(train), 4)

    def test_popularity_baseline(self):
        model = PopularityBaseline()
        model.fit(self.ratings_df)
        recs = model.recommend(user_id=1, train_df=self.ratings_df, top_k=2)
        self.assertEqual(len(recs), 1)  # movie 4 is unseen by user 1
        self.assertEqual(recs[0], 4)

    def test_content_based_prediction(self):
        model = ContentBasedRecommender()
        model.fit(self.movies_df, self.ratings_df)
        pred = model.predict_rating(user_id=1, movie_id=4)
        self.assertTrue(1.0 <= pred <= 5.0)

    def test_item_cf_recommendation(self):
        model = ItemBasedCF()
        model.fit(self.ratings_df)
        recs = model.recommend(user_id=1, train_df=self.ratings_df, top_k=1)
        self.assertEqual(len(recs), 1)

    def test_ranking_metrics(self):
        prec = calculate_precision_at_k([1, 2, 3], [1, 4], k=3)
        self.assertAlmostEqual(prec, 1/3)
        ndcg = calculate_ndcg_at_k([1, 2, 3], [1], k=3)
        self.assertAlmostEqual(ndcg, 1.0)

if __name__ == '__main__':
    unittest.main()
