import pandas as pd

def load_data(movies_path='DSA4060_Week6_Movies.csv', ratings_path='DSA4060_Week6_Ratings.csv'):
    """Load movies and ratings datasets."""
    movies_df = pd.read_csv(movies_path)
    ratings_df = pd.read_csv(ratings_path)
    return movies_df, ratings_df

def temporal_leave_one_out_split(ratings_df):
    """
    Splits interactions such that each user's latest rating (by timestamp)
    is held out for testing, while remaining ratings are used for training.
    """
    ratings_sorted = ratings_df.sort_values(by=['userId', 'timestamp'])
    test_df = ratings_sorted.groupby('userId').last().reset_index()
    train_df = ratings_sorted.drop(test_df.index).reset_index(drop=True)
    return train_df, test_df
