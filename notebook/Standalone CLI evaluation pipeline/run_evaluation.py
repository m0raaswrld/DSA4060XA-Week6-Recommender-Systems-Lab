import os
import pandas as pd
from src.data_loader import load_data, create_train_test_split
from src.models import PopularityRecommender, ContentBasedRecommender, ItemCFRecommender
from src.metrics import rating_metrics, catalogue_coverage, average_novelty, average_diversity

def main():
    print("Loading data...")
    movies, ratings = load_data()
    train, test = create_train_test_split(ratings)
    print(f"Train samples: {len(train)}, Test samples: {len(test)}")

    pop = PopularityRecommender()
    pop.fit(train, movies)

    cb = ContentBasedRecommender()
    cb.fit(train, movies)

    cf = ItemCFRecommender()
    cf.fit(train, movies)

    models = {"Popularity": pop, "Content-Based": cb, "Item-CF": cf}
    results = []

    for name, model in models.items():
        preds = test.apply(lambda r: model.predict(r["user_id"], r["movie_id"], train if name != "Popularity" else None), axis=1)
        mae, rmse = rating_metrics(test["rating"], preds)
        cov = catalogue_coverage(model, train, movies, k=3)
        nov = average_novelty(model, train, movies, k=3)
        div = average_diversity(model, train, movies, k=3)
        results.append({"Model": name, "MAE": round(mae, 4), "RMSE": round(rmse, 4), "Coverage": round(cov, 4), "Novelty": round(nov, 4), "Diversity": round(div, 4)})

    df_res = pd.DataFrame(results)
    print("\n=== Evaluation Summary ===")
    print(df_res.to_string(index=False))

if __name__ == "__main__":
    main()
