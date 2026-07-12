import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Output file paths
EVALUATION_METRICS_CSV = "evaluation_metrics.csv"
EVALUATION_REPORT_TXT = "evaluation_metrics_report.txt"
EVALUATION_FIGURE = "evaluation_metrics_comparison.png"
FIGURE_DIR = "figures"
FIGURE_DPI = 300

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "figure.titlesize": 16,
})


def ensure_output_directories():
    """Create required output folders if they do not already exist."""
    os.makedirs(FIGURE_DIR, exist_ok=True)


def load_dataset(path="reliability_scores.csv"): 
    """Load the ranked product dataset from the existing recommendation output.

    The dataset is expected to already contain the recommendation engine outputs
    and reliability scores. This function does not alter the ranking logic.
    """
    return pd.read_csv(path)


def define_ground_truth(df):
    """Define ground truth relevance for each product using the dataset assumptions.

    A product is considered relevant if:
      - Average Rating >= 4.0
      - Average Review Sentiment >= 0.60
      - Description ↔ Review Congruency >= 0.60

    This yields a binary relevance label for each item.
    """
    relevant = (
        (df["rating"] >= 4.0)
        & (df["sentiment"] >= 0.60)
        & (df["description_review_congruency"] >= 0.60)
    )
    return relevant.astype(int)


def sort_by_model(df, model_name):
    """Return products sorted for each evaluated model.

    Models:
      - Rating-only Ranking: sort by average rating descending.
      - Popularity-only Ranking: sort by popularity descending.
      - Reliability-aware Ranking: sort by reliability descending.
    """
    if model_name == "Rating-only Ranking":
        return df.sort_values(by="rating", ascending=False).reset_index(drop=True)
    if model_name == "Popularity-only Ranking":
        return df.sort_values(by="popularity", ascending=False).reset_index(drop=True)
    if model_name == "Reliability-aware Ranking":
        return df.sort_values(by="reliability", ascending=False).reset_index(drop=True)
    raise ValueError(f"Unknown model: {model_name}")


def precision_at_k(relevance, k):
    """Compute Precision@K.

    Precision@K = (# relevant items in top K) / K.
    """
    if k <= 0:
        return 0.0
    return relevance[:k].sum() / float(k)


def recall_at_k(relevance, k, total_relevant):
    """Compute Recall@K.

    Recall@K = (# relevant items in top K) / (# relevant items in the dataset).
    """
    if total_relevant == 0:
        return 0.0
    return relevance[:k].sum() / float(total_relevant)


def dcg_at_k(relevance, k):
    """Compute Discounted Cumulative Gain at K.

    DCG@K = sum_{i=1}^K rel_i / log2(i + 1),
    where rel_i is binary relevance in position i.
    """
    relevance = np.asarray(relevance[:k], dtype=float)
    if relevance.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevance.size + 2))
    return np.sum(relevance / discounts)


def ndcg_at_k(relevance, k):
    """Compute Normalized Discounted Cumulative Gain at K.

    NDCG@K = DCG@K / IDCG@K,
    where IDCG@K is the DCG of the ideal ranking with the same number of relevant items.
    """
    dcg = dcg_at_k(relevance, k)
    ideal_relevance = np.sort(np.asarray(relevance, dtype=float))[::-1]
    idcg = dcg_at_k(ideal_relevance, k)
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(relevance):
    """Compute Reciprocal Rank.

    MRR for a single ranked list is 1 / rank_of_first_relevant_item.
    If no relevant item exists, the score is 0.
    """
    relevance = np.asarray(relevance, dtype=int)
    relevant_positions = np.where(relevance == 1)[0]
    if relevance.size == 0 or relevant_positions.size == 0:
        return 0.0
    return 1.0 / float(relevant_positions[0] + 1)


def average_precision(relevance):
    """Compute Average Precision for a ranked list.

    AP = (1 / R) * sum_{i=1}^N (Precision@i * rel_i),
    where R is the total number of relevant items in the list.
    """
    relevance = np.asarray(relevance, dtype=int)
    total_relevant = relevance.sum()
    if total_relevant == 0:
        return 0.0

    precisions = []
    relevant_count = 0
    for idx, rel in enumerate(relevance, start=1):
        if rel == 1:
            relevant_count += 1
            precisions.append(relevant_count / float(idx))
    return sum(precisions) / float(total_relevant)


def evaluate_model(df, relevance, model_name):
    """Evaluate a model and compute ranking metrics.

    Returns a dictionary of metrics for the model.
    """
    ranked_df = sort_by_model(df, model_name)
    ranked_relevance = relevance.loc[ranked_df.index].values
    total_relevant = int(relevance.sum())

    precision_5 = precision_at_k(ranked_relevance, 5)
    precision_10 = precision_at_k(ranked_relevance, 10)
    recall_5 = recall_at_k(ranked_relevance, 5, total_relevant)
    recall_10 = recall_at_k(ranked_relevance, 10, total_relevant)
    ndcg_5 = ndcg_at_k(ranked_relevance, 5)
    ndcg_10 = ndcg_at_k(ranked_relevance, 10)
    mrr = reciprocal_rank(ranked_relevance)
    map_score = average_precision(ranked_relevance)

    return {
        "Model": model_name,
        "Precision@5": round(precision_5, 4),
        "Precision@10": round(precision_10, 4),
        "Recall@5": round(recall_5, 4),
        "Recall@10": round(recall_10, 4),
        "NDCG@5": round(ndcg_5, 4),
        "NDCG@10": round(ndcg_10, 4),
        "MRR": round(mrr, 4),
        "MAP": round(map_score, 4),
    }


def write_metrics_csv(metrics, path=EVALUATION_METRICS_CSV):
    """Write the evaluation metrics table to a CSV file."""
    df = pd.DataFrame(metrics)
    df.to_csv(path, index=False)


def write_report(metrics, relevant_count, total_count, path=EVALUATION_REPORT_TXT):
    """Write a plain-text evaluation report explaining the setup and results."""
    best_precision = max(metrics, key=lambda row: row["Precision@10"])
    best_recall = max(metrics, key=lambda row: row["Recall@10"])
    best_ndcg = max(metrics, key=lambda row: row["NDCG@10"])
    best_map = max(metrics, key=lambda row: row["MAP"])
    best_mrr = max(metrics, key=lambda row: row["MRR"])

    with open(path, "w", encoding="utf-8") as f:
        f.write("EVALUATION METRICS REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write("GROUND TRUTH ASSUMPTION\n")
        f.write("- A product is considered RELEVANT if all of the following hold:\n")
        f.write("    • Average Rating >= 4.0\n")
        f.write("    • Average Review Sentiment >= 0.60\n")
        f.write("    • Description ↔ Review Congruency >= 0.60\n")
        f.write("- This assumption is necessary because the dataset lacks explicit user-item relevance labels.\n")
        f.write("- Total products evaluated: {}\n".format(total_count))
        f.write("- Total relevant products: {}\n\n".format(relevant_count))

        f.write("METRIC DEFINITIONS\n")
        f.write("- Precision@K = (# relevant items in top K) / K.\n")
        f.write("- Recall@K = (# relevant items in top K) / (# relevant items in the dataset).\n")
        f.write("- NDCG@K = DCG@K / IDCG@K.\n")
        f.write("  • DCG@K = sum_{i=1}^K rel_i / log2(i + 1) for binary relevance rel_i.\n")
        f.write("  • IDCG@K is the maximum possible DCG@K under ideal ranking.\n")
        f.write("- MRR = 1 / rank of first relevant item in the ranked list.\n")
        f.write("- MAP = mean average precision over the ranked list; it averages precision at each rank where a relevant item appears.\n\n")

        f.write("EVALUATED MODELS\n")
        f.write("1. Rating-only Ranking: products sorted descending by average rating.\n")
        f.write("2. Popularity-only Ranking: products sorted descending by popularity score.\n")
        f.write("3. Reliability-aware Ranking: products sorted descending by reliability score.\n\n")

        f.write("RESULTS\n")
        for row in metrics:
            f.write("- {}\n".format(row["Model"]))
            f.write("  • Precision@5: {}\n".format(row["Precision@5"]))
            f.write("  • Precision@10: {}\n".format(row["Precision@10"]))
            f.write("  • Recall@5: {}\n".format(row["Recall@5"]))
            f.write("  • Recall@10: {}\n".format(row["Recall@10"]))
            f.write("  • NDCG@5: {}\n".format(row["NDCG@5"]))
            f.write("  • NDCG@10: {}\n".format(row["NDCG@10"]))
            f.write("  • MRR: {}\n".format(row["MRR"]))
            f.write("  • MAP: {}\n\n".format(row["MAP"]))

        f.write("COMPARISON SUMMARY\n")
        f.write("- Best Precision@10: {} ({})\n".format(best_precision["Model"], best_precision["Precision@10"]))
        f.write("- Best Recall@10: {} ({})\n".format(best_recall["Model"], best_recall["Recall@10"]))
        f.write("- Best NDCG@10: {} ({})\n".format(best_ndcg["Model"], best_ndcg["NDCG@10"]))
        f.write("- Best MAP: {} ({})\n".format(best_map["Model"], best_map["MAP"]))
        f.write("- Best MRR: {} ({})\n\n".format(best_mrr["Model"], best_mrr["MRR"]))

        f.write("INTERPRETATION\n")
        f.write("- The evaluation compares three scoring strategies under a common relevance assumption.\n")
        f.write("- Precision measures how many of the top-K recommendations are relevant.\n")
        f.write("- Recall measures how well the model retrieves all relevant products from the corpus.\n")
        f.write("- NDCG accounts for both relevance and ranking position, favoring relevant items appearing earlier.\n")
        f.write("- MRR emphasizes the rank of the first relevant recommendation.\n")
        f.write("- MAP summarizes ranking quality across all relevant items.\n\n")

        f.write("STRENGTHS\n")
        f.write("- This evaluation provides a quantitative comparison of rating, popularity, and reliability rankings.\n")
        f.write("- Using multiple metrics ensures that performance is assessed by both top-K accuracy and ranking quality.\n")
        f.write("- The report is reproducible from the existing dataset outputs without modifying the recommendation engine.\n\n")

        f.write("LIMITATIONS\n")
        f.write("- The ground truth is an assumption derived from product-level features, not explicit relevance labels.\n")
        f.write("- Metrics are computed for a single dataset-level ranking, not user-specific recommendation sessions.\n")
        f.write("- Biases in rating, sentiment, or congruency measurement may affect the relevance definition.\n")
        f.write("- Results depend on the quality of the built features and the arbitrary thresholds used for relevance.\n")


def plot_comparison(metrics, path=None):
    """Generate a grouped bar chart comparing evaluation metrics across models."""
    if path is None:
        path = os.path.join(FIGURE_DIR, EVALUATION_FIGURE)

    categories = ["Precision@10", "Recall@10", "NDCG@10"]
    models = [row["Model"] for row in metrics]
    values = {cat: [row[cat] for row in metrics] for cat in categories}

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, cat in enumerate(categories):
        ax.bar(x + idx * width, values[cat], width, label=cat, edgecolor="black", alpha=0.85)

    ax.set_title("Evaluation Metrics Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI, format="png")
    plt.close(fig)


def main():
    ensure_output_directories()
    df = load_dataset()
    relevance = define_ground_truth(df)

    models = [
        "Rating-only Ranking",
        "Popularity-only Ranking",
        "Reliability-aware Ranking",
    ]

    metrics = []
    for model in models:
        metrics.append(evaluate_model(df, relevance, model))

    write_metrics_csv(metrics)
    write_report(metrics, int(relevance.sum()), len(df))
    plot_comparison(metrics)
    print("Generated evaluation metrics, report, and comparison chart successfully.")


if __name__ == "__main__":
    main()
