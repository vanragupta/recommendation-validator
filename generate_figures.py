import os
import pandas as pd
import matplotlib.pyplot as plt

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


def ensure_figure_dir():
    os.makedirs(FIGURE_DIR, exist_ok=True)


def save_figure(fig, filename):
    path = os.path.join(FIGURE_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI, format="png")
    plt.close(fig)


def histogram_plot(series, title, xlabel, filename, bins=30, color="#4C72B0"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(series.dropna(), bins=bins, color=color, edgecolor="black", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.45)
    save_figure(fig, filename)


def bar_plot(x, y, title, xlabel, ylabel, filename, color="#4C72B0", rotation=0):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x, y, color=color, edgecolor="black", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(x)))
    ax.set_xticklabels(x, rotation=rotation, ha="right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    save_figure(fig, filename)


def horizontal_bar_plot(labels, values, title, xlabel, ylabel, filename, color="#4C72B0"):
    fig, ax = plt.subplots(figsize=(10, 10))
    y_pos = range(len(labels))
    ax.barh(y_pos, values, color=color, edgecolor="black", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)
    save_figure(fig, filename)


def correlation_heatmap(df, labels, title, filename, cmap="coolwarm"):
    corr = df[labels].corr()
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = f"{corr.iloc[i, j]:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="white" if abs(corr.iloc[i, j]) > 0.55 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation")
    ax.grid(False)
    save_figure(fig, filename)


def main():
    ensure_figure_dir()

    results_file = "reliability_scores.csv"
    ablation_file = "ablation_results.csv"
    baseline_file = "baseline_comparison.csv"
    runtime_file = "runtime_results.csv"

    results_df = pd.read_csv(results_file)
    ablation_df = pd.read_csv(ablation_file)
    baseline_df = pd.read_csv(baseline_file)
    runtime_df = pd.read_csv(runtime_file)

    histogram_plot(
        results_df["popularity"],
        "Popularity Score Distribution",
        "Popularity Score",
        "popularity_distribution.png",
    )

    histogram_plot(
        results_df["sentiment"],
        "Review Sentiment Distribution",
        "Review Sentiment",
        "review_sentiment_distribution.png",
    )

    histogram_plot(
        results_df["emoji_score"],
        "Emoji Sentiment Distribution",
        "Emoji Sentiment",
        "emoji_distribution.png",
    )

    histogram_plot(
        results_df["description_review_congruency"],
        "Description ↔ Review Congruency Distribution",
        "Description ↔ Review Congruency",
        "description_review_congruency_distribution.png",
    )

    histogram_plot(
        results_df["review_review_congruency"],
        "Review ↔ Review Congruency Distribution",
        "Review ↔ Review Congruency",
        "review_review_congruency_distribution.png",
    )

    histogram_plot(
        results_df["emoji_text_congruency"],
        "Emoji ↔ Text Congruency Distribution",
        "Emoji ↔ Text Congruency",
        "emoji_text_congruency_distribution.png",
    )

    histogram_plot(
        results_df["emoji_emoji_congruency"],
        "Emoji ↔ Emoji Congruency Distribution",
        "Emoji ↔ Emoji Congruency",
        "emoji_emoji_congruency_distribution.png",
    )

    histogram_plot(
        results_df["review_rating_congruency"],
        "Review ↔ Rating Congruency Distribution",
        "Review ↔ Rating Congruency",
        "review_rating_congruency_distribution.png",
    )

    histogram_plot(
        results_df["emoji_rating_congruency"],
        "Emoji ↔ Rating Congruency Distribution",
        "Emoji ↔ Rating Congruency",
        "emoji_rating_congruency_distribution.png",
    )

    histogram_plot(
        results_df["final_product_bias"],
        "Bias Score Distribution",
        "Bias Score",
        "bias_distribution.png",
    )

    histogram_plot(
        results_df["reliability"],
        "Reliability Score Distribution",
        "Reliability Score",
        "reliability_distribution.png",
    )

    category_order = ["hair", "face", "body"]
    category_means = results_df.groupby("category")["reliability"].mean().reindex(category_order)
    bar_plot(
        category_means.index.tolist(),
        category_means.values,
        "Category-wise Average Reliability",
        "Category",
        "Average Reliability",
        "category_reliability.png",
        color="#55A868",
    )

    top20_df = results_df.sort_values("reliability", ascending=False).head(20)
    horizontal_bar_plot(
        top20_df["product_name"].tolist()[::-1],
        top20_df["reliability"].tolist()[::-1],
        "Top 20 Recommended Products by Reliability",
        "Reliability Score",
        "Product",
        "top20_products.png",
        color="#8172B3",
    )

    corr_labels = [
        "popularity",
        "sentiment",
        "emoji_score",
        "description_review_congruency",
        "review_review_congruency",
        "emoji_text_congruency",
        "emoji_emoji_congruency",
        "review_rating_congruency",
        "emoji_rating_congruency",
        "final_product_bias",
        "reliability",
    ]
    correlation_heatmap(
        results_df,
        corr_labels,
        "Feature Correlation Heatmap",
        "feature_correlation_heatmap.png",
    )

    bar_plot(
        ablation_df["model"].tolist(),
        ablation_df["average_score"].tolist(),
        "Ablation Study Comparison",
        "Model",
        "Average Score",
        "ablation_study.png",
        color="#E15759",
        rotation=45,
    )

    bar_plot(
        baseline_df["baseline"].tolist(),
        baseline_df["average_score"].tolist(),
        "Baseline Comparison",
        "Baseline Model",
        "Average Score",
        "baseline_comparison.png",
        color="#76B7B2",
        rotation=30,
    )

    runtime_sorted = runtime_df.sort_values("duration_seconds", ascending=False)
    bar_plot(
        runtime_sorted["stage"].tolist(),
        runtime_sorted["duration_seconds"].tolist(),
        "Runtime Comparison",
        "Pipeline Stage",
        "Duration (seconds)",
        "runtime_analysis.png",
        color="#59A14F",
        rotation=45,
    )

    feature_columns = [
        "popularity",
        "sentiment",
        "emoji_score",
        "description_review_congruency",
        "review_review_congruency",
        "emoji_text_congruency",
        "emoji_emoji_congruency",
        "review_rating_congruency",
        "emoji_rating_congruency",
        "final_product_bias",
    ]
    importance_values = (
        results_df[feature_columns].corrwith(results_df["reliability"]).abs().reindex(feature_columns)
    )
    bar_plot(
        importance_values.index.tolist(),
        importance_values.values.tolist(),
        "Feature Importance Relative to Reliability",
        "Absolute Pearson correlation with Reliability",
        "Feature",
        "feature_importance.png",
        color="#4C72B0",
        rotation=45,
    )

    print("Generated 18 publication-quality figures successfully.")


if __name__ == "__main__":
    main()
