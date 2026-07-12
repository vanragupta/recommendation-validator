import json
import re
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from math import log
import warnings
warnings.filterwarnings('ignore')
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# =========================================================
# INPUT AND OUTPUT FILE PATHS
# =========================================================

META_FILE = "meta_All_Beauty.jsonl"
REVIEWS_FILE = "All_Beauty.jsonl"
OUTPUT_CSV = "amazon_beauty_recommendation_dataset.csv"
RELIABILITY_OUTPUT = "reliability_scores.csv"
FEATURE_OUTPUT = "feature_scores.csv"
BIAS_ANALYSIS_OUTPUT = "bias_analysis.csv"
FINAL_RECOMMENDATIONS = "recommendations.txt"
RECOMMENDATION_SUMMARY = "recommendation_summary.txt"
REVIEW_BIAS_OUTPUT = "review_bias_analysis.csv"
SCORING_EXPLANATION_FILE = "scoring_methodology.txt"
RESULTS_ONE_PRODUCT_FILE = "results_for_one_product.xlsx"
ABLATION_RESULTS_OUTPUT = "ablation_results.csv"
BASELINE_COMPARISON_OUTPUT = "baseline_comparison.csv"
RUNTIME_OUTPUT = "runtime_results.csv"
STATISTICS_OUTPUT = "statistics.csv"
EVALUATION_REPORT_OUTPUT = "evaluation_report.txt"

TARGET_PRODUCTS = {
    "hair": 50,
    "face": 50,
    "body": 50
}

REVIEWS_PER_PRODUCT = 10

timings = {}

# =========================================================
# SENTIMENT DICTIONARIES
# =========================================================

POSITIVE_WORDS = {
    'good', 'great', 'excellent', 'amazing', 'love', 'perfect', 'wonderful',
    'best', 'fantastic', 'awesome', 'beautiful', 'happy', 'satisfied',
    'recommend', 'worth', 'soft', 'smooth', 'hydrating', 'moisturizing',
    'gentle', 'effective', 'works', 'result', 'improve', 'clear', 'clean',
    'fresh', 'nice', 'lovely', 'favorite', 'impressed', 'quality'
}

NEGATIVE_WORDS = {
    'bad', 'worst', 'terrible', 'awful', 'hate', 'disappointed', 'waste',
    'useless', 'damage', 'break', 'breakout', 'irritate', 'allergic',
    'dry', 'drying', 'greasy', 'sticky', 'chemical', 'burn', 'pain',
    'return', 'refund', 'fake', 'scam', 'useless', 'horrible', 'smell'
}

EMOJI_SENTIMENT = {
    # Positive emojis
    '😍': 1.0, '❤️': 1.0, '✨': 0.8, '💯': 0.9, '🔥': 0.8,
    '😊': 0.7, '👍': 0.6, '💪': 0.6, '🎉': 0.7, '⭐': 0.7,
    '🌟': 0.8, '💖': 0.9, '💕': 0.8, '🌸': 0.6, '✅': 0.5,
    # Negative emojis
    '😭': -0.9, '😡': -1.0, '🤮': -1.0, '👎': -0.8, '💔': -0.8,
    '😤': -0.7, '😠': -0.8, '💀': -0.6, '🤬': -1.0, '😒': -0.5,
    # Neutral
    '😐': 0.0, '🤔': -0.2, '😕': -0.3
}


# =========================================================
# CATEGORY KEYWORDS
# =========================================================

CATEGORY_KEYWORDS = {
    "hair": ["shampoo", "conditioner", "hair oil", "hair mask", "hair serum",
             "hair spray", "hair cream", "hair care", "hair treatment"],
    "face": ["face wash", "cleanser", "moisturizer", "serum", "sunscreen",
             "face cream", "facial cleanser", "toner", "face mask", "facial"],
    "body": ["body wash", "body lotion", "soap", "body cream", "body butter",
             "body scrub", "body care", "body oil", "lotion"]
}


# =========================================================
# UTILITY FUNCTIONS
# =========================================================

def contains_emoji(text):
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "]+",
        flags=re.UNICODE
    )
    return bool(emoji_pattern.search(text))


def extract_emojis(text):
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.findall(text)


def simple_sentiment_score(text):
    if not text:
        return 0.0

    text_lower = text.lower()
    words = set(re.findall(r'\b[a-z]+\b', text_lower))

    pos_count = sum(1 for w in words if w in POSITIVE_WORDS)
    neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)

    total = pos_count + neg_count
    if total == 0:
        return 0.0

    return (pos_count - neg_count) / total


def normalize_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:2000]


# =========================================================
# WORD2VEC + COSINE SIMILARITY FUNCTIONS
# (Replaces Jaccard similarity for congruency)
# =========================================================

def tokenize_for_w2v(text):
    """Lowercase and tokenize text for Word2Vec."""
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return text.split()


def build_word2vec_model(texts):
    """
    Build a Word2Vec model from a list of texts.
    Trained locally on all texts for that product
    (description + all reviews).
    """
    tokenized = [tokenize_for_w2v(text) for text in texts]

    model = Word2Vec(
        sentences=tokenized,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        epochs=10
    )

    return model


def sentence_vector(text, model):
    """
    Convert a text to a single vector by averaging
    Word2Vec word vectors for each word in the text.
    Returns zero vector if no words are found in vocabulary.
    """
    words = tokenize_for_w2v(text)
    vectors = []

    for word in words:
        if word in model.wv:
            vectors.append(model.wv[word])

    if not vectors:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


def word2vec_cosine_similarity(text1, text2, model):
    """
    Compute cosine similarity between two texts
    using their Word2Vec sentence vectors.
    Returns a float in range [-1, 1], typically [0, 1]
    for natural language.
    """
    vec1 = sentence_vector(text1, model)
    vec2 = sentence_vector(text2, model)

    similarity = cosine_similarity([vec1], [vec2])[0][0]

    return float(similarity)


def compute_popularity_score(rating, review_count, max_reviews):
    """Compute a product-level popularity score from rating and review count."""
    if max_reviews <= 0:
        return 0.0
    return (
        (rating / 5.0) * 0.7
        + (log(review_count + 1) / log(max_reviews + 1)) * 0.3
    )


def review_emoji_sentiment_score(review_text):
    """Compute a per-review emoji sentiment score between -1 and 1."""
    emojis = extract_emojis(review_text)
    if not emojis:
        return 0.0

    scores = [EMOJI_SENTIMENT.get(e, 0.0) for e in emojis]
    return sum(scores) / len(scores)


def normalize_rating_for_congruency(rating):
    """Normalize a star rating from 1-5 into [-1, 1] for congruency comparison."""
    try:
        rating = float(rating)
    except Exception:
        return 0.0
    return max(-1.0, min(1.0, (rating - 3.0) / 2.0))


def review_text_emoji_congruency(text_sentiment, emoji_sentiment):
    """Compute congruency between review text sentiment and emoji sentiment."""
    return max(0.0, min(1.0, 1.0 - abs(text_sentiment - emoji_sentiment) / 2.0))


def compute_review_review_congruency(review_texts):
    """Compute average pairwise review-review similarity using Word2Vec + cosine."""
    if len(review_texts) < 2:
        return 0.0

    w2v_model = build_word2vec_model(review_texts)
    vectors = [sentence_vector(text, w2v_model) for text in review_texts]
    similarities = []

    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            similarities.append(cosine_similarity([vectors[i]], [vectors[j]])[0][0])

    if not similarities:
        return 0.0
    return float(round(sum(similarities) / len(similarities), 4))


def compute_emoji_emoji_congruency(emoji_scores):
    """Measure emotional consistency between emoji sentiment scores across reviews."""
    if len(emoji_scores) < 2:
        return 0.0

    similarities = []
    for i in range(len(emoji_scores)):
        for j in range(i + 1, len(emoji_scores)):
            diff = abs(emoji_scores[i] - emoji_scores[j])
            similarities.append(max(0.0, 1.0 - diff / 2.0))

    if not similarities:
        return 0.0
    return float(round(sum(similarities) / len(similarities), 4))


def compute_rating_congruency(sentiment, rating):
    """Compute congruency between sentiment and review rating."""
    rating_norm = normalize_rating_for_congruency(rating)
    return max(0.0, min(1.0, 1.0 - abs(sentiment - rating_norm) / 2.0))


def normalize_to_unit_interval(value, min_value=-1.0, max_value=1.0):
    """Normalize a value from [min_value, max_value] to [0, 1]."""
    if value is None or max_value == min_value:
        return 0.0
    normalized = (value - min_value) / (max_value - min_value)
    return max(0.0, min(1.0, normalized))


def normalize_cosine_similarity(score):
    """Normalize cosine similarity from [-1,1] to [0,1]."""
    return normalize_to_unit_interval(score, -1.0, 1.0)


def review_sentiment_category(sentiment_score):
    """Classify a review as positive, negative, or neutral from sentiment polarity."""
    if sentiment_score >= 0.2:
        return "positive"
    if sentiment_score <= -0.2:
        return "negative"
    return "neutral"


def emoji_sentiment_category(score):
    """Classify emoji sentiment as positive, negative, or neutral."""
    if score >= 0.2:
        return "positive"
    if score <= -0.2:
        return "negative"
    return "neutral"


def compute_pre_consumption_bias(congruency_score):
    """Compute pre-consumption bias score from description-review congruency."""
    return float(round(max(0.0, min(1.0, 1.0 - congruency_score)), 4))


def compute_pre_consumption_bias_label(congruency_score, threshold=0.40):
    """Label products based on description-review congruency threshold."""
    if congruency_score < threshold * 0.5:
        return "High Pre-consumption Bias"
    if congruency_score < threshold:
        return "Medium Pre-consumption Bias"
    return "Low Pre-consumption Bias"


def final_bias_label(final_bias_score):
    """Assign a bias label to the product based on final bias score."""
    if final_bias_score >= 0.66:
        return "High Bias"
    if final_bias_score >= 0.33:
        return "Medium Bias"
    return "Low Bias"


def compute_group_congruency(review_text, group_texts, model):
    """Compute average normalized cosine similarity between one review and a group."""
    if not group_texts:
        return 0.0
    review_vec = sentence_vector(review_text, model)
    similarities = [cosine_similarity([review_vec], [sentence_vector(text, model)])[0][0]
                    for text in group_texts]
    avg_similarity = float(round(sum(similarities) / len(similarities), 4))
    return normalize_cosine_similarity(avg_similarity)


def compute_per_review_congruency(description, reviews):
    """
    For a single product:
      - Build one Word2Vec model on description + all reviews
      - Compute cosine similarity: description <-> each review
    Returns a list of REVIEWS_PER_PRODUCT scores.
    """
    all_texts = [description] + reviews

    # Build product-specific Word2Vec model
    w2v_model = build_word2vec_model(all_texts)

    congruency_scores = []
    for review in reviews:
        score = word2vec_cosine_similarity(description, review, w2v_model)
        congruency_scores.append(round(float(score), 4))

    return congruency_scores


# =========================================================
# EXCEL RESULTS GENERATOR (results_for_one_product.xlsx)
# =========================================================

def generate_results_excel(results_rows, output_path):
    """
    Generate a styled Excel workbook with product recommendation details.

    Each row contains product metadata, 10 reviews, and reliability features.
    Low congruency values are highlighted in red.
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Recommendations"

    # --- Header styling ---
    header_fill = PatternFill(
        start_color="1F4E79",
        end_color="1F4E79",
        fill_type="solid"
    )
    header_font = Font(color="FFFFFF", bold=True, size=11)
    center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    low_congruency_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

    # --- Define headers ---
    headers = [
        "Product Name",
        "Category",
        "Description",
    ]
    headers += [f"Review {i}" for i in range(1, REVIEWS_PER_PRODUCT + 1)]
    headers += [
        "Popularity Score",
        "Review Sentiment",
        "Emoji Sentiment",
        "Description ↔ Review Congruency",
        "Review ↔ Review Congruency",
        "Emoji ↔ Text Congruency",
        "Emoji ↔ Emoji Congruency",
        "Review ↔ Rating Congruency",
        "Emoji ↔ Rating Congruency",
        "Average Review Bias",
        "Pre-consumption Bias",
        "Final Product Bias",
        "Reliability Score"
    ]

    # Write headers
    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    ws.freeze_panes = "A2"

    # Alternating row colors
    fill_light = PatternFill(start_color="F7FBFF", end_color="F7FBFF", fill_type="solid")
    fill_white = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    low_threshold = 0.4
    congruency_columns = {
        "Description ↔ Review Congruency",
        "Review ↔ Review Congruency",
        "Emoji ↔ Text Congruency",
        "Emoji ↔ Emoji Congruency",
        "Review ↔ Rating Congruency",
        "Emoji ↔ Rating Congruency"
    }
    reliability_thresholds = {
        "low": 0.33,
        "medium": 0.66
    }
    bias_thresholds = {
        "low": 0.33,
        "high": 0.66
    }

    for row_idx, result in enumerate(results_rows, 2):
        row_fill = fill_light if row_idx % 2 == 0 else fill_white

        values = [
            result["product_name"],
            result["category"],
            result["description"],
        ]
        values += result["reviews"]
        values += [
            result["popularity"],
            result["review_sentiment"],
            result["emoji_sentiment"],
            result["description_review_congruency"],
            result["review_review_congruency"],
            result["emoji_text_congruency"],
            result["emoji_emoji_congruency"],
            result["review_rating_congruency"],
            result["emoji_rating_congruency"],
            result["average_review_bias"],
            result["pre_consumption_bias_score"],
            result["final_product_bias"],
            result["reliability"]
        ]

        for col_idx, value in enumerate(values, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.fill = row_fill
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
            cell.border = thin_border

            header = headers[col_idx - 1]
            if header in congruency_columns and isinstance(value, (int, float)) and value < low_threshold:
                cell.fill = low_congruency_fill

            if header == "Reliability Score" and isinstance(value, (int, float)):
                if value >= reliability_thresholds["medium"]:
                    cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                elif value >= reliability_thresholds["low"]:
                    cell.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
                else:
                    cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

            if header == "Final Product Bias" and isinstance(value, (int, float)):
                if value < bias_thresholds["low"]:
                    cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                elif value < bias_thresholds["high"]:
                    cell.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
                else:
                    cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

    for col_idx, header in enumerate(headers, 1):
        col_letter = get_column_letter(col_idx)
        if header == "Product Name":
            ws.column_dimensions[col_letter].width = 40
        elif header == "Description":
            ws.column_dimensions[col_letter].width = 60
        elif header.startswith("Review "):
            ws.column_dimensions[col_letter].width = 35
        else:
            ws.column_dimensions[col_letter].width = 18

    wb.save(output_path)
    print(f"   Saved results Excel to {output_path}")


def compute_ablation_results(df):
    """Compute ablation model recommendation scores and top products."""
    model_definitions = [
        ("Popularity Score only", ["popularity"]),
        ("Review Sentiment only", ["sentiment"]),
        ("Emoji Sentiment only", ["emoji_score"]),
        ("Description ↔ Review Congruency only", ["description_review_congruency"]),
        ("Popularity + Review Sentiment", ["popularity", "sentiment"]),
        ("Popularity + Emoji", ["popularity", "emoji_score"]),
        ("Review Sentiment + Emoji", ["sentiment", "emoji_score"]),
        ("Popularity + Congruency", ["popularity", "description_review_congruency"]),
        ("Popularity + Sentiment + Emoji", ["popularity", "sentiment", "emoji_score"]),
        ("Full Reliability Model", ["reliability"])
    ]

    rows = []
    for model_name, features in model_definitions:
        score = df[features].mean(axis=1)
        sorted_df = df.assign(model_score=score).sort_values("model_score", ascending=False)
        rows.append({
            "model": model_name,
            "average_score": float(round(score.mean(), 4)),
            "top_10_asins": ";".join(sorted_df["asin"].head(10).astype(str).tolist()),
            "top_10_product_names": ";".join(sorted_df["product_name"].head(10).astype(str).tolist())
        })

    return pd.DataFrame(rows)


def compute_baseline_comparison(df):
    """Compare rating-only, popularity-only, and reliability ranking baselines."""
    baseline_rows = []
    normalized_rating = df["rating"] / 5.0
    models = [
        ("Rating-only ranking", normalized_rating),
        ("Popularity-only ranking", df["popularity"]),
        ("Reliability-aware ranking", df["reliability"])
    ]

    for model_name, scores in models:
        sorted_df = df.assign(model_score=scores).sort_values("model_score", ascending=False)
        baseline_rows.append({
            "baseline": model_name,
            "average_score": float(round(scores.mean(), 4)),
            "top_10_asins": ";".join(sorted_df["asin"].head(10).astype(str).tolist()),
            "top_10_product_names": ";".join(sorted_df["product_name"].head(10).astype(str).tolist())
        })

    return pd.DataFrame(baseline_rows)


def compute_statistics(df):
    """Compute descriptive statistics and correlation matrix for key features."""
    feature_map = {
        "Popularity": "popularity",
        "Sentiment": "sentiment",
        "Emoji": "emoji_score",
        "DescriptionReviewCongruency": "description_review_congruency",
        "ReviewReviewCongruency": "review_review_congruency",
        "EmojiTextCongruency": "emoji_text_congruency",
        "EmojiEmojiCongruency": "emoji_emoji_congruency",
        "ReviewRatingCongruency": "review_rating_congruency",
        "EmojiRatingCongruency": "emoji_rating_congruency",
        "Bias": "final_product_bias",
        "Reliability": "reliability"
    }

    metrics = []
    for feature_name, col in feature_map.items():
        series = df[col].dropna()
        metrics.append({
            "feature": feature_name,
            "mean": float(round(series.mean(), 4)),
            "median": float(round(series.median(), 4)),
            "std": float(round(series.std(ddof=0), 4)),
            "variance": float(round(series.var(ddof=0), 4)),
            "min": float(round(series.min(), 4)),
            "max": float(round(series.max(), 4)),
            "25th_percentile": float(round(series.quantile(0.25), 4)),
            "75th_percentile": float(round(series.quantile(0.75), 4))
        })

    metrics_df = pd.DataFrame(metrics)
    corr_df = df[[col for col in feature_map.values()]].corr()

    metrics_df.to_csv(STATISTICS_OUTPUT, index=False)
    with open(STATISTICS_OUTPUT, "a", encoding="utf-8") as f:
        f.write("\n")
        f.write("Correlation Matrix\n")
    corr_df.to_csv(STATISTICS_OUTPUT, mode="a")

    return metrics_df, corr_df


def write_evaluation_report(df, category_counts, timings, ablation_df, baseline_df, stats_df, corr_df):
    """Generate a plain-text evaluation report summarizing the analysis."""
    reliability_mean = float(round(df["reliability"].mean(), 4))
    best_product = df.sort_values("reliability", ascending=False).iloc[0]
    worst_product = df.sort_values("reliability", ascending=True).iloc[0]

    feature_cols = [
        "popularity",
        "sentiment",
        "emoji_score",
        "description_review_congruency",
        "review_review_congruency",
        "emoji_text_congruency",
        "emoji_emoji_congruency",
        "review_rating_congruency",
        "emoji_rating_congruency",
        "final_product_bias"
    ]
    importance = df[feature_cols].corrwith(df["reliability"]).abs().sort_values(ascending=False)

    with open(EVALUATION_REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("EVALUATION REPORT\n")
        f.write("="*40 + "\n\n")
        f.write(f"Number of products: {len(df)}\n")
        f.write(f"Category distribution: Hair={category_counts['hair']}, Face={category_counts['face']}, Body={category_counts['body']}\n")
        f.write(f"Average Reliability: {reliability_mean}\n")
        f.write(f"Best Product: {best_product['product_name']} (ASIN: {best_product['asin']}, Reliability: {best_product['reliability']})\n")
        f.write(f"Worst Product: {worst_product['product_name']} (ASIN: {worst_product['asin']}, Reliability: {worst_product['reliability']})\n\n")

        f.write("Feature importance by correlation with Reliability:\n")
        for feature_name, corr_value in importance.items():
            f.write(f"  - {feature_name}: {round(corr_value, 4)}\n")
        f.write("\n")

        f.write("Runtime summary:\n")
        for stage, duration in timings.items():
            f.write(f"  - {stage}: {round(duration, 4)} seconds\n")
        f.write("\n")

        f.write("Ablation study summary:\n")
        for _, row in ablation_df.iterrows():
            f.write(f"  - {row['model']}: average_score={row['average_score']}\n")
        f.write("\n")

        f.write("Baseline comparison summary:\n")
        for _, row in baseline_df.iterrows():
            f.write(f"  - {row['baseline']}: average_score={row['average_score']}\n")
        f.write("\n")

        f.write("Statistics summary:\n")
        f.write(f"  - Features analyzed: {len(stats_df)}\n")
        f.write(f"  - Correlation matrix rows: {len(corr_df)}\n")

    return EVALUATION_REPORT_OUTPUT


# =========================================================
# STEP 1: LOAD PRODUCTS
# =========================================================

print("\n" + "="*60)
print("RELIABILITY-AWARE RECOMMENDATION SYSTEM")
print("Word2Vec + Cosine Similarity for Text Congruency")
print("="*60)

print("\n STEP 1: Loading products...")
start_time = time.time()
products = []

with open(META_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % 10000 == 0 and i > 0:
            print(f"   Processed {i} products...", end="\r")

        try:
            item = json.loads(line)

            asin = item.get("parent_asin") or item.get("asin")
            title = item.get("title", "")

            if not asin or not title:
                continue

            title_lower = title.lower()
            category = None
            for cat, keywords in CATEGORY_KEYWORDS.items():
                if any(kw in title_lower for kw in keywords):
                    category = cat
                    break

            if not category:
                continue

            rating = item.get("average_rating", 3.0)
            if rating is None:
                rating = 3.0
            else:
                try:
                    rating = float(rating)
                except:
                    rating = 3.0

            rating_count = item.get("rating_number", 0)
            if rating_count is None:
                rating_count = 0

            description = item.get("description", "")
            if isinstance(description, list):
                description = " ".join(description)
            description = str(description).strip()

            if not description or len(description) < 20:
                continue

            products.append({
                "asin": asin,
                "title": title,
                "category": category,
                "rating": rating,
                "rating_count": rating_count,
                "description": description
            })

        except:
            continue

print(f"\n   Loaded {len(products)} products")

products_df = pd.DataFrame(products)
products_df = products_df.drop_duplicates(subset=["asin"])
products_df = products_df.sort_values("rating_count", ascending=False)

timings["dataset_loading"] = time.time() - start_time
print("\n Category distribution:")
print(products_df["category"].value_counts())


# =========================================================
# STEP 2: SELECT TOP PRODUCTS
# =========================================================

print("\n STEP 2: Selecting top products...")
start_time = time.time()
selected = []

for category, target in TARGET_PRODUCTS.items():
    cat_df = products_df[products_df["category"] == category].head(target)
    selected.append(cat_df)
    print(f"   {category}: {len(cat_df)} selected")

selected_df = pd.concat(selected)
selected_asins = set(selected_df["asin"])

print(f"   Total selected: {len(selected_df)}")
timings["feature_engineering"] = time.time() - start_time


# =========================================================
# STEP 3: LOAD REVIEWS
# =========================================================

print("\n STEP 3: Loading reviews...")
start_time = time.time()
reviews_map = defaultdict(list)

with open(REVIEWS_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % 50000 == 0 and i > 0:
            print(f"   Processed {i} reviews...", end="\r")

        try:
            review = json.loads(line)
            asin = review.get("parent_asin") or review.get("asin")

            if asin not in selected_asins:
                continue

            text = review.get("text", "")
            if not text or len(text) < 20:
                continue

            rating = review.get("rating")
            if rating is None:
                rating = review.get("star_rating") or review.get("stars") or review.get("overall")
            try:
                rating = float(rating)
            except Exception:
                rating = 0.0

            reviews_map[asin].append({
                "text": str(text).strip(),
                "rating": rating
            })

        except:
            continue

print(f"\n   Loaded reviews for {len(reviews_map)} products")
timings["dataset_loading"] = timings.get("dataset_loading", 0) + (time.time() - start_time)


# =========================================================
# STEP 4: BUILD DATASET
# =========================================================

print("\n STEP 4: Building dataset...")
start_time = time.time()
final_rows = []

for _, row in selected_df.iterrows():
    asin = row["asin"]
    reviews = reviews_map.get(asin, [])

    if len(reviews) < REVIEWS_PER_PRODUCT:
        continue

    unique_reviews = []
    seen_texts = set()
    for review in reviews:
        if review["text"] not in seen_texts:
            seen_texts.add(review["text"])
            unique_reviews.append(review)
    reviews = unique_reviews

    # Prioritize reviews with emojis
    emoji_first = sorted(reviews, key=lambda x: contains_emoji(x["text"]), reverse=True)
    top_reviews = emoji_first[:REVIEWS_PER_PRODUCT]

    row_data = {
        "asin": asin,
        "product_name": row["title"],
        "category": row["category"],
        "rating": row["rating"],
        "review_count": row["rating_count"],
        "description": normalize_text(row["description"])
    }

    for i, review in enumerate(top_reviews, 1):
        row_data[f"review_{i}"] = review["text"]
        row_data[f"review_{i}_rating"] = review["rating"]

    final_rows.append(row_data)

final_df = pd.DataFrame(final_rows)

# Save the initial product dataset.
final_df.to_csv(OUTPUT_CSV, index=False)
print(f"   Saved {len(final_df)} products to {OUTPUT_CSV}")
timings["feature_engineering"] = timings.get("feature_engineering", 0) + (time.time() - start_time)


# =========================================================
# STEP 5: COMPUTE RELIABILITY SCORES
# (Word2Vec + Cosine Similarity replaces Jaccard)
# =========================================================

print("\n" + "="*60)
print("STEP 5: Computing Reliability Scores")
print("(Word2Vec + Cosine Similarity for Text Congruency)")
print("="*60)

results = []
feature_rows = []
excel_rows = []  # Rows for results_for_one_product.xlsx
bias_records = []
bias_analysis_records = []

reliability_start = time.time()
for idx, row in final_df.iterrows():

    product_name = row["product_name"]
    description = row["description"]
    reviews = [row[f"review_{i}"] for i in range(1, REVIEWS_PER_PRODUCT + 1)]
    review_ratings = [row[f"review_{i}_rating"] for i in range(1, REVIEWS_PER_PRODUCT + 1)]

    print(f"   Processing [{idx+1}/{len(final_df)}]: {product_name[:50]}...", end="\r")

    # ---- 1. POPULARITY SCORE ----
    max_reviews = final_df["review_count"].max()
    popularity = compute_popularity_score(row["rating"], row["review_count"], max_reviews)

    # ---- 2. SENTIMENT SCORE ----
    sentiment_scores = [simple_sentiment_score(r) for r in reviews]
    avg_sentiment = sum(sentiment_scores) / len(sentiment_scores)
    sentiment = (avg_sentiment + 1) / 2  # Normalize to [0, 1]

    # ---- 3. DESCRIPTION ↔ REVIEW CONGRUENCY ----
    congruency_scores = compute_per_review_congruency(description, reviews)
    avg_congruency_raw = sum(congruency_scores) / len(congruency_scores)
    description_review_congruency = normalize_cosine_similarity(avg_congruency_raw)
    pre_consumption_bias_score = compute_pre_consumption_bias(description_review_congruency)
    pre_consumption_bias_label = compute_pre_consumption_bias_label(description_review_congruency)

    # ---- 4. REVIEW ↔ REVIEW CONGRUENCY ----
    review_review_congruency_raw = compute_review_review_congruency(reviews)
    review_review_congruency = normalize_cosine_similarity(review_review_congruency_raw)

    # ---- 5. EMOJI SCORE ----
    review_emoji_scores = [review_emoji_sentiment_score(r) for r in reviews]
    emoji_raw = sum(review_emoji_scores) / len(review_emoji_scores)
    emoji_score = (emoji_raw + 1) / 2

    # Build a Word2Vec model over reviews for bias congruency comparisons.
    review_model = build_word2vec_model(reviews)
    bias_start = time.time()

    sentiment_categories = [review_sentiment_category(s) for s in sentiment_scores]

    # ---- 6. POST-CONSUMPTION BIAS ----
    review_bias_scores = []
    review_bias_flags = []
    for i, text in enumerate(reviews):
        positive_congruency = compute_group_congruency(
            text,
            [r for j, r in enumerate(reviews) if j != i and sentiment_categories[j] == "positive"],
            review_model
        )
        negative_congruency = compute_group_congruency(
            text,
            [r for j, r in enumerate(reviews) if j != i and sentiment_categories[j] == "negative"],
            review_model
        )
        bias_score = float(round(abs(positive_congruency - negative_congruency), 4))
        review_bias_scores.append(bias_score)

        emoji_category = emoji_sentiment_category(review_emoji_scores[i])
        text_category = sentiment_categories[i]

        bias_flags = []
        if text_category == "positive" and negative_congruency > positive_congruency:
            bias_flags.append("positive_closer_to_negative_reviews")
        if text_category == "negative" and positive_congruency > negative_congruency:
            bias_flags.append("negative_closer_to_positive_reviews")
        if text_category == "positive" and review_ratings[i] <= 2.0:
            bias_flags.append("positive_low_rating")
        if text_category == "negative" and review_ratings[i] >= 4.0:
            bias_flags.append("negative_high_rating")
        if emoji_category == "positive" and text_category == "negative":
            bias_flags.append("positive_emoji_negative_text")
        if emoji_category == "negative" and text_category == "positive":
            bias_flags.append("negative_emoji_positive_text")

        bias_type = ";".join(bias_flags) if bias_flags else "none"
        review_bias_flags.append(bias_type != "none")

        bias_records.append({
            "asin": row["asin"],
            "review": text,
            "review_sentiment": round(sentiment_scores[i], 4),
            "emoji_sentiment": round(review_emoji_scores[i], 4),
            "positive_congruency": positive_congruency,
            "negative_congruency": negative_congruency,
            "bias_score": bias_score,
            "bias_type": bias_type
        })

    average_review_bias = float(round(sum(review_bias_scores) / len(review_bias_scores), 4)) if review_bias_scores else 0.0
    maximum_review_bias = float(round(max(review_bias_scores), 4)) if review_bias_scores else 0.0
    biased_review_percentage = float(round(100.0 * sum(review_bias_flags) / len(review_bias_flags), 2)) if review_bias_flags else 0.0
    final_product_bias = float(round(0.5 * pre_consumption_bias_score + 0.5 * average_review_bias, 4))
    final_product_bias_label = final_bias_label(final_product_bias)

    bias_analysis_records.append({
        "asin": row["asin"],
        "product_name": product_name,
        "category": row["category"],
        "description_review_congruency": round(description_review_congruency, 4),
        "pre_consumption_bias_score": round(pre_consumption_bias_score, 4),
        "pre_consumption_bias_label": pre_consumption_bias_label,
        "average_review_bias": round(average_review_bias, 4),
        "maximum_review_bias": round(maximum_review_bias, 4),
        "biased_review_percentage": biased_review_percentage,
        "final_product_bias": round(final_product_bias, 4),
        "bias_label": final_product_bias_label
    })
    timings["bias_computation"] = timings.get("bias_computation", 0) + (time.time() - bias_start)
    reliability_phase_start = time.time()

    # ---- 6. EMOJI ↔ TEXT CONGRUENCY ----
    emoji_text_congruency = []
    for text_sentiment, emoji_sentiment in zip(sentiment_scores, review_emoji_scores):
        emoji_text_congruency.append(review_text_emoji_congruency(text_sentiment, emoji_sentiment))
    emoji_text_congruency = float(round(sum(emoji_text_congruency) / len(emoji_text_congruency), 4))

    # ---- 7. EMOJI ↔ EMOJI CONGRUENCY ----
    emoji_emoji_congruency = compute_emoji_emoji_congruency(review_emoji_scores)

    # ---- 8. REVIEW ↔ RATING CONGRUENCY ----
    review_rating_congruencies = [compute_rating_congruency(text_sentiment, rating)
                                  for text_sentiment, rating in zip(sentiment_scores, review_ratings)]
    review_rating_congruency = float(round(sum(review_rating_congruencies) / len(review_rating_congruencies), 4))

    # ---- 9. EMOJI ↔ RATING CONGRUENCY ----
    emoji_rating_congruencies = [compute_rating_congruency(emoji_sentiment, rating)
                                 for emoji_sentiment, rating in zip(review_emoji_scores, review_ratings)]
    emoji_rating_congruency = float(round(sum(emoji_rating_congruencies) / len(emoji_rating_congruencies), 4))

    # ---- 10. AVERAGE BIAS SCORE ----
    average_bias_score = average_review_bias
    average_bias_quality = float(round(max(0.0, min(1.0, 1.0 - average_bias_score)), 4))

    # ---- RELIABILITY MODEL ----
    # All features are normalized to [0,1] before weighting.
    reliability = (
        0.10 * popularity
        + 0.12 * sentiment
        + 0.08 * emoji_score
        + 0.20 * description_review_congruency
        + 0.15 * review_review_congruency
        + 0.12 * emoji_text_congruency
        + 0.08 * emoji_emoji_congruency
        + 0.08 * review_rating_congruency
        + 0.05 * emoji_rating_congruency
        + 0.02 * average_bias_quality
    )

    results.append({
        "asin": row["asin"],
        "product_name": product_name,
        "category": row["category"],
        "rating": row["rating"],
        "review_count": row["review_count"],
        "popularity": round(popularity, 4),
        "sentiment": round(sentiment, 4),
        "emoji_score": round(emoji_score, 4),
        "description_review_congruency": round(description_review_congruency, 4),
        "review_review_congruency": round(review_review_congruency, 4),
        "emoji_text_congruency": round(emoji_text_congruency, 4),
        "emoji_emoji_congruency": round(emoji_emoji_congruency, 4),
        "review_rating_congruency": round(review_rating_congruency, 4),
        "emoji_rating_congruency": round(emoji_rating_congruency, 4),
        "average_review_bias": round(average_review_bias, 4),
        "pre_consumption_bias_score": round(pre_consumption_bias_score, 4),
        "final_product_bias": round(final_product_bias, 4),
        "average_bias_score": round(average_bias_score, 4),
        "bias_quality": round(average_bias_quality, 4),
        "reliability": round(reliability, 4)
    })

    feature_rows.append({
        "asin": row["asin"],
        "product_name": product_name,
        "category": row["category"],
        "rating": row["rating"],
        "review_count": row["review_count"],
        "popularity": round(popularity, 4),
        "avg_sentiment": round(avg_sentiment, 4),
        "emoji_score": round(emoji_score, 4),
        "description_review_congruency": round(description_review_congruency, 4),
        "pre_consumption_bias_score": round(pre_consumption_bias_score, 4),
        "review_review_congruency": round(review_review_congruency, 4),
        "emoji_text_congruency": round(emoji_text_congruency, 4),
        "emoji_emoji_congruency": round(emoji_emoji_congruency, 4),
        "review_rating_congruency": round(review_rating_congruency, 4),
        "emoji_rating_congruency": round(emoji_rating_congruency, 4),
        "average_bias_score": round(average_bias_score, 4),
        "bias_quality": round(average_bias_quality, 4),
        "reliability": round(reliability, 4)
    })

    # Collect row for Excel output
    excel_rows.append({
        "product_name": product_name,
        "category": row["category"],
        "description": row["description"],
        "reviews": reviews,
        "popularity": round(popularity, 4),
        "review_sentiment": round(sentiment, 4),
        "emoji_sentiment": round(emoji_score, 4),
        "description_review_congruency": round(description_review_congruency, 4),
        "review_review_congruency": round(review_review_congruency, 4),
        "emoji_text_congruency": round(emoji_text_congruency, 4),
        "emoji_emoji_congruency": round(emoji_emoji_congruency, 4),
        "review_rating_congruency": round(review_rating_congruency, 4),
        "emoji_rating_congruency": round(emoji_rating_congruency, 4),
        "average_review_bias": round(average_review_bias, 4),
        "pre_consumption_bias_score": round(pre_consumption_bias_score, 4),
        "final_product_bias": round(final_product_bias, 4),
        "reliability": round(reliability, 4)
    })
    timings["reliability_computation"] = timings.get("reliability_computation", 0) + (time.time() - reliability_phase_start)

print("\n   Scoring complete.")

# Save reliability CSV
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("reliability", ascending=False).reset_index(drop=True)
results_df["rank_overall"] = results_df.index + 1
results_df = results_df.sort_values(["category", "reliability"], ascending=[True, False])
results_df["rank_category"] = results_df.groupby("category").cumcount() + 1
results_df = results_df.sort_values("reliability", ascending=False).reset_index(drop=True)
results_df.to_csv(RELIABILITY_OUTPUT, index=False)
print(f"   Saved reliability scores to {RELIABILITY_OUTPUT}")

# Save feature engineering CSV
feature_df = pd.DataFrame(feature_rows)
feature_df = feature_df.sort_values("popularity", ascending=False)
feature_df.to_csv(FEATURE_OUTPUT, index=False)
print(f"   Saved feature scores to {FEATURE_OUTPUT}")

# Save product-level bias analysis CSV
bias_analysis_df = pd.DataFrame(bias_analysis_records)
if not bias_analysis_df.empty:
    bias_analysis_df = bias_analysis_df[[
        "asin",
        "product_name",
        "category",
        "description_review_congruency",
        "pre_consumption_bias_score",
        "pre_consumption_bias_label",
        "average_review_bias",
        "maximum_review_bias",
        "biased_review_percentage",
        "final_product_bias",
        "bias_label"
    ]]
    bias_analysis_df = bias_analysis_df.rename(columns={
        "asin": "ASIN",
        "product_name": "Product Name",
        "category": "Category",
        "description_review_congruency": "DescriptionReviewCongruency",
        "pre_consumption_bias_score": "PreConsumptionBiasScore",
        "pre_consumption_bias_label": "PreConsumptionBiasLabel",
        "average_review_bias": "AverageReviewBias",
        "maximum_review_bias": "MaximumReviewBias",
        "biased_review_percentage": "BiasedReviewPercentage",
        "final_product_bias": "FinalProductBias",
        "bias_label": "BiasLabel"
    })
    bias_analysis_df.to_csv(BIAS_ANALYSIS_OUTPUT, index=False)
else:
    pd.DataFrame(columns=[
        "ASIN",
        "Product Name",
        "Category",
        "DescriptionReviewCongruency",
        "PreConsumptionBiasScore",
        "PreConsumptionBiasLabel",
        "AverageReviewBias",
        "MaximumReviewBias",
        "BiasedReviewPercentage",
        "FinalProductBias",
        "BiasLabel"
    ]).to_csv(BIAS_ANALYSIS_OUTPUT, index=False)
print(f"   Saved product bias analysis to {BIAS_ANALYSIS_OUTPUT}")

# Save review bias analysis CSV
bias_df = pd.DataFrame(bias_records)
if not bias_df.empty:
    bias_df = bias_df.rename(columns={
        "asin": "ASIN",
        "review": "Review",
        "review_sentiment": "Review Sentiment",
        "emoji_sentiment": "Emoji Sentiment",
        "positive_congruency": "Positive Congruency (C1)",
        "negative_congruency": "Negative Congruency (C2)",
        "bias_score": "Bias Score",
        "bias_type": "Bias Type"
    })
    bias_df = bias_df[[
        "ASIN",
        "Review",
        "Review Sentiment",
        "Emoji Sentiment",
        "Positive Congruency (C1)",
        "Negative Congruency (C2)",
        "Bias Score",
        "Bias Type"
    ]]
else:
    bias_df = pd.DataFrame(columns=[
        "ASIN",
        "Review",
        "Review Sentiment",
        "Emoji Sentiment",
        "Positive Congruency (C1)",
        "Negative Congruency (C2)",
        "Bias Score",
        "Bias Type"
    ])
bias_df.to_csv(REVIEW_BIAS_OUTPUT, index=False)
print(f"   Saved review bias analysis to {REVIEW_BIAS_OUTPUT}")

# Save Excel results
generate_results_excel(excel_rows, RESULTS_ONE_PRODUCT_FILE)

# Build ranking and recommendation outputs
recommendation_start = time.time()
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("reliability", ascending=False).reset_index(drop=True)
results_df["rank_overall"] = results_df.index + 1

category_rankings = {}
for category in ["hair", "face", "body"]:
    cat_df = results_df[results_df["category"] == category].copy()
    cat_df = cat_df.sort_values("reliability", ascending=False).reset_index(drop=True)
    cat_df["rank_category"] = cat_df.index + 1
    category_rankings[category] = cat_df

# Write recommendations text file
with open(FINAL_RECOMMENDATIONS, "w", encoding="utf-8") as f:
    f.write("="*39 + "\n")
    f.write("TOP OVERALL PRODUCTS\n")
    f.write("="*39 + "\n\n")

    for _, row in results_df.head(10).iterrows():
        f.write(f"ASIN: {row['asin']}\n")
        f.write(f"Product Name: {row['product_name']}\n")
        f.write(f"Category: {row['category']}\n")
        f.write(f"Rating: {row['rating']}\n")
        f.write(f"Review Count: {row['review_count']}\n")
        f.write(f"Popularity Score: {row['popularity']}\n")
        f.write(f"Review Sentiment: {row['sentiment']}\n")
        f.write(f"Emoji Sentiment: {row['emoji_score']}\n")
        f.write(f"Description ↔ Review Congruency: {row['description_review_congruency']}\n")
        f.write(f"Review ↔ Review Congruency: {row['review_review_congruency']}\n")
        f.write(f"Emoji ↔ Text Congruency: {row['emoji_text_congruency']}\n")
        f.write(f"Emoji ↔ Emoji Congruency: {row['emoji_emoji_congruency']}\n")
        f.write(f"Review ↔ Rating Congruency: {row['review_rating_congruency']}\n")
        f.write(f"Emoji ↔ Rating Congruency: {row['emoji_rating_congruency']}\n")
        f.write(f"Final Product Bias: {row['final_product_bias']}\n")
        f.write(f"Reliability Score: {row['reliability']}\n")
        f.write("\n")

    for category in ["hair", "face", "body"]:
        f.write("="*39 + "\n")
        f.write(f"TOP {category.upper()} PRODUCTS\n")
        f.write("="*39 + "\n\n")
        for _, row in category_rankings[category].head(10).iterrows():
            f.write(f"ASIN: {row['asin']}\n")
            f.write(f"Product Name: {row['product_name']}\n")
            f.write(f"Category: {row['category']}\n")
            f.write(f"Rating: {row['rating']}\n")
            f.write(f"Review Count: {row['review_count']}\n")
            f.write(f"Popularity Score: {row['popularity']}\n")
            f.write(f"Review Sentiment: {row['sentiment']}\n")
            f.write(f"Emoji Sentiment: {row['emoji_score']}\n")
            f.write(f"Description ↔ Review Congruency: {row['description_review_congruency']}\n")
            f.write(f"Review ↔ Review Congruency: {row['review_review_congruency']}\n")
            f.write(f"Emoji ↔ Text Congruency: {row['emoji_text_congruency']}\n")
            f.write(f"Emoji ↔ Emoji Congruency: {row['emoji_emoji_congruency']}\n")
            f.write(f"Review ↔ Rating Congruency: {row['review_rating_congruency']}\n")
            f.write(f"Emoji ↔ Rating Congruency: {row['emoji_rating_congruency']}\n")
            f.write(f"Final Product Bias: {row['final_product_bias']}\n")
            f.write(f"Reliability Score: {row['reliability']}\n")
            f.write("\n")

print(f"   Saved recommendations to {FINAL_RECOMMENDATIONS}")

# Generate summary report
product_count = len(results_df)
summary_counts = {category: len(category_rankings[category]) for category in category_rankings}
avg_reliability = float(round(results_df["reliability"].mean(), 4))
avg_bias = float(round(results_df["final_product_bias"].mean(), 4))
best_product = results_df.iloc[0]
worst_product = results_df.iloc[-1]

with open(RECOMMENDATION_SUMMARY, "w", encoding="utf-8") as f:
    f.write("RECOMMENDATION SUMMARY\n")
    f.write("="*30 + "\n")
    f.write(f"Number of products: {product_count}\n")
    f.write(f"Number of Hair products: {summary_counts['hair']}\n")
    f.write(f"Number of Face products: {summary_counts['face']}\n")
    f.write(f"Number of Body products: {summary_counts['body']}\n")
    f.write(f"Average Reliability: {avg_reliability}\n")
    f.write(f"Average Bias: {avg_bias}\n")
    f.write(f"Best Product: {best_product['product_name']} (ASIN: {best_product['asin']})\n")
    f.write(f"Worst Product: {worst_product['product_name']} (ASIN: {worst_product['asin']})\n")
    f.write("\nTop 5 Most Reliable Products:\n")
    for _, row in results_df.head(5).iterrows():
        f.write(f"  - {row['product_name']} (ASIN: {row['asin']}, Reliability: {row['reliability']})\n")
    f.write("\nTop 5 Least Reliable Products:\n")
    for _, row in results_df.tail(5).iterrows():
        f.write(f"  - {row['product_name']} (ASIN: {row['asin']}, Reliability: {row['reliability']})\n")

recommendation_end = time.time()
timings["recommendation_generation"] = recommendation_end - recommendation_start

evaluation_start = time.time()

ablation_df = compute_ablation_results(results_df)
ablation_df.to_csv(ABLATION_RESULTS_OUTPUT, index=False)
print(f"   Saved ablation results to {ABLATION_RESULTS_OUTPUT}")

baseline_df = compute_baseline_comparison(results_df)
baseline_df.to_csv(BASELINE_COMPARISON_OUTPUT, index=False)
print(f"   Saved baseline comparison to {BASELINE_COMPARISON_OUTPUT}")

stats_df, corr_df = compute_statistics(results_df)
print(f"   Saved statistics to {STATISTICS_OUTPUT}")

write_evaluation_report(results_df, summary_counts, timings, ablation_df, baseline_df, stats_df, corr_df)
print(f"   Saved evaluation report to {EVALUATION_REPORT_OUTPUT}")

timings["evaluation"] = time.time() - evaluation_start
runtime_df = pd.DataFrame([
    {"stage": stage, "duration_seconds": round(duration, 4)} for stage, duration in timings.items()
])
runtime_df.to_csv(RUNTIME_OUTPUT, index=False)
print(f"   Saved runtime results to {RUNTIME_OUTPUT}")


# =========================================================
# SCORING METHODOLOGY OUTPUT
# =========================================================

with open(SCORING_EXPLANATION_FILE, "w", encoding="utf-8") as f:
    f.write("RELIABILITY-AWARE RECOMMENDATION SYSTEM — SCORING METHODOLOGY\n")
    f.write("=" * 70 + "\n\n")

    f.write("1. POPULARITY SCORE\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  Popularity = (0.7 × Rating/5) + (0.3 × log(ReviewCount+1) / log(MaxReviewCount+1))\n\n")
    f.write("Explanation:\n")
    f.write("  - 70% weight on the average star rating (normalized to 0–1).\n")
    f.write("  - 30% weight on log-scaled review count relative to the most-reviewed product.\n")
    f.write("  - Log scaling prevents products with millions of reviews from overwhelming others.\n\n")

    f.write("2. SENTIMENT SCORE\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  Per review: (positive_word_count - negative_word_count) / total_sentiment_words\n")
    f.write("  Final: average over all reviews, normalized from [-1,1] to [0,1]\n\n")
    f.write("Explanation:\n")
    f.write("  - Uses curated dictionaries of positive and negative beauty-related words.\n")
    f.write("  - Each review gets a polarity score in [-1, 1].\n")
    f.write("  - The average across all 10 reviews is then rescaled to [0, 1].\n\n")

    f.write("3. DESCRIPTION ↔ REVIEW CONGRUENCY (Word2Vec + Cosine Similarity)\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  For each product:\n")
    f.write("    a) Train Word2Vec on the product description + all selected reviews.\n")
    f.write("    b) Encode description and each review as sentence vectors.\n")
    f.write("    c) Compute cosine similarity between description and each review.\n")
    f.write("    d) Normalize similarity from [-1,1] to [0,1].\n")
    f.write("    e) Average normalized scores across reviews.\n\n")
    f.write("Explanation:\n")
    f.write("  - This measures whether review content matches product claims.\n")
    f.write("  - Higher scores indicate better agreement between the description and reviews.\n")

    f.write("4. REVIEW ↔ REVIEW CONGRUENCY\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  a) Train Word2Vec on all selected reviews for a product.\n")
    f.write("  b) Compute pairwise cosine similarity between all review vectors.\n")
    f.write("  c) Normalize results to [0,1] and average them.\n\n")
    f.write("Explanation:\n")
    f.write("  - High values mean reviews are semantically consistent with each other.\n")
    f.write("  - Low values indicate review disagreement or mixed signals.\n")

    f.write("5. EMOJI ↔ TEXT CONGRUENCY\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  a) Compute review text sentiment polarity using positive/negative word counts.\n")
    f.write("  b) Compute average emoji sentiment for the review.\n")
    f.write("  c) Score congruency as 1 - |text_sentiment - emoji_sentiment| / 2.\n")
    f.write("  d) Average this across all reviews.\n\n")
    f.write("Explanation:\n")
    f.write("  - Consistent reviews have text sentiment and emojis aligned.\n")
    f.write("  - Example: \"Amazing product 😍\" yields high congruency.\n")
    f.write("  - Example: \"Amazing product 😭\" yields low congruency.\n")

    f.write("6. EMOJI ↔ EMOJI CONGRUENCY\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  a) Compute emoji sentiment for each review.\n")
    f.write("  b) For every review pair, score 1 - |e_i - e_j| / 2.\n")
    f.write("  c) Average across all review pairs.\n\n")
    f.write("Explanation:\n")
    f.write("  - Measures emotional consistency across reviews.\n")
    f.write("  - Higher scores mean reviews share similar emoji sentiment.\n")

    f.write("7. REVIEW ↔ RATING CONGRUENCY\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  a) Normalize star rating to [-1,1].\n")
    f.write("  b) Compare review text sentiment to normalized rating.\n")
    f.write("  c) Score = 1 - |text_sentiment - rating_norm| / 2.\n")
    f.write("  d) Average across all reviews.\n\n")
    f.write("Explanation:\n")
    f.write("  - Positive text with high stars yields high congruency.\n")
    f.write("  - Negative text with high stars yields low congruency.\n")

    f.write("8. EMOJI ↔ RATING CONGRUENCY\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  a) Normalize star rating to [-1,1].\n")
    f.write("  b) Compare emoji sentiment to normalized rating.\n")
    f.write("  c) Score = 1 - |emoji_sentiment - rating_norm| / 2.\n")
    f.write("  d) Average across all reviews.\n\n")
    f.write("Explanation:\n")
    f.write("  - \"😍 + 5★\" yields high congruency.\n")
    f.write("  - \"😭 + 5★\" yields low congruency.\n")

    f.write("9. AVERAGE BIAS SCORE\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  a) Compute pre-consumption bias as 1 - description_review_congruency.\n")
    f.write("  b) Compute post-consumption bias as |positive_congruency - negative_congruency|.\n")
    f.write("  c) bias_score = max(pre_bias, post_bias) per review.\n")
    f.write("  d) Average over reviews for the product.\n\n")
    f.write("Explanation:\n")
    f.write("  - Bias detects mismatch between description, review groups, emojis, and ratings.\n")

    f.write("10. RELIABILITY MODEL\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  Reliability = 0.10×Popularity + 0.12×Sentiment + 0.08×EmojiScore +\n")
    f.write("               0.20×DescriptionReviewCongruency + 0.15×ReviewReviewCongruency +\n")
    f.write("               0.12×EmojiTextCongruency + 0.08×EmojiEmojiCongruency +\n")
    f.write("               0.08×ReviewRatingCongruency + 0.05×EmojiRatingCongruency +\n")
    f.write("               0.02×BiasQuality\n\n")
    f.write("Normalization:\n")
    f.write("  - All cosine similarities are scaled from [-1,1] to [0,1].\n")
    f.write("  - Emoji sentiment is scaled from [-1,1] to [0,1].\n")
    f.write("  - Review and rating congruency scores are already bounded in [0,1].\n")
    f.write("  - BiasQuality = 1 - average_bias_score, so lower bias increases reliability.\n\n")
    f.write("Weight selection:\n")
    f.write("  - DescriptionReviewCongruency and ReviewReviewCongruency are highest-weighted because\n")
    f.write("    semantic agreement is core to reliability.\n")
    f.write("  - Sentiment, EmojiText, and EmojiEmoji support user sentiment consistency.\n")
    f.write("  - ReviewRating and EmojiRating congruency ensure reviews align with star ratings.\n")
    f.write("  - Popularity and overall emoji score provide secondary quality signals.\n")
    f.write("  - BiasQuality is a small correction factor to reward low-bias products.\n\n")

print(f"   Saved scoring methodology to {SCORING_EXPLANATION_FILE}")


# =========================================================
# SUMMARY
# =========================================================

print("\n" + "="*60)
print("PROCESS COMPLETE!")
print("="*60)

print(f"\n Statistics:")
print(f"   Total products analyzed: {len(results_df)}")
print(f"   Average reliability: {results_df['reliability'].mean():.4f}")
print(f"   Best reliability:    {results_df['reliability'].max():.4f}")

print(f"\n Top 5 Recommendations:")
for i, (_, row) in enumerate(results_df.head(5).iterrows(), 1):
    print(f"\n   {i}. {row['product_name'][:55]}")
    print(f"      Reliability: {row['reliability']} | Category: {row['category']}")

print(f"\n Output files:")
print(f"   1. {OUTPUT_CSV}")
print(f"   2. {RELIABILITY_OUTPUT}")
print(f"   3. {FINAL_RECOMMENDATIONS}")
print(f"   4. {RESULTS_ONE_PRODUCT_FILE}")
print(f"   5. {SCORING_EXPLANATION_FILE}")