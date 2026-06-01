import pandas as pd
import json
import re
import numpy as np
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
FINAL_RECOMMENDATIONS = "top_recommendations.txt"
REVIEW_BIAS_OUTPUT = "review_bias_analysis.csv"
SCORING_EXPLANATION_FILE = "scoring_methodology.txt"
RESULTS_ONE_PRODUCT_FILE = "results_for_one_product.xlsx"

TARGET_PRODUCTS = {
    "hair": 50,
    "face": 50,
    "body": 50
}

REVIEWS_PER_PRODUCT = 10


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


def emoji_sentiment_score(reviews):
    if not reviews:
        return 0.0

    total_score = 0
    emoji_count = 0

    for review in reviews:
        emojis = extract_emojis(review)
        for emoji in emojis:
            score = EMOJI_SENTIMENT.get(emoji, 0.0)
            total_score += score
            emoji_count += 1

    if emoji_count == 0:
        return 0.0

    return total_score / emoji_count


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
    Generate a styled Excel workbook matching the
    results_for_one_product template structure.

    Each row = one product.
    Columns:
      - Description/Reviews (product name)
      - Popularity Score
      - Sentiment Polarity
      - Text-to-text congruency 1 ... Text-to-text congruency 10
      - Emoji Score
      - Reliability Score
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"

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

    # --- Define headers ---
    headers = (
        ["Description/Reviews", "Popularity Score", "Sentiment Polarity"]
        + [f"Text-to-text congruency {i}" for i in range(1, REVIEWS_PER_PRODUCT + 1)]
        + ["Emoji Score", "Reliability Score"]
    )

    # Write headers
    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    # Freeze header row
    ws.freeze_panes = "A2"

    # Alternating row colors
    fill_light = PatternFill(start_color="DDEEFF", end_color="DDEEFF", fill_type="solid")
    fill_white = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

    # Write data rows
    for row_idx, result in enumerate(results_rows, 2):
        row_fill = fill_light if row_idx % 2 == 0 else fill_white

        values = (
            [result["product_name"], result["popularity"], result["sentiment"]]
            + result["congruency_scores"]  # list of 10 scores
            + [result["emoji_score"], result["reliability"]]
        )

        for col_idx, value in enumerate(values, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.fill = row_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border

    # Adjust column widths
    ws.column_dimensions["A"].width = 45  # product name
    for col_idx in range(2, len(headers) + 1):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = 18

    wb.save(output_path)
    print(f"   Saved results Excel to {output_path}")


# =========================================================
# STEP 1: LOAD PRODUCTS
# =========================================================

print("\n" + "="*60)
print("RELIABILITY-AWARE RECOMMENDATION SYSTEM")
print("Word2Vec + Cosine Similarity for Text Congruency")
print("="*60)

print("\n STEP 1: Loading products...")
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

print("\n Category distribution:")
print(products_df["category"].value_counts())


# =========================================================
# STEP 2: SELECT TOP PRODUCTS
# =========================================================

print("\n STEP 2: Selecting top products...")
selected = []

for category, target in TARGET_PRODUCTS.items():
    cat_df = products_df[products_df["category"] == category].head(target)
    selected.append(cat_df)
    print(f"   {category}: {len(cat_df)} selected")

selected_df = pd.concat(selected)
selected_asins = set(selected_df["asin"])

print(f"   Total selected: {len(selected_df)}")


# =========================================================
# STEP 3: LOAD REVIEWS
# =========================================================

print("\n STEP 3: Loading reviews...")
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

            reviews_map[asin].append(str(text).strip())

        except:
            continue

print(f"\n   Loaded reviews for {len(reviews_map)} products")


# =========================================================
# STEP 4: BUILD DATASET
# =========================================================

print("\n STEP 4: Building dataset...")
final_rows = []

for _, row in selected_df.iterrows():
    asin = row["asin"]
    reviews = reviews_map.get(asin, [])

    if len(reviews) < REVIEWS_PER_PRODUCT:
        continue

    reviews = list(dict.fromkeys(reviews))

    # Prioritize reviews with emojis
    emoji_first = sorted(reviews, key=lambda x: contains_emoji(x), reverse=True)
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
        row_data[f"review_{i}"] = review

    final_rows.append(row_data)

final_df = pd.DataFrame(final_rows)
final_df.to_csv(OUTPUT_CSV, index=False)

print(f"   Saved {len(final_df)} products to {OUTPUT_CSV}")


# =========================================================
# STEP 5: COMPUTE RELIABILITY SCORES
# (Word2Vec + Cosine Similarity replaces Jaccard)
# =========================================================

print("\n" + "="*60)
print("STEP 5: Computing Reliability Scores")
print("(Word2Vec + Cosine Similarity for Text Congruency)")
print("="*60)

results = []
excel_rows = []  # Rows for results_for_one_product.xlsx

for idx, row in final_df.iterrows():

    product_name = row["product_name"]
    description = row["description"]
    reviews = [row[f"review_{i}"] for i in range(1, REVIEWS_PER_PRODUCT + 1)]

    print(f"   Processing [{idx+1}/{len(final_df)}]: {product_name[:50]}...", end="\r")

    # ---- 1. POPULARITY SCORE ----
    max_reviews = final_df["review_count"].max()
    popularity = (
        (row["rating"] / 5.0) * 0.7
        + (log(row["review_count"] + 1) / log(max_reviews + 1)) * 0.3
    )

    # ---- 2. SENTIMENT SCORE ----
    sentiment_scores = [simple_sentiment_score(r) for r in reviews]
    avg_sentiment = sum(sentiment_scores) / len(sentiment_scores)
    sentiment = (avg_sentiment + 1) / 2  # Normalize to [0, 1]

    # ---- 3. TEXT CONGRUENCY: Word2Vec + Cosine Similarity ----
    # Returns list of 10 per-review scores (description <-> each review)
    congruency_scores = compute_per_review_congruency(description, reviews)

    # Average congruency across all reviews for the reliability formula
    avg_congruency = sum(congruency_scores) / len(congruency_scores)
    # Clamp to [0, 1] in case of floating point edge cases
    avg_congruency = max(0.0, min(1.0, avg_congruency))

    # ---- 4. EMOJI SCORE ----
    emoji_raw = emoji_sentiment_score(reviews)
    emoji_score = (emoji_raw + 1) / 2

    # ---- FINAL RELIABILITY SCORE ----
    reliability = (
        0.20 * popularity
        + 0.25 * sentiment
        + 0.35 * avg_congruency
        + 0.20 * emoji_score
    )

    results.append({
        "product": product_name,
        "category": row["category"],
        "rating": row["rating"],
        "popularity": round(popularity, 4),
        "sentiment": round(sentiment, 4),
        "avg_congruency": round(avg_congruency, 4),
        "emoji": round(emoji_score, 4),
        "reliability": round(reliability, 4)
    })

    # Collect row for Excel output
    excel_rows.append({
        "product_name": product_name,
        "popularity": round(popularity, 4),
        "sentiment": round(avg_sentiment, 4),   # raw sentiment polarity
        "congruency_scores": congruency_scores,  # list of 10 scores
        "emoji_score": round(emoji_score, 4),
        "reliability": round(reliability, 4)
    })

print("\n   Scoring complete.")

# Save reliability CSV
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("reliability", ascending=False)
results_df.to_csv(RELIABILITY_OUTPUT, index=False)
print(f"   Saved reliability scores to {RELIABILITY_OUTPUT}")

# Save Excel results
generate_results_excel(excel_rows, RESULTS_ONE_PRODUCT_FILE)


# =========================================================
# STEP 6: FINAL RECOMMENDATIONS
# =========================================================

print("\n" + "="*60)
print(" STEP 6: Final Recommendations")
print("="*60)

with open(FINAL_RECOMMENDATIONS, "w", encoding="utf-8") as f:
    f.write("="*70 + "\n")
    f.write("RELIABILITY-AWARE PRODUCT RECOMMENDATIONS\n")
    f.write("Method: Popularity + Sentiment + Word2Vec Congruency + Emoji\n")
    f.write("="*70 + "\n\n")

    f.write(" TOP 20 MOST RELIABLE PRODUCTS\n")
    f.write("-"*70 + "\n")
    for i, (_, row) in enumerate(results_df.head(20).iterrows(), 1):
        f.write(f"\n{i}. {row['product'][:70]}\n")
        f.write(f"   Category: {row['category']} | ⭐ {row['rating']}/5\n")
        f.write(f"   Reliability Score: {row['reliability']}\n")
        f.write(
            f"   → Popularity:{row['popularity']} | "
            f"Sentiment:{row['sentiment']} | "
            f"Congruency(avg):{row['avg_congruency']} | "
            f"Emoji:{row['emoji']}\n"
        )

    for category in ["hair", "face", "body"]:
        cat_df = results_df[results_df["category"] == category].head(10)
        if len(cat_df) > 0:
            f.write(f"\n\n TOP 10 {category.upper()} PRODUCTS\n")
            f.write("-"*70 + "\n")
            for i, (_, row) in enumerate(cat_df.iterrows(), 1):
                f.write(f"\n{i}. {row['product'][:70]}\n")
                f.write(f"   Reliability: {row['reliability']} | ⭐ {row['rating']}/5\n")

print(f"   Saved recommendations to {FINAL_RECOMMENDATIONS}")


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

    f.write("3. TEXT CONGRUENCY SCORE (Word2Vec + Cosine Similarity)\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  For each product:\n")
    f.write("    a) Build a Word2Vec model (vector_size=100, window=5) trained on\n")
    f.write("       the product description + all 10 reviews.\n")
    f.write("    b) Represent each text as the mean of its word vectors (sentence vector).\n")
    f.write("    c) Compute cosine similarity between description vector and each review vector:\n")
    f.write("         congruency_i = cosine_similarity(desc_vector, review_i_vector)\n")
    f.write("    d) Average congruency = mean(congruency_1 ... congruency_10)\n\n")
    f.write("Explanation:\n")
    f.write("  - Cosine similarity measures the angle between two vectors (0=unrelated, 1=identical).\n")
    f.write("  - Word2Vec captures semantic meaning, not just word overlap.\n")
    f.write("  - Per-review scores are stored individually in results_for_one_product.xlsx.\n")
    f.write("  - The average is used in the final reliability formula.\n\n")

    f.write("4. EMOJI SCORE\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  Raw = average sentiment value of all emojis found across all reviews\n")
    f.write("  Final = (raw + 1) / 2   [normalized from [-1,1] to [0,1]]\n\n")
    f.write("Explanation:\n")
    f.write("  - Each emoji is mapped to a sentiment value in [-1, 1].\n")
    f.write("  - The average of all emoji scores across 10 reviews is computed.\n")
    f.write("  - If no emojis are present, score defaults to 0.5 (neutral) after normalization.\n\n")

    f.write("5. FINAL RELIABILITY SCORE\n")
    f.write("-" * 50 + "\n")
    f.write("Formula:\n")
    f.write("  Reliability = 0.20 × Popularity\n")
    f.write("              + 0.25 × Sentiment\n")
    f.write("              + 0.35 × Avg_Congruency\n")
    f.write("              + 0.20 × Emoji\n\n")
    f.write("Weight rationale:\n")
    f.write("  - Congruency (35%): Highest weight — measures alignment between claims and reviews.\n")
    f.write("  - Sentiment (25%): Captures review tone across the full review set.\n")
    f.write("  - Popularity (20%): Balances rating quality and quantity.\n")
    f.write("  - Emoji (20%): Supplementary emotional signal from emoji usage.\n")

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
    print(f"\n   {i}. {row['product'][:55]}")
    print(f"      Reliability: {row['reliability']} | Category: {row['category']}")

print(f"\n Output files:")
print(f"   1. {OUTPUT_CSV}")
print(f"   2. {RELIABILITY_OUTPUT}")
print(f"   3. {FINAL_RECOMMENDATIONS}")
print(f"   4. {RESULTS_ONE_PRODUCT_FILE}")
print(f"   5. {SCORING_EXPLANATION_FILE}")