import pandas as pd
import json
import re
import numpy as np
from collections import defaultdict
from math import log
import warnings

warnings.filterwarnings('ignore')

# =========================================================
# INPUT / OUTPUT FILES
# =========================================================

META_FILE = "meta_All_Beauty.jsonl"

REVIEWS_FILE = "All_Beauty.jsonl"

OUTPUT_CSV = "amazon_beauty_recommendation_dataset.csv"

RELIABILITY_OUTPUT = "reliability_scores.csv"

FINAL_RECOMMENDATIONS = "top_recommendations.txt"

REVIEW_BIAS_OUTPUT = "review_bias_analysis.csv"

# =========================================================
# CONFIG
# =========================================================

TARGET_PRODUCTS = {
    "hair": 50,
    "face": 50,
    "body": 50
}

REVIEWS_PER_PRODUCT = 10

RELIABILITY_THRESHOLD = 0.60

# =========================================================
# POSITIVE WORDS
# =========================================================

POSITIVE_WORDS = {

    'good', 'great', 'excellent', 'amazing',
    'love', 'perfect', 'wonderful', 'best',
    'fantastic', 'awesome', 'beautiful',
    'happy', 'satisfied', 'recommend',
    'worth', 'soft', 'smooth',
    'hydrating', 'moisturizing',
    'gentle', 'effective', 'works',
    'result', 'improve', 'clear',
    'clean', 'fresh', 'nice',
    'lovely', 'favorite',
    'impressed', 'quality'
}

# =========================================================
# NEGATIVE WORDS
# =========================================================

NEGATIVE_WORDS = {

    'bad', 'worst', 'terrible',
    'awful', 'hate',
    'disappointed', 'waste',
    'useless', 'damage',
    'break', 'breakout',
    'irritate', 'allergic',
    'dry', 'drying',
    'greasy', 'sticky',
    'chemical', 'burn',
    'pain', 'return',
    'refund', 'fake',
    'scam', 'horrible',
    'smell'
}

# =========================================================
# EMOJI SENTIMENT
# =========================================================

EMOJI_SENTIMENT = {

    # Positive emojis
    '😍': 1.0,
    '❤️': 1.0,
    '✨': 0.8,
    '💯': 0.9,
    '🔥': 0.8,
    '😊': 0.7,
    '👍': 0.6,
    '💪': 0.6,
    '🎉': 0.7,
    '⭐': 0.7,
    '🌟': 0.8,
    '💖': 0.9,
    '💕': 0.8,
    '🌸': 0.6,
    '✅': 0.5,

    # Negative emojis
    '😭': -0.9,
    '😡': -1.0,
    '🤮': -1.0,
    '👎': -0.8,
    '💔': -0.8,
    '😤': -0.7,
    '😠': -0.8,
    '💀': -0.6,
    '🤬': -1.0,
    '😒': -0.5,

    # Neutral emojis
    '😐': 0.0,
    '🤔': -0.2,
    '😕': -0.3
}

# =========================================================
# CATEGORY KEYWORDS
# =========================================================

CATEGORY_KEYWORDS = {

    "hair": [

        "shampoo",
        "conditioner",
        "hair oil",
        "hair mask",
        "hair serum",
        "hair spray",
        "hair cream",
        "hair care",
        "hair treatment"
    ],

    "face": [

        "face wash",
        "cleanser",
        "moisturizer",
        "serum",
        "sunscreen",
        "face cream",
        "facial cleanser",
        "toner",
        "face mask",
        "facial"
    ],

    "body": [

        "body wash",
        "body lotion",
        "soap",
        "body cream",
        "body butter",
        "body scrub",
        "body care",
        "body oil",
        "lotion"
    ]
}

# =========================================================
# CHECK IF TEXT HAS EMOJI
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

    return bool(
        emoji_pattern.search(text)
    )

# =========================================================
# EXTRACT EMOJIS
# =========================================================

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

# =========================================================
# SIMPLE SENTIMENT SCORE
# =========================================================

def simple_sentiment_score(text):

    if not text:
        return 0.0

    text_lower = text.lower()

    words = set(
        re.findall(
            r'\b[a-z]+\b',
            text_lower
        )
    )

    pos_count = sum(

        1

        for w in words

        if w in POSITIVE_WORDS
    )

    neg_count = sum(

        1

        for w in words

        if w in NEGATIVE_WORDS
    )

    total = pos_count + neg_count

    if total == 0:
        return 0.0

    return (
        pos_count - neg_count
    ) / total

# =========================================================
# EMOJI SENTIMENT SCORE
# =========================================================

def emoji_sentiment_score(reviews):

    if not reviews:
        return 0.0

    total_score = 0

    emoji_count = 0

    for review in reviews:

        emojis = extract_emojis(review)

        for emoji in emojis:

            score = EMOJI_SENTIMENT.get(
                emoji,
                0.0
            )

            total_score += score

            emoji_count += 1

    if emoji_count == 0:
        return 0.0

    return total_score / emoji_count

# =========================================================
# JACCARD SIMILARITY
# =========================================================

def jaccard_similarity(text1, text2):

    if not text1 or not text2:
        return 0.5

    words1 = set(
        re.findall(
            r'\b[a-z]+\b',
            text1.lower()
        )
    )

    words2 = set(
        re.findall(
            r'\b[a-z]+\b',
            text2.lower()
        )
    )

    if not words1 or not words2:
        return 0.5

    intersection = words1.intersection(words2)

    union = words1.union(words2)

    return len(intersection) / len(union)

# =========================================================
# AVERAGE CONGRUENCY
# =========================================================

def average_congruency(
    target_review,
    review_group
):

    if not review_group:
        return 0.0

    similarities = []

    for review in review_group:

        sim = jaccard_similarity(
            target_review,
            review
        )

        similarities.append(sim)

    return (
        sum(similarities)
        / len(similarities)
    )

# =========================================================
# NORMALIZE TEXT
# =========================================================

def normalize_text(text):

    if not isinstance(text, str):

        text = str(text)

    text = text.lower()

    text = re.sub(
        r'[^a-z0-9\s]',
        '',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text[:2000]

# =========================================================
# LOAD PRODUCT METADATA
# =========================================================

print("\n" + "="*60)

print("RELIABILITY-AWARE RECOMMENDATION SYSTEM")

print("="*60)

print("\nSTEP 1: Loading products...")

products = []

with open(
    META_FILE,
    "r",
    encoding="utf-8"
) as f:

    for i, line in enumerate(f):

        if i % 10000 == 0 and i > 0:

            print(
                f"Processed {i} products...",
                end="\r"
            )

        try:

            item = json.loads(line)

            asin = (
                item.get("parent_asin")
                or item.get("asin")
            )

            title = item.get(
                "title",
                ""
            )

            if not asin or not title:
                continue

            title_lower = title.lower()

            category = None

            for cat, keywords in CATEGORY_KEYWORDS.items():

                if any(
                    kw in title_lower
                    for kw in keywords
                ):

                    category = cat
                    break

            if not category:
                continue

            rating = item.get(
                "average_rating",
                3.0
            )

            if rating is None:
                rating = 3.0

            try:
                rating = float(rating)

            except:
                rating = 3.0

            rating_count = item.get(
                "rating_number",
                0
            )

            if rating_count is None:
                rating_count = 0

            description = item.get(
                "description",
                ""
            )

            if isinstance(description, list):

                description = " ".join(
                    description
                )

            description = str(
                description
            ).strip()

            if (
                not description
                or len(description) < 20
            ):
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

print(f"\nLoaded {len(products)} products")

# =========================================================
# CREATE DATAFRAME
# =========================================================

products_df = pd.DataFrame(products)

products_df = products_df.drop_duplicates(
    subset=["asin"]
)

products_df = products_df.sort_values(
    "rating_count",
    ascending=False
)

print("\nCategory distribution:")

print(
    products_df["category"]
    .value_counts()
)

# =========================================================
# SELECT PRODUCTS
# =========================================================

print("\nSTEP 2: Selecting top products...")

selected = []

for category, target in TARGET_PRODUCTS.items():

    cat_df = products_df[
        products_df["category"] == category
    ].head(target)

    selected.append(cat_df)

    print(
        f"{category}: {len(cat_df)} selected"
    )

selected_df = pd.concat(selected)

selected_asins = set(
    selected_df["asin"]
)

print(
    f"\nTotal selected: {len(selected_df)}"
)

# =========================================================
# LOAD REVIEWS
# =========================================================

print("\nSTEP 3: Loading reviews...")

reviews_map = defaultdict(list)

with open(
    REVIEWS_FILE,
    "r",
    encoding="utf-8"
) as f:

    for i, line in enumerate(f):

        if i % 50000 == 0 and i > 0:

            print(
                f"Processed {i} reviews...",
                end="\r"
            )

        try:

            review = json.loads(line)

            asin = (
                review.get("parent_asin")
                or review.get("asin")
            )

            if asin not in selected_asins:
                continue

            text = review.get(
                "text",
                ""
            )

            if not text or len(text) < 20:
                continue

            reviews_map[asin].append(
                str(text).strip()
            )

        except:
            continue

print(
    f"\nLoaded reviews for "
    f"{len(reviews_map)} products"
)

# =========================================================
# BUILD DATASET
# =========================================================

print("\nSTEP 4: Building dataset...")

final_rows = []

for _, row in selected_df.iterrows():

    asin = row["asin"]

    reviews = reviews_map.get(
        asin,
        []
    )

    if len(reviews) < REVIEWS_PER_PRODUCT:
        continue

    reviews = list(
        dict.fromkeys(reviews)
    )

    emoji_first = sorted(

        reviews,

        key=lambda x:
            contains_emoji(x),

        reverse=True
    )

    top_reviews = emoji_first[
        :REVIEWS_PER_PRODUCT
    ]

    row_data = {

        "asin":
            asin,

        "product_name":
            row["title"],

        "category":
            row["category"],

        "rating":
            row["rating"],

        "review_count":
            row["rating_count"],

        "description":
            normalize_text(
                row["description"]
            )
    }

    for i, review in enumerate(
        top_reviews,
        1
    ):

        row_data[
            f"review_{i}"
        ] = review

    final_rows.append(row_data)

final_df = pd.DataFrame(final_rows)

final_df.to_csv(
    OUTPUT_CSV,
    index=False
)

print(
    f"Saved {len(final_df)} products "
    f"to {OUTPUT_CSV}"
)

# =========================================================
# STEP 5: RELIABILITY ANALYSIS
# =========================================================

print("\n" + "="*60)

print("STEP 5: Computing Reliability Scores")

print("="*60)

results = []

review_bias_results = []

for idx, row in final_df.iterrows():

    description = row["description"]

    reviews = [

        row[f"review_{i}"]

        for i in range(
            1,
            REVIEWS_PER_PRODUCT + 1
        )
    ]

    # =====================================================
    # SPLIT REVIEWS
    # =====================================================

    positive_reviews = []

    negative_reviews = []

    neutral_reviews = []

    for review in reviews:

        score = simple_sentiment_score(review)

        if score > 0:

            positive_reviews.append(review)

        elif score < 0:

            negative_reviews.append(review)

        else:

            neutral_reviews.append(review)

    # =====================================================
    # COMBINED REVIEWS
    # =====================================================

    all_reviews_text = " ".join(reviews)

    # =====================================================
    # REVIEW LEVEL BIAS
    # =====================================================

    for review in reviews:

        review_sentiment = simple_sentiment_score(
            review
        )

        positive_congruency = average_congruency(
            review,
            positive_reviews
        )

        negative_congruency = average_congruency(
            review,
            negative_reviews
        )

        bias_type = "none"

        rating = row["rating"]

        # =================================================
        # POSITIVE REVIEW MATCHING NEGATIVES
        # =================================================

        if review_sentiment > 0:

            if (
                negative_congruency
                >
                positive_congruency
            ):

                bias_type = (
                    "post_consumption_bias"
                )

        # =================================================
        # NEGATIVE REVIEW MATCHING POSITIVES
        # =================================================

        elif review_sentiment < 0:

            if (
                positive_congruency
                >
                negative_congruency
            ):

                bias_type = (
                    "post_consumption_bias"
                )

        # =================================================
        # POSITIVE TEXT + LOW RATING
        # =================================================

        if (
            review_sentiment > 0
            and rating <= 2
        ):

            bias_type = (
                "rating_sentiment_mismatch"
            )

        # =================================================
        # NEGATIVE TEXT + HIGH RATING
        # =================================================

        if (
            review_sentiment < 0
            and rating >= 4
        ):

            bias_type = (
                "rating_sentiment_mismatch"
            )

        # =================================================
        # BIAS SCORE
        # =================================================

        bias_score = 0.0

        if bias_type != "none":

            bias_score = abs(

                positive_congruency

                -

                negative_congruency
            )

        review_bias_results.append({

            "asin":
                row["asin"],

            "review":
                review,

            "review_sentiment":
                round(
                    review_sentiment,
                    3
                ),

            "positive_congruency":
                round(
                    positive_congruency,
                    3
                ),

            "negative_congruency":
                round(
                    negative_congruency,
                    3
                ),

            "bias_type":
                bias_type,

            "bias_score":
                round(
                    bias_score,
                    3
                )
        })

    # =====================================================
    # POPULARITY SCORE
    # =====================================================

    max_reviews = final_df[
        "review_count"
    ].max()

    popularity = (

        (row["rating"] / 5.0) * 0.7

        +

        (
            log(
                row["review_count"] + 1
            )

            /

            log(max_reviews + 1)
        ) * 0.3
    )

    # =====================================================
    # SENTIMENT SCORE
    # =====================================================

    sentiment_scores = [

        simple_sentiment_score(r)

        for r in reviews
    ]

    avg_sentiment = (

        sum(sentiment_scores)

        /

        len(sentiment_scores)
    )

    sentiment = (
        avg_sentiment + 1
    ) / 2

    # =====================================================
    # TEXT CONGRUENCY
    # =====================================================

    congruency_raw = jaccard_similarity(

        description,

        all_reviews_text
    )

    congruency = congruency_raw

    # =====================================================
    # EMOJI SCORE
    # =====================================================

    emoji_raw = emoji_sentiment_score(
        reviews
    )

    emoji_score = (
        emoji_raw + 1
    ) / 2

    # =====================================================
    # PRODUCT LEVEL BIAS
    # =====================================================

    product_bias_scores = []

    for result in review_bias_results:

        if result["asin"] == row["asin"]:

            product_bias_scores.append(
                result["bias_score"]
            )

    average_bias = (

        sum(product_bias_scores)

        /

        len(product_bias_scores)

    ) if product_bias_scores else 0.0

    # =====================================================
    # FINAL RELIABILITY SCORE
    # =====================================================

    reliability = (

        0.18 * popularity

        +

        0.22 * sentiment

        +

        0.30 * congruency

        +

        0.15 * emoji_score

        +

        0.15 * (1 - average_bias)
    )

    results.append({

        "product":
            row["product_name"],

        "category":
            row["category"],

        "rating":
            row["rating"],

        "popularity":
            round(popularity, 3),

        "sentiment":
            round(sentiment, 3),

        "congruency":
            round(congruency, 3),

        "emoji":
            round(emoji_score, 3),

        "average_bias":
            round(average_bias, 3),

        "reliability":
            round(reliability, 3)
    })

# =========================================================
# SAVE RELIABILITY SCORES
# =========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "reliability",
    ascending=False
)

results_df.to_csv(
    RELIABILITY_OUTPUT,
    index=False
)

# =========================================================
# SAVE REVIEW BIAS ANALYSIS
# =========================================================

bias_df = pd.DataFrame(
    review_bias_results
)

bias_df.to_csv(
    REVIEW_BIAS_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print(
    f"\nSaved reliability scores to "
    f"{RELIABILITY_OUTPUT}"
)

print(
    f"Saved bias analysis to "
    f"{REVIEW_BIAS_OUTPUT}"
)

# =========================================================
# STEP 6: FINAL RECOMMENDATIONS
# =========================================================

print("\n" + "="*60)

print("STEP 6: Final Recommendations")

print("="*60)

with open(
    FINAL_RECOMMENDATIONS,
    "w",
    encoding="utf-8"
) as f:

    f.write("="*70 + "\n")

    f.write(
        "RELIABILITY-AWARE PRODUCT "
        "RECOMMENDATIONS\n"
    )

    f.write("="*70 + "\n\n")

    # =====================================================
    # TOP OVERALL
    # =====================================================

    f.write(
        "TOP 20 MOST RELIABLE PRODUCTS\n"
    )

    f.write("-"*70 + "\n")

    for i, (_, row) in enumerate(

        results_df.head(20).iterrows(),

        1
    ):

        f.write(
            f"\n{i}. "
            f"{row['product'][:70]}\n"
        )

        f.write(
            f"Category: {row['category']} "
            f"| ⭐ {row['rating']}/5\n"
        )

        f.write(
            f"Reliability Score: "
            f"{row['reliability']}\n"
        )

        f.write(

            f"Popularity:{row['popularity']} "

            f"| Sentiment:{row['sentiment']} "

            f"| Congruency:{row['congruency']} "

            f"| Emoji:{row['emoji']} "

            f"| Bias:{row['average_bias']}\n"
        )

    # =====================================================
    # CATEGORY WISE
    # =====================================================

    for category in [

        "hair",
        "face",
        "body"
    ]:

        cat_df = results_df[
            results_df["category"] == category
        ].head(10)

        if len(cat_df) > 0:

            f.write(
                f"\n\nTOP 10 "
                f"{category.upper()} PRODUCTS\n"
            )

            f.write("-"*70 + "\n")

            for i, (_, row) in enumerate(

                cat_df.iterrows(),

                1
            ):

                f.write(
                    f"\n{i}. "
                    f"{row['product'][:70]}\n"
                )

                f.write(
                    f"Reliability:"
                    f" {row['reliability']} "
                    f"| ⭐ {row['rating']}/5\n"
                )

print(
    f"Saved recommendations to "
    f"{FINAL_RECOMMENDATIONS}"
)

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "="*60)

print("PROCESS COMPLETE!")

print("="*60)

print(f"\nStatistics:")

print(
    f"Total products analyzed: "
    f"{len(results_df)}"
)

print(
    f"Average reliability: "
    f"{results_df['reliability'].mean():.3f}"
)

print(
    f"Best reliability: "
    f"{results_df['reliability'].max():.3f}"
)

print(f"\nTop 5 Recommendations:")

for i, (_, row) in enumerate(

    results_df.head(5).iterrows(),

    1
):

    print(
        f"\n{i}. "
        f"{row['product'][:55]}"
    )

    print(
        f"Reliability:"
        f" {row['reliability']} "

        f"| Category:"
        f" {row['category']}"
    )

print(f"\nOutput files:")

print(f"1. {OUTPUT_CSV}")

print(f"2. {RELIABILITY_OUTPUT}")

print(f"3. {FINAL_RECOMMENDATIONS}")

print(f"4. {REVIEW_BIAS_OUTPUT}")

print("\n" + "="*60)

print("DONE")

print("="*60)