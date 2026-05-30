import pandas as pd
import json
import re
import numpy as np
from collections import defaultdict
from math import log
import warnings
warnings.filterwarnings('ignore')

#input and output file paths

META_FILE = "meta_All_Beauty.jsonl"
REVIEWS_FILE = "All_Beauty.jsonl"
OUTPUT_CSV = "amazon_beauty_recommendation_dataset.csv"
RELIABILITY_OUTPUT = "reliability_scores.csv"
FINAL_RECOMMENDATIONS = "top_recommendations.txt"
REVIEW_BIAS_OUTPUT = "review_bias_analysis.csv"
SCORING_EXPLANATION_FILE = "scoring_methodology.txt"

TARGET_PRODUCTS = {
    "hair": 50,
    "face": 50,
    "body": 50
}

REVIEWS_PER_PRODUCT = 10


#data for sentinemt analysis

# Positive words dictionary
POSITIVE_WORDS = {
    'good', 'great', 'excellent', 'amazing', 'love', 'perfect', 'wonderful',
    'best', 'fantastic', 'awesome', 'beautiful', 'happy', 'satisfied',
    'recommend', 'worth', 'soft', 'smooth', 'hydrating', 'moisturizing',
    'gentle', 'effective', 'works', 'result', 'improve', 'clear', 'clean',
    'fresh', 'nice', 'lovely', 'favorite', 'impressed', 'quality'
}

# Negative words dictionary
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

#for categorizing the products

CATEGORY_KEYWORDS = {
    "hair": ["shampoo", "conditioner", "hair oil", "hair mask", "hair serum", 
             "hair spray", "hair cream", "hair care", "hair treatment"],
    "face": ["face wash", "cleanser", "moisturizer", "serum", "sunscreen", 
             "face cream", "facial cleanser", "toner", "face mask", "facial"],
    "body": ["body wash", "body lotion", "soap", "body cream", "body butter", 
             "body scrub", "body care", "body oil", "lotion"]
}

#Check if text has emojis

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

#Extract all emojis from text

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


#Calculate sentiment based on word counting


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
    
    # Returns value between -1 and 1
    return (pos_count - neg_count) / total


#Calculate sentiment from emojis in reviews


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

#congruency score using jaccard similarity

def jaccard_similarity(text1, text2):
    if not text1 or not text2:
        return 0.5
    
    # Convert to sets of words
    words1 = set(re.findall(r'\b[a-z]+\b', text1.lower()))
    words2 = set(re.findall(r'\b[a-z]+\b', text2.lower()))
    
    if not words1 or not words2:
        return 0.5
    
    # Jaccard similarity = intersection / union
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union)

#calculating the congruency for both types of reviews

def average_congruency(target_review, review_group):

    if not review_group:
        return 0.0

    similarities = []

    for review in review_group:

        sim = jaccard_similarity(
            target_review,
            review
        )

        similarities.append(sim)

    return sum(similarities) / len(similarities)


# Basic text normalization

def normalize_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:2000]

# loading product metadta

print("\n" + "="*60)
print("RELIABILITY-AWARE RECOMMENDATION SYSTEM")
print("NO DOWNLOADS REQUIRED - Using built-in methods")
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
            
            # Detect category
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

# Remove duplicates
products_df = pd.DataFrame(products)
products_df = products_df.drop_duplicates(subset=["asin"])
products_df = products_df.sort_values("rating_count", ascending=False)

print("\n Category distribution:")
print(products_df["category"].value_counts())

#selecting products on the basis we need

print("\n STEP 2: Selecting top products...")
selected = []

for category, target in TARGET_PRODUCTS.items():
    cat_df = products_df[products_df["category"] == category].head(target)
    selected.append(cat_df)
    print(f"   {category}: {len(cat_df)} selected")

selected_df = pd.concat(selected)
selected_asins = set(selected_df["asin"])

print(f"  Total selected: {len(selected_df)}")

# loading the reviews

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

#building the dataset with reviews and product info

print("\n STEP 4: Building dataset...")
final_rows = []

for _, row in selected_df.iterrows():
    asin = row["asin"]
    reviews = reviews_map.get(asin, [])
    
    if len(reviews) < REVIEWS_PER_PRODUCT:
        continue
    
    # Remove duplicates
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

print(f"  Saved {len(final_df)} products to {OUTPUT_CSV}")

# using all the methods to compute reliability scores for each product and generate recommendations

print("\n" + "="*60)
print("STEP 5: Computing Reliability Scores")
print("(Using Jaccard Similarity + Word Sentiment + Emojis)")
print("="*60)

results = []

review_bias_results = []

for idx, row in final_df.iterrows():
    # Extract data
    description = row["description"]
    reviews = [row[f"review_{i}"] for i in range(1, REVIEWS_PER_PRODUCT + 1)]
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
        all_reviews_text = " ".join(reviews)

        review_sentiment = simple_sentiment_score(review)

        positive_congruency = average_congruency(
            review,
            positive_reviews
        )

        negative_congruency = average_congruency(
            review,
            negative_reviews
        )
    
    # 1. POPULARITY SCORE
    max_reviews = final_df["review_count"].max()
    popularity = (row["rating"] / 5.0) * 0.7 + (log(row["review_count"] + 1) / log(max_reviews + 1)) * 0.3
    
    # 2. SENTIMENT SCORE using word counting
    sentiment_scores = [simple_sentiment_score(r) for r in reviews]
    avg_sentiment = sum(sentiment_scores) / len(sentiment_scores)
    sentiment = (avg_sentiment + 1) / 2  # Normalize to [0,1]
    
    # 3. CONGRUENCY SCORE using Jaccard similarity
    congruency_raw = jaccard_similarity(description, all_reviews_text)
    congruency = (congruency_raw + 1) / 2 if congruency_raw <= 1 else 1.0
    
    # 4. EMOJI SCORE
    emoji_raw = emoji_sentiment_score(reviews)
    emoji_score = (emoji_raw + 1) / 2
    
    # FINAL RELIABILITY SCORE
    reliability = (
        0.20 * popularity +
        0.25 * sentiment +
        0.35 * congruency +
        0.20 * emoji_score
    )
    
    results.append({
        "product": row["product_name"],
        "category": row["category"],
        "rating": row["rating"],
        "popularity": round(popularity, 3),
        "sentiment": round(sentiment, 3),
        "congruency": round(congruency, 3),
        "emoji": round(emoji_score, 3),
        "reliability": round(reliability, 3)
    })

# Create results DataFrame
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("reliability", ascending=False)
results_df.to_csv(RELIABILITY_OUTPUT, index=False)

print(f"\n   Saved reliability scores to {RELIABILITY_OUTPUT}")

#generating reccomendations based on the reliability scores and other factors

print("\n" + "="*60)
print(" STEP 6: Final Recommendations")
print("="*60)

with open(FINAL_RECOMMENDATIONS, "w", encoding="utf-8") as f:
    f.write("="*70 + "\n")
    f.write("RELIABILITY-AWARE PRODUCT RECOMMENDATIONS\n")
    f.write("Based on: Popularity + Sentiment + Congruency + Emoji Analysis\n")
    f.write("="*70 + "\n\n")
    
    # Top 20 overall
    f.write(" TOP 20 MOST RELIABLE PRODUCTS\n")
    f.write("-"*70 + "\n")
    for i, (_, row) in enumerate(results_df.head(20).iterrows(), 1):
        f.write(f"\n{i}. {row['product'][:70]}\n")
        f.write(f"   Category: {row['category']} | ⭐ {row['rating']}/5\n")
        f.write(f"   Reliability Score: {row['reliability']}\n")
        f.write(f"   → Popularity:{row['popularity']} | Sentiment:{row['sentiment']} | Congruency:{row['congruency']} | Emoji:{row['emoji']}\n")
    
    # By category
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
# PRINT SUMMARY
# =========================================================

print("\n" + "="*60)
print("PROCESS COMPLETE!")
print("="*60)

print(f"\n📊 Statistics:")
print(f"   Total products analyzed: {len(results_df)}")
print(f"   Average reliability: {results_df['reliability'].mean():.3f}")
print(f"   Best reliability: {results_df['reliability'].max():.3f}")

print(f"\n Top 5 Recommendations:")
for i, (_, row) in enumerate(results_df.head(5).iterrows(), 1):
    print(f"\n   {i}. {row['product'][:55]}")
    print(f"      Reliability: {row['reliability']} | Category: {row['category']}")

print(f"\n Output files:")
print(f"   1. {OUTPUT_CSV}")
print(f"   2. {RELIABILITY_OUTPUT}")
print(f"   3. {FINAL_RECOMMENDATIONS}")


# =========================================================
# SCORING METHODOLOGY OUTPUT
# =========================================================

with open(SCORING_EXPLANATION_FILE, "w", encoding="utf-8") as f:
    f.write("RELIABILITY-AWARE RECOMMENDATION SYSTEM\n")
    f.write("=" * 70 + "\n\n")
    f.write("POPULARITY SCORE\n")
    f.write("Popularity = (0.7 * Rating/5) + (0.3 * log(ReviewCount+1)/log(MaxReviewCount+1))\n\n")
    f.write("SENTIMENT SCORE\n")
    f.write("Computed using positive and negative word dictionaries.\n\n")
    f.write("TEXT CONGRUENCY SCORE\n")
    f.write("Uses Jaccard Similarity between description and reviews.\n\n")
    f.write("EMOJI SCORE\n")
    f.write("Computed from emoji sentiment dictionary.\n\n")
    f.write("FINAL RELIABILITY SCORE\n")
    f.write("0.20*Popularity + 0.25*Sentiment + 0.35*Congruency + 0.20*Emoji\n")

print("\n" + "="*60)
print("DONE")
print("="*60)