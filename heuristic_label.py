"""
TakeMeter — Heuristic Labeler (no API needed)
Labels real r/nba posts using rule-based patterns matching the taxonomy.
Produces dataset.csv immediately. Run label_with_groq.py later to verify.

Run: /opt/anaconda3/bin/python3 heuristic_label.py
"""
import json, csv, re, random

OUTDIR = "/Users/jonathandiaz/Library/Application Support/Claude/local-agent-mode-sessions/c031958f-1d00-4b91-91ac-79f8ef9d4a41/7e1bfdcb-38eb-4b29-8269-be54ba8512ef/local_c0896ba8-2bab-4857-9666-3442922a5fa3/outputs"

with open(f"{OUTDIR}/raw_reddit_posts.json", encoding="utf-8") as f:
    posts = json.load(f)

random.seed(42)
random.shuffle(posts)

# ── Heuristic classifiers ─────────────────────────────────────────────────

def count_numbers(text):
    """Count numeric tokens (including decimals and percentages)."""
    return len(re.findall(r'\b\d+\.?\d*%?\b', text))

def count_caps_words(text):
    """Count fully-capitalized words (3+ chars)."""
    return len(re.findall(r'\b[A-Z]{3,}\b', text))

def has_stat_terms(text):
    t = text.lower()
    stat_terms = [
        "ts%", "true shooting", "per 100", "offensive rating", "defensive rating",
        "ortg", "drtg", "net rating", "win share", "bpm", "vorp", "raptor",
        "efficiency", "per game", "field goal", "three point", "assist ratio",
        "turnover rate", "usage rate", "box plus", "value over replacement",
        "advanced stat", "according to", "statistically", "historically",
        "compared to", "in nba history", "all time", "per 36", "per 48",
        "sample size", "correlation", "regression"
    ]
    return any(term in t for term in stat_terms)

def is_reaction(text):
    t_lower = text.lower()
    caps_words = count_caps_words(text)
    exclamations = text.count("!")
    # Strong reaction signals
    reaction_phrases = [
        "lmao", "lmfao", "omg", "oh my god", "holy shit", "wtf", "lol",
        "bruh", "bro ", "i can't", "i cannot", "i'm crying", "im crying",
        "screaming", "dead 💀", "no way", "what the", "game thread",
        "let's go", "lets go", "let's fucking go", "we won", "we lost",
        "my heart", "i love this", "this is unreal", "unbelievable",
        "as a fan", "as a [a-z]+ fan", "year[s]? of", "since [0-9]",
        "i've been", "i have been", "first time", "all my life"
    ]
    has_reaction = any(phrase in t_lower for phrase in reaction_phrases)
    # Short + emotional = reaction
    short_emotional = (len(text) < 150 and (exclamations >= 2 or caps_words >= 2))
    # Many caps + exclamations
    caps_heavy = caps_words >= 4 or (caps_words >= 2 and exclamations >= 3)
    return has_reaction or short_emotional or caps_heavy

def is_analysis(text):
    t_lower = text.lower()
    num_count = count_numbers(text)
    # Need multiple numbers OR stat terms with at least one number
    has_stats = has_stat_terms(t_lower)
    multi_numbers = num_count >= 3
    stat_with_number = has_stats and num_count >= 1
    # Long analytical post with numbers
    long_with_numbers = len(text) > 200 and num_count >= 4
    return multi_numbers or stat_with_number or long_with_numbers

def label(text):
    """Returns: 'analysis', 'hot_take', or 'reaction'. None = skip."""
    # Skip very short, deleted, or URL-only posts
    if len(text) < 65 or text.startswith("http"):
        return None
    # Skip posts that are mostly quotes/removed
    if text.startswith(">") and len(text) < 150:
        return None

    if is_reaction(text):
        return "reaction"
    if is_analysis(text):
        return "analysis"
    # Hot take: opinionated statement without strong stats
    # Must have enough words to be a real claim
    words = text.split()
    if len(words) >= 10:
        return "hot_take"
    return None

# ── Label all posts ────────────────────────────────────────────────────────
labeled = {"analysis": [], "hot_take": [], "reaction": []}
skipped = 0

for post in posts:
    result = label(post["text"])
    if result is None:
        skipped += 1
    else:
        labeled[result].append(post["text"])

print("Raw label counts (before balancing):")
for k, v in labeled.items():
    print(f"  {k}: {len(v)}")
print(f"  skipped: {skipped}")

# ── Balance targets ────────────────────────────────────────────────────────
# Real r/nba has fewer analytical posts — use what we have, target 210+
analysis_n  = min(len(labeled["analysis"]),  60)   # limited by real data availability
hot_take_n  = min(len(labeled["hot_take"]),  70)   # 60+70+70 = 200
reaction_n  = min(len(labeled["reaction"]),  70)   # matches spec minimum

print(f"\nDataset targets: analysis={analysis_n}, hot_take={hot_take_n}, reaction={reaction_n}")
total = analysis_n + hot_take_n + reaction_n
print(f"Total examples: {total}")

if total < 200:
    print("WARNING: fewer than 200 examples — consider lowering filter thresholds")

# ── Build and shuffle dataset ──────────────────────────────────────────────
rows = []
for lbl, n in [("analysis", analysis_n), ("hot_take", hot_take_n), ("reaction", reaction_n)]:
    for text in labeled[lbl][:n]:
        rows.append({"text": text, "label": lbl, "notes": "real r/nba post, rule-based label"})

random.shuffle(rows)

out_path = f"{OUTDIR}/dataset.csv"
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["text", "label", "notes"])
    writer.writeheader()
    writer.writerows(rows)

from collections import Counter
dist = Counter(r["label"] for r in rows)
print(f"\nSaved {len(rows)} examples to dataset.csv")
print(f"Distribution: {dict(dist)}")
print("\nSample analysis posts:")
for r in [r for r in rows if r["label"] == "analysis"][:3]:
    print(f"  → {r['text'][:120]}")
print("\nSample hot_takes:")
for r in [r for r in rows if r["label"] == "hot_take"][:3]:
    print(f"  → {r['text'][:120]}")
print("\nSample reactions:")
for r in [r for r in rows if r["label"] == "reaction"][:3]:
    print(f"  → {r['text'][:120]}")
print("\nDone. Upload dataset.csv to Colab to run the starter notebook.")
