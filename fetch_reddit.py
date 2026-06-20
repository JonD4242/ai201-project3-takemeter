"""
TakeMeter — Real r/nba Data Collection via Pullpush.io
Fetches actual r/nba posts and comments from the Pushshift archive.
Run: /opt/anaconda3/bin/python3 fetch_reddit.py
"""
import json, time, urllib.request

BASE = "https://api.pullpush.io/reddit"

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "takemeter-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read())
    except Exception as e:
        print(f"  ERROR: {e}")
        return {"data": []}

collected = []

def add(text, source):
    text = text.strip()
    if (60 < len(text) < 580
            and text not in ("[deleted]", "[removed]", "")
            and not text.startswith("http")
            and sum(c.isalpha() for c in text) > 30):
        collected.append({"text": text[:580], "source": source})

# ── 1. Top posts (self-text) — good for analysis & hot_take ──────────────────
print("Fetching top r/nba submission posts...")
for score_thresh in [5000, 1000, 500]:
    url = (f"{BASE}/submission/search/?subreddit=nba&size=100"
           f"&sort_type=score&sort=desc&score=%3E{score_thresh}&is_self=true")
    data = fetch(url)
    for item in data.get("data", []):
        selftext = (item.get("selftext") or "").strip()
        title = (item.get("title") or "").strip()
        if len(selftext) > 80:
            add(selftext, f"submission/{item.get('id','')}")
        elif len(title) > 70:
            add(title, f"title/{item.get('id','')}")
    print(f"  score>{score_thresh}: {len(collected)} total so far")
    time.sleep(1)

print("Fetching more recent posts...")
for before in ["", "&before=1700000000", "&before=1680000000"]:
    url = f"{BASE}/submission/search/?subreddit=nba&size=100&sort_type=score&sort=desc{before}"
    data = fetch(url)
    for item in data.get("data", []):
        selftext = (item.get("selftext") or "").strip()
        title = (item.get("title") or "").strip()
        if len(selftext) > 80:
            add(selftext, f"submission/{item.get('id','')}")
        elif len(title) > 70:
            add(title, f"title/{item.get('id','')}")
    time.sleep(1)

print(f"Posts so far: {len(collected)}")

# ── 2. Comments — game threads (reactions) ────────────────────────────────────
print("Fetching high-score comments (reactions/hot_takes)...")
for score in [100, 50, 20]:
    url = f"{BASE}/comment/search/?subreddit=nba&size=500&sort_type=score&sort=desc&score=%3E{score}"
    data = fetch(url)
    for item in data.get("data", []):
        body = (item.get("body") or "").strip()
        add(body, f"comment/{item.get('id','')}")
    print(f"  score>{score}: {len(collected)} total")
    time.sleep(1)

print("Fetching recent comments...")
url = f"{BASE}/comment/search/?subreddit=nba&size=500&sort_type=created_utc&sort=desc"
data = fetch(url)
for item in data.get("data", []):
    body = (item.get("body") or "").strip()
    add(body, f"comment_recent/{item.get('id','')}")
time.sleep(1)

# ── Deduplicate ───────────────────────────────────────────────────────────────
seen = set()
deduped = []
for p in collected:
    key = p["text"][:100]
    if key not in seen:
        seen.add(key)
        deduped.append(p)

print(f"\nTotal unique items: {len(deduped)}")
with open("raw_reddit_posts.json", "w", encoding="utf-8") as f:
    json.dump(deduped, f, indent=2, ensure_ascii=False)
print("Saved raw_reddit_posts.json")
print("Next: run label_with_groq.py to build dataset.csv")
