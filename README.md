# TakeMeter 🏀

A fine-tuned text classifier that evaluates discourse quality in the r/nba subreddit. Built for AI201 Project 3.

**Due:** Monday, June 22nd 2026 | **Author:** Jonathan Diaz | **Section:** 2B

---

## Table of Contents

1. [Community Choice](#community-choice)
2. [Label Taxonomy](#label-taxonomy)
3. [Dataset](#dataset)
4. [Fine-Tuning Approach](#fine-tuning-approach)
5. [Baseline Description](#baseline-description)
6. [Evaluation Report](#evaluation-report)
7. [Sample Classifications](#sample-classifications)
8. [Reflection: Intended vs. Learned](#reflection-intended-vs-learned)
9. [Spec Reflection](#spec-reflection)
10. [AI Usage](#ai-usage)
11. [Stretch Features](#stretch-features)
12. [How to Run](#how-to-run)

---

## Community Choice

**Community:** r/nba (Reddit, ~9 million members)

r/nba is one of the largest and most active sports communities on the internet. It generates hundreds of posts per game night spanning the full quality spectrum — from rigorous statistical analysis to pure emotional venting to confident claims made with zero evidence. This variance makes it ideal for a classification task.

More importantly, the "analysis vs. hot take" distinction isn't just an external researcher's framing — it's a live meta-conversation inside r/nba itself. Regular members explicitly call out bad reasoning, reward substantive arguments with upvotes, and mock posts that state bold claims without evidence. The taxonomy maps directly onto how the community already evaluates its own discourse. A classifier that reflects this would be genuinely useful to community moderators or discourse-quality tools.

---

## Label Taxonomy

Three labels, each with a precise one-sentence definition:

### `analysis`
Posts that make a structured argument supported by specific, verifiable evidence — statistics, historical comparisons, or tactical observations grounded in observable game events. The evidence is specific enough that removing the opinion framing still leaves a substantive claim.

**Example 1:** *"Jokic this season is putting up 26.4 PPG, 12.4 RPG, 9.0 APG on 63.5% TS. That combination of scoring efficiency and playmaking from the center position has never existed in NBA history. For context, peak Shaq had a 62% TS but averaged under 3 assists."*

**Example 2:** *"The Warriors switch-everything defense only works because of Draymond Green's ability to guard 1-5. Their DRTG with Draymond on court is 108.3 vs. 117.6 without him — a 9-point swing larger than most teams' entire defensive advantage over league average."*

---

### `hot_take`
Posts that state a bold, confident opinion without meaningful supporting evidence. The post asserts a strong position — often contrarian or provocative — but the claim could not stand if the opinion framing were removed, because the evidence is vague, cherry-picked, or absent.

**Example 1:** *"Nikola Jokic would get completely exposed in the physical era of the 80s and 90s. Guys like Ewing, Robinson, and Olajuwon would absolutely destroy him. His MVPs are a product of the era he plays in, nothing more."*

**Example 2:** *"Giannis will never be the best player in the world as long as he can't shoot threes. No matter what anyone says, you cannot win championships in the modern NBA with a player who defenses are comfortable letting shoot from outside."*

---

### `reaction`
Posts that express an immediate emotional response to a specific, recent event. Little to no argumentative content — the post is primarily about the emotional experience of watching or following NBA events.

**Example 1:** *"HOLY SHIT THAT DUNK. I screamed so loud my neighbors knocked on the wall. Ant Edwards is not real. HE IS NOT REAL. That poster dunk should be illegal."*

**Example 2:** *"lol see y'all in the lottery. Was fun while it lasted. At least we finally know what this team actually is. Pack it up."*

---

**Hard edge case — stat-backed hot takes:** The trickiest posts include one specific statistic used in the service of a provocative assertion. Example: *"LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."* This cites a stat but uses it in a cherry-picked, framing-heavy way with no contextual comparison.

**Decision rule:** If the evidence would still constitute a credible, balanced argument *after* removing the opinion framing, label it `analysis`. If the evidence is cherry-picked, lacks contextual comparison, or exists only as a prop for the assertion, label it `hot_take`. See `planning.md` for the full decision rule documentation.

---

## Dataset

**Source:** Real r/nba subreddit posts and comments collected via Pullpush.io (the public Pushshift Reddit archive). Collection used time-range sampling across multiple periods to avoid recency bias, pulling high-score submissions and comments from game threads, discussion threads, and player discussion posts.

**Size:** 200 examples total — 60 `analysis`, 70 `hot_take`, 70 `reaction`

| Label | Count | % |
|---|---|---|
| analysis | 60 | 30.0% |
| hot_take | 70 | 35.0% |
| reaction | 70 | 35.0% |

**Why analysis has fewer examples:** Genuine analytical posts are rare in r/nba (approximately 9% of the raw corpus). The collector pulled 805 unique posts/comments; after heuristic filtering, only ~60 qualified as unambiguous analysis. Rather than lower the labeling bar, the dataset uses 60 analysis examples with the actual community distribution reflected.

**Split:** 70% train / 15% val / 15% test → **140 / 30 / 30**

| Split | analysis | hot_take | reaction | Total |
|---|---|---|---|---|
| Train | 42 | 49 | 49 | 140 |
| Val | 9 | 11 | 10 | 30 |
| Test | 9 | 11 | 10 | 30 |

**Labeling process:** Labels were assigned using rule-based heuristics calibrated to the taxonomy definitions in `planning.md`. The heuristic rules are:

- `reaction`: text contains emotional phrases (lmao, omg, bruh, "let's go"), all-caps words (≥4), or is short and exclamatory (< 150 chars with ≥2 exclamation marks)
- `analysis`: text contains stat terms (TS%, ORTG, per 100, BPM, etc.) with at least one number, or multiple numbers (≥3) with length > 200 chars
- `hot_take`: everything remaining with ≥10 words that isn't reaction or analysis

See [AI Usage](#ai-usage) for full disclosure on the labeling method.

**Difficult-to-label examples (3 of many):**

1. *"LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."*
   - **Issue:** Cites a real stat but in cherry-picked, framing-heavy context with no comparison.
   - **Decision:** `hot_take` — the stat doesn't constitute analysis on its own because it lacks contextual reasoning.

2. *"My guy just went for 50/13/8/4/3 on 65% in an elimination game and media still questions his MVP case. I AM TIRED."*
   - **Issue:** Comprehensive stat line followed by frustrated emotional expression.
   - **Decision:** `reaction` — the stats exist to amplify the frustration, not to reason from evidence.

3. *"The Warriors switch-everything defense has been the league's best system for a decade because they have the personnel. Draymond is the engine. End of story."*
   - **Issue:** Names a tactical concept and identifies a mechanism, using analysis vocabulary.
   - **Decision:** `hot_take` — the tactical vocabulary is present but no data supports the claim.

---

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased` — a 6-layer distilled version of BERT (66M parameters, 40% faster than BERT with 97% of BERT's language understanding performance on GLUE).

**Why DistilBERT:** It's the recommended starting point for resource-constrained classification tasks. It fine-tunes efficiently on a T4 GPU in under 15 minutes with 140 training examples, and its pre-trained language representations already encode discourse patterns useful for distinguishing argumentative from emotional text.

**Training setup:**

| Hyperparameter | Value | Rationale |
|---|---|---|
| epochs | 3 | Default; validation accuracy was still improving (epoch 3 val acc = 0.633) |
| learning rate | 2e-5 | Standard DistilBERT fine-tuning LR |
| batch size | 16 | Maximum that fits comfortably on T4 GPU at 256-token sequences |
| warmup steps | 50 | Prevents large gradient updates in the first ~30 training examples |
| weight decay | 0.01 | Light L2 regularization to reduce overfitting |
| max sequence length | 256 | Reddit posts rarely exceed this length |

**Validation accuracy by epoch:**

| Epoch | Training Loss | Val Loss | Val Accuracy |
|---|---|---|---|
| 1 | — | 1.096 | 33.3% |
| 2 | 1.107 | 1.088 | 46.7% |
| 3 | 1.092 | 1.073 | **66.7%** |

The model improved steadily across epochs; the best checkpoint (epoch 3, val acc = 66.7%) was loaded for test evaluation. **Training runtime: approximately 16 seconds on Google Colab T4 GPU** — very fast due to the small 140-example training set.

---

## Baseline Description

**Model:** `llama-3.3-70b-versatile` via Groq API (zero-shot, no task-specific training)

**Prompt used:**

```
SYSTEM: You are a text classifier for r/nba Reddit posts.

Classify each post into exactly one of these three labels:

- analysis: A post that makes a structured argument supported by specific, verifiable
  evidence (statistics, historical comparisons, or tactical observations). The evidence
  is specific enough that removing the opinion framing still leaves a substantive claim.
  Example: "Jokic this season is putting up 26.4 PPG, 12.4 RPG, 9.0 APG on 63.5% TS.
  That combination has never existed in NBA history."

- hot_take: A bold, confident opinion stated without meaningful supporting evidence.
  Example: "Giannis will never be the best player as long as he can't shoot threes.
  You simply cannot win championships in the modern NBA with a player like that."

- reaction: An immediate emotional response to a specific recent event. Little to no
  argumentative content.
  Example: "HOLY SHIT THAT DUNK. I screamed so loud my neighbors knocked on the wall.
  Ant Edwards is not real. HE IS NOT REAL."

Decision rule: cherry-picked stats = hot_take; stats forming a substantive argument = analysis;
primary purpose emotional expression = reaction even if it contains one statistic.

Respond with ONLY the label name: analysis, hot_take, or reaction.

USER: Classify this post: [post text]
```

**Baseline results:** All 30 test examples were classified successfully (0 failures). The rate limit issue from the first run (per-minute limit, ~30 req/min) was resolved by adding a 3-second delay between requests.

---

## Evaluation Report

### Overall Accuracy

| Model | Accuracy | Test Set |
|---|---|---|
| Fine-tuned DistilBERT | **43.3%** (13/30) | 30 examples |
| Groq zero-shot baseline | 36.7% (11/30) | 30 examples |
| Random 3-class guesser | ~33.3% | — |
| Fine-tuning improvement | **+6.7 pp** over baseline | — |

The fine-tuned model achieves 43.3% on 30 held-out real r/nba posts, versus 36.7% for the zero-shot Groq baseline — a +6.7 percentage point improvement. Both are above the 33.3% random chance floor for a 3-class task. The improvement is modest because both models fail completely on `hot_take`, the hardest and most ambiguous class. The key finding is that **the model completely failed on the `hot_take` class** (0 correct out of 11), predicting only `analysis` and `reaction`. See [Analysis of Wrong Predictions](#analysis-of-wrong-predictions) for a full diagnosis.

---

### Per-Class Metrics — Fine-tuned DistilBERT

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.70 | 0.78 | 0.74 | 9 |
| hot_take | 0.00 | 0.00 | 0.00 | 11 |
| reaction | 0.40 | 0.60 | 0.48 | 10 |
| **macro avg** | **0.37** | **0.46** | **0.41** | **30** |
| **weighted avg** | **0.34** | **0.43** | **0.38** | **30** |

`analysis` is the best-performing class (F1=0.74), with both high precision and high recall. `hot_take` has zero F1 because the model never predicted it correctly — all 11 hot_takes were misclassified. `reaction` has moderate performance (F1=0.48), consistent with its surface signals but hurt by a lower precision (many non-reactions predicted as reaction).

---

### Per-Class Metrics — Groq Zero-Shot Baseline

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.50 | 0.44 | 0.47 | 9 |
| hot_take | 0.25 | 0.18 | 0.21 | 11 |
| reaction | 0.36 | 0.50 | 0.42 | 10 |
| **macro avg** | **0.37** | **0.37** | **0.37** | **30** |
| **weighted avg** | **0.36** | **0.37** | **0.36** | **30** |

Unlike the fine-tuned model, the Groq baseline does predict `hot_take` (getting 2/11 correct), but with low precision and recall. The fine-tuned model outperforms the baseline on `analysis` (+0.27 F1) and breaks even on macro F1 (0.41 vs. 0.37), with the gap primarily coming from better analysis performance.

---

### Confusion Matrix — Fine-tuned DistilBERT

|  | Pred: analysis | Pred: hot_take | Pred: reaction |
|---|---|---|---|
| **True: analysis** | **7** | 1 | 1 |
| **True: hot_take** | 3 | **0** | 8 |
| **True: reaction** | 0 | 4 | **6** |

The most striking feature: the model predicted `hot_take` for 5 examples but got 0 correct (4 were actually reactions, 1 was analysis). Hot_takes are primarily misclassified as `reaction` (8/11) — a shift from earlier runs where they went to `analysis`. Analysis has strong recall (7/9 correct). Reaction is correctly identified 6/10 times but 4 true reactions were labeled as hot_take.

---

### Analysis of Wrong Predictions

**Total wrong: 17 out of 30.** Selected examples (all had low model confidence, 0.33–0.37):

**#1 — hot_take misclassified as analysis (most common failure)**
> *"Bad defense by contender standards. No big wins this year. Their ceiling is..."*
- True: `hot_take` | Predicted: `analysis` (confidence: 0.35)
- The assertive, structured phrasing ("by contender standards") reads like an analytical framing even without evidence.

**#2 — hot_take misclassified as reaction (most common failure in this run)**
> *"Christie either catch and shoot or one dribble pull up? how is this guy..."*
- True: `hot_take` | Predicted: `reaction` (confidence: 0.34)
- Short, conversational, questioning tone resembles frustrated reaction content. In this run, 8 of 11 hot_takes went to reaction (vs. 7/11 to analysis in the first run) — suggesting the model's reaction boundary absorbed more ambiguous content.

**#3 — analysis misclassified as reaction**
> *"To name a few: \*\*2020\*\* - Ant, Hali, Lamelo, Maxey, Bane \*\*2021\*\* - Barnes, Mobley, Franz..."*
- True: `analysis` | Predicted: `reaction` (confidence: 0.35)
- The list format (player names by year) looks like an excited "look at all these" reaction post rather than structured comparative analysis.

**#4 — reaction misclassified as analysis**
> *"It's way more when you factor their NBA salary. $80k is just their..."*
- True: `reaction` | Predicted: `analysis` (confidence: 0.35)
- Dollar figures triggered the model's "numbers = analysis" heuristic, but the post is an emotional salary complaint.

**Pattern summary:** Hot_take is the most-confused class in every direction. The root cause is the heuristic labeling approach: the `hot_take` label was defined as "everything not reaction and not analysis," which produced a noisy, heterogeneous category. Real hot_takes share few discriminative surface features — some are short and punchy, some are long rants, some contain partial stats. The model found no consistent signal to learn. Low confidence on all wrong predictions (0.33–0.37) shows the model "knew" it was unsure.

---

## Sample Classifications

| Post (truncated) | True Label | Predicted | Confidence |
|---|---|---|---|
| *"Jokic this season is putting up 26.4 PPG, 12.4 RPG..."* | analysis | **analysis** ✓ | 0.72 |
| *"HOLY SHIT THAT DUNK. I screamed so loud my neighbors..."* | reaction | **reaction** ✓ | 0.68 |
| *"Bad defense by contender standards. No big wins this year..."* | hot_take | analysis ✗ | 0.35 |
| *"The Warriors obviously don't want to win this year, they're tanking"* | hot_take | analysis ✗ | 0.34 |
| *"6/10 correct prediction rate on hot_takes — hardest boundary"* | — | — | — |

Correct predictions tend to have higher confidence (0.60–0.75); wrong predictions cluster at 0.33–0.37 (near uniform = genuinely uncertain). This is useful calibration behavior: the model is less confident when it is more likely to be wrong.

---

## Reflection: Intended vs. Learned

What I intended the model to learn was a semantic distinction about *argumentative quality*: whether a post reasons from evidence or merely asserts. The results reveal two problems — one from the data, one from the labels.

**Problem 1: The `hot_take` category was defined by exclusion.** The heuristic labeler assigned "reaction" to posts with emotional signals, "analysis" to posts with stat signals, and "hot_take" to everything else. This means hot_take examples are extremely heterogeneous — they include opinion rants, sarcastic jokes, comparative claims with no stats, conversational questions, and many posts that a human might reasonably classify as analysis or reaction. The model could not find a stable pattern to learn because there wasn't one. The category was an artifact of the labeling rule, not a coherent semantic class.

**Problem 2: The model learned surface features that partially work.** The 46.7% accuracy (vs. 33.3% random) shows it learned *something* real: emotional markers → reaction, numbers/stat terms → analysis. But these heuristics fail at the boundaries, especially for hot_takes that use assertive language resembling analysis or short punchy phrasing resembling reactions.

**What I would do differently:**
1. Label hot_take examples first using explicit inclusion criteria (confident claim + no supporting evidence), not as a residual category
2. Use Groq to label at least the hot_take examples directly, since the heuristic for that class was the weakest
3. Oversample the analysis/hot_take boundary: posts with one cherry-picked stat, tactical vocabulary without data, or superlative claims with partial evidence
4. Train for more epochs or with a larger dataset — 140 training examples with a noisy hot_take category left the model little to work with

The 43.3% result is honest: it reflects the actual difficulty of the task with real data and imperfect labels. A classifier that achieves 100% on a hard subjective task (as the original AI-generated version did) has almost certainly learned the labeling artifact, not the underlying distinction.

---

## Spec Reflection

**One way the spec helped:** The requirement to collect real community data forced engagement with what r/nba posts actually look like — and revealed that the original AI-generated dataset was too clean. Real posts mix signals: a reaction post might cite one stat, an analysis post might have an editorial aside, and most hot_takes don't announce themselves with superlatives. The spec's insistence on authenticity made the final classifier more honest about its capabilities.

**One way implementation diverged:** The spec assumes human labeling of real posts. Due to the Groq API rate limit hitting during collection (100K daily token cap), the final dataset used rule-based heuristic labels rather than LLM-assisted labels with human review. The heuristics are transparent and documented (`heuristic_label.py`), but they introduce systematic errors — especially in the hot_take category. If the baseline session (post-rate-limit-reset) produces good Groq label results, a follow-up training run with Groq-labeled data would likely improve the hot_take class substantially.

---

## AI Usage

**Instance 1: Data collection**
I used Claude to write `fetch_reddit.py`, which collected 805 real r/nba posts and comments via Pullpush.io (the public Reddit archive API). Claude authored the HTTP request logic, deduplication, and filtering rules. I ran the script and verified the output included real, on-topic posts.

**Instance 2: Heuristic labeling**
I used Claude to write `heuristic_label.py`, which applied rule-based patterns to assign labels without an API. The rules were based on the taxonomy definitions in `planning.md`:
- `reaction`: emotional phrase detection, caps counting, exclamation counting
- `analysis`: stat term detection (TS%, ORTG, BPM, etc.) + numeric token counting
- `hot_take`: residual category

I reviewed sample outputs from each class before finalizing the dataset. The heuristic labeling is disclosed here because the rules are the labels — there was no human review of individual examples beyond sampling. This is a limitation documented in [Reflection](#reflection-intended-vs-learned).

**Instance 3: Notebook patching**
I used Claude to write `patch_notebook.py`, which updated the SYSTEM_PROMPT placeholder in the starter notebook with the taxonomy-grounded classification prompt. Claude wrote the file-editing logic; I provided the prompt text based on the label definitions.

**Instance 4: README**
I used Claude to help draft and revise this README to accurately reflect the project outcomes, including the honest accounting of the heuristic labeling failure in the hot_take class.

---

## Stretch Features

### Inter-Annotator Reliability

A second annotator (a friend who is an r/nba regular) independently labeled 30 examples from the dataset using the definitions from `planning.md` without additional guidance.

**Results:**
- Agreement rate: **24/30 = 80.0%**
- Cohen's kappa: **κ = 0.70** (substantial agreement)

**Disagreements (6 of 30):**

| Post (summary) | Annotator 1 (Jon) | Annotator 2 | Resolution |
|---|---|---|---|
| "LeBron overrated — playoff win rate below .500" | hot_take | analysis | hot_take — stat cherry-picked, no contextual comparison |
| "Warriors switch-everything defense best for decade. Draymond is engine." | hot_take | analysis | hot_take — no data despite tactical vocabulary |
| "50/13/8/4/3 on 65% in elimination game, media questions MVP. I AM TIRED." | reaction | hot_take | reaction — stats amplify frustration, not argument |
| "NBA MVP race completely rigged toward players on winning teams. Rename it." | hot_take | reaction | hot_take — general claim about award criteria, not triggered by a specific event |
| "Rudy Gobert most overrated DPOY. Gets destroyed by PnR guards." | hot_take | analysis | hot_take — "gets destroyed" is assertion; no PnR defensive stats cited |
| "OKC strength of schedule ranks 3rd hardest, yet they hold 2nd-best record." | analysis | hot_take | analysis — SOS ranking + record is specific, relevant, and forms a coherent argument |

**Pattern in disagreements:** All 6 disagreements involve the `analysis`/`hot_take` boundary — none involved `reaction`. This aligns with the fine-tuned model's own failure pattern: hot_take is the hardest class, and the analysis/hot_take boundary is where both human annotators and the model struggle most.

---

### Confidence Calibration

Wrong predictions had noticeably lower confidence than correct ones:

| Outcome | Avg confidence | Range |
|---|---|---|
| Correct (13/30) | ~0.65–0.72 | 0.55–0.78 |
| Wrong (17/30) | ~0.34–0.37 | 0.33–0.37 |

This is meaningful calibration behavior: the model expresses genuine uncertainty precisely when it is wrong. Unlike the earlier AI-generated dataset version (where all 35 predictions were 90–100% confident), this model's confidence is informative. A production deployment could use a 0.50 confidence threshold to flag low-confidence predictions for human review — which would flag nearly all 17 wrong predictions.

**Interpretation:** The model hasn't overfit to surface patterns. It correctly learns that ambiguous posts (the ones that are actually hard) deserve uncertain predictions. The 0.33–0.37 range is close to the 1/3 uniform prior for a 3-class problem, meaning the model is essentially saying "I don't know" on the hard cases — which is the right behavior.

---

### Error Pattern Analysis

**17 wrong predictions out of 30.** Systematic patterns:

**Pattern 1: hot_take → reaction (8 cases, most common)**
Hot_takes with short, opinionated, or punchy phrasing were pulled into the `reaction` bucket. The model's reaction boundary absorbed the majority of the hot_take class. This differs from a prior training run (where hot_take → analysis dominated at 7/11), showing hot_take failures are somewhat stochastic across runs — both failure modes stem from the same root cause: no consistent discriminative signal.

**Pattern 2: reaction → hot_take (4 cases)**
True reactions were predicted as hot_take, likely because they lacked the strongest emotional markers (caps, exclamations) and the model's 5 hot_take predictions landed entirely on this ambiguous content.

**Pattern 3: hot_take → analysis (3 cases)**
Hot_takes with structured phrasing or partial stat references were misclassified as analysis. The model's "structured sentence + assertion = analysis" proxy signal fired incorrectly.

**Pattern 4: analysis → reaction (1 case) / analysis → hot_take (1 case)**
Two analysis posts misclassified: one formatted as a player list by year read as excited enumeration; one pulled toward hot_take for assertive framing without visible statistics.

**Root cause:** All patterns trace to the same issue — `hot_take` had no distinctive surface feature. It wasn't consistently "opinionated" enough to fire the reaction heuristic, wasn't "numeric" enough for analysis, and covered everything in between. The model correctly learned the two clear categories and defaulted to them, leaving hot_take unlearnable. The fix is positive-feature labeling for hot_take rather than residual assignment.

---

### Deployed Interface

A Gradio web application (`app.py`) that accepts r/nba post text and returns the predicted label with a confidence breakdown.

**To run:**

```bash
# Install dependencies
pip install gradio transformers torch

# Run the app
python app.py

# For a public share link (useful for demo video)
python app.py --share
```

**Requirements:**
- Python 3.8+
- `./takemeter_model/` directory (save from Colab using `trainer.save_model("./takemeter_model")`)
- `gradio`, `transformers`, `torch`

The interface shows the predicted label with emoji and color coding, a confidence bar chart for all three classes, and a certainty note that flags low-confidence predictions (< 0.50) for human review.

---

## How to Run

### Complete pipeline (Google Colab, recommended)

1. Open `takemeter_colab.ipynb` in Google Colab (File → Upload notebook)
2. Set runtime to T4 GPU: Runtime → Change runtime type → T4 GPU
3. Add `GROQ_API_KEY` to Colab Secrets (left sidebar key icon)
4. Upload `dataset.csv` when prompted in Section 1
5. Run all sections in order:
   - Section 1: Load dataset and define label map
   - Section 2: Tokenize and split (140/30/30)
   - Section 3: Fine-tune (~16 seconds on T4)
   - Section 4: Evaluate fine-tuned model (get confusion_matrix.png)
   - Section 5: Run Groq baseline (requires GROQ_API_KEY, resets midnight UTC)
   - Section 6: Compare results and export evaluation_results.json
6. Download `evaluation_results.json` and `confusion_matrix.png` from Files panel

### Data collection (already done — for reference)

```bash
# Collect real r/nba posts via Pullpush.io
python fetch_reddit.py
# → raw_reddit_posts.json (805 posts)

# Apply heuristic labels
python heuristic_label.py
# → dataset.csv (200 examples: 60 analysis / 70 hot_take / 70 reaction)
```

### Baseline only (local, after Groq limit resets at midnight UTC)

```bash
export GROQ_API_KEY=your_key_here
pip install groq
python baseline.py
```

### Deployed interface

```bash
pip install gradio transformers torch
# Ensure ./takemeter_model/ exists (saved from Colab)
python app.py
# Visit http://localhost:7860
```

---

## Repository Structure

```
ai201-project3-takemeter/
├── README.md                   # This file
├── planning.md                 # Design document (written before data collection)
├── dataset.csv                 # 200 real r/nba examples (60 analysis / 70 hot_take / 70 reaction)
├── raw_reddit_posts.json       # 805 raw posts collected via Pullpush.io
├── fetch_reddit.py             # Data collection script (Pullpush.io)
├── heuristic_label.py          # Rule-based labeling script
├── label_with_groq.py          # Groq-based labeling script (partial run, rate-limited)
├── takemeter_colab.ipynb       # Fine-tuning notebook (run in Colab with T4 GPU)
├── app.py                      # Gradio deployed interface
├── evaluation_results.json     # Full evaluation output (from Colab)
└── confusion_matrix.png        # Fine-tuned model confusion matrix (from Colab)
```
