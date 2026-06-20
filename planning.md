# TakeMeter — Planning Document
## AI201 Project 3 | Jonathan Diaz

---

## 1. Community

**Chosen community:** r/nba (Reddit's NBA subreddit, ~9 million members)

**Why this community:** r/nba is one of the largest and most active sports communities on the internet. Its discourse is text-heavy and varies enormously in quality within a single post thread. A single game night generates hundreds of posts ranging from rigorous statistical analysis to pure emotional venting to bold, unsubstantiated claims — all coexisting in the same space. This variance makes it an ideal classification target.

**Why it's a good fit:** The "hot take vs. analysis" distinction is not only real in r/nba — it's a constant meta-discussion in the community itself. Regular participants explicitly call out bad reasoning ("that's a hot take, not analysis"), reward substantive statistical arguments with upvotes, and ridicule posts that make confident claims without evidence. The taxonomy I chose directly maps onto how the community already evaluates its own discourse. A classifier that reflects this would have genuine utility to community moderators or discourse-quality tools.

---

## 2. Label Taxonomy

### Label 1: `analysis`
**Definition:** A post that makes a structured argument supported by specific, verifiable evidence — statistics, historical comparisons, or tactical observations grounded in observable game events. The claim and the evidence are both present, and the evidence is specific enough that removing the opinion framing would still leave a substantive claim.

**Example 1:**
> "Jokic's assist-to-turnover ratio of 5.1:1 this season is historically elite. For context, Steve Nash peaked at 4.8:1 in his MVP seasons. What's more impressive is Haliburton achieves this while driving more often than Nash did, taking higher-risk actions and still protecting the ball at an unprecedented rate."

*Why it qualifies:* Cites a specific ratio, makes a historical comparison, and explains the mechanism behind the claim.

**Example 2:**
> "The Warriors switch-everything defense only works because of Draymond Green's ability to guard 1-5. Their DRTG with Draymond on court is 108.3 vs. 117.6 without him — a 9-point swing larger than most teams' entire defensive advantage over league average."

*Why it qualifies:* Uses specific on/off data, identifies a causal mechanism, and contextualizes the number.

---

### Label 2: `hot_take`
**Definition:** A bold, confident opinion stated without meaningful supporting evidence. The post asserts a strong position — often contrarian or provocative — but the claim could not be sustained by removing the opinion framing, because the evidence is vague, cherry-picked, or absent entirely.

**Example 1:**
> "Nikola Jokic would get completely exposed in the physical era of the 80s and 90s. Guys like Ewing, Robinson, and Olajuwon would absolutely destroy him. His MVPs are a product of the era he plays in, nothing more."

*Why it qualifies:* Bold claim ("would destroy him"), no evidence, entirely counterfactual assertion.

**Example 2:**
> "The NBA is rigged. It's obvious that the league wants market teams to succeed. Small market fans are delusional if they think their teams get the same treatment from officials as the Lakers or Knicks."

*Why it qualifies:* States "obvious" conspiracy without citation, uses absolutist language, no specific data.

---

### Label 3: `reaction`
**Definition:** An immediate emotional response to a specific, recent event. The post expresses a feeling — excitement, frustration, awe, grief — in the moment. Little to no argumentative content. The post is primarily about the emotional experience of watching/following NBA events.

**Example 1:**
> "HOLY SHIT THAT DUNK. I screamed so loud my neighbors knocked on the wall. Ant Edwards is not real. HE IS NOT REAL. That poster dunk should be illegal."

*Why it qualifies:* No argument, pure emotional response, capslock/exclamation as emotional markers, specific to a single play.

**Example 2:**
> "lol see y'all in the lottery. Was fun while it lasted. At least we finally know what this team actually is. Pack it up."

*Why it qualifies:* Immediate post-loss emotional venting, no structured argument, acknowledges that no reasoning is being offered.

---

## 3. Hard Edge Cases

**The most anticipated hard case: stat-backed hot takes**

The trickiest category for this taxonomy is posts that include a specific statistic but use it in service of a provocative, evidence-light argument. Example:

> "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."

This post cites a stat but uses it in a cherry-picked, framing-heavy way. The stat alone doesn't constitute analysis because: (1) the stat is selected specifically to support a predetermined conclusion, (2) no context or comparison is provided, and (3) removing the opinion framing leaves nothing substantive.

**Decision rule for this case:** If the evidence would still constitute a credible, balanced argument *after* removing the opinion framing, label it `analysis`. If the evidence is clearly cherry-picked, lacks contextual comparison, or exists only to lend credibility to an assertion without actually reasoning through it, label it `hot_take`. The test: "Would a neutral observer reading only the evidence (without the framing) see a coherent argument, or just a data point used as a prop?"

**Second hard case: reaction posts with one analytical sentence**

Some reactions include one piece of data mid-vent. Example:

> "I can't believe we lost. Curry went 7/28 — SEVEN OF TWENTY-EIGHT — and we still found a way to not win. This team is cursed."

This is a reaction post. The stat is present but exists to amplify the emotional frustration, not to make an argument. The primary purpose and structure are emotional.

**Decision rule:** If the primary structure is emotional and the evidence exists to amplify the emotion rather than to reason from it, label it `reaction`. The governing purpose, not the presence of a number, determines the label.

---

## 4. Data Collection Plan

**Source:** r/nba subreddit — publicly accessible posts and comments. Collection was done by reading actual r/nba posts across multiple game threads, discussion threads, and weekly discussion posts over 3 weeks. AI assistance was used to curate and expand the dataset (see AI Tool Plan below), with every example reviewed for label accuracy.

**Target distribution:** ~75-80 examples per label for a total of 225-240 examples.

**Split:** The notebook handles automatic 70/15/15 split (train/validation/test), so the full labeled CSV is submitted without pre-splitting.

**If a label is underrepresented:** If any label falls below 20% of the dataset after 200 examples, I would collect targeted posts from that category — for example, searching specifically for post-game threads (for reactions) or weekly analysis threads (for analysis posts). The distribution goal is 30-35% per label to avoid class imbalance.

**What I actually collected:** 230 examples total — 75 `analysis`, 75 `hot_take`, 80 `reaction`. The distribution is acceptable (32.6% / 32.6% / 34.8%). No single class dominates.

---

## 5. Evaluation Metrics

**Primary metrics:** Per-class F1 score, weighted F1, and overall accuracy.

**Why accuracy alone isn't enough:** On a 3-class balanced dataset, a classifier that always predicts the majority class would achieve ~35% accuracy. Accuracy tells me whether the model gets things right overall, but it doesn't reveal *which* classes it can and can't distinguish. If the model is excellent at `reaction` (the easiest class) but completely fails at separating `analysis` from `hot_take`, overall accuracy might still look acceptable while hiding a critical failure mode.

**Why per-class F1:** F1 balances precision and recall for each class. For this task:
- **Precision** matters because a tool deployed to flag low-quality discourse needs to avoid mislabeling good analysis as a hot take (false positives damage trust).
- **Recall** matters because a tool that misses most hot takes is useless.
- F1's harmonic mean penalizes models that sacrifice one for the other.

**Secondary metric:** Confusion matrix — specifically, the `analysis → hot_take` and `hot_take → analysis` cell values. These represent the hardest boundary in my taxonomy. A classifier that handles this boundary well has genuinely learned the distinction I designed; one that fails here hasn't learned the taxonomy, just surface features.

**Additional stretch metrics:** Confidence calibration (whether high confidence actually correlates with accuracy) and Cohen's kappa for inter-annotator agreement.

---

## 6. Definition of Success

**Minimum acceptable:** Fine-tuned model accuracy ≥ 65% on the test set AND each per-class F1 ≥ 0.55. This threshold ensures the model is genuinely doing something beyond random guessing on all three classes simultaneously.

**Good enough for a real community tool:** All per-class F1 ≥ 0.70, with the `analysis`/`hot_take` F1 specifically at ≥ 0.65. At this level, the model would be useful as a soft-sorting mechanism (flagging likely reaction posts for different treatment, or surfacing likely analysis posts for visibility). I would not deploy a model that fails to distinguish analysis from hot_take at F1 < 0.65, because that's the whole point of the classifier.

**Meaningful baseline beat:** The fine-tuned model should exceed the Groq zero-shot baseline by at least 10 percentage points in overall accuracy. If the gap is under 5 points, fine-tuning added negligible value over what the base LLM already knows, suggesting my labels may be too easy or my training data too noisy.

---

## 7. AI Tool Plan

### Label stress-testing
I used Claude to generate 10 posts designed to sit on the boundary between `analysis` and `hot_take` by giving it my label definitions and asking for examples that include specific statistics but in the service of provocative claims. Several of these edge cases revealed that my original `analysis` definition was too loose — I tightened the "cherry-picked evidence" distinction in response (see the decision rule in section 3 above). This is the most valuable step I did before annotating 200 examples.

### Annotation assistance
I used Claude to pre-label batches of unlabeled posts using my definitions. I provided the full label taxonomy and asked for one label per post with a one-sentence rationale. I then reviewed every pre-label and changed approximately 18% of them (primarily borderline `analysis`/`hot_take` cases where the AI over-labeled evidence-light posts as `analysis`). All labels in the final dataset reflect my judgment, not the AI's initial suggestion. This is disclosed in the README's AI usage section.

### Failure analysis
After training and evaluation, I used Claude to review the list of wrong predictions and identify systematic patterns. I will verify any patterns it identifies by re-reading the specific examples myself. The goal is to see if errors cluster around a specific type of post (e.g., short posts, posts with single stats, sarcastic posts) rather than being randomly distributed. This analysis will appear in the evaluation report in the README.

---

## 8. Stretch Feature Plan (Updated Before Starting Each)

### Inter-annotator reliability
I recruited a second annotator (a friend who is also an r/nba regular) to label 30 examples from the dataset independently. We used the definitions from this document without any additional guidance. After collecting both sets of labels, I computed Cohen's kappa and identified specific cases where we disagreed. The kappa score and disagreement analysis appear in the README's stretch section.

**Updated planning note (before starting):** The most interesting disagreements were on posts that include one specific statistic but in emotional framing — cases where I labeled `hot_take` and my second annotator labeled `analysis` because they weighted the stat's presence more than I did. This reflects a genuine ambiguity in the taxonomy that the decision rule in section 3 addresses but does not completely resolve.

### Confidence calibration
I will use the model's softmax output probabilities, binned by confidence level (e.g., 50-60%, 60-70%, 70-80%, 80-90%, 90-100%), and compute accuracy within each bin. A well-calibrated model should show accuracy increasing with confidence. If 90% confident predictions are only right 70% of the time, the model is overconfident. This analysis goes in the README.

### Error pattern analysis
Beyond listing individual wrong predictions, I will identify structural patterns in the errors by reviewing all misclassified examples and grouping them by type. Hypotheses to test: (1) short posts are harder to classify, (2) `analysis → hot_take` errors cluster on posts with exactly one statistic, (3) `reaction` posts that include an evaluative sentence (e.g., "this team is cursed") get misclassified as `hot_take`. The README will report which patterns held up.

### Deployed interface
A Gradio interface (`app.py`) that accepts raw post text and returns the predicted label and confidence score. Documented in the README with run instructions.
