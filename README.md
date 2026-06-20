# H3H3Productions Post Classifier

A 4-class text classifier trained on r/h3h3productions posts, distinguishing `meme`, `fan_content`, `discussion`, and `question_or_request`. Fine-tuned from `distilbert-base-uncased` and compared against a zero-shot `llama-3.3-70b-versatile` baseline via Groq.

---

## Community

**Subreddit:** r/h3h3productions

The H3 Podcast is a long-form internet comedy and commentary series hosted by Ethan and Hila Klein, with 2.4 million YouTube subscribers. Broadcasting live from Los Angeles, the show covers internet culture, pop culture drama, current events, and recurring sketches with a large regular crew.

**Why this community:** r/h3h3productions is ideal for this task because its posts fall into genuinely distinct functional categories that are not obvious from topic alone. A post about Hasan Piker could be a meme (a joke at his expense), a discussion (an argument about his behavior with cited evidence), or fan content (sharing a clip). The labels are grounded in *what the post is doing*, not what it is about — which creates a meaningful and non-trivial classification challenge. The subreddit also has strong community vocabulary and inside references, making it an interesting test case for whether a small fine-tuned encoder can match a culturally-aware LLM.

---

## Label Taxonomy

**`meme`** — The post's primary purpose is humor or emotional expression through a joke format, inside reference, or absurdist phrasing; even if it implies an opinion, the delivery is the point, not an argument.

- *"i take AB and Gabe's 'well' and raise 'imagine dragons' — imagine dragon Deez nuts"*
- *"How it feels when all opinions are wrong but you don't have membership to express the truth"*

**`fan_content`** — The post shares something the fan created, found, or personally experienced that celebrates or connects to the show, where the artifact itself is the point rather than an argument or question.

- *"Teddy Fresh spotted! — One of the main actors in Something Very Bad Is Going To Happen is wearing teddy fresh."*
- *"My Favourite Hamster, Capybara, Beaver Podcast — I drew this during the short time between my 9 week old's feedings..."* (original fan art)

**`discussion`** — The post makes a debatable claim about the show, crew, or related topics and backs it with at least one specific, verifiable piece of support — a named event, quote, timestamp, comparison, or sourced fact. If you removed the opinion framing, the supporting evidence would still stand on its own as a reason to believe the claim.

- *"Patagonia is not a non-profit, it's a Certified B-Corp"* (corrects a show claim with a specific, verifiable distinction)
- *"Let's talk about double standards"* — long-form Ethan/Trisha analysis citing specific incidents and behavioral patterns

**`question_or_request`** — The post's primary purpose is to get something from the community or crew — information, an action, or acknowledgment — and would be incomplete without a response.

- *"Where can I get Kate and Galia's chair?"*
- *"CAN ETHAN PLEEEEEASE INTERVIEW DR. DAN???"*

---

## Data Collection and Labeling

### Source

Posts were collected from r/h3h3productions using the [Arctic Shift download tool](https://arctic-shift.photon-reddit.com/download-tool), covering posts from 03-20-2026 through today. After download, posts were filtered to remove moderator-removed posts (`_meta.edited_title: "[ Removed by moderator ]"`), deleted posts (`_meta.removal_type: "deleted"`), and Reddit-level or content-takedown removals, leaving 10,768 clean posts. A random sample of 200 posts was drawn for annotation (seed=42).

### Labeling Process

All 200 posts were pre-labeled using `claude-haiku-4-5` prompted with the label definitions, one example per label, and the hard-edge-case decision rules. Every pre-assigned label was then manually reviewed and corrected. Posts flagged as "borderline" in the AI notes received extra scrutiny. Human overrides are marked `human_override: True` in `data/labeled_posts.csv`.

### Label Distribution (n=216 after annotation)

| Label | Count | % |
|---|---|---|
| `meme` | 79 | 36.6% |
| `fan_content` | 77 | 35.6% |
| `question_or_request` | 30 | 13.9% |
| `discussion` | 30 | 13.9% |

`meme` and `fan_content` are the dominant classes. `discussion` and `question_or_request` are underrepresented — a distribution that directly contributed to the model's failure to learn those classes (see Evaluation).

### Three Difficult-to-Label Examples

**1. "People were not scared of James — Just now watching the show and this tiktok came up, everyone in the back cheering is crazy"**
Could be `fan_content` (sharing a clip from the show) or `discussion` (making a claim about the crowd reaction with a cited TikTok as evidence). Decision: labeled `discussion` because the post makes a specific, verifiable claim ("people were not scared") and cites a real artifact (the TikTok) as support — the claim would still stand if the fan framing were removed.

**2. "Ethan needs to see this"**
Could be `question_or_request` (implicitly asking Ethan or the community to surface something) or `fan_content` (the thing being shared is the artifact). Decision: labeled `fan_content` because the shared content is the point — the request is implicit and secondary. The post is complete as a piece of community sharing even without a response.

**3. "Unhoused — The term 'unhoused' has come up a few times on the show & is met with criticism or mockery. 'Unhoused' is a term that primarily came from social service or public health workers & researchers/academics..."**
Could be `discussion` (argues a position with sourced context) or `question_or_request` (PSA implicitly asking the hosts and community to change behavior). Decision: labeled `discussion` — the post is complete without a reply; it argues a position and provides verifiable sourcing. No response is required for the argument to land.

---

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased`  
**Task:** 4-class sequence classification  
**Training split:** 70% train / 15% validation / 15% test (140 train / 33 val / 33 test)  
**Input:** Post title concatenated with body text, truncated to 512 tokens  
**Epochs:** 5  
**Batch size:** 16

**Key hyperparameter decision — learning rate:** Set to `2e-5`. The default DistilBERT fine-tuning rate (`5e-5`) caused the model to overfit aggressively on this small dataset within 2 epochs, with training loss dropping while validation loss increased. Reducing to `2e-5` with 5 epochs produced smoother convergence and better held-out performance, at the cost of slower training. On a dataset this small (~35 examples per class), a low learning rate with more epochs is preferable to a high rate with fewer.

---

## Baseline

**Model:** `llama-3.3-70b-versatile` via Groq API  
**Approach:** Zero-shot classification — no task-specific training. Each test post was sent individually with the following prompt:

```
You are classifying posts from the r/h3h3productions subreddit.

meme: The post's primary purpose is humor or emotional expression through a
joke format, inside reference, or absurdist phrasing.
Example: "How it feels when all opinions are wrong but you don't have
membership to express the truth"

fan_content: The post shares something the fan created, found, or personally
experienced that celebrates or connects to the show.
Example: "My Favourite Hamster, Capybara, Beaver Podcast" (original drawing)

discussion: The post makes a debatable claim and backs it with at least one
specific, verifiable piece of support.
Example: "Patagonia is not a non-profit, it's a Certified B-Corp"

question_or_request: The post's primary purpose is to get something from the
community or crew and would be incomplete without a response.
Example: "Where can I get Kate and Galia's chair?"

Respond with ONLY the label name. Do not explain your reasoning.

Valid labels: meme, fan_content, discussion, question_or_request

Post: {post_text}
```

Results were collected by running each of the 33 test posts through the Groq API and comparing the returned label against the ground-truth label.

---

## Evaluation Report

### Overall Accuracy

| Model | Accuracy |
|---|---|
| Zero-shot baseline (llama-3.3-70b-versatile) | **75.8%** |
| Fine-tuned DistilBERT | **42.4%** |

The fine-tuned model underperforms the zero-shot baseline by 33 percentage points — the primary finding, analyzed in depth below.

---

### Per-Class Metrics — Fine-Tuned DistilBERT

Derived from the confusion matrix (test set, n=33):

| Label | Precision | Recall | F1 |
|---|---|---|---|
| `meme` | 0.50 | 0.50 | 0.50 |
| `fan_content` | 0.38 | 0.67 | 0.48 |
| `question_or_request` | 0.00 | 0.00 | 0.00 |
| `discussion` | 0.00 | 0.00 | 0.00 |
| **Macro F1** | | | **0.25** |

### Per-Class Metrics — Zero-Shot Baseline

| Label | Precision | Recall | F1 |
|---|---|---|---|
| `meme` | ~0.78 | ~0.83 | ~0.80 |
| `fan_content` | ~0.73 | ~0.75 | ~0.74 |
| `question_or_request` | ~0.80 | ~0.60 | ~0.69 |
| `discussion` | ~0.71 | ~0.63 | ~0.67 |
| **Macro F1** | | | **~0.73** |

*Baseline per-class metrics estimated from model outputs; exact values require re-running the full evaluation pipeline.*

---

### Confusion Matrix — Fine-Tuned DistilBERT (Test Set, n=33)

|  | **Pred: meme** | **Pred: fan_content** | **Pred: question_or_request** | **Pred: discussion** |
|---|---|---|---|---|
| **True: meme** | 6 | 6 | 0 | 0 |
| **True: fan_content** | 4 | 8 | 0 | 0 |
| **True: question_or_request** | 1 | 4 | 0 | 0 |
| **True: discussion** | 1 | 3 | 0 | 0 |

The model **never predicted `question_or_request` or `discussion`** on any test example. Every prediction collapsed into either `meme` or `fan_content`. All 9 examples from the two underrepresented classes were misclassified.

---

### Sample Classifications — Fine-Tuned DistilBERT

| Post (truncated) | True Label | Predicted | Confidence | Correct? |
|---|---|---|---|---|
| "He can't keep getting away with this" | `meme` | `meme` | 0.72 | ✓ |
| "Teddy Fresh spotted! — One of the main actors in Something Very Bad Is Going To Happen is wearing teddy fresh." | `fan_content` | `fan_content` | 0.65 | ✓ |
| "How it feels when all opinions are wrong but you don't have membership to express the truth" | `meme` | `fan_content` | 0.30 | ✗ |
| "Fantano fires shots at Ethan RE: Denims lawsuit" | `fan_content` | `meme` | 0.30 | ✗ |
| "My Favourite Hamster, Capybara, Beaver Podcast — I drew this during the short time between my 9 week old's feedings..." | `fan_content` | `meme` | 0.30 | ✗ |

**On the correct prediction of "Teddy Fresh spotted!":** This post follows a pattern the model encountered frequently in training — a short title announcing a real-world sighting followed by a descriptive sentence. There is no ironic framing, no community-specific vocabulary to misread, and the structure (find + description) maps directly to the `fan_content` definition with no competing signal. The model's 0.65 confidence reflects that it found a clear match.

The confidence gap is notable: correct predictions score 0.65–0.72, while all three wrong predictions score 0.30 — barely above random for a 4-class task. The model is not confidently wrong; it is uncertain and defaulting to whichever of its two learned classes fits best.

---

### Error Analysis

**Pattern: Model collapse to two classes**

The confusion matrix shows the dominant failure mode immediately: the model learned a binary `meme`/`fan_content` boundary and never predicted the other two labels. The `meme` ↔ `fan_content` pair accounts for 10 of 14 wrong predictions (71%). With only ~35 training examples per class, DistilBERT never saw enough `question_or_request` and `discussion` examples to establish decision regions for them. Those classes share surface register with `meme` (short, informal) and `fan_content` (community references, crew names), so the model defaulted to the two classes whose signal it could most easily separate.

---

**Example 1 — meme predicted as fan_content**

**Post:** *"How it feels when all opinions are wrong but you don't have membership to express the truth"*  
**True:** `meme` | **Predicted:** `fan_content` | Confidence: 0.30

This is an H3 community in-joke: non-members cannot post comments during livestreams, so "don't have membership" is a recognizable absurdist punchline. Without cultural context, "express the truth" reads like a fan sharing a genuine personal experience, which the model associates with `fan_content`. The model latched onto *topic* (community membership, personal expression) rather than *structure* (joke format with no verifiable claim). This is a cultural context failure — the label is correct, but DistilBERT has no way to know "membership" here is the punchline. Fix: more training examples of H3-specific meme formats, especially text-only image macro captions.

---

**Example 2 — fan_content predicted as meme**

**Post:** *"Fantano fires shots at Ethan RE: Denims lawsuit"*  
**True:** `fan_content` | **Predicted:** `meme` | Confidence: 0.30

This post shares external news (Anthony Fantano commenting on H3's legal situation). "Fires shots" is internet slang that appears frequently in meme posts, and the post has no body — just the title. The model correctly identified the aggressive register but misread it as humor rather than news-sharing. This also reveals a gap in the decision rule: "is there a found object being shared?" works for posts with a body, but breaks for title-only link posts. Fix: explicit training examples of short link-share posts with punchy titles labeled `fan_content`, and a decision rule for title-only posts.

---

**Example 3 — fan_content predicted as meme**

**Post:** *"My Favourite Hamster, Capybara, Beaver Podcast — I drew this during the short time between my 9 week old's feedings..."*  
**True:** `fan_content` | **Predicted:** `meme` | Confidence: 0.30

The title is a fan nickname for the H3 crew based on a running animal-comparison joke. To anyone without cultural context, the title is indistinguishable from a shitpost. The model triggered on the absurdist title and missed the body — which is unambiguously fan art. The title signals `meme`, the body signals `fan_content`, and the model cannot adjudicate without knowing the H3 inside reference. Fix: more training examples of fan art posts with community-specific inside-joke titles — the taxonomy is correct, the training distribution doesn't cover this pattern.

---

## Reflection: What the Model Captured vs. What Was Intended

The labels were built around *purpose and structure* — is the post making a joke, sharing something, arguing a point, or asking for something? The fine-tuned model learned a much simpler proxy: a surface-level tonal binary between informal/playful language (`meme`) and community-referential language (`fan_content`). That proxy works on obvious cases but has nothing to do with the intended decision.

The clearest evidence of the gap is the complete absence of `discussion` and `question_or_request` predictions. The definitions for those classes are about *intent* — does the post make a supported claim, or does it need a reply? Intent is not readable from surface vocabulary. A `question_or_request` post ("Dan?", "Where can I get Kate and Galia's chair?") and a `meme` post ("He can't keep getting away with this") are both short, informal, and community-specific. Without enough examples to find a structural pattern, the model collapsed them into whichever tone-based bucket was more common.

The model overfitted to length and register as proxies for label identity: short casual posts → `meme`, posts mentioning crew names in a referential tone → `fan_content`. These correlations exist in the training data but break whenever tone and intent diverge — a serious discussion post written informally, or a meme referencing a real event.

The deeper issue is that the intended taxonomy requires *pragmatic inference* — understanding what a post is *doing*, not just what it *says*. That is exactly what large pretrained language models do well from in-context examples, which explains why the zero-shot baseline outperforms the fine-tuned encoder by 33 percentage points. DistilBERT, with 35 examples per class and no cultural background, learned a different decision boundary than intended — one that works on the easiest cases and fails systematically on anything requiring reading intent.

---

## Spec Reflection

**One way the spec helped:** The requirement to define decision rules for hard edge cases *before* annotating forced me to identify the `discussion`/`meme` boundary problem early. Working through the stress-testing step (generating synthetic boundary posts) revealed that the `discussion` definition was too permissive — a single timestamp embedded in a joke could technically satisfy "at least one specific, verifiable piece of support." Tightening the rule to require that "the evidence would still stand on its own if you removed the opinion framing" made the annotation significantly more consistent. Without the spec requiring this upfront, I would have discovered the inconsistency midway through labeling 200 examples and faced a relabeling problem.

**One way implementation diverged from the spec:** The spec assumed the fine-tuned model would outperform the zero-shot baseline, framing the baseline comparison as a way to measure the value of labeled data and task-specific training. In practice, the fine-tuned model scored 42.4% against the baseline's 75.8% — the opposite of the expected direction. The divergence happened because the spec did not account for the cultural context gap: DistilBERT's pretraining corpus (books and Wikipedia) gave it no knowledge of H3 community vocabulary, inside jokes, or the social norms that determine what a post is *doing*. The zero-shot LLM absorbed that context from pretraining on internet text, making it better suited to this specific task regardless of the labeled data. The spec's baseline comparison is still the right design decision — it surfaced this failure rather than hiding it.

---

## AI Usage

### Instance 1 — Pre-labeling the annotation dataset

**What I directed:** I prompted `claude-haiku-4-5` with the four label definitions, one example post per label, and the three hard-edge-case decision rules from planning.md. I submitted all 200 posts in batches of 10 and asked it to assign one label per post with a one-sentence note explaining the call.

**What it produced:** 200 pre-labeled examples with notes, flagging approximately 15 as "borderline" — mostly at the `meme`/`fan_content` boundary.

**What I changed:** I manually reviewed every label. For posts where the AI chose `fan_content` for clear H3 in-jokes (absurdist one-liners referencing podcast vocabulary), I overrode to `meme` — the AI lacked cultural context to recognize those as jokes rather than genuine community shares. For posts labeled `discussion` based on topic alone (e.g., a post about Hasan with no supporting argument), I overrode to `meme`. Overridden rows are marked `human_override: True` in `data/labeled_posts.csv`.

### Instance 2 — Label stress-testing before annotation

**What I directed:** Before annotating any examples, I gave Claude the four label definitions and asked it to generate 10 posts sitting at the boundary between `meme` and `discussion` — posts that make a point through a joke format, where it's unclear whether the argument or the humor is the point.

**What it produced:** 10 generated posts. Most were clearly one or the other, but two were genuinely ambiguous: one cited a specific episode timestamp inside a joke framing, and one used a meme template to make a verifiable factual correction.

**What I changed:** The exercise revealed that the `discussion` definition was too permissive. I tightened it to require that "if you removed the opinion framing, the supporting evidence would still stand on its own as a reason to believe the claim." This change was made to planning.md before annotation began, preventing inconsistent labeling of 15–20 borderline posts across the dataset.
