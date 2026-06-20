## Community
/r/h3h3productions

With 2.4 million subscribers on Youtube, The H3 Podcast is a massively popular, long-form internet comedy and commentary series hosted by comedians Ethan and Hila Klein. Broadcasting live from Los Angeles, the show features a deep, regular crew and covers internet culture, pop culture drama, current events, and sketches.
Lots of posts are fan content made by fans to appreciate the show, meme posts to poke fun at the H3 crew, requests by the fans about suggestions or inquiry, and lastly discussions by the subreddit what the hosts and h3 family has on their take. 


## Labels

### `meme`
**Key signal:** 
 The post's primary purpose is humor or emotional expression through a joke format, inside reference, or absurdist phrasing — even if it implies an opinion, the delivery is the point, not an argument.

**Example:** "How it feels when all opinions are wrong but you don't have membership to express the truth"

### `fan_content`
**Key signal:**  The post shares something the fan created, found, or personally experienced that celebrates or connects to the show, where the artifact itself is the point rather than an argument or question.

**Example:** "My Favourite Hamster, Capybara, Beaver Podcast" (original drawing of the crew)

### `discussion`
**Key signal:** The post makes a debatable claim about the show, crew, or related topics and backs it with at least one specific, verifiable piece of support — a named event, quote, timestamp, comparison, or sourced fact.

**Example: ** "Patagonia is not a non-profit, it's a Certified B-Corp" (corrects a show claim with a specific, verifiable distinction)

### `question_or_request`

 **Key signal:** The post's primary purpose is to get something from the community or crew — information, an action, or acknowledgment — and would be incomplete without a response.

**Example:** "Where can I get Kate and Galia's chair?"

Respond with ONLY the label name.
Do not explain your reasoning.

Valid labels:
meme
fan_content
discussion
question_or_request

## Hard edge cases

**Canonical ambiguous post:**
> *"The term 'unhoused' has come up a few times on the show & is met with criticism or mockery. 'Unhoused' is a term that primarily came from social service or public health workers & researchers/academics. I get resistance to changing language..."*

This could be `discussion` (makes a claim backed by sourced context) or `question_or_request` (reads like a PSA implicitly asking the hosts and community to change behavior).

**Decision rule:** If the post is complete as written — it does not need a response to fulfill its purpose — label it `discussion`. This post argues a position with sourced support; no response is required for the argument to land. → `discussion`.

**Additional rules:**
- A venting post about Reddit policy or drama: if it takes a position with at least one named supporting reason, label it `discussion`; if it is purely emotional with no grounded argument, label it `meme`.
- A post that wraps a meme format around a factual correction (e.g., carrot-counting): if the punchline is the point, label it `meme`; if specific verifiable evidence is the point and the humor is decorative, label it `discussion`.
- A post sharing a clip or link with no commentary: label it `fan_content` if it celebrates something, `meme` if the framing is ironic or joke-based.

## Data collection plan
 Where will you collect examples? How many per label? What will you do if a label is underrepresented after 200 examples?

Data was collected from r/h3h3productions using the Arctic Shift download tool (https://arctic-shift.photon-reddit.com/download-tool), covering posts from 03-20-2026 through today. Posts were filtered to remove: moderator-removed posts (`edited_title: "[ Removed by moderator ]"`), deleted posts (`removal_type: "deleted"`), and any remaining Reddit-level or content-takedown removals, leaving 10,768 clean posts.

A random sample of 200 posts will be drawn for annotation, targeting ~50 examples per label. If any label is underrepresented after the initial sample (fewer than 30 examples), additional posts will be drawn and filtered to that label until balance is achieved. Link-only posts with no text body will be excluded from the annotation pool.

## Evaluation metrics
Which metrics will you use to evaluate your model and why are those the right ones for this specific task? (Accuracy alone is not enough — explain what else you need and why.)

Both the fine-tuned DistilBERT model and the Groq llama-3.3-70b-versatile zero-shot baseline will be evaluated on the same held-out test set using the following metrics:

**Overall accuracy** — reported for both models as a top-line comparison, but interpreted carefully: if `meme` dominates the label distribution, a model that always predicts `meme` could score ~40–50% accuracy while being useless. Accuracy alone does not surface this failure.

**Per-class F1 (precision + recall per label)** — the primary metric. F1 catches two distinct failure modes: a model that is overly cautious (high precision, low recall) and one that over-predicts a label (high recall, low precision). Reporting per-class F1 for all four labels (`meme`, `fan_content`, `discussion`, `question_or_request`) shows whether the model is ignoring any class entirely.

**Macro F1** — the unweighted average of per-class F1 scores, treating all four labels equally regardless of how frequently they appear. This is the single best summary number for a balanced 4-class task because it penalizes the model for performing poorly on any one label.

**Confusion matrix** — a 4×4 table showing predicted vs. true labels for both models. This is the most diagnostic output: the hard edge cases defined above (meme vs. discussion, PSA vs. question) will appear as specific off-diagonal cells, making it clear whether the model learned the right boundaries or collapsed them.

**At least 3 error analysis examples** — specific test posts the fine-tuned model got wrong, with an explanation of whether the error reflects a labeling ambiguity, insufficient training signal, or a genuine model failure. This distinguishes between "the label was hard" and "the model learned the wrong thing."

## Definition of success: 
What performance would make this classifier genuinely useful? What would you accept as "good enough" for deployment in a real community tool?

**Baseline floor:** A random classifier on 4 balanced classes achieves ~25% accuracy and ~0.25 macro F1. A majority-class baseline on this dataset will likely reach ~40–50% accuracy. The fine-tuned DistilBERT must meaningfully beat both baselines to demonstrate that fine-tuning added value.

**Success threshold:** Macro F1 ≥ 0.70, with no individual class F1 below 0.55. This means the model performs better than chance on every label, not just the easy ones, and is not ignoring any category.

**Comparison against zero-shot:** The fine-tuned DistilBERT should outperform Groq's llama-3.3-70b-versatile zero-shot baseline on macro F1. If the zero-shot LLM matches or beats the fine-tuned model, that is a meaningful finding: it suggests the labeled dataset was too small, the labels were too ambiguous, or DistilBERT lacks the capacity to capture the community-specific context that a large LLM handles by default.

**Deployment bar:** For a real community tool — e.g. auto-tagging posts on the subreddit or filtering content by type — macro F1 ≥ 0.75 with no class below 0.65 would be the minimum acceptable threshold, since individual misclassifications are visible to community members and erode trust quickly.

## AI Tool Plan

### 1. Label stress-testing (before annotation)

Before annotating examples, give Claude the four label definitions and the three decision boundary rules, then prompt it to generate 10 posts that sit at the boundary between two specific label pairs:
- `meme` vs. `discussion` — posts that make a point through a joke format
- `discussion` vs. `question_or_request` — posts that argue a position but implicitly ask for a behavior change
- `fan_content` vs. `meme` — posts that share something found IRL but frame it ironically

If any generated post cannot be cleanly assigned to one label using the existing decision rules, tighten the definition before starting annotation — not after. The boundary test for each generated post: apply the decision boundary question for both candidate labels and see if they give conflicting answers. If they do, the rule needs to be more specific.

### 2. Annotation assistance

Claude will be used to pre-label a first pass of the 200-post sample before manual review. The prompt will include the full label definitions, all three decision boundary rules, and the canonical ambiguous post with its resolution.

Tracking: each pre-labeled example will be saved with an `ai_prelabeled: true` flag in the annotation file. During manual review, each AI label will be independently verified and overridden where it disagrees with the decision rules. Final labels that differ from the AI pre-label will be flagged with `human_override: true` so the disagreement rate can be reported in the AI usage disclosure section.

Tool: Claude (claude-sonnet-4-6), prompted with label definitions and one in-context example per label.

### 3. Failure analysis (after evaluation)

After running both models on the test set, the list of wrong predictions — post text, true label, predicted label — will be passed to Claude with the prompt: "Identify patterns in these misclassifications. Group them by which label pair is confused and describe what surface feature or phrasing the model likely latched onto instead of the true signal."

What to look for:
- Are errors clustered on specific label pairs (e.g., `meme` predicted as `discussion` whenever the post contains a named person)?
- Do errors share a length pattern (very short posts defaulting to `meme`, long posts defaulting to `discussion`)?
- Are any errors actually labeling mistakes that should be corrected in the annotation?

Verification: every pattern Claude identifies will be manually confirmed by checking at least 3 examples that fit the pattern. Patterns supported by fewer than 3 examples will not be reported as findings.