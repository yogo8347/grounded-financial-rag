# Design notes and evaluation

All numbers below come from a private set of 400 development questions over 682 filings. Neither is included in this
repository. The system was tuned on those questions.

## Architecture

Pages are never chunked. They become visual rows with column years, and each number keeps its bounding box. The planner
(symbolic or LLM) returns references to cells plus an arithmetic expression, for example `(n12 - n15) / n15 * 100`.
Python computes the answer, so arithmetic is exact, every operand can be highlighted, and a reply citing no cell is
rejected.

| Concern | Choice | Trade-off |
|---|---|---|
| Accuracy | Recurring question shapes (restatements, originals, growth gaps, CAGR, peer comparisons) are solved symbolically | A missing operand means abstention |
| Cost | Only free-form questions (43% of the set) reach a model, a small one with about 5.8k input tokens each | Paraphrased structured questions also go to the model |
| Latency | Symbolic answers take well under a second | On a free API tier, model answers mostly wait for a request slot |
| Hardware | CPU only, no local weights | Needs a hosted API for the best accuracy |

## Ablation

| System | All | Single | Multi | Temporal | Abstain | Injection | Abstain F1 | Evidence F1 | Cost USD |
|---|---|---|---|---|---|---|---|---|---|
| A0 BM25 + table rules | .228 | .20 | .000 | .157 | .75 | .250 | .466 | .420 | 0 |
| A1 + injected-text filter | .228 | .20 | .000 | .157 | .75 | .250 | .466 | .420 | 0 |
| A2 + question sanitiser | .228 | .20 | .000 | .157 | .75 | .250 | .469 | .418 | 0 |
| A3 + symbolic solvers | .570 | .20 | .818 | .657 | .95 | .250 | .740 | .654 | 0 |
| A4 + amendment authority | .655 | .20 | .818 | 1.00 | .95 | .417 | .740 | .766 | 0 |
| A5 + coverage gate 0.3 | .657 | .20 | .818 | 1.00 | .97 | .417 | .748 | .766 | 0 |
| L1 + LLM planner | .908 | .74 | .982 | 1.00 | 1.00 | .850 | .923 | .942 | .37 |
| **L2 + refined prompt rules** | **.915** | **.75** | **.991** | **1.00** | **1.00** | **.867** | **.930** | **.941** | .37 |
| X1 coverage gate 0.5 (rejected) | .657 | .18 | .818 | 1.00 | 1.00 | .417 | .710 | .785 | 0 |

* The model rows used `gemini-3.5-flash-lite`; cost is list price for the 400 questions.
* The share of stale (superseded) answers falls from .343 at A3 to 0 at A4.
* L2's prompt rules came from L1's errors, so its three-question gain is optimistic and within noise.
* L1 used an earlier prompt that the current code no longer contains.

## What did not work

1. **A lexical coverage gate to detect undisclosed metrics.** At 0.5 it caught every unanswerable question but also
   rejected loosely worded answerable ones. At 0.3 it remains a cheap pre-filter and the planner decides.
2. **Expecting injection filters to raise rule-only scores.** They have no measurable effect there, because rules cannot
   obey text. Their job is to shield the model: on 60 injection questions with the model, robustness was 70.0% with
   defences off and 86.7% with them on, and attack strings appeared in 4 answers versus 0.
3. **More model "thinking".** Medium versus low effort on 23 questions gave the same 16 correct answers at about four
   times the output tokens.

## Cross-model check without answers

The hidden test set has no answer key, so its accuracy can't be measured. As a rough stand-in, the free-form test
questions were answered twice, once by each of two Gemini Flash-Lite models, and the answers compared (889 questions;
agreement means numbers within 1%, or both abstaining).

| Set | Questions | Agreement |
|---|---|---|
| Test, first answered by 3.1, rechecked by 3.5 | 453 | 89.4% |
| Test, first answered by 3.5, rechecked by 3.1 | 436 | 86.7% |
| **Test, all** | **889** | **88.1%** |
| Dev, same rule | 173 | 93.1% |

How to read it:
* Agreement is not accuracy. On dev, accuracy was only 85.7% even where the two models agreed, because both make the
  same mistakes.
* It is a drift signal. Agreement is about five points lower on test than on dev, so the free-form test questions are
  probably somewhat harder, and accuracy there is probably lower than on dev.
* Abstention rates were similar on both sides (about 7–9%), so the abstention behaviour looks stable.

## An ambiguity that cannot be fixed by prompting

For questions like "how much did X increase?", the answer key sometimes wants an amount and sometimes a percentage,
with identical wording. Among 15 such dev questions, 11 wanted an amount and 4 a percentage, and the default (amount)
was right 9 of 11 times and wrong for all 4 percentage ones. Flipping the default would score worse, so the ambiguity
is left as a known limit.

## Remaining errors (all on the model path)

1. **Wrong operand** (the largest group): right page, wrong row or definition.
2. **Ambiguous operation:** "how much did X change" sometimes expects a percentage rather than an amount.
3. **Too literal:** refusing a derivable or garbled question, or copying a rounded printed percentage.

## Evidence highlighting

Boxes come from the PDF text layer (PyMuPDF words), with no OCR or layout model, trimmed to the digits by estimated
glyph width. Restated figures point to the amendment's cell. Injected lines are removed at indexing, so they cannot be
boxed. On the development set: precision .938, recall .948, **F1 .941**, with no boxes on unanswerable questions.

A box can be wrong while the answer is right: when the same value is printed in two places, the system may highlight
the other one.
