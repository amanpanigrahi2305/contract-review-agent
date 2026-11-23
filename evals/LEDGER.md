# Eval ledger

Each entry: the prediction, written **before** the run, then the measured result (copied
from the result file named in the entry). Predictions are guesses; results are measured.

Models: small = `gpt-4.1-mini`, large = `gpt-4.1`, embeddings = `text-embedding-3-small`.

---

## 1. B on dev (10 contracts, CUAD train split): first real run, pipeline check

**Prediction (2026-11-23, before the run):**
- detection F1 0.75 to 0.85; span F1 0.55 to 0.70
- grounding first try >= 0.90 (the prompt asks for verbatim quotes, excerpts are short)
- review rate 0.20 to 0.35
- cost per contract USD 0.005 to 0.015; latency p50 5 to 15 s

**Result** (`evals/results/B-dev10-real-20261123T093925Z.json`): detection P 0.759 /
R 0.932 / F1 0.837; span F1 0.796; grounding first try 0.852; review rate 0.08;
auto-accepted precision 0.717; cost per contract USD 0.0118; latency p50 6.1 s, p95 8.9 s.
Spend USD 0.118.

Grounding was lower than predicted. Cause found on dev: CUAD texts contain layout filler
inside sentences ("pursuant ------------- hereto"); the model drops it when quoting, so
faithful quotes failed the check. Fix: the checker treats runs of 3+ filler characters as
whitespace (words must still match exactly). This is a checker bug fix, made on dev,
before any test-set run, and it applies to A, B and C alike.

**1b. Same run after the fix** (`B-dev10-real-20261123T094255Z-fillerfix.json`, replayed
from the response cache, USD 0): grounding first try 0.852 -> 0.944, review rate
0.08 -> 0.03, detection and span unchanged (F1 0.837, span F1 0.796).

---

## 2. A on test (60 contracts): baseline, full contract in one gpt-4.1 call

**Prediction (2026-11-23, before the run):**
- detection F1 about 0.80 (the large model sees everything)
- span F1 about 0.60 (it may quote longer passages than the lawyers' spans)
- grounding first try about 0.85 (long context, more paraphrase risk)
- cost per contract about USD 0.03; latency p50 about 15 s

**Result** (`evals/results/A-test60-real-20261123T094910Z.json`, no cache): detection
P 0.827 / R 0.909 / F1 0.866; span F1 0.808; grounding first try 0.961; review rate
0.032; auto-accepted precision 0.834; cost per contract USD 0.0265; latency p50 3.3 s,
p95 5.6 s; no contract needed truncation (largest prompt 54,632 tokens). Run cost USD 1.59.

Better than predicted on every metric except cost (as predicted) and much faster than
predicted: one long-context call is quicker than I guessed. Grounding was high: gpt-4.1
copies verbatim well.

---

## 3. B on test (60 contracts): RAG + gpt-4.1-mini + grounding check and retry

**Prediction (2026-11-23, before the run):**
- detection F1 about 0.78 (a bit below A: retrieval can miss a clause)
- span F1 about 0.62
- grounding first try about 0.92
- cost per contract about USD 0.01 (about 3x cheaper than A); latency p50 about 8 s

**Result** (`evals/results/B-test60-real-20261123T095031Z.json`, no cache): detection
P 0.751 / R 0.939 / F1 0.835; span F1 0.765; grounding first try 0.958; review rate
0.032; auto-accepted precision 0.763; cost per contract USD 0.0097; latency p50 3.1 s,
p95 11.5 s. Run cost USD 0.58.

F1 close to the prediction, 0.031 below A; cost 2.7x lower than A, as predicted. Recall is
higher than A's but precision is much lower: the small model says "present" too often.
The review queue does not catch these false positives (review rate 3%, auto-accepted
precision 0.763), so the confidence rules are not doing their job yet.

**Note on two earlier test runs** (`A-test60-real-20261123T094432Z.json`,
`B-test60-real-20261123T094432Z.json`): I started them by mistake in a way that was
killed after a few seconds, then started them again. The killed attempt had already made
some calls, so the second attempt replayed 14 (A) and 132 (B) answers from the cache, and
the two ran at the same time, which mixed their spend counts. Their quality metrics are
close to the clean runs above (A F1 0.862, B F1 0.841), but their latency is not real, so
they are kept for the record only. `report.py` uses the clean runs.

---

## 4. C on dev (10 contracts): B + a verifier pass by the large model

**The one change** (chosen from `evals/ERRORS.md`): after the grounding check passes for a
"present" answer, `gpt-4.1` sees the cited passage with 600 characters of context on each
side, the CUAD definition and a short "does not count" note, writes its reason first and
then decides. If it says the passage does not establish the clause, the answer becomes
"not present" (the candidate passage is kept) and goes to the review queue. Retrieval,
chunking, the extraction prompt and the small model are unchanged from B.

Why: 13 of 23 dev errors were look-alike passages marked present (groups 1 and 2), all
auto-accepted with confidence >= 0.8. A second, independent judgment targets exactly
those, and its disagreement is the review signal that self-reported confidence was not.

**Prediction (2026-11-23, before the run):**
- false positives 13 -> about 6; true positives 41 -> about 39
- detection precision 0.759 -> about 0.87; recall 0.932 -> about 0.89; F1 0.837 -> about 0.88
- review rate 0.03 -> about 0.10
- cost per contract USD 0.010 -> about 0.022 (one large-model call per present answer)

**Result** (`evals/results/C-dev10-real-20261123T100432Z.json`, no cache): TP 35, FP 2,
FN 9, TN 54. Precision 0.946 / recall 0.795 / F1 0.864; span F1 0.840; review rate 0.19;
auto-accepted precision 0.943; cost per contract USD 0.0207; latency p50 5.0 s, p95 7.3 s.
Run cost USD 0.21.

The verifier rejected 17 "present" answers: 11 were real false positives and 6 were true
clauses (renewal x2, uncapped liability, change of control, anti-assignment, expiration
"until terminated"). Precision rose more than predicted and recall fell more than
predicted; F1 rose less than predicted (+0.027, not +0.04). The 6 wrongly rejected clauses
are not lost silently: all rejections go to the review queue with the candidate passage.
I did not tune the verifier further on dev; the test run below uses it as is.

---

## 5. C on test (60 contracts)

**Prediction (2026-11-23, before the run, written together with entry 4):**
- detection precision 0.751 -> about 0.84; recall 0.939 -> about 0.91; F1 0.835 -> about
  0.87 (close to A's 0.866)
- span F1 0.765 -> about 0.79
- review rate 3% -> about 9%; auto-accepted precision 0.763 -> about 0.88
- cost per contract USD 0.0097 -> about 0.022 (still below A's 0.0265); latency p50 3.1 s
  -> about 4.5 s

**Result** (`evals/results/C-test60-real-20261123T100536Z.json`, no cache): TP 191, FP 17,
FN 40, TN 352. Precision 0.918 / recall 0.827 / F1 0.870; span F1 0.815; grounding first
try 0.962; review rate 15.0%; auto-accepted precision 0.919; cost per contract USD
0.0191; latency p50 4.3 s, p95 6.0 s. Run cost USD 1.15.

Against the prediction: F1 0.870 (predicted about 0.87), span F1 0.815 (about 0.79),
auto-accepted precision 0.919 (about 0.88), cost USD 0.0191 (about 0.022), latency p50
4.3 s (about 4.5 s). Precision went higher (0.918 vs about 0.84) and recall lower (0.827 vs
about 0.91) than predicted, the same pattern as on dev. Review rate 15% (predicted about
9%).

Against B: F1 +0.035, precision +0.167, recall -0.112, auto-accepted precision
0.763 -> 0.919. The verifier rejected 80 "present" answers: 51 were false positives and 29
were true clauses, which now wait in the review queue instead of being auto-accepted
as wrong or right. Expiration value accuracy fell from 45.5% to 39.4% because rejected
expiration answers lose their value.

Against A: same F1 (0.870 vs 0.866) and span F1 (0.815 vs 0.808) at 28% lower cost per
contract (USD 0.0191 vs 0.0265), with higher precision (0.918 vs 0.827) and higher
auto-accepted precision (0.919 vs 0.834), but lower recall (0.827 vs 0.909) and a
5x larger review queue (15% vs 3.2%).

---

## 6. C on test again (same 60 contracts), with the NFKC grounding fix

**Why a re-run:** the run in entry 5 used the grounding check before commit `b5276db`,
which folds Unicode compatibility forms (NFKC) so that, for example, a Greek question mark
U+037E in PDF text matches the ";" a model writes. The fix was found on a PDF upload after
entry 5. The product ships with the fix, so the published C result should come from the
same code. Nothing else changed: same sample, models, prompts, retrieval and verifier.
The entry 5 file `C-test60-real-20261123T100536Z.json` is kept; `report.py` uses the
newest clean real run of each approach.

**What the fix can change on this sample (measured before the run, from the entry 5 raw
file and the CUAD texts):** 6 of the 60 test contracts contain a character that NFKC
changes (U+2026 "…" 152 times, U+2122 "™" 10, U+00B5 5, U+00BD 2, U+00BA 1). In the
entry 5 run, 10 quotes failed grounding on the first try and 5 still failed after the
retry; none of the 10 is in one of those 6 contracts. With the same model outputs, the fix
would change no answer. So most of any difference in this re-run will come from run-to-run
variation of the models (temperature 0 is not fully deterministic), not from the fix.

**Prediction (2026-11-23, before the run):**
- detection F1 0.870 -> 0.86 to 0.88; span F1 0.815 -> 0.80 to 0.83
- auto-accepted precision 0.919 -> 0.90 to 0.94; review rate 15.0% -> 13% to 17%
- grounding first try about 0.96; quotes still ungrounded after the retry about 5 (0 to 8)
- 5 to 20 of the 600 present / not-present answers differ from the entry 5 run, mostly
  verifier decisions on borderline passages
- cost per contract about USD 0.019 (run cost USD 1.05 to 1.25); total spend after the
  run about USD 7.0, under the USD 9 guard

**Result** (`evals/results/C-test60-real-20261123T213345Z-nfkc.json`, no cache, commit
`3f403b5`): TP 189, FP 18, FN 42, TN 351. Precision 0.913 / recall 0.818 / F1 0.863;
span F1 0.804; grounding first try 0.952; review rate 15.3%; auto-accepted precision
0.913; cost per contract USD 0.0190; latency p50 4.8 s, p95 7.1 s. Run cost USD 1.14;
total spend after the run USD 7.02.

Against the prediction: inside the predicted range on F1, span F1 (at the low end),
auto-accepted precision, review rate, cost, quotes ungrounded after the retry (7) and
answers changed (7). Grounding first try was 0.952, a little under the predicted 0.96.

What changed, from `uv run python -m evals.compare_runs C-test60-real-20261123T100536Z
C-test60-real-20261123T213345Z-nfkc`: 7 of 600 present / not-present answers differ
(2 are now right, 5 are now wrong), 16 review statuses and 3 span results differ; the
verifier rejected 80 answers in both runs. I also re-ran every final quote of both runs
through the grounding check as it was before `b5276db` (a one-off check, not kept as a
script): the result is the same for all 287 quotes of this run and all 288 of entry 5.
So no answer in this run depended on the NFKC fix; the 7 changes are run-to-run variation
of the models at temperature 0.

What this means: two identical C runs differ by 0.007 F1 (0.870 vs 0.863). That is more
than the gap between A and C (0.866 vs 0.863), so a single run cannot rank A and C on F1.
Entry 7 puts bootstrap intervals on this.

---

## 7. Bootstrap confidence intervals (no model calls)

**Method:** `evals/bootstrap.py` resamples the 60 test contracts with replacement 1,000
times (seed 2305) and recomputes detection F1, span F1 and auto-accepted precision on each
resample, from the raw files of the existing runs. The 95% interval is the 2.5th to
97.5th percentile. Contracts are the unit because the 10 answers of one contract share a
text and a model run. It also computes paired intervals for the differences (C - A,
C - B, B - A) on the same resampled contracts.

**Prediction (2026-11-23, before computing):**
- detection F1 intervals about 0.07 wide (about +/- 0.035); span F1 a bit wider
- the A and C intervals overlap for detection F1 and span F1; the paired F1 difference
  C - A includes zero
- auto-accepted precision: the A and C intervals overlap a little, but the paired
  difference C - A stays above zero
- C - B on F1: the paired difference is above zero, but only just

**Result** (`evals/results/bootstrap.json`; the runs shown in the README: A `094910Z`,
B `095031Z`, C `213345Z-nfkc`):

| Run | Detection F1 [95% CI] | Span F1 [95% CI] | Auto-accepted precision [95% CI] |
|---|---|---|---|
| A | 0.866 [0.827, 0.899] | 0.808 [0.759, 0.852] | 0.834 [0.785, 0.880] |
| B | 0.835 [0.800, 0.865] | 0.765 [0.726, 0.807] | 0.763 [0.716, 0.805] |
| C | 0.863 [0.832, 0.894] | 0.804 [0.763, 0.844] | 0.913 [0.879, 0.947] |
| C - A (paired) | -0.003 [-0.034, +0.030] | -0.005 [-0.046, +0.042] | +0.079 [+0.043, +0.120] |
| C - B (paired) | +0.028 [-0.005, +0.066] | +0.038 [+0.003, +0.079] | +0.150 [+0.110, +0.192] |
| B - A (paired) | -0.031 [-0.064, +0.001] | -0.043 [-0.085, +0.001] | -0.071 [-0.113, -0.031] |

The entry 5 C run gives F1 0.870 [0.843, 0.897]; the 0.007 between the two C runs is well
inside either interval.

Against the prediction: F1 intervals are 0.062 to 0.072 wide and span F1 intervals 0.081
to 0.093 (as predicted). A and C overlap on F1 and span F1, and the paired F1 difference
includes zero (as predicted). For auto-accepted precision the A and C intervals overlap by
only 0.001 (A up to 0.880, C from 0.879) and the paired difference stays above zero (as
predicted). C - B on F1 was wrong: the interval [-0.005, +0.066] includes zero, so the
verifier's gain in F1 over B is not clear on this sample; its gains in span F1 and
auto-accepted precision are.

What it means: on 60 contracts, A and C cannot be told apart on detection or span
quality. What C buys over A is cost (28% less per contract) and auto-accepted precision
(+0.079, a clear difference), and it pays with recall and review work.
