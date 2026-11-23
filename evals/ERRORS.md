# Error analysis (dev set only)

Run: approach B on the 10-contract dev set (CUAD **train** split, never the test set),
`evals/results/B-dev10-real-20261123T094255Z-fillerfix.json`, after the grounding fix in
LEDGER entry 1. 100 clause decisions: 41 TP, 13 FP, 3 FN, 43 TN, plus span and value misses.

I read every failure (23 in total) and grouped them by cause. Quotes are short CUAD
excerpts (CC BY 4.0, The Atticus Project), cut with "...".

**The most important finding:** all 23 failures were auto-accepted, with model confidence
0.80 to 1.00. The model's own confidence carries no signal, so the review queue (3% of
clauses) never sees the errors.

## Summary

| # | Cause | Count | Type |
|---|---|---|---|
| 1 | Look-alike passage marked present (over-broad reading of the CUAD definition) | 9 | FP |
| 2 | "Present" contradicts the model's own reason | 4 | FP |
| 3 | Expiration value is relative; lawyers give the computed date | 5 | value |
| 4 | Non-Compete missed (competitor restrictions read as other clauses, or not seen) | 3 | FN |
| 5 | Right topic, wrong or wider span | 2 | span |
| | **Total** | **23** | |

Group 1 and group 2 are 13 of 23 errors, all false positives, all auto-accepted. They need a
second, independent look at each "present" answer against the definition. That is
approach C (see LEDGER.md).

## 1. Look-alike passage marked present (9)

The excerpt is about a nearby topic, and the model stretches the definition.

1. **Change Of Control**, GlobalTechnologiesGroup: quotes the assignment clause ("no
   party may assign ... without the other party's prior written consent.
   Notwithstanding ..., either party may assign ... without the other party's
   consent ..."). A merger carve-out in an assignment clause is not a change-of-control
   right (no termination right, no consent or notice because of the change of control).
2. **Change Of Control**, NetGrocer: "Neither party may assign this Agreement ... except
   that no such consent will be required in connection with (i) a merger,
   reorganization or sale of all ..." Same pattern.
3. **Change Of Control**, GSV: the same assignment-with-merger-carve-out wording.
4. **Change Of Control**, Neoforma: "16.2 NO ASSIGNMENT ... provided, however, that either
   Party may transfer ..." Same pattern.
5. **Renewal Term**, GSV: "the first year of the term ... will be extended without
   additional ... fees for up to an additional four (4) months" if clickthroughs are not
   delivered. A conditional make-good extension, not a renewal term.
6. **Termination For Convenience**, XLI Technologies: "XLI and/or WCC may renegotiate
   and/or cancel this Agreement at any time ... in the event any of the following
   conditions occur". Termination on conditions is not termination without cause.
7. **Uncapped Liability**, Aspirity: an indemnity ("Contractor agrees to indemnify and hold
   Company ... harmless ...") read as uncapped liability because no cap is written next
   to it.
8. **Exclusivity**, Neurobo: a supply clause ("Dong-A shall (i) supply to NeuroBo the
   Licensed Products ...") read as an exclusive requirements commitment.
9. **Exclusivity**, NetGrocer: "Excite will not ... display on the Excite Site content ...
   promoting NetGrocer's 'Competitors'". The lawyers labeled this passage Non-Compete;
   the model called it Exclusivity (see also 4.1).

## 2. "Present" contradicts the model's own reason (4)

The model picks the closest passage, sets `present=true`, and then explains why the
clause is absent.

10. **Renewal Term**, iMine: reason: "the agreement expires unless extended by both
    parties in writing, indicating renewal requires mutual agreement rather than
    automatic renewal."
11. **Exclusivity**, iMine: quotes the title "NON-EXCLUSIVE DISTRIBUTOR AGREEMENT";
    reason: "explicitly titled as a Non-Exclusive Distributor Agreement, indicating no
    exclusivity commitment."
12. **Termination For Convenience**, Neurobo: quotes the termination-for-breach clause;
    reason: "only for cause (material breach or bankruptcy), no clause allowing
    termination for convenience."
13. **Uncapped Liability**, Stamps.com: quotes the limitation-of-liability clause;
    reason: "capping liability ..., indicating liability is capped, so uncapped liability
    is not present."

## 3. Expiration value is relative; the lawyers' answer is a date (5)

The quote is right (span Jaccard 0.68 to 1.0), but the excerpt states the term relative to
an effective or launch date, the model cannot see that date, and the value becomes
"P1Y after start". CUAD's lawyers computed the calendar date.

14. GlobalTechnologiesGroup: "end twelve (12) months after the Launch". Gold 2006-07-13,
    predicted "P1Y after start".
15. iMine: "remain in full force and effect for a period of two years (2)". Gold
    2020-07-19, predicted "P2Y after start".
16. Stamps.com: "end on the fifth anniversary of the Effective Date". Gold 2004-04-27,
    predicted "P5Y after start".
17. Neoforma: "through the day prior to the second anniversary of the Effective Date".
    Gold 2001-11-19, predicted "P2Y after start".
18. GSV: "will not end until Excite displays ... a total of XXXX impressions". Gold
    "perpetual"; the model guessed "two years" (P2Y). The term has no fixed end.

## 4. Non-Compete missed (3)

19. NetGrocer: "Excite will not enter into any agreement to display ... content ...
    promoting NetGrocer's 'Competitors'". The model put this passage under Exclusivity
    (item 9), so Non-Compete came back "not present".
20. GSV: "Excite will in 'good faith' ensure Client that the above mentioned banners ...
    will be more prominently presented than any other 'competitive retailer's' banners".
    A soft competitor restriction that the model did not see as non-compete.
21. iMine: "The Distributor shall not, during the term of this Agreement, directly or
    indirectly market, sell, distribute ... any products which are competitive with the
    iMine Products". A plain non-compete. The model said "neither excerpt contains" one,
    so either retrieval missed it or the model misread it.

## 5. Right topic, wrong or wider span (2)

22. **Exclusivity**, Stamps.com: the quote starts at the "(d) Exclusivity" heading and runs
    into a "provided, however" proviso. The lawyers labeled the two sub-clauses
    separately, so the best Jaccard is 0.378 (< 0.5).
23. **Change Of Control**, Stamps.com: the model quotes the assignment clause; the
    labeled passage is a trigger elsewhere ("MBE ceases to own at least [***] shares of
    common stock of the Company"). Jaccard 0.122.

## What this means

- **Precision is the problem, not recall** (dev recall 0.932, precision 0.759; test
  B 0.939 / 0.751). Groups 1 and 2 are judgment errors on a passage that is in front of the
  model, not retrieval errors.
- **The confidence signal is broken.** Self-reported confidence is near 0.95 for right
  and wrong answers alike, so rule-based review routing cannot catch these errors.
- Group 3 needs the effective date in context (a retrieval change); group 4 is a
  definition overlap (Non-Compete vs Exclusivity) that the lawyers resolve case by case.

**Chosen change for C:** an independent verifier pass by the large model on every
"present" answer (groups 1 and 2, 13 of 23 errors). Details and the prediction are in
LEDGER.md, entry 4. Not chosen: an effective-date retrieval for group 3 (5 errors, value
only, not detection), and a Non-Compete prompt change (3 errors).
