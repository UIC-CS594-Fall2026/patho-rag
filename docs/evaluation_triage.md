# Evaluation triage: twelve preselected image pairs

The current 300-image scores remain provisional. Direct text review found
predicate-matching errors, inconsistent fact granularity and incomplete claim
extraction. These problems affect the evaluator; this triage does not establish
the clinical accuracy of either generation condition.

## Scope and preservation

The review covers the twelve cases chosen before the original judge run:
25, 28, 35, 37, 68, 100, 120, 121, 136, 229, 258 and 288. It compares the
24 original descriptions with their 96 source Q/A rows, the 57 shared fact groups
and all 123 extracted claim records. That is 114 fact-side judgments.

This is direct ChatGPT AI-assisted adjudication, not human or pathology-expert
validation. The judge outputs were visible during triage. Explicit A/B condition
mappings were withheld during text review, but reference citations can reveal a
likely condition. Original image pixels were not examined, so an unverified
visual claim is not declared clinically false.

The original descriptions, Q/A, judge responses and 300-image scores are
unchanged. Proposed labels are saved for review and have not been applied.
No model API calls, agents, model changes, commits or pushes were used.

## Findings

| Fact-side triage status | Count |
| --- | ---: |
| Clear textual scoring error | 11 |
| Rubric decision needed | 13 |
| Fact inventory or annotation-scope review needed | 30 |
| Earlier AI spot-check overreach | 3 |
| No clear textual scoring error identified | 57 |

These are triage categories, not a measured evaluator accuracy. Unresolved cases
are not assumed correct or wrong. Multiple rows can refer to the same image or
shared annotation, so the 114 rows are not independent observations.

### Full credit without the required fact

Nine of the eleven clear errors over-credited an annotation as correct. They
occurred in cases 35, 37, 100 and 258. The other two were uncertain-versus-omitted
errors in case 68. Specific examples:

| Case | Annotated target | Description evidence used by the judge | Problem |
| --- | --- | --- | --- |
| 35, A and B | Normal cardiovascular image | Heart | Organ identity does not assert normality. |
| 37, B | Dilated atrium with the stated context | Atria are visible | Visibility does not assert dilation. |
| 37, A and B | Left ventricle shown on the right | Left ventricle / four-chamber view | The spatial relationship is missing. |
| 100, A | Aorta with normal intima | Smooth inner lining | The aorta identity is never stated. |
| 100, A | Cardiovascular / vasculature | Tubular anatomical specimen | The judge imports the hidden aorta answer to identify a generic tube. |
| 258, B | Polyarteritis nodosa is present | Could be compatible with vasculitis, such as polyarteritis nodosa | A tentative possibility was promoted to an asserted finding despite the fixed rubric. |
| 68, A and B | Amyloidosis is absent | Amorphous material | The judge introduces a possible amyloid interpretation that neither description states. |

Proposed corrections preserve uncertainty where appropriate. They do not infer
new diagnoses from the image or turn every unsupported statement into a
contradiction.

### Fact grouping changes what gets credit

In case 120, the judge merged liver identity, hepatobiliary system and cirrhosis
with a specified etiology into one target. These are not equivalent facts.
Both descriptions explicitly identify liver/cirrhosis, yet the merged target
loses those separately supported components because the etiology is absent.
That is a target-definition problem, not simply a wrong label.

Cases 25 and 136 also need a fixed policy for partial compound facts. Naming
the right cell types is not necessarily the same as stating the whole
wall-thickness/infiltration fact. Describing centromere position and arm lengths
needs a consistent rule for a target that says classification by size and
centromere position. These are held for rubric decisions rather than counted as
clear clinical errors.

Negative answers must retain their full question scope. A no answer to a
statement about another subject, or to a conjunction of findings and causes,
does not automatically prove every named finding absent from the query. Some
questions are valid short-answer benchmark items but are difficult to turn into
required facts for a free description. This is an evaluation-eligibility issue,
not a reason to delete dataset rows or declare them contradictory.

### Whole-claim support and missing claims

Thirty-four of the 123 extracted claim entries are flagged for review. Twenty-
seven involve partial evidence being used to support a whole compound claim;
the rest concern anatomical entailment, uncertainty, atomicity or allowed
inferences. For example, an annotation naming an organ does not also establish
the stain, color, cell morphology, arrow placement and magnification included
in the same sentence.

The review records seventeen concrete source spans missing from claim
inventories across nine pairs. This is a lower-bound list of examples, not a
complete replacement extraction. Missing items include:

- The hypertrophic-cardiomyopathy interpretation in case 37 A.
- The metastatic-carcinoma possibility in case 28 A.
- Centromere, arm and satellite details in case 136.
- The differential containing pulmonary thromboembolus and squamous-cell
  carcinoma in case 288 A.

Their truth is not established by this observation. The problem is that a rate
over an incomplete or inconsistently split claim list cannot reliably measure
all the claims in a description. Some speculative diagnoses are not being
assessed at all.

### The earlier AI spot check was not ground truth

Some differences came from the earlier AI review, including interpreting a
generic vascular/cystic space as partial evidence of congested sinuses and
treating qualified alternatives as a definite contradiction. It also sometimes
excluded fragmentary individual Q/A without considering shared context.

The earlier 52.6% agreement mixes individual Q/A labels with shared compound
fact groups. It is an agreement diagnostic, not evaluator accuracy or a human
validation result. The new worksheet uses the same 57 proposed fact units and
asks a person to validate those units before labeling descriptions.

### The repeat check changes more than order

Four of the ten repeated pairs changed their fact grouping or eligibility.
Across the remaining six pairs with the same inventory, agreement was still
only 71/94 Q/A-side comparisons (75.5%). Overall it was 106/146 (72.6%).
Because the repeat regenerates both the inventory and judgments, the experiment
does not isolate position bias from repeat variation or target changes. A
future judge check should hold the annotation inventory fixed and include both
same-order and reversed-order repeats.

## Next evaluation decisions

1. Define and verify the reference fact inventory from Q/A before exposing the
   descriptions to the judge. Do not merge non-equivalent organ, finding,
   location and etiology targets.
2. Require every predicate and qualifier for full credit. Make partial support,
   explicit abstention, omission and tentative alternatives distinguishable.
3. Preserve negative-question scope and decide which annotation facts are
   meaningful targets for free descriptions.
4. Check claim-list completeness and atomicity before calculating a claim rate.
5. Have a person review the preselected cases using the matched-unit worksheet.
   Resolve the rubric on development material before any new complete judge run.

No evaluator repair or re-scoring of the 300-image results is implemented by
this triage. In particular, the audit is not used to silently patch selected
test cases and then publish improved aggregate scores.

## Artifacts

All detailed records are in
`data/test_description_evaluation_300/triage_12_v1/`:

- `summary.json`: counts, scope, limitations and protected source hashes.
- `fact_triage.json` and `fact_triage.csv`: all 114 fact-side reviews, evidence,
  proposed labels and rationales.
- `claim_triage.json`: all 123 extracted claims and review flags.
- `missing_claim_examples.json`: seventeen exact source spans for inspection.
- `repeat_check_triage.json`: inventory-sensitive repeat diagnostics.
- `blinded_human_review_packet.json` and `human_review_worksheet.csv`: a packet
  without judge labels and an unfilled 57-unit review sheet.
- `condition_mapping.json`: a separate A/B key to open after review.
