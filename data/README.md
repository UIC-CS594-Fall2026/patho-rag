# PathVQA data inspection

All 32,632 rows were inspected and all 4,288 distinct images were decoded.
Multiple questions per image, short answers, and different image types are
normal dataset characteristics. Repeated identical records and a small set of
confirmed yes/no label conflicts were also found. These findings do not
establish that the dataset is broadly unreliable.

## 1. What each row contains

Every row has:

- **Image:** the actual JPEG bytes and a filename.
- **Question:** a question about that image.
- **Answer:** the reference answer.

There is no separate paragraph description, organ label, disease label, or
patient ID. Most descriptive information comes from the Q/A pairs.

## 2. How much data we have

| Split | Q/A rows | Unique images | Repeated identical image-Q/A rows |
| --- | ---: | ---: | ---: |
| Train | 19,654 | 2,599 | 1,659 |
| Validation | 6,259 | 832 | 530 |
| Test | 6,719 | 858 | 608 |

A typical image has seven Q/A rows. Some have up to 32.

The split image counts add to 4,289, but one image appears in both train and
validation, giving 4,288 distinct images overall.

## 3. Repeated annotations

There are 2,797 repeated image-question-answer rows within splits, about 8.57%
of all rows.

These counts compare the original image bytes, question text, and answer text,
without treating different filenames as different images. Repeated identical
records are redundant, but do not by themselves mean that the answers are
incorrect.

Across all splits, there are 2,800 repeated image-question-answer occurrences.
The difference is three records that also repeat between train and validation.

## 4. Multiple answers and confirmed yes/no conflicts

There are 1,140 image/question groups with multiple answer strings. This does
not automatically indicate an error. For one image, "What is present?" has
answers including "esophagus," "gastrointestinal," and "varices," describing
different aspects of the image. Multiple answers can be valid.

There are 16 cases where the exact same image and question have both "yes" and
"no" answers:

- Train: 12 cases.
- Validation: 1 case.
- Test: 3 cases.

All 16 cases were independently rechecked by comparing the original JPEG
bytes and exact question text, without relying on computed image IDs. For
example, one image has both answers to "Is larynx present?"

These 16 pairs involve 32 rows, about 0.10% of the dataset. This does not mean
that all 32 labels are wrong, and it is not an estimate of the dataset's total
error rate.

Their exact source locations are saved locally in
`data/inspection/answer_conflicts.json`. Neither label has been selected as the
correct one. The independent verification is recorded in
`data/inspection/recheck.json`.

## 5. Question and answer patterns

| Answer category | Rows |
| --- | ---: |
| Yes | 8,906 |
| No | 7,332 |
| Open-ended answer | 16,394 |

Almost half the rows are yes/no questions. Open-ended answers average only
2.56 words.

The three most common questions account for 33.67% of all rows:

- "What is present?"
- "What does this image show?"
- "Where is this?"

Their wording alone tells us little without the image. A question answered
"no" describes something absent, so its wording cannot simply be treated as a
positive fact.

## 6. Image variety and formats

The visually checked samples include:

- Microscope images.
- Photographs of specimens.
- Molecular and explanatory diagrams.
- A hand X-ray.

These examples show variety, but the proportion of each image type has not
been counted.

All images are JPEGs, with different original color modes:

- 3,818 RGB.
- 452 CMYK.
- 18 grayscale.

Sizes also vary. All images decoded successfully, with no missing or blank
fields in the dataset.

## 7. What remains uncertain

There is no exact image overlap between train and test, but that does not rule
out similar crops, resized copies, or other near-duplicates. This audit also
does not establish medical correctness.

The original downloaded files were not changed or relabeled, and their checksums
are unchanged. A separate row-cleaned copy is described in Section 9 below.
The detailed report and inspection outputs remain local under
`data/inspection/` and are ignored by Git.

## 8. Published context and external checks

- [Pathological Visual Question Answering, He et al.](https://arxiv.org/html/2010.12435v1):
  the PathVQA authors describe medical verification of the annotations and
  acknowledge that some noise and errors may remain. This does not verify our
  exact local counts.
- [PathChat paper, Lu et al., Extended Figure 8](https://arxiv.org/html/2312.07814v1):
  the researchers discuss examples of vague questions and contradictory
  reference answers in PathVQA. Their findings provide published context,
  rather than verification of our specific 16 cases.
- [Separate public PathVQA repackaging audit](https://huggingface.co/datasets/nursultandev/pathmmu-pathvqa):
  the maintainer reports 4,288 distinct images, one train/validation image
  overlap, and 2,800 repeated image-question-answer occurrences across all
  splits for the same upstream revision. These agree with our counts. This
  is a separate maintainer's audit, not an official author audit.

## 9. Separate row-cleaned copy

The local `data/pathvqa_clean/` copy preserves valid Q/A and keeps one copy of
each exact image-question-answer record within its original split. Both labels
for the 16 confirmed yes/no conflicts are set aside in a quarantine file.

| Split | Repeated rows removed | Conflicting rows set aside | Retained rows |
| --- | ---: | ---: | ---: |
| Train | 1,659 | 24 | 17,971 |
| Validation | 530 | 2 | 5,727 |
| Test | 608 | 6 | 6,105 |
| Total | 2,797 | 32 | 29,803 |

All original images remain in their original splits, and the retained image
bytes, questions, and answers are unchanged. Other valid Q/A for the images with
conflicting labels are preserved. Exclusion reasons and source-row mappings are
saved with the cleaned copy.

Cross-split exact and visual overlap was deliberately left unchanged. The
cleaned copy does not establish image-independent evaluation and should be
identified as a derived dataset when reporting scores. The cleaned data,
quarantine, and audit files remain local and are ignored by Git.
