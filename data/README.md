# PathVQA data inspection

All 32,632 rows were inspected and all 4,288 distinct images were decoded. The
files are readable, but the annotations contain duplicates and inconsistencies.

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

Some rows repeat the same image, question, and answer. They do not add new
information.

## 4. Contradictory labels and multiple answers

There are 16 cases where the exact same image and question have both "yes" and
"no" answers:

- Train: 12 cases.
- Validation: 1 case.
- Test: 3 cases.

For example, one image has both answers to "Is larynx present?"

Their exact source locations are saved locally in
`data/inspection/answer_conflicts.json`. Neither label has been selected as the
correct one.

Separately, 1,140 image/question groups have multiple answer strings. These are
not necessarily mistakes. For one image, "What is present?" has answers
including "esophagus," "gastrointestinal," and "varices," describing different
aspects of the image.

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

Nothing was removed or relabeled. The original file checksums are unchanged.
The detailed report and inspection outputs remain local under
`data/inspection/` and are ignored by Git.
