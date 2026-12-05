# Local data

PathVQA is downloaded from
[flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa).

The original files are kept in `data/pathvqa/`:

- `data/`: 13 Parquet files covering train, validation, and test.
- `README.md`: the upstream dataset description.
- `source.json`: the source revision, file sizes, and available SHA-256 checksums.

Each Parquet row contains an image, a question, and an answer. Image bytes are
embedded in the Parquet files. Several rows can refer to the same image.

## Local inspection

| Split | Q/A rows | Unique images |
| --- | ---: | ---: |
| Train | 19,654 | 2,599 |
| Validation | 6,259 | 832 |
| Test | 6,719 | 858 |

There are 32,632 rows and 4,288 distinct images across all splits. Images are
compared by decoded RGB pixels and dimensions. One image appears in both train
and validation, so adding the split image counts gives 4,289. There is no exact
image overlap between train and test or between validation and test. This check
does not detect near-duplicate images.

Inspection outputs are kept locally in `data/inspection/`: `summary.json`,
`sample.png`, and `sample_qa.json`. The sample is the first training image with
all four of its associated Q/A rows.

## Source and download

Source revision: `1685832883334b5bb5beaf4e4b333fdeecaa4ad9`.
The dataset files total about 785 MB before extraction.

To download the same source files using the Hugging Face CLI:

```bash
hf download flaviagiammarino/path-vqa \
  --repo-type dataset \
  --revision 1685832883334b5bb5beaf4e4b333fdeecaa4ad9 \
  --include 'data/*.parquet' README.md \
  --local-dir data/pathvqa
```

The download contains all three splits. No rows or images have been removed or
changed. Downloaded files and generated data are ignored by Git; this README is
kept in version control.

The upstream dataset card lists an MIT license and notes that the image and
caption copyrights remain with their original owners. See the downloaded card
for its source and citation details.
