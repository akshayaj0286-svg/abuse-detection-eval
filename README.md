# Hate-speech detection: where does the classifier fail?

A classifier that sends likely hate speech to human review, with the evaluation needed to
decide whether it can be trusted. It is trained on 24,783 public tweets labelled by
[Davidson et al. (2017)](https://ojs.aaai.org/index.php/ICWSM/article/view/14955).

**Content warning:** the dataset contains hateful language. It is downloaded by the code and is
not stored in this repository.

## Findings

1. **Accuracy hides the problem.** The model is 94.1% accurate, but so is doing almost nothing:
   never flagging a post scores 93.9%. At 53% precision it catches 24% of hate speech.
2. **Long posts slip through.** Recall is 41% for posts under 50 characters and 10% for posts of
   100 or more.
3. **Simple evasion works on a keyword model.** Writing words in leetspeak cuts the baseline's
   recall from 26% to 16%. Text normalisation and character n-grams keep it at 25%.
4. **Hardening did not improve ordinary performance.** The PR-AUC gain on unmodified posts is
   0.008, with a 95% interval of -0.018 to 0.033, so there is no evidence of a real difference.
5. **Mistakes are mostly about severity.** 62 of the 63 wrongly flagged posts were labelled
   "offensive but not hate speech". 80% of hate posts in the test set had a split annotator vote.

![Recall by post length](reports/recall_by_length.png)

## Results on 4,861 held-out posts (297 hate speech)

| | Baseline: word TF-IDF | Hardened: normalised words + characters |
|---|---|---|
| PR-AUC (95% interval) | 0.368 (0.313–0.428) | 0.376 (0.318–0.435) |
| Precision | 54.3% | 53.3% |
| Recall (95% interval) | 25.6% (20.5–30.3) | 24.2% (19.1–29.4) |
| Recall, leetspeak | 15.5% | 24.6% |
| Recall, dot inserted in words | 13.8% | 24.2% |
| Recall, repeated letters | 16.5% | 20.2% |
| Recall, swapped letters | 18.2% | 17.5% |

The normaliser is written to undo leetspeak and dots, so those two rows show that a known attack
is fixed. Swapped letters are not handled, and the hardened model is no better there.

## Method

- **Data:** posts are loaded into SQLite. SQL removes duplicates and builds the slices. Splits are
  made by a hash of the normalised text, so copies of a tweet cannot be in both train and test.
- **Models:** logistic regression with balanced class weights. Regularisation is chosen by
  validation PR-AUC.
- **Threshold:** the lowest score that reaches 50% precision on validation data, meaning about
  half of the posts sent to reviewers would be hate speech.
- **Evaluation:** intervals are from 1,000 bootstrap samples. Slice metrics are computed in
  [SQL](sql/03_slice_metrics.sql).
- **Serving:** FastAPI with `/score` and a `/drift` check that compares recent scores with the
  validation scores. Submitted text is not stored.

## Run it

Needs Python 3.13.

```bash
pip install -r requirements.txt
export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"
python -m abuse_eval.data        # download, load into SQLite, print the audit
python -m abuse_eval.train       # train, evaluate, write reports/
python -m abuse_eval.plot
pytest
uvicorn abuse_eval.api:app       # then open http://localhost:8000/docs
```

Or `docker build -t abuse-eval . && docker run -p 8000:8000 abuse-eval`.

### Compare with an LLM

`llm_compare.py` tests a short prompt and a policy-based prompt with a Gemini model on the same
posts. It reports blocked replies separately and adjusts precision to the real hate-speech rate.
**No LLM results are included yet.**

```bash
export GEMINI_API_KEY=...
python -m abuse_eval.llm_compare --model MODEL_NAME --split val
```

## Limits

- This is a study project and is not fit for real moderation.
- The labels are noisy, and [later work](https://arxiv.org/abs/1905.12516) by the dataset's first
  author examines racial bias in it. There is no author information here, so that bias is not measured.
- The posts are English tweets from before 2018, selected with a hate-speech lexicon. The rate of
  hate speech and the vocabulary will differ elsewhere.
- Some slices are small. The long-post slice has 96 hate posts.

## Next steps

- Find out why long posts are missed, for example by scoring them in shorter windows.
- Run the LLM comparison and check whether it helps on long posts.
