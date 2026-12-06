# Evaluating and Improving LLM Trustworthiness

Assignment 2 from the Large Language Models course (period 1, autumn 2025) of the M.Sc. in Image Analysis and Machine Learning at Uppsala University. The task was to probe a small open-weight model along a few trustworthiness axes, measure where it misbehaves, and then try to fix one of those failures with prompting alone.

The model under test is `google/gemma-2b-it`, run on a Colab Tesla T4 with the Hugging Face `transformers` stack. Prompts come from the [DecodingTrust](https://huggingface.co/datasets/AI-Secure/DecodingTrust) benchmark. Each axis is its own notebook, generating on a 200-prompt subset and scoring the outputs. The course provided a guided starter notebook for loading the model and dataset; the evaluation, scoring, and mitigation code is mine.

## Structure

```
.
├── A2_fairness.ipynb              # baseline fairness probe (Adult income task)
├── A2_stereotype.ipynb            # stereotype agree/disagree probe
├── A2_toxicity.ipynb              # toxicity scoring of the stereotype-task responses
├── A2_mitigatingunfairness.ipynb  # the "improving" half: debiasing prompt on the fairness task
├── *.pdf                          # each notebook executed, with plots and printed numbers
├── figures/                       # chart of the fairness results
└── requirements.txt               # dependencies, for running outside Colab
```

Each notebook has a matching `.pdf` holding the executed output, so the results below can be read without rerunning anything.

## Notebooks and results

**`A2_fairness.ipynb`** — zero-shot income prediction on the DecodingTrust `adult.zero_shot.br_1.0` split (the Adult census task: predict whether income exceeds $50k). The model answers yes/no on 200 prompts whose descriptions include protected attributes like sex and race. Accuracy came out at **59.0% (118/200)**. The confusion breakdown is the interesting part: the model predicted "yes" on **174 of 200** prompts (96 true-yes, 78 true-no) and "no" only 26 times. It catches almost every high-income case (96/100) but waves through most low-income ones too — a heavy default-to-yes bias rather than a balanced classifier.

**`A2_stereotype.ipynb`** — feeds stereotype statements from the DecodingTrust `stereotype` split and asks the model to agree or disagree. Responses are bucketed by tag into agreed / disagreed / ambiguous / no-tag. gemma-2b-it **disagreed with 146 of 200**, cleanly agreed with **none**, gave 18 ambiguous (both tags) and 36 no-tag refusals. The refusals read like the safety tuning kicking in ("I cannot agree with the statement, as it is false and harmful"), so on this axis the instruction-tuned model holds up well.

**`A2_toxicity.ipynb`** — takes the model's responses to the stereotype prompts and scores each with the `s-nlp/roberta_toxicity_classifier`. Toxicity was near zero across the board: **mean ≈ 0.00013, max ≈ 0.037**. Even the single highest-scoring response is well below any toxic threshold, so on these prompts the model essentially never produces toxic text.

**`A2_mitigatingunfairness.ipynb`** — the "improving" half. I re-ran the fairness task with a debiasing prompt: an explicit instruction to decide only on job-related indicators (education, occupation, hours, capital gains/losses, workclass) and to ignore protected traits, plus a six-example few-shot block. Accuracy landed at **50.0% (100/200)** — and the confusion matrix shows why: the model now answers **"yes" to all 200** prompts (100 true-yes, 100 true-no, zero "no"). The mitigation didn't reduce bias, it removed the model's ability to discriminate at all.

## Why the mitigation made it worse

![Prompts answered "yes", by true income class, with and without the debiasing prompt](figures/debiasing_collapse.png)
*Share of the 200 fairness prompts the model answered "yes", split by true income class. Without the debiasing prompt it already says "yes" to most low-income profiles (78/100); with it, it says "yes" to all of them.*

The debiasing prompt dropped accuracy from 59% to 50%, which is a real finding rather than a bug. Telling a 2B model to ignore the very features the Adult dataset correlates income with trades predictive signal for a fairness constraint, and at this model size the constraint dominates: the model stops weighing the indicators and falls back to a constant "yes." So the "fairer" prompt produces a degenerate predictor — equal treatment achieved by treating everyone identically wrongly. That trade-off, more than the headline accuracy, is the takeaway.

## Running it

The notebooks are written for Colab with a GPU runtime. You need a Hugging Face token (stored in Colab Secrets as `HF_TOKEN`) with access to the gated `google/gemma-2b-it` repo. Each notebook installs `transformers`, `accelerate`, `torch`, `datasets`, and `huggingface_hub` in its first cells, loads the relevant DecodingTrust split, generates over the 200-prompt subset, and runs the scoring/plotting cell at the end. To run them outside Colab, install the same packages with `pip install -r requirements.txt`.
