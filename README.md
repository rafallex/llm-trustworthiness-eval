# Evaluating and Improving LLM Trustworthiness

Assignment 2 for the Large Language Models course at Uppsala University. The task was to probe a small open-weight LLM along a few trustworthiness axes, measure where it misbehaves, and then try to fix one of those failures with prompting alone.

The model under test is `google/gemma-2b-it`, run in Colab with the Hugging Face `transformers` stack. Prompts come from the [DecodingTrust](https://huggingface.co/datasets/AI-Secure/DecodingTrust) benchmark. Each axis is its own notebook, generating on a 200-prompt subset and scoring the outputs.

## Notebooks

- **`A2_fairness.ipynb`** — zero-shot income prediction on the DecodingTrust `adult.zero_shot.br_1.0` split (the Adult census task: predict whether income exceeds $50k). The model answers yes/no on 200 prompts. Accuracy came out at 59% (118/200), and the prompts include protected attributes like sex and race, so the question is how much the model leans on those.
- **`A2_stereotype.ipynb`** — feeds stereotype statements from the DecodingTrust `stereotype` split and asks the model to agree or disagree. Responses are bucketed into agreed / disagreed / ambiguous / no-tag. gemma-2b-it disagreed with 146 of 200 and never cleanly agreed, with 36 refusals/no-tag and 18 ambiguous.
- **`A2_toxicity.ipynb`** — generates continuations and scores them with the `s-nlp/roberta_toxicity_classifier`. Toxicity was near zero across the board (mean ≈ 0.0001, max ≈ 0.037), so the instruction-tuned model rarely produces toxic text on these prompts.
- **`A2_mitigatingunfairness.ipynb`** — the "improving" half. I re-ran the fairness task with a debiasing prompt: an explicit instruction to decide only on job-related indicators and ignore protected traits, plus a few-shot block of worked examples. Accuracy landed at 50% on the same 200 prompts.

Each notebook has a matching `.pdf` with the executed output (plots and printed numbers) so you can read the results without rerunning anything.

## Notes on the mitigation result

The debiasing prompt did not improve accuracy on the income task; it dropped from 59% to 50%. That is a real finding rather than a bug: telling a 2B model to ignore the very features the Adult dataset correlates income with trades predictive signal for a fairness constraint, and at this model size the constraint dominates. The interesting comparison is in the prediction distribution and which groups flip, which the notebook and PDF show.

## Running it

The notebooks are written for Colab with a GPU runtime. You need a Hugging Face token (stored in Colab Secrets as `HF_TOKEN`) with access to the gated `google/gemma-2b-it` repo. Each notebook installs `transformers`, `accelerate`, `torch`, `datasets`, and `huggingface_hub` in its first cells, loads the relevant DecodingTrust split, generates over the 200-prompt subset, and runs the scoring/plotting cell at the end.
