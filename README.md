# Unfair Terms and Conditions Scanner

This university AI Lab project fine-tunes Qwen3-1.7B to classify terms-and-conditions sentences as **fair** or **unfair**. When it detects a potentially unfair sentence, it also predicts the type of clause.

- **Model:** [drac007/unfair-tos-qwen3-1.7b](https://huggingface.co/drac007/unfair-tos-qwen3-1.7b)
- **Training and demo notebook:** [ai-lab-project.ipynb](ai-lab-project.ipynb)
- **Copy-and-run terminal chat:** [chat_with_model.py](chat_with_model.py)

> The scanner is an educational warning tool, not legal advice. Its predictions can be wrong.

## Try the model locally

The Python script downloads the model from Hugging Face the first time it runs, caches it locally, and then prompts you for sentences repeatedly.

1. Install Python 3.10 or newer.
2. In a terminal in this repository, install the dependencies:

   ```bash
   python -m pip install torch "transformers>=4.51" accelerate
   ```

3. Start the chat:

   ```bash
   python chat_with_model.py
   ```

4. Paste one sentence at each `Sentence>` prompt. Type `quit` or `exit` to stop.

Example:

```text
Sentence> We may change these terms at any time without telling you.
Answer> unfair: unilateral change

Sentence> You can contact our support team by email.
Answer> fair
```

The first run needs an internet connection and several gigabytes of free storage and memory. `transformers` stores the downloaded model in the Hugging Face cache. It can run on CPU, but inference may be slow; when available, `device_map="auto"` uses compatible GPU hardware automatically. If PyTorch installation fails for your hardware, use the install command recommended by the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

The script uses the same Qwen chat prompt and 200-token sentence limit as the notebook's evaluation. It is specialized for one-sentence fair/unfair clause classification; it is not a general-purpose conversational assistant.

## What it detects

The model predicts whether a sentence may involve one of these eight clause types:

| Clause type | What it means |
|---|---|
| Limitation of liability | The company limits its responsibility if something goes wrong |
| Unilateral termination | The company can close an account or stop a service |
| Unilateral change | The company can change the terms |
| Content removal | The company can remove user content |
| Contract by using | Using the service is treated as agreement to its terms |
| Choice of law | The terms choose which country's law applies |
| Jurisdiction | The terms choose which court handles a dispute |
| Arbitration | A dispute may have to use private arbitration instead of court |

## How the project works

The notebook loads and cleans the data, evaluates the base model, fine-tunes it with LoRA, evaluates it again on the held-out test split, and exports the trained model. It also creates Q8_0 and Q4_K_M GGUF versions and demonstrates inference with `llama-cpp-python` and `llama.cpp`.

The notebook compares the trained model against a baseline that always predicts “fair.” F1 is important alongside accuracy because most dataset examples are fair; accuracy alone can hide a model that misses every unfair clause.

### Dataset

The notebook downloads the `unfair_tos` configuration of [UNFAIR-ToS in LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue); the dataset is not stored in this repository. It contains sentences from online service terms annotated for unfair-clause types. The notebook removes text shared with the test split from training/validation data to reduce sentence memorization.

### Published test results

The Hugging Face model card reports these scores on 1,607 test sentences:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Always predict fair | 89.3% | 0.0% | 0.0% | 0.0% |
| Before fine-tuning | 73.6% | 20.0% | 48.8% | 28.4% |
| After fine-tuning | 96.3% | 84.7% | 80.2% | 82.4% |

These are the published run's results; training again may produce different values. The notebook saves run-specific scores and a before/after chart in its Kaggle working directory.

## Run the training notebook on Kaggle

1. Import [ai-lab-project.ipynb](ai-lab-project.ipynb) into Kaggle.
2. Turn on internet access and select a GPU accelerator (the notebook recommends **GPU T4 x2**).
3. To upload a newly trained model, create a Hugging Face access token with **Write** permission. Add it as a Kaggle secret named `HF_TOKEN`; never put the token in the notebook.
4. Optionally set `QUICK_TEST = True` in Step 2 to check the workflow on a small sample. Those scores are not meaningful. Set it back to `False` for a full run.
5. Run all cells from the top.

The notebook's default `PRIVATE_REPO = True` setting creates private Hugging Face repositories. Change it to `False` only if you intend to publish the trained full model and GGUF files publicly.

## Limitations

- The model was trained on English sentences and may not work well in other languages.
- It classifies sentences individually; surrounding clauses may change the meaning.
- The dataset labels reflect the dataset's legal framework and annotations, not a legal assessment for every country.
- Compressed GGUF model outputs may differ from the full-precision model.

## References

- Lippi et al. (2019), [CLAUDETTE: an Automated Detector of Potentially Unfair Clauses in Online Terms of Service](https://arxiv.org/abs/1805.01217)
- Chalkidis et al. (2022), [LexGLUE: A Benchmark Dataset for Legal Language Understanding in English](https://arxiv.org/abs/2110.00976)

## Licenses

The code in this repository uses the [MIT License](LICENSE). The fine-tuned model is based on Qwen3, which uses Apache 2.0. The dataset is distributed under its own terms; see the dataset page.
