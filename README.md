# Unfair Terms and Conditions Scanner

Most people press "I agree" without reading the rules, and unfair rules can be hidden inside. This project trains a small language model, [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), to read each sentence of a terms and conditions text and say whether it is **fair** or **unfair** to the user. If it is unfair, the model also names the kind of unfair rule.

It is a university AI Lab project. Everything is in one Kaggle notebook: [unfair_terms_scanner_kaggle.ipynb](unfair_terms_scanner_kaggle.ipynb).

> This tool gives a warning, not legal advice. It can be wrong.

## What it looks for

| Kind | What it means |
|---|---|
| Limitation of liability | The company says it is not responsible if something goes wrong |
| Unilateral termination | The company can close your account or stop the service by its own choice |
| Unilateral change | The company can change the rules by its own choice |
| Content removal | The company can delete your content by its own choice |
| Contract by using | You agree to the rules just by using the service |
| Choice of law | The company chooses which country's law is used |
| Jurisdiction | The company chooses which court you must go to |
| Arbitration | You may have to use a private process instead of a normal court |

## How it works

1. **Load and clean the data.** Sentences that also appear in the test set are removed from the training and validation data, so the model cannot just remember the answers.
2. **Test the model before training**, and compare it with a baseline that always says "fair".
3. **Train with LoRA** for 2 epochs. The epoch with the best validation F1-score is kept.
4. **Test again after training** on the same test set, and look at the mistakes.
5. **Upload the model** to Hugging Face.
6. **Convert it to GGUF** (Q8_0 and Q4_K_M), so it can run on a normal computer without a GPU.
7. **Run the scanner** on any text, with Python or llama.cpp.

The main score is F1, not accuracy. Most sentences are fair, so a model that always says "fair" gets high accuracy but finds no unfair rules.

## Run it on Kaggle

1. Import `unfair_terms_scanner_kaggle.ipynb` into Kaggle.
2. In the notebook settings, set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
3. Make a Hugging Face access token with **Write** permission. In Kaggle, open **Add-ons → Secrets**, save it as `HF_TOKEN`, and turn it on for this notebook. Never paste the token into the notebook itself.
4. Optional: set `QUICK_TEST = True` in Step 2 to check quickly that every step works. The scores from a quick test mean nothing, so set it back to `False` for the real run.
5. Run all cells from the top.

The notebook creates two repositories in your Hugging Face account: `unfair-tos-qwen3-1.7b` and `unfair-tos-qwen3-1.7b-GGUF`. They are private unless you set `PRIVATE_REPO = False`.

To scan your own text, change `MY_TERMS` in Step 13. To use the model on your own computer, follow the last section of the notebook.

### Main settings

| Setting | Default | Meaning |
|---|---|---|
| `QUICK_TEST` | `False` | Use very little data, only to check that the steps work |
| `EPOCHS` | `2` | How many times the model reads the training data |
| `BATCH_SIZE` | `8` | Sentences read together |
| `LEARNING_RATE` | `2e-4` | How big each learning step is |
| `UNFAIR_COPIES` | `3` | How often each unfair sentence is repeated, because they are rare |
| `MAX_TOKENS` | `200` | Longer sentences are cut here |

### If the GPU runs out of memory

- **After a crash, restart the session** and run all cells from the top. A crashed run can keep the GPU memory full, and running one cell again does not free it. Step 5 checks for this and tells you.
- If it still happens after a restart, set `BATCH_SIZE = 4`.

## Dataset

The project uses **UNFAIR-ToS**, the `unfair_tos` part of [LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue). It has sentences from the terms of 50 online services, marked by legal experts.

| Part | Sentences (before cleaning) |
|---|---|
| Train | 5,532 |
| Validation | 2,275 |
| Test | 1,607 |

## Results

The final scores are not added yet. A full run saves them to `results.json`, draws a before and after chart in `before_after.png`, and puts the scores on the Hugging Face model page.

## Limits

- It works on English text only.
- It reads one sentence at a time, so it can miss a rule that needs the sentences around it.
- The data was marked using European Union consumer law. Other countries have different rules.
- The GGUF files are compressed, so their answers can differ a little from the full model.

## References

- Lippi et al. (2019), [CLAUDETTE: an Automated Detector of Potentially Unfair Clauses in Online Terms of Service](https://arxiv.org/abs/1805.01217)
- Chalkidis et al. (2022), [LexGLUE: A Benchmark Dataset for Legal Language Understanding in English](https://arxiv.org/abs/2110.00976)

## License

The code in this repository uses the [MIT License](LICENSE). Qwen3-1.7B uses Apache 2.0. The dataset has its own terms, listed on its Hugging Face page.
