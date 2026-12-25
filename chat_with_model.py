import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "drac007/unfair-tos-qwen3-1.7b"
MAX_INPUT_TOKENS = 200

UNFAIR_TYPES = (
    "limitation of liability",
    "unilateral termination",
    "unilateral change",
    "content removal",
    "contract by using",
    "choice of law",
    "jurisdiction",
    "arbitration",
)

SYSTEM_PROMPT = (
    "You check terms and conditions for consumers. "
    "Decide if the sentence is fair or unfair to the user. "
    "A sentence is unfair if it is one of these: "
    + "; ".join(UNFAIR_TYPES)
    + ". Answer 'fair', or 'unfair: ' followed by the kind."
)


def make_prompt(sentence: str) -> str:
    return (
        "<|im_start|>system\n"
        + SYSTEM_PROMPT
        + "<|im_end|>\n"
        + "<|im_start|>user\nSentence: "
        + sentence
        + "<|im_end|>\n"
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main() -> None:
    print(f"Loading {MODEL_ID}. The first run downloads the model and caches it locally.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    end_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    print("Ready. Enter one terms-and-conditions sentence at a time; type 'quit' to exit.")
    while True:
        try:
            sentence = input("\nSentence> ").strip()
        except EOFError:
            print()
            break

        if sentence.lower() in {"quit", "exit"}:
            break
        if not sentence:
            continue

        sentence_ids = tokenizer(sentence, add_special_tokens=False)["input_ids"]
        if len(sentence_ids) > MAX_INPUT_TOKENS:
            sentence = tokenizer.decode(sentence_ids[:MAX_INPUT_TOKENS])

        inputs = tokenizer(
            make_prompt(sentence),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                eos_token_id=end_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

        answer = tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        print(f"Answer> {answer or 'No answer generated.'}")


if __name__ == "__main__":
    main()
