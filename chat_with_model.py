import re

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


def split_sentences(terms: str) -> list[str]:
    normalized_terms = " ".join(terms.split())
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized_terms)
        if sentence.strip()
    ]


def read_terms() -> str | None:
    print("Paste the full terms text. Type END on its own line when finished, or quit to exit.")
    lines = []
    while True:
        try:
            line = input("Terms> " if not lines else "... ")
        except EOFError:
            return "\n".join(lines) if lines else None

        if not lines and line.strip().lower() in {"quit", "exit"}:
            return None
        if line.strip().upper() == "END":
            return "\n".join(lines)
        lines.append(line)


def classify_sentence(sentence: str, tokenizer, model, end_token_id: int) -> str:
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

    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    ).strip()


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

    while True:
        terms = read_terms()
        if terms is None:
            break
        sentences = split_sentences(terms)
        if not sentences:
            print("No sentences found. Paste some text to scan.")
            continue

        counts = {"fair": 0, "unfair": 0, "unclear": 0}
        print()
        for number, sentence in enumerate(sentences, start=1):
            answer = classify_sentence(sentence, tokenizer, model, end_token_id)
            normalized_answer = answer.casefold()

            if normalized_answer.startswith("unfair"):
                counts["unfair"] += 1
                clause_type = answer.partition(":")[2].strip() or "type not specified"
                print(f"{number}. UNFAIR - {sentence}")
                print(f"   Clause type: {clause_type}")
            elif normalized_answer.startswith("fair"):
                counts["fair"] += 1
                print(f"{number}. FAIR - {sentence}")
            else:
                counts["unclear"] += 1
                print(f"{number}. UNCLEAR - {sentence}")
                print(f"   Model response: {answer or 'No answer generated.'}")

        print(
            f"\nSummary: {len(sentences)} sentences | "
            f"{counts['fair']} fair | {counts['unfair']} potentially unfair | "
            f"{counts['unclear']} unclear"
        )


if __name__ == "__main__":
    main()
