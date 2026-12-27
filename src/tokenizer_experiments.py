"""
For working through 2.7
"""

import json
import time

import tokenizer
from common import bytes_to_gpt2_unicode


def save_vocab(vocab: dict[int, bytes], filepath: str):
    """using the fixture format"""
    # convert
    vocab_str = {}
    for _id, token_bytes in vocab.items():
        vocab_str[bytes_to_gpt2_unicode(token_bytes)] = _id

    # save
    with open(filepath, "w") as f:
        json.dump(vocab_str, f)


def save_merges(merges: list[tuple[bytes, bytes]], filepath: str):
    """..."""
    with open(filepath, "w") as f:
        for left, right in merges:
            line = (
                bytes_to_gpt2_unicode(left) + " " + bytes_to_gpt2_unicode(right) + "\n"
            )
            f.write(line)


def train_and_save_bpe(input_path: str, vocab_size: int, special_tokens: list[str]):

    # Train
    start = time.perf_counter()
    vocab, merges = tokenizer.train_bpe_v2(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
    )
    print(f"train total: {time.perf_counter() - start:.2f}s")

    # Save
    output_path_vocab = input_path.removesuffix(".txt") + "_vocab.json"
    print(f"saving vocab to: {output_path_vocab}")
    save_vocab(vocab, output_path_vocab)
    output_path_merges = input_path.removesuffix(".txt") + "_merges.txt"
    print(f"saving merges to: {output_path_merges}")
    save_merges(merges, output_path_merges)


if __name__ == "__main__":
    train_and_save_bpe(
        input_path="./data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )
