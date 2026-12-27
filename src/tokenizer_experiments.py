"""
For working through 2.7
"""

import os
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


def save_reduced_dataset(
    input_path="./data/owt_train.txt",
    target_mb: int = 1_000,
    special_tokens: list[str] = ["<|endoftext|>"],
):
    """
    For trying to work with the owt data with limited memory.
    """
    
    with open(input_path, "rb") as f:
        # Get total file size in bytes
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        f.seek(0)

        num_chunks = file_size // (target_mb * 1024 * 1024) or 1

        split_special_token = special_tokens[0].encode("utf-8")
        boundaries = tokenizer.find_chunk_boundaries(f, num_chunks, split_special_token)
        reduced_boundary = boundaries[1]

        f.seek(0)
        reduced_dataset = f.read(reduced_boundary)

    output_path = input_path.removesuffix(".txt") + f"_{target_mb}.txt"
    with open(output_path, "wb") as f:
        f.write(reduced_dataset)


if __name__ == "__main__":
    # save_reduced_dataset(
    #     input_path="./data/owt_train.txt",
    #     target_mb=1000,
    #     special_tokens=["<|endoftext|>"],
    # )
    train_and_save_bpe(
        # input_path="./data/TinyStoriesV2-GPT4-train.txt",
        # vocab_size=10000,
        input_path="./data/owt_valid.txt",
        vocab_size=32000,
        special_tokens=["<|endoftext|>"],
    )
