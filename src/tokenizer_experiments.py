"""
For working through 2.7
"""

import mmap
import os
import json
import time
import random
from collections import defaultdict

from src import tokenizer
from src.common import bytes_to_gpt2_unicode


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


def sample_documents(
    input_path="./data/owt_train.txt",
    n: int = 10,
    separator: str = "<|endoftext|>",
    headroom: int = 4096,
) -> list[str]:
    """no edge cases"""

    documents = []
    separator_bytes = separator.encode("utf-8")
    separator_len = len(separator_bytes)
    with open(input_path, "rb") as f:

        # get total size
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        f.seek(0)

        # now special seeking
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for _ in range(n):
                # pick random location, leaving some headroom
                pos = random.randint(0, file_size - headroom)
                start = mm.find(separator_bytes, pos) + separator_len
                end = mm.find(separator_bytes, start)
                document_bytes = mm[start : end + separator_len]
                documents.append(document_bytes.decode("utf-8"))

    return documents


def run_2_7_a_b():
    """Would've worked better in a Jupyter notebook.."""

    # instantiate
    tokenizer_ts = tokenizer.Tokenizer.from_files(
        "./data/TinyStoriesV2-GPT4-train_vocab.json",
        "./data/TinyStoriesV2-GPT4-train_merges.txt",
        special_tokens=["<|endoftext|>"],
    )
    tokenizer_owt = tokenizer.Tokenizer.from_files(
        "./data/owt_train_vocab.json",
        "./data/owt_train_merges.txt",
        special_tokens=["<|endoftext|>"],
    )

    # we can do a bit more than just 10
    docs_ts = sample_documents("./data/TinyStoriesV2-GPT4-train.txt", n=1000)
    docs_owt = sample_documents("./data/owt_train.txt", n=1000)

    ratios = defaultdict(list[float])
    for tok, t_name in [
        (tokenizer_ts, "tokenizer_ts"),
        (tokenizer_owt, "tokenizer_owt"),
    ]:
        tok: tokenizer.Tokenizer
        for docs, d_name in [(docs_ts, "docs_ts"), (docs_owt, "docs_owt")]:
            for doc in docs:
                num_bytes = len(doc.encode("utf-8"))
                doc_enc = tok.encode(doc)
                num_tokens = len(doc_enc)
                ratio = num_bytes / num_tokens
                ratios[t_name + " | " + d_name].append(ratio)

    for key, value in ratios.items():
        print(f"{key:<24}: {sum(value) / len(value):.2f} bytes/token")


def run_2_7_c():
    tokenizer_owt = tokenizer.Tokenizer.from_files(
        "./data/owt_train_vocab.json",
        "./data/owt_train_merges.txt",
        special_tokens=["<|endoftext|>"],
    )

    n = 10_000
    docs = sample_documents("./data/owt_train.txt", n=n)

    # first, count the total bytes outside of the main loop to isolate timing
    total_bytes = 0
    for doc in docs:
        total_bytes += len(doc.encode("utf-8"))

    # now time it
    start = time.perf_counter()
    for doc in docs:
        tokenizer_owt.encode(doc)
    duration = time.perf_counter() - start
    throughput = total_bytes / duration

    print(f"Processed {total_bytes:,} bytes in {duration:.2f}s")
    print(f"Estimated throughput: {throughput:,.2f} bytes/second")
    print(f"Pile duration estimate: {825_000_000_000 / throughput:,.2f}s")


if __name__ == "__main__":  #
    # save_reduced_dataset(
    #     input_path="./data/owt_train.txt",
    #     target_mb=1000,
    #     special_tokens=["<|endoftext|>"],
    # )
    # train_and_save_bpe(
    #     # input_path="./data/TinyStoriesV2-GPT4-train.txt",
    #     # vocab_size=10000,
    #     input_path="./data/owt_train.txt",
    #     vocab_size=32000,
    #     special_tokens=["<|endoftext|>"],
    # )

    # run_2_7_a_b()
    run_2_7_c()
