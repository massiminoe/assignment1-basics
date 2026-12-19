import time
import regex as re
import os

# pre-tokenizer regex
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def train_bpe_v1(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    # init vocab
    vocab: dict[int, bytes] = {}
    for i in range(256):
        vocab[i] = bytes((i,))
    curr_vocab_size = 256
    for token in special_tokens:
        vocab[curr_vocab_size] = token.encode("utf-8")
        curr_vocab_size += 1

    # Read the file
    with open(input_path) as f:
        corpus = f.read()

    # split on special, assuming only one
    assert len(special_tokens) == 1
    documents = corpus.split(special_tokens[0])

    # pre tokenize and get frequencies
    frequency_table: dict[tuple[bytes, ...], int] = {}
    start = time.perf_counter()
    for document in documents:
        for pre_token in re.finditer(PAT, document):
            pre_token = pre_token.group().encode("utf-8")  # bytes
            pre_token = tuple(bytes((b,)) for b in pre_token)  # tuple
            frequency_table[pre_token] = frequency_table.get(pre_token, 0) + 1
    print(f'pre_tokenize: {time.perf_counter() - start:.2f}s')

    # big, do the merging
    start = time.perf_counter()
    m1_times = []
    m2a_times = []
    m2b_times = []
    merges: list[tuple[bytes, bytes]] = []
    while curr_vocab_size < vocab_size:
        
        # regenerate it every time for now
        start_m1 = time.perf_counter()
        pair_frequencies: dict[tuple[bytes, bytes], int] = {}
        for pre_token, count in frequency_table.items():
            for i in range(len(pre_token) - 1):
                pair = (pre_token[i], pre_token[i + 1])
                pair_frequencies[pair] = pair_frequencies.get(pair, 0) + count
        m1_times.append(time.perf_counter() - start_m1)

        # get most common and merge
        start_m2a = time.perf_counter()
        top_pair = max([(count, pair) for (pair, count) in pair_frequencies.items()])[1]
        m2a_times.append(time.perf_counter() - start_m2a)
        top_pair_bytes = top_pair[0] + top_pair[1]
        updates: list[tuple[tuple[bytes], tuple[bytes]]] = [] # old pre_token, new pre_token
        start_m2b = time.perf_counter()
        for pre_token, count in frequency_table.items():
            # check if top_pair is in pre_token
            new_pre_token = []
            i = 0
            merged = False
            while i < len(pre_token):
                # if merge
                if (i < len(pre_token) - 1) and (
                    (pre_token[i], pre_token[i + 1]) == top_pair
                ):
                    new_pre_token.append(top_pair_bytes)
                    i += 2
                    merged = True
                else:  # no merge
                    new_pre_token.append(pre_token[i])
                    i += 1
            if merged:
                updates.append((pre_token, tuple(new_pre_token)))
        m2b_times.append(time.perf_counter() - start_m2b)
            
        # perform the updates
        for old, new in updates:
            frequency_table[new] = frequency_table[old]
            del frequency_table[old]
        merges.append(top_pair)
        vocab[curr_vocab_size] = top_pair_bytes
        curr_vocab_size += 1
        
    print(f'm1 total: {sum(m1_times):.2f}s')
    print(f'm2a total: {sum(m2a_times):.2f}s')
    print(f'm2b total: {sum(m2b_times):.2f}s')
    print(f'merge time: {time.perf_counter() - start:.2f}s')

    return vocab, merges


if __name__ == "__main__":
    start = time.perf_counter()
    train_bpe_v1(
        input_path="./data/TinyStoriesV2-GPT4-valid.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )
    print(f'total: {time.perf_counter() - start:.2f}s')
