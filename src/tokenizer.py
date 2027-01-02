import time
import heapq
import json
import regex as re
import os
from typing import BinaryIO, Iterable, Iterator
import multiprocessing as mp
from collections import defaultdict

from src.common import gpt2_unicode_to_bytes

from tqdm import tqdm

# pre-tokenizer regex
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


# need this for efficient m2a
class HeapqEntry:
    def __init__(self, priority, item):
        self.priority = priority
        self.item = item

    def __lt__(a, b):
        # this is a bit backwards since we want to return max
        if a.priority < b.priority:
            return False
        elif b.priority < a.priority:
            return True
        else:  # lexicographic tiebreak
            return a.item > b.item


class MaxIndexedPriorityQueue:
    def __init__(self, valid_priorities):
        self.heap = []
        self.valid_priorities = valid_priorities  # this is source of truth

    def push(self, item, priority):
        # use negative for max
        entry = HeapqEntry(priority, item)
        heapq.heappush(self.heap, entry)

    def pop_max(self):
        while self.heap:
            entry: HeapqEntry = heapq.heappop(self.heap)
            if self.valid_priorities.get(entry.item) == entry.priority:
                return entry.item, entry.priority


class Tokenizer:

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        """Given a vocabulary, a list of merges, and a list of special tokens,
        return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

        Args:
            vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
            special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
                be split into multiple tokens, and will always be kept as a single token.

        Returns:
            A BPE tokenizer that uses the provided vocab, merges, and special tokens.
        """
        self.id2token = vocab
        self.token2id = {token: _id for _id, token in self.id2token.items()}
        self.merges = merges
        self.merge_index = Tokenizer.build_merge_index(merges)
        self.special_tokens = special_tokens

    @staticmethod
    def build_merge_index(
        merges: list[tuple[bytes, bytes]],
    ) -> dict[tuple[bytes, bytes], int]:
        merge_index = {}
        for i, merge in enumerate(merges):
            merge_index[merge] = i
        return merge_index

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        # read vocab
        with open(vocab_filepath) as f:
            vocab_raw: dict[str, int] = json.load(f)
        vocab = {
            token_id: gpt2_unicode_to_bytes(token)
            for token, token_id in vocab_raw.items()
        }

        # read merges
        merges = []
        with open(merges_filepath) as f:
            for line in f.readlines():
                left, right = line.rstrip("\n").split(" ")
                left = gpt2_unicode_to_bytes(left)
                right = gpt2_unicode_to_bytes(right)
                merges.append((left, right))

        # instantiate
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def encode(self, text: str) -> list[int]:

        # 1. pre-tokenize
        if self.special_tokens is not None and len(self.special_tokens) > 0:
            special_token_pattern = "|".join(
                map(re.escape, sorted(self.special_tokens, key=len, reverse=True))
            )
            # add parentheses so we also get returned the capturing groups.
            special_token_pattern = "(" + special_token_pattern + ")"
            parts = re.split(special_token_pattern, text)
        else:
            parts = [text]
        pre_tokens: list[tuple[bool, tuple[bytes]]] = []
        is_special = False
        for part in parts:
            if is_special:
                special_token = (part.encode("utf-8"),)
                pre_tokens.append((is_special, special_token))
            else:
                for pre_token in re.finditer(PAT, part):
                    pre_token = pre_token.group().encode("utf-8")  # bytes
                    pre_token = tuple(bytes((b,)) for b in pre_token)  # tuple
                    pre_tokens.append((is_special, pre_token))
            is_special = not is_special  # alternate per the capture groups

        for i, (is_special, pre_token) in enumerate(pre_tokens):
            if is_special:
                continue
            merged = True
            while merged:
                merged = False
                top_j = None
                top_pair = None
                top_priority = 1e8  #
                j = 0
                while j < len(pre_token) - 1:
                    pair = (pre_token[j], pre_token[j + 1])
                    if (
                        pair in self.merge_index
                        and self.merge_index[pair] < top_priority
                    ):
                        top_pair = pair
                        top_j = j
                        top_priority = self.merge_index[pair]
                    j += 1

                if top_pair is not None:
                    new_pre_token = (
                        pre_token[:top_j]
                        + (pre_token[top_j] + pre_token[top_j + 1],)
                        + pre_token[top_j + 2 :]
                    )
                    pre_token = new_pre_token
                    merged = True
            pre_tokens[i] = (is_special, pre_token)

        # 3. now we can convert all tokens to their ids
        result: list[int] = []
        for _, pre_token in pre_tokens:
            for token in pre_token:
                result.append(self.token2id[token])

        return result

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        tokens: list[bytes] = []
        for _id in ids:
            tokens.append(self.id2token[_id])
        return b"".join(tokens).decode("utf-8", errors="replace")


#####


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
    print(f"pre_tokenize: {time.perf_counter() - start:.2f}s")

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
        updates: list[tuple[tuple[bytes], tuple[bytes]]] = (
            []
        )  # old pre_token, new pre_token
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

    print(f"m1 total: {sum(m1_times):.2f}s")
    print(f"m2a total: {sum(m2a_times):.2f}s")
    print(f"m2b total: {sum(m2b_times):.2f}s")
    print(f"merge time: {time.perf_counter() - start:.2f}s")

    return vocab, merges


###### V2 start


# let's use this directly from the reference.
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(
        split_special_token, bytes
    ), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pre_tokenize_chunk(args: tuple) -> dict[str, int]:
    """"""
    # unpack
    input_path: str | os.PathLike
    special_tokens: list[str]
    chunk_start: int
    chunk_end: int
    input_path, special_tokens, chunk_start, chunk_end = args

    with open(input_path, "rb") as f:
        f.seek(chunk_start)
        chunk = f.read(chunk_end - chunk_start).decode("utf-8", errors="strict")

    # now split chunk on special tokens
    special_token_pattern = "|".join(
        map(re.escape, sorted(special_tokens, key=len, reverse=True))
    )
    frequency_table: dict[str, int] = {}
    for part in re.split(special_token_pattern, chunk):
        for pre_token in re.finditer(PAT, part):
            pre_token = pre_token.group()
            frequency_table[pre_token] = frequency_table.get(pre_token, 0) + 1

    return frequency_table


def pre_tokenize_v2(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    num_processes: int = 8,
    num_chunks: int = 64,
) -> dict[tuple[bytes, ...], int]:
    """Let's put it in a function this time
    known limitations:
    - expects > 0 special tokens
    - special token 0 must be present
    - may not work if special token 0 is a substring of another special token
    """
    frequency_table: dict[str, int] = defaultdict(int)

    with open(input_path, "rb") as f:
        split_special_token = special_tokens[0].encode("utf-8")
        boundaries = find_chunk_boundaries(f, num_chunks, split_special_token)

    args = []
    for i in range(len(boundaries) - 1):
        args.append((input_path, special_tokens, boundaries[i], boundaries[i + 1]))
    with mp.Pool(num_processes) as pool:
        for result in pool.imap_unordered(pre_tokenize_chunk, args):
            for pre_token, count in result.items():
                frequency_table[pre_token] += count

    # now convert str to bytes - deferred computation
    frequency_table_bytes: dict[tuple[bytes, ...], int] = {}
    for pre_token, count in frequency_table.items():
        pre_token = pre_token.encode("utf-8")  # bytes
        pre_token = tuple(bytes((b,)) for b in pre_token)  # tuple
        frequency_table_bytes[pre_token] = count

    return frequency_table_bytes


def train_bpe_v2(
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

    start = time.perf_counter()
    frequency_table = pre_tokenize_v2(input_path, special_tokens)
    # pre token stats
    print(f"pre_tokenize time: {time.perf_counter() - start:.2f}s")
    print(f"# of pre_tokens: {sum(frequency_table.values()):,}")
    print(f"# of unique pre_tokens: {len(frequency_table):,}")
    print(
        f"longest pre_token length: {max([len(key) for key in frequency_table.keys()])}"
    )
    print(
        f"mean pre_token length: {sum([len(key) for key in frequency_table.keys()]) / len(frequency_table):.2f}"
    )
    #

    ####
    # big, do the merging
    start = time.perf_counter()

    # Generate the full pair frequencies once
    # Maintain index of pair, list of pre_tokens
    start_m1 = time.perf_counter()
    pair_index: dict[tuple[bytes, bytes], set[tuple[bytes]]] = defaultdict(set)
    pair_frequencies: dict[tuple[bytes, bytes], int] = defaultdict(int)
    for pre_token, count in frequency_table.items():
        for i in range(len(pre_token) - 1):
            pair = (pre_token[i], pre_token[i + 1])
            pair_frequencies[pair] += count
            pair_index[pair].add(pre_token)
    # generate pq now
    pq = MaxIndexedPriorityQueue(valid_priorities=pair_frequencies)
    for pair, count in pair_frequencies.items():
        pq.push(pair, pair_frequencies[pair])
    # m1 stats
    print(f"\n\nm1 time: {time.perf_counter() - start_m1:.2f}s")
    print(f"heap size: {len(pq.heap)}")
    print(f"pair count: {len(pair_frequencies)}")
    #

    # big work
    m2a_times = []
    m2b_times = []
    affected = []
    merges: list[tuple[bytes, bytes]] = []
    with tqdm(total=vocab_size, desc="Vocab size") as pbar:
        pbar.update(curr_vocab_size)
        while curr_vocab_size < vocab_size:

            # get most common and merge
            start_m2a = time.perf_counter()
            top_pair = pq.pop_max()[0]
            top_pair_bytes = top_pair[0] + top_pair[1]
            m2a_times.append(time.perf_counter() - start_m2a)

            # now update any pre_tokens including the top pair
            start_m2b = time.perf_counter()
            pair_index_removals = []  # pair, pre_token
            pair_index_additions = []  # pair, pre_token
            updated_pairs: set[tuple[bytes, bytes]] = set()  # for pq
            affected.append(len(pair_index[top_pair]))
            for pre_token in pair_index[top_pair]:

                # 1. create new_pre_token
                new_pre_token = []
                i = 0
                while i < len(pre_token):
                    # if merge
                    if (i < len(pre_token) - 1) and (
                        (pre_token[i], pre_token[i + 1]) == top_pair
                    ):
                        new_pre_token.append(top_pair_bytes)
                        i += 2
                    else:  # no merge
                        new_pre_token.append(pre_token[i])
                        i += 1
                new_pre_token = tuple(new_pre_token)

                # 2. remove old pre_token from accounting
                count = frequency_table[pre_token]
                for i in range(len(pre_token) - 1):
                    pair = (pre_token[i], pre_token[i + 1])
                    if pair_frequencies[pair] == count:
                        del pair_frequencies[pair]
                    else:
                        pair_frequencies[pair] -= count
                        # pq.push(pair, pair_frequencies[pair])
                        updated_pairs.add(pair)
                    pair_index_removals.append([pair, pre_token])
                del frequency_table[pre_token]

                # 3. add new pre_token to accounting
                for i in range(len(new_pre_token) - 1):
                    pair = (new_pre_token[i], new_pre_token[i + 1])
                    pair_frequencies[pair] += count
                    # pq.push(pair, pair_frequencies[pair])
                    updated_pairs.add(pair)
                    pair_index_additions.append([pair, new_pre_token])
                frequency_table[new_pre_token] = count

            # update the index now we are done iterating
            for pair, pre_token in pair_index_removals:
                pair_index[pair].discard(pre_token)
            for pair, pre_token in pair_index_additions:
                pair_index[pair].add(pre_token)
            for pair in updated_pairs:
                pq.push(pair, pair_frequencies[pair])

            m2b_times.append(time.perf_counter() - start_m2b)

            merges.append(top_pair)
            vocab[curr_vocab_size] = top_pair_bytes
            curr_vocab_size += 1
            pbar.update()

            # print stats periodically - debug
            # if curr_vocab_size % 10 == 0:
            #     print(
            #         f"{curr_vocab_size:>5} | m2a {m2a_times[-1]:.2f} | m2b {m2b_times[-1]:.2f} | aff {affected[-1]:>6,} | heap size {len(pq.heap):>9,}"
            #     )

    print(f"m2a total: {sum(m2a_times):.2f}s")
    print(f"m2b total: {sum(m2b_times):.2f}s")
    print(f"merge time: {time.perf_counter() - start:.2f}s")
    ####

    return vocab, merges


if __name__ == "__main__":
    start = time.perf_counter()
    vocab, merges = train_bpe_v2(
        # input_path="./data/TinyStoriesV2-GPT4-valid.txt",
        input_path="./data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )
    print(f"total: {time.perf_counter() - start:.2f}s")
    # print longest token
    max_len = -1
    longest_token = None
    for token in vocab.values():
        if len(token) > max_len:
            longest_token = token
            max_len = len(token)
    print(f"Longest token: {longest_token}")
