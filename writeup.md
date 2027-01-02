This is the writeup for the assignment. We're not doing full typeset, and some questions may be skipped.

## Byte-Pair Encoding (BPE) Tokenizer

### 2.1 The Unicode Standard

**(a)** What Unicode character does `chr(0)` return?

It returns `\x00`, the Null character.

**(b)** How does this character’s string representation (`__repr__()`) differ from its printed representation?

Its string representation is its hexadecimal encoding ('\x00'), whereas its
printed representation is blank.

**(c)** What happens when this character occurs in text?

Either its encoding will be inserted as a string ('\x00') or it will be invisible, depending on
if it `str()` or `__repr__()` is implicitly used, respectively.

### 2.2 Unicode Encodings

(a) Why may UTF-8 be preferable?

First, UTF-8 is the dominant encoding across the web, and so is the natural choice. Beyond that,
UTF-8 and UTF-32 encodings use more bytes and will thus be more computationally expensive to handle.

(b) Why is `decode_utf8_bytes_to_str_wrong` wrong?

This function cannot handle Unicode characteres with mulit-byte representations.
E.g., `b'\xe3\x81\x93'` which is `こ`. 

(c) Give a two-byte sequence that does not decode to any Unicode character(s). 

`b'\xe3\x81'`

This is the two-byte prefix of a three-byte character which is necessarily not a valid character
on its own.

### 2.5 

#### train_bpe_tinystories

(a)

Ran in total of 30s on my Macbook. Peak memory consumption ~350MB. Longest token was `b' accomplishment'`!

```
max@Mac assignment1-basics % uv run /usr/bin/time -l python src/tokenizer.py
pre_tokenize time: 16.36s
m1 time: 0.24s
Vocab size: 100%|█████████████████████████████████████████████████████████████████████████████████████████| 10000/10000 [00:13<00:00, 752.56it/s]
m2a total: 7.44s
m2b total: 5.84s
merge time: 13.53s
total: 29.99s
Longest token: b' accomplishment'
       30.06 real       139.80 user         1.60 sys
           550551552  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
              382331  page reclaims
                   7  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                 454  voluntary context switches
               65886  involuntary context switches
         90784394029  instructions retired
         59707708425  cycles elapsed
           345654016  peak memory footprint
```

(b)

Pre-tokenization took the longest (16.36s). This was parallelised across 8 processes, otherwise pretty simple.

A number of optimisations were implemented for the "merging" steps; previously were the bottleneck.


#### train_bpe_expts_owt

Ran in 45 minutes on my laptop (24 GB RAM).


### 2.7

(a)

Looking at the combinations:

```
tokenizer_ts  | docs_ts  : 4.13 bytes/token
tokenizer_owt | docs_owt: 4.44 bytes/token
```

OWT's is highest. It is unclear how much of this is explained by having
a larger vocabulary versus training on more data.

(b)

```
tokenizer_ts  | docs_owt : 3.24 bytes/token
tokenizer_owt | docs_ts : 4.02 bytes/token
```

OWT performs better on the out-of-distribution set. Some possible explanations: larger vocab, benefits of larger training corpus, TinyStories is "easier." 

(c)

```
Processed 49,376,383 bytes in 28.32s
Estimated throughput: 1,743,753.14 bytes/second
Pile duration estimate: 473,117.43s
```

About 131 hours for Pile on a single process.

(d)

`uint16` has enough space for 32K unique positive integers, and is the smallest standard size with that property.

