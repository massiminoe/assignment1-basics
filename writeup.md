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
