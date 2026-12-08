# Tiny Bigram Next-Token Generator (Pure Python)

A lightweight, zero-dependency statistical language model written in pure Python that learns adjacent token transition counts from a small text corpus and generates new sentences token by token.

## Overview

Rather than training a neural network, this script builds a bigram (previous-token -> next-token) frequency table from input sentences wrapped with `<START>` and `<END>` boundary tokens. During generation, it samples the next token step by step using temperature-scaled weights until it hits `<END>`, reaches a dead end, or hits `max_tokens`.

## Key Features

* **Zero external dependencies:** Uses only Python's built-in `re` and `random` modules.
* **Word & punctuation tokenization:** Lowercases text and splits alphanumeric words from sentence-ending punctuation (`.`, `!`, `?`).
* **Statistical transition learning:** Counts how often each token follows another across the training corpus.
* **Temperature-controlled sampling:** Adjusts token selection randomness via a `temperature` parameter (`< 1.0` for sharper/more predictable choices, `> 1.0` for more varied choices).
* **Token-by-token generation:** Supports optional starting words, boundary markers (`<START>` / `<END>`), `max_tokens` limits, and clean punctuation formatting.

## How It Works

1. **Tokenize:** Convert each sentence into lowercase word and punctuation tokens, bounded by `<START>` and `<END>`.
2. **Count transitions:** Record frequencies of `(prev_token, next_token)` pairs in a nested dictionary (`counts[prev_token][next_token]`).
3. **Sample & generate:** Start at `<START>` (or a given `start_word`), repeatedly sample a next token weighted by `count ** (1.0 / temperature)`, append tokens until `<END>` or `max_tokens`, and format the resulting string.

## Limitations

* **1-token context (bigram):** Only looks at the immediately preceding token, which can cause awkward phrasing, abrupt topic jumps, or repetition loops on small datasets.
* **Small-corpus sensitivity:** Limited to vocabulary and transitions present in the provided sentences, with no grammar rules, embeddings, or neural generalization.
