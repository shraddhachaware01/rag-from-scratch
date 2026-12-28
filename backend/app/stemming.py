"""Light English stemming, from scratch (no ML libraries).

Stemming chops common word endings so different forms of one word become
the same token: "chunking", "chunks" and "chunked" all become "chunk",
so a question using one form can match a document using another. Plain
TF-IDF/BM25 tokenisation treats those as three unrelated words.

This is deliberately a *light* stemmer, not the full Porter algorithm:
a short ordered list of suffix rules, each guarded so short words and
words that merely end in the same letters ("king", "this", "status")
are left alone. The trade-off is honest and known: it will miss some
pairs a full stemmer catches ("retrieval" -> "retriev" only via the
-al rule below, "generating"/"generation" still differ), and it can
over-merge ("university"/"universe" style collisions are possible in
principle). Whether it helps *this* corpus is measured, not assumed:
see the stemming rows in ``evals/compare_retrievers.py``.

Stemming is opt-in (``stem=True`` on the indexes); the default
tokenisation is unchanged, so existing scores stay comparable.
"""

_VOWELS = set("aeiou")


def _undouble(word: str) -> str:
    """running -> runn -> run; stopped -> stopp -> stop."""
    if len(word) >= 2 and word[-1] == word[-2] and word[-1] not in _VOWELS:
        return word[:-1]
    return word


def stem(word: str) -> str:
    """Return the stem of one lowercase token."""
    if len(word) <= 3 or not word.isalpha():
        return word
    # studies -> studi, queries -> queri (matches study -> studi below)
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "i"
    # quickly -> quick (before the -y rule, which would give "quickli")
    if word.endswith("ly") and len(word) > 5:
        return word[:-2]
    if word.endswith("y") and len(word) > 3 and word[-2] not in _VOWELS:
        word = word[:-1] + "i"
        return word
    # retrieval -> retriev, so it meets retrieving -> retriev
    if word.endswith("al") and len(word) > 6:
        word = word[:-2]
    # generating -> generat, generation stays generation (known miss)
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            if any(c in _VOWELS for c in base):
                return _undouble(base)
    # classes -> class, watches -> watch, promises -> promis
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("es") and len(word) > 4 and word[-3] in "sxz":
        word = word[:-2]
    # chunks -> chunk, documents -> document; status/this untouched
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    # promise -> promis, state/states -> stat, generate -> generat:
    # a final -e is dropped so singular and plural/-ing forms meet.
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word
