# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Generate English G2P reference fixtures in the standard test data directory."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.g2p.prepare import (
    DIALECTS,
    check_environment,
    feature_buckets,
    load_nlp,
    reference_package,
    save,
)


def lexical_fixtures(nlp, embeddings, directory):
    examples = sorted(nlp.tokenizer.rules)
    examples.extend(
        [
            "Dr. Jones emailed test@example.com at 4:32 p.m.",
            "fooBar \u0130stanbul \u039f\u03a3 \u039f\u03a3\u0301 a\u0301://example.com",
            " \tHello  world.\r\nNext\u00a0line.  ",
            "(-12.50), A007B x2y foo/bar",
        ]
    )
    records = []
    for text in examples:
        doc = nlp(text)
        records.append(
            {
                "text": text,
                "tokens": [{"text": t.text, "norm": t.norm_, "whitespace": t.whitespace_, "tag": t.tag_} for t in doc],
                "features": feature_buckets(doc, embeddings).tolist() if len(doc) else [],
            }
        )
    save(directory / "frontend.fixtures.json", records)


def phoneme_fixtures(reference, nlp, embeddings, directory):
    from g2p_reference.espeak import EspeakFallback

    corpus = [
        "",
        "Hello, world!",
        "The apple and the banana.",
        "I used to record the record.",
        "A record, to record. The wind will wind the watch.",
        "AM am an AN a A THE to in I",
        "It's John's; the dogs' bowls.",
        "Dr. Smith can't attend at 3:15 p.m.; he'll arrive tomorrow.",
        "U.S.A. CPU NASA Ph.D. XMLParser fooBar well-known x2y foo/bar",
        "cats dogs boxes watches wanted rated waiting running studies studied",
        "  Hello  world.\tNext\nline!  ",
        "Hello\u00a0world.\r\nNext\u2003line.",
        "(Hello) \u201cworld\u201d \u2014 yes\u2026",
        "\u2018Hello\u2019 \u2013 wait\u2014what?! ...",
        "[Kokoro](/k\u02c8Ok\u0259\u0279O/) is [great](+2).",
        "[New York](/nu j\u02c8\u0254\u0279k/) and [123](#an&) dollars.",
        "[test](-2) [word](-1) [again](0) [today](+0.5) [NOW](2)",
        "[word](https://example.com) [one](#a) [100](#n) [101](#&)",
        "[multi word](/a b/) [word](/x//) [123](#a&&#)",
        "caf\u00e9 na\u00efve \uff11\uff12\uff13",
        "Caf\u00e9 cafe\u0301, Stra\u00dfe \u0130stanbul \u039f\u03a3.",
        "\uff21\uff22\uff23 \ufb01 \u00b2\u00b3 \u2460 \u0661\u0662\u0663",
        "test@example.com https://example.com/a a\u0301://example.com cafe\u0301@example.com",
        "blorptastic zzyzx quuxify",
        "0 1 11 20 21 99 100 101 110 999 1,001 100,001 1,000,001",
        "1900 1901 1909 1910 2000 2001 2010 2026 2101",
        "21st 42nd 103rd 1000th 1000001st 1980s 1990's",
        "$0.01 $1.01 $2.00 $1.5 $2.5000 \u00a31 \u00a32 \u20ac3.45",
        "001 010 0123 A007B A101B A100B 1.2.3.4 -12 -3.50",
        "Weigh 1,234.50, 0.125, .005 and 100.00.",
        "[a](-2\n) and [word](0.5).",
    ]
    corpus.extend(f"The price was {n} dollars." for n in (19, 23, 105, 342, 10001, 100100, 10000001))
    corpus.extend(
        f"The amount is {n}.{fraction:03d}."
        for n, fraction in ((0, 1), (12, 340), (9, 999), (123456789, 123), (9999999999999, 125))
    )
    samples = [(text, None, True) for text in corpus]
    samples.extend([("waiting rated butter bottle.", "2.0", True), ("  I am here.  ", None, False)])
    fallback_fixtures = []
    for dialect in DIALECTS:
        g2p = reference.G2P.__new__(reference.G2P)
        g2p.british = dialect == "gb"
        g2p.nlp = nlp
        g2p.lexicon = reference.Lexicon(g2p.british)
        g2p.unk = "\u2753"
        fallback = EspeakFallback(british=g2p.british)
        g2p.fallback = fallback
        fixtures = []
        for text, version, preprocess in samples:
            g2p.version = version
            fallback.version = version
            phonemes, tokens = g2p(text, preprocess=preprocess)
            records = []
            for token in tokens:
                records.append(
                    {
                        "text": token.text,
                        "tag": token.tag,
                        "whitespace": token.whitespace,
                        "phonemes": token.phonemes,
                        "start_ts": token.start_ts,
                        "end_ts": token.end_ts,
                        "rating": getattr(token, "rating", None),
                        "_": {
                            key: getattr(token._, key)
                            for key in ("is_head", "alias", "stress", "currency", "num_flags", "prespace", "rating")
                        },
                    }
                )
            processed = reference.G2P.preprocess(text)[0] if preprocess else text
            doc = nlp(processed)
            fixtures.append(
                {
                    "input": text,
                    "processed": processed,
                    "version": version,
                    "preprocess": preprocess,
                    "phonemes": phonemes,
                    "tokens": records,
                    "spacy": [
                        {"text": t.text, "norm": t.norm_, "whitespace": t.whitespace_, "tag": t.tag_} for t in doc
                    ],
                    "features": feature_buckets(doc, embeddings).tolist() if len(doc) else [],
                }
            )
        save(directory / f"{dialect}.fixtures.json", fixtures)
        for version in (None, "2.0"):
            fallback.version = version
            for word in ("quuxify", "zzyzx", "blorptastic", "foo/bar", "foo-bar", "foo.bar", "q" * 63, "..."):
                token = reference.MToken(text=word, tag="", whitespace="")
                phonemes, rating = fallback(token)
                fallback_fixtures.append(
                    {"word": word, "british": g2p.british, "version": version, "phonemes": phonemes, "rating": rating}
                )
    save(directory / "espeak.fixtures.json", fallback_fixtures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "test" / "data" / "g2p_english")
    directory = parser.parse_args().directory.resolve()
    if not (directory / "manifest.json").is_file():
        raise RuntimeError("Run tools/g2p/prepare.py for this directory before generating fixtures")
    check_environment()
    reference = reference_package(directory)
    nlp = load_nlp()
    embeddings = [layer for layer in nlp.get_pipe("tok2vec").model.walk() if layer.name == "hashembed"]
    lexical_fixtures(nlp, embeddings, directory)
    phoneme_fixtures(reference, nlp, embeddings, directory)
    print(f"Generated English G2P fixtures in {directory}")


if __name__ == "__main__":
    main()
