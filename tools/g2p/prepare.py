# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Prepare pinned Misaki English resources and independent reference fixtures."""

import argparse
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import shutil
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import spacy
import torch
from huggingface_hub import hf_hub_download
from num2words import num2words
from onnx import TensorProto, helper, numpy_helper
from spacy import attrs
from transformers import BartForConditionalGeneration

MISAKI = "fba1236595f2d2bf21d414ba6e57d25256afada3"
MODELS = {
    "us": "a5631b285d18d59483c32c0c3379cb9fac924f4b",
    "gb": "d8357d5067fa26a5c34134d6bbcf4bbf000c0ac8",
}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=90) as response:
        path.write_bytes(response.read())


def reference_package(directory):
    root = directory / "reference"
    base = f"https://raw.githubusercontent.com/hexgrad/misaki/{MISAKI}"
    for name in (
        "__init__.py",
        "en.py",
        "token.py",
        "data/__init__.py",
        "data/us_gold.json",
        "data/us_silver.json",
        "data/gb_gold.json",
        "data/gb_silver.json",
    ):
        fetch(f"{base}/misaki/{name}", root / name)
    for name, digest in {
        "en.py": "a9c36c90a3fa6c6084e9042fd8e19f6049add4f1435d8fe5ca1b77f3529a98f4",
        "token.py": "5ff6ce45da6766cdc1e3d5c91b0b2b093d912b8df6f2da327af56f88ad43f073",
        "__init__.py": "3ebbe9b05a7115f57ef4291eaea1fcc3d6a3ee3a78e19ce5436d855dfe483889",
    }.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Upstream reference checksum mismatch: {name}")
    fetch(f"{base}/LICENSE", directory / "Misaki.LICENSE")
    spec = importlib.util.spec_from_file_location(
        "g2p_reference", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    spec = importlib.util.spec_from_file_location("g2p_reference.en", root / "en.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def unicode_tables(directory):
    properties = directory / "DerivedCoreProperties.txt"
    fetch("https://www.unicode.org/Public/15.0.0/ucd/DerivedCoreProperties.txt", properties)
    if (
        hashlib.sha256(properties.read_bytes()).hexdigest()
        != "d367290bc0867e6b484c68370530bdd1a08b6b32404601b8c7accaf83e05628d"
    ):
        raise RuntimeError("Unicode data checksum mismatch")
    sets = {"Cased": set(), "Case_Ignorable": set()}
    for line in properties.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        interval, name = (part.strip() for part in line.split(";"))
        if name in sets:
            endpoints = interval.split("..")
            sets[name].update(range(int(endpoints[0], 16), int(endpoints[-1], 16) + 1))
    rows = []
    for scalar in range(0x110000):
        if 0xD800 <= scalar < 0xE000:
            continue
        c = chr(scalar)
        flags = (
            int(c.isalpha())
            | (int(c.isupper()) << 1)
            | (int(c.isspace()) << 2)
            | ((scalar in sets["Cased"]) << 3)
            | ((scalar in sets["Case_Ignorable"]) << 4)
        )
        digit = int(unicodedata.numeric(c)) if c.isdigit() else -1
        mappings = [getattr(c, name)() for name in ("lower", "upper", "title")]
        mappings = [value if value != c else "" for value in mappings]
        if flags or digit >= 0 or any(mappings):
            rows.append([scalar, flags, digit, *mappings])
    save(directory / "unicode.json", {"version": unicodedata.unidata_version, "characters": rows})
    save(
        directory / "numbers.json",
        {
            "small": [num2words(i) for i in range(1000)],
            "scales": ["", *[num2words(10**n).removeprefix("one ") for n in range(3, 304, 3)]],
        },
    )


def pcre_expression(expression):
    expression = expression.replace("(?u)", "").replace(r"\Z", r"\z")
    expression = re.sub(r"\\U([0-9a-fA-F]{8})|\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1] or m[2], 16)), expression)
    # Match Python re's character classes rather than PCRE2's broader Unicode \w.
    classes = {
        "w": r"\p{L}\p{N}_",
        "s": r"\x{9}-\x{d}\x{1c}-\x{20}\x{85}\x{a0}\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}",
    }
    output = []
    in_class = False
    i = 0
    while i < len(expression):
        c = expression[i]
        if c == "\\":
            escaped = expression[i + 1]
            if escaped.lower() in classes:
                body = classes[escaped.lower()]
                if in_class and escaped.isupper():
                    raise ValueError("Unsupported negated class inside a class")
                output.append(body if in_class else f"[{'^' if escaped.isupper() else ''}{body}]")
            elif escaped == "b" and not in_class:
                body = classes["w"]
                output.append(f"(?:(?<=[{body}])(?![{body}])|(?<![{body}])(?=[{body}]))")
            else:
                output.append(expression[i : i + 2])
            i += 2
        else:
            if c == "[":
                in_class = True
            elif c == "]":
                in_class = False
            output.append(c)
            i += 1
    return "".join(output)


class Graph:
    def __init__(self):
        self.nodes = []
        self.constants = []
        self.serial = 0

    def constant(self, value):
        name = f"constant_{self.serial}"
        self.serial += 1
        self.constants.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(self, kind, *inputs, **attributes):
        name = f"value_{self.serial}"
        self.serial += 1
        self.nodes.append(helper.make_node(kind, inputs, [name], **attributes))
        return name

    def slice(self, value, start, end):
        return self.op(
            "Slice",
            value,
            self.constant(np.array([start], dtype=np.int64)),
            self.constant(np.array([end], dtype=np.int64)),
            self.constant(np.array([0], dtype=np.int64)),
        )

    def maxout_norm(self, value, maxout, norm):
        weights = maxout.get_param("W")
        nout, pieces, nin = weights.shape
        linear = self.op("MatMul", value, self.constant(weights.reshape(nout * pieces, nin).T.copy()))
        linear = self.op("Add", linear, self.constant(maxout.get_param("b").reshape(-1).copy()))
        linear = self.op("Reshape", linear, self.constant(np.array([-1, nout, pieces], dtype=np.int64)))
        value = self.op("ReduceMax", linear, axes=[2], keepdims=0)
        mean = self.op("ReduceMean", value, axes=[1], keepdims=1)
        centered = self.op("Sub", value, mean)
        variance = self.op("ReduceMean", self.op("Mul", centered, centered), axes=[1], keepdims=1)
        variance = self.op("Add", variance, self.constant(np.array(1e-8, dtype=np.float32)))
        normalized = self.op("Mul", centered, self.op("Pow", variance, self.constant(np.array(-0.5, dtype=np.float32))))
        return self.op(
            "Add", self.op("Mul", normalized, self.constant(norm.get_param("G"))), self.constant(norm.get_param("b"))
        )


def export_tagger(nlp, directory):
    graph = Graph()
    layers = list(nlp.get_pipe("tok2vec").model.walk())
    embeddings = [layer for layer in layers if layer.name == "hashembed"]
    maxouts = [layer for layer in layers if layer.name == "maxout"]
    norms = [layer for layer in layers if layer.name == "layernorm"]
    if len(embeddings) != 6 or len(maxouts) != 5 or len(norms) != 5:
        raise ValueError("Unsupported spaCy small tagger architecture")
    columns = []
    for column, embedding in enumerate(embeddings):
        table = graph.constant(embedding.get_param("E").copy())
        ids = graph.op("Gather", "features", graph.constant(np.array(column, dtype=np.int64)), axis=1)
        values = []
        for bucket in range(4):
            indices = graph.op("Gather", ids, graph.constant(np.array(bucket, dtype=np.int64)), axis=1)
            values.append(graph.op("Gather", table, indices, axis=0))
        value = values[0]
        for extra in values[1:]:
            value = graph.op("Add", value, extra)
        columns.append(value)
    value = graph.maxout_norm(graph.op("Concat", *columns, axis=1), maxouts[0], norms[0])
    value = graph.op("Pad", value, graph.constant(np.array([4, 0, 4, 0], dtype=np.int64)))
    for maxout, norm in zip(maxouts[1:], norms[1:]):
        previous = graph.slice(graph.op("Pad", value, graph.constant(np.array([1, 0, 0, 0], dtype=np.int64))), 0, -1)
        following = graph.slice(
            graph.op("Pad", value, graph.constant(np.array([0, 0, 1, 0], dtype=np.int64))), 1, 2**63 - 1
        )
        expanded = graph.op("Concat", previous, value, following, axis=1)
        value = graph.op("Add", value, graph.maxout_norm(expanded, maxout, norm))
    classifier = next(layer for layer in nlp.get_pipe("tagger").model.walk() if layer.name == "softmax")
    scores = graph.op(
        "Add",
        graph.op("MatMul", graph.slice(value, 4, -4), graph.constant(classifier.get_param("W").T.copy())),
        graph.constant(classifier.get_param("b").copy()),
    )
    graph.nodes.append(helper.make_node("Identity", [scores], ["scores"]))
    model = helper.make_model(
        helper.make_graph(
            graph.nodes,
            "spacy_english_tagger",
            [helper.make_tensor_value_info("features", TensorProto.INT64, ["tokens", 6, 4])],
            [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["tokens", 50])],
            graph.constants,
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    onnx.save(model, directory / "tagger.onnx")
    return embeddings


def feature_buckets(doc, embeddings):
    values = doc.to_array([getattr(attrs, name) for name in ("NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE")])
    return np.stack(
        [
            layer.ops.hash(np.ascontiguousarray(values[:, i]), layer.attrs["seed"]) % layer.get_param("E").shape[0]
            for i, layer in enumerate(embeddings)
        ],
        axis=1,
    ).astype(np.int64)


def export_tokenizer(nlp, directory, embeddings):
    tokenizer = nlp.tokenizer
    if tokenizer.token_match is not None:
        raise ValueError("Unsupported non-default English token_match")
    getter = nlp.vocab.lex_attr_getters[attrs.NORM]
    lookups = []
    while isinstance(getter, functools.partial):
        if getter.func.__name__ != "_get_attr_unless_lookup":
            raise ValueError("Unsupported normalization getter")
        getter, tables = getter.args
        lookups.extend(tables)
    from spacy.strings import hash_string

    norms = {}
    for lookup in reversed(lookups):
        for key, value in lookup.items():
            norms[str(hash_string(key) if isinstance(key, str) else key)] = value
    from spacy.symbols import IDS, NORM, ORTH

    rules = {
        key: [{"text": token[ORTH], "norm": token.get(NORM)} for token in rule] for key, rule in tokenizer.rules.items()
    }
    patterns = {
        key: pcre_expression(getattr(tokenizer, field).__self__.pattern)
        for key, field in (
            ("prefix", "prefix_search"),
            ("suffix", "suffix_search"),
            ("infix", "infix_finditer"),
            ("url", "url_match"),
        )
    }
    save(
        directory / "tokenizer.json",
        {
            **patterns,
            "rules": rules,
            "norms": norms,
            "symbols": IDS,
            "labels": list(nlp.get_pipe("tagger").labels),
            "embeddings": [
                {"seed": layer.attrs["seed"], "rows": layer.get_param("E").shape[0]} for layer in embeddings
            ],
        },
    )
    session = ort.InferenceSession(str(directory / "tagger.onnx"), providers=["CPUExecutionProvider"])
    for text in (
        "One test.",
        "I record a record and used to use it.",
        "A banana costs $12.50.",
        "I'm  here.\nNext",
        "a",
        "Caf\u00e9 cafe\u0301, Stra\u00dfe \u0130stanbul.",
    ):
        doc = nlp(text)
        predictions = session.run(None, {"features": feature_buckets(doc, embeddings)})[0].argmax(axis=1)
        expected = [nlp.get_pipe("tagger").labels.index(token.tag_) for token in doc]
        np.testing.assert_array_equal(predictions, expected)
    lexical_tests = sorted(nlp.tokenizer.rules)
    lexical_tests += [
        "Dr. Jones emailed test@example.com at 4:32 p.m.",
        "fooBar \u0130stanbul \u039f\u03a3 \u039f\u03a3\u0301 a\u0301://example.com",
        " \tHello  world.\r\nNext\u00a0line.  ",
        "(-12.50), A007B x2y foo/bar",
    ]
    records = []
    for text in lexical_tests:
        doc = nlp(text)
        records.append(
            {
                "text": text,
                "tokens": [{"text": t.text, "norm": t.norm_, "whitespace": t.whitespace_, "tag": t.tag_} for t in doc],
                "features": feature_buckets(doc, embeddings).tolist() if len(doc) else [],
            }
        )
    save(directory / "frontend.fixtures.json", records)


class BartEncoder(torch.nn.Module):
    def __init__(self, bart):
        super().__init__()
        self.encoder = bart.model.encoder

    def forward(self, input_ids):
        return self.encoder(input_ids=input_ids, return_dict=False)[0]


class BartDecoder(torch.nn.Module):
    def __init__(self, bart):
        super().__init__()
        self.decoder = bart.model.decoder
        self.projection = bart.lm_head
        self.register_buffer("bias", bart.final_logits_bias)

    def forward(self, input_ids, encoder_state):
        state = self.decoder(
            input_ids=input_ids, encoder_hidden_states=encoder_state, use_cache=False, return_dict=False
        )[0]
        return self.projection(state) + self.bias


def export_fallback(dialect, directory):
    repo = f"PeterReid/graphemes_to_phonemes_en_{dialect}"
    model = (
        BartForConditionalGeneration.from_pretrained(repo, revision=MODELS[dialect], attn_implementation="eager")
        .cpu()
        .eval()
    )
    ids = torch.tensor([[1, 10, 11, 2]])
    prefix = torch.tensor([[1, 9]])
    with torch.no_grad():
        state = BartEncoder(model)(ids)
        torch.onnx.export(
            BartEncoder(model),
            (ids,),
            str(directory / f"{dialect}.encoder.onnx"),
            dynamo=False,
            input_names=["input_ids"],
            output_names=["encoder_state"],
            opset_version=17,
            dynamic_axes={"input_ids": {1: "letters"}, "encoder_state": {1: "letters"}},
        )
        torch.onnx.export(
            BartDecoder(model),
            (prefix, state),
            str(directory / f"{dialect}.decoder.onnx"),
            dynamo=False,
            input_names=["input_ids", "encoder_state"],
            output_names=["logits"],
            opset_version=17,
            dynamic_axes={"input_ids": {1: "phones"}, "encoder_state": {1: "letters"}, "logits": {1: "phones"}},
        )
    # Export resets the shared modules' train/eval state; reference generation must be deterministic.
    model.eval()
    config = {
        "graphemes": model.config.grapheme_chars,
        "phonemes": model.config.phoneme_chars,
        "position_limit": model.config.max_position_embeddings,
        "decoder_limit": model.generation_config.max_length + 1,
        "start": model.generation_config.decoder_start_token_id,
        "end": model.generation_config.eos_token_id,
        "forced_end": model.generation_config.forced_eos_token_id,
    }
    save(directory / f"{dialect}.fallback.json", config)
    encoder = ort.InferenceSession(str(directory / f"{dialect}.encoder.onnx"), providers=["CPUExecutionProvider"])
    decoder = ort.InferenceSession(str(directory / f"{dialect}.decoder.onnx"), providers=["CPUExecutionProvider"])
    characters = {c: i for i, c in enumerate(config["graphemes"])}
    for word in ("quuxify", "zzyzx", " unknown", "q" * 62):
        source = np.array([[1, *[characters.get(c, 3) for c in word], 2]], dtype=np.int64)
        hidden = encoder.run(None, {"input_ids": source})[0]
        generated = [config["start"]]
        while len(generated) < config["decoder_limit"]:
            prediction = decoder.run(
                None, {"input_ids": np.array([generated], dtype=np.int64), "encoder_state": hidden}
            )[0]
            next_id = (
                config["forced_end"]
                if len(generated) + 1 == config["decoder_limit"]
                else int(prediction[0, -1].argmax())
            )
            generated.append(next_id)
            if next_id == config["end"]:
                break
        with torch.no_grad():
            expected = model.generate(torch.from_numpy(source))[0].tolist()
        if generated != expected:
            raise ValueError(f"{dialect} fallback export differs for {word!r}")
    shutil.copyfile(
        hf_hub_download(repo, "README.md", revision=MODELS[dialect]), directory / f"{dialect}.model-card.md"
    )
    return model


def make_fixtures(reference, nlp, models, embeddings, directory):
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
    samples += [("waiting rated butter bottle.", "2.0", True), ("  I am here.  ", None, False)]
    for dialect, model in models.items():
        g2p = reference.G2P.__new__(reference.G2P)
        g2p.british = dialect == "gb"
        g2p.nlp = nlp
        g2p.lexicon = reference.Lexicon(g2p.british)
        g2p.unk = "\u2753"
        fallback = reference.FallbackNetwork.__new__(reference.FallbackNetwork)
        fallback.model = model
        fallback.device = torch.device("cpu")
        fallback.grapheme_to_token = {c: i for i, c in enumerate(model.config.grapheme_chars)}
        fallback.token_to_phoneme = {i: c for i, c in enumerate(model.config.phoneme_chars)}
        g2p.fallback = fallback
        fixtures = []
        for text, version, preprocess in samples:
            g2p.version = version
            phonemes, tokens = g2p(text, preprocess=preprocess)
            token_data = []
            for token in tokens:
                token_data.append(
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
                    "tokens": token_data,
                    "spacy": [
                        {"text": t.text, "norm": t.norm_, "whitespace": t.whitespace_, "tag": t.tag_} for t in doc
                    ],
                    "features": feature_buckets(doc, embeddings).tolist() if len(doc) else [],
                }
            )
        save(directory / f"{dialect}.fixtures.json", fixtures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for package, version in (
        ("spacy", "3.8.5"),
        ("thinc", "8.3.6"),
        ("torch", "2.8.0"),
        ("transformers", "4.51.3"),
        ("num2words", "0.5.14"),
        ("regex", "2024.11.6"),
    ):
        if importlib.metadata.version(package).split("+")[0] != version:
            raise RuntimeError(f"Expected {package} {version}; install tools/g2p/requirements.txt")
    if unicodedata.unidata_version != "15.0.0":
        raise RuntimeError("Use Python 3.12 (Unicode 15.0.0)")
    torch.set_num_threads(1)
    reference = reference_package(directory)
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    if nlp.meta["version"] != "3.8.0":
        raise RuntimeError("Expected en_core_web_sm 3.8.0")
    unicode_tables(directory)
    embeddings = export_tagger(nlp, directory)
    export_tokenizer(nlp, directory, embeddings)
    models = {dialect: export_fallback(dialect, directory) for dialect in MODELS}
    for dialect in MODELS:
        for kind in ("gold", "silver"):
            shutil.copyfile(
                directory / "reference" / "data" / f"{dialect}_{kind}.json", directory / f"{dialect}.{kind}.json"
            )
    make_fixtures(reference, nlp, models, embeddings, directory)
    for package, filename in (
        ("spacy", "LICENSE"),
        ("thinc", "LICENSE"),
        ("en_core_web_sm", "LICENSE"),
        ("en_core_web_sm", "LICENSES_SOURCES"),
        ("num2words", "COPYING"),
    ):
        distribution = importlib.metadata.distribution(package)
        candidates = [p for p in distribution.files if p.name == filename and ".dist-info" in str(p)]
        if len(candidates) != 1:
            raise RuntimeError(f"Cannot locate {package} {filename}")
        shutil.copyfile(distribution.locate_file(candidates[0]), directory / f"{package}.{filename}")
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.iterdir()
        if path.is_file() and path.name != "manifest.json"
    }
    save(
        directory / "manifest.json",
        {
            "schema": 1,
            "misaki": MISAKI,
            "spacy": "3.8.5",
            "english_model": "3.8.0",
            "unicode": unicodedata.unidata_version,
            "fallbacks": MODELS,
            "sha256": files,
        },
    )
    print(f"Prepared and verified fresh G2P resources: {directory}")


if __name__ == "__main__":
    main()
