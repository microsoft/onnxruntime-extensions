# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Prepare pinned resources for the native Misaki English G2P tokenizer."""

import argparse
import ctypes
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

import espeakng_loader
import numpy as np
import onnx
import onnxruntime as ort
import spacy
from num2words import num2words
from onnx import TensorProto, helper, numpy_helper
from spacy import attrs

MISAKI = "e820629b96334db28227df37f280e4836d46fadb"
DIALECTS = ("us", "gb")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=90) as response:
        path.write_bytes(response.read())


def download_reference(directory):
    root = directory / "reference"
    base = f"https://raw.githubusercontent.com/hexgrad/misaki/{MISAKI}"
    for name in (
        "__init__.py",
        "en.py",
        "espeak.py",
        "token.py",
        "data/__init__.py",
        "data/us_gold.json",
        "data/us_silver.json",
        "data/gb_gold.json",
        "data/gb_silver.json",
    ):
        fetch(f"{base}/misaki/{name}", root / name)
    for name, digest in {
        "en.py": "ddf67ad3bc4dd98143dcc9b6fbcde259b9d879d8b91684201cf0deeb07aa9910",
        "espeak.py": "ebc39e807eeae7b99322109d8477aa16b605427f9cc852a4b1f6f72c45806a09",
        "token.py": "5ff6ce45da6766cdc1e3d5c91b0b2b093d912b8df6f2da327af56f88ad43f073",
        "__init__.py": "3ebbe9b05a7115f57ef4291eaea1fcc3d6a3ee3a78e19ce5436d855dfe483889",
    }.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Upstream reference checksum mismatch: {name}")
    fetch(f"{base}/LICENSE", directory / "Misaki.LICENSE")
    return root


def reference_package(directory):
    root = download_reference(directory)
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


def prepare_espeak(directory):
    library = Path(espeakng_loader.get_library_path())
    data = Path(espeakng_loader.get_data_path())
    bundle = directory / "espeak"
    bundle.mkdir(exist_ok=True)
    shutil.copyfile(library, bundle / library.name)
    shutil.copytree(data, bundle / "espeak-ng-data", dirs_exist_ok=True)
    handle = ctypes.CDLL(str(library))
    handle.espeak_Info.argtypes = [ctypes.POINTER(ctypes.c_char_p)]
    handle.espeak_Info.restype = ctypes.c_char_p
    version = handle.espeak_Info(None).decode("utf-8")
    fetch(
        "https://raw.githubusercontent.com/espeak-ng/espeak-ng/4870adfa25b1a32b4361592f1be8a40337c58d6c/COPYING",
        directory / "espeak.COPYING",
    )
    save(
        directory / "espeak.json",
        {
            "library": f"espeak/{library.name}",
            "data": "espeak/espeak-ng-data",
            "version": version,
            "loader": importlib.metadata.version("espeakng-loader"),
        },
    )
    return version


def check_environment():
    for package, version in (
        ("spacy", "3.8.5"),
        ("thinc", "8.3.6"),
        ("espeakng-loader", "0.2.4"),
        ("phonemizer-fork", "3.3.2"),
        ("num2words", "0.5.14"),
        ("regex", "2024.11.6"),
    ):
        if importlib.metadata.version(package).split("+")[0] != version:
            raise RuntimeError(f"Expected {package} {version}; install tools/g2p/requirements.txt")
    if unicodedata.unidata_version != "15.0.0":
        raise RuntimeError("Use Python 3.12 (Unicode 15.0.0)")


def load_nlp():
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    if nlp.meta["version"] != "3.8.0":
        raise RuntimeError("Expected en_core_web_sm 3.8.0")
    return nlp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    check_environment()
    download_reference(directory)
    nlp = load_nlp()
    unicode_tables(directory)
    embeddings = export_tagger(nlp, directory)
    export_tokenizer(nlp, directory, embeddings)
    espeak_version = prepare_espeak(directory)
    for dialect in DIALECTS:
        for kind in ("gold", "silver"):
            shutil.copyfile(
                directory / "reference" / "data" / f"{dialect}_{kind}.json", directory / f"{dialect}.{kind}.json"
            )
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
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    save(
        directory / "manifest.json",
        {
            "schema": 2,
            "misaki": MISAKI,
            "spacy": "3.8.5",
            "english_model": "3.8.0",
            "unicode": unicodedata.unidata_version,
            "espeak": espeak_version,
            "sha256": files,
        },
    )
    print(f"Prepared and verified fresh G2P resources: {directory}")


if __name__ == "__main__":
    main()
