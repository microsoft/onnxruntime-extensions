# English G2P (native C++)

The optional `ortx_english_g2p` library implements:

```text
English UTF-8 text -> phoneme string + ordered Misaki token records
```

It includes spaCy-compatible English tokenization, whitespace handling, POS
feature extraction, annotation alignment, pronunciation dictionaries, number
expansion, morphology, contextual pronunciation, and neural OOV fallback.
The learned tagger and fallback execute through ONNX Runtime. Inference does
not require Python, make network requests, or download files.

There is **no** Kokoro vocabulary mapping, boundary-token insertion, inference
chunking, truncation, preprocessor registration, or GenAI integration.

## Reference and scope

The reference configuration is:

- Misaki source revision `fba1236595f2d2bf21d414ba6e57d25256afada3`.
- spaCy 3.8.5, Thinc 8.3.6, and `en_core_web_sm` 3.8.0 (`trf=False`).
- US and British dictionaries and pinned PeterReid neural fallback models.
- Python 3.12 / Unicode 15.0.0 for offline resource preparation.

This source revision differs from the published Misaki 0.9.4 package.
The fallback matches Misaki's default **neural** fallback, not Kokoro's
explicitly supplied eSpeak fallback. Python callback preprocessors/fallbacks
and transformer-based spaCy tagging are not included.

Inputs are assumed to fit the downstream model's single-pass phoneme limit.
The G2P library does not enforce a Kokoro limit. It does reject processed input
over spaCy's default 1,000,000 Unicode code points and unknown words exceeding
the fallback model's 64 input positions (including two boundaries).
Invalid UTF-8, unavailable resources, and inference failures raise exceptions;
they are not converted into successful empty or truncated results.

## Prepare resources

Use a separate Python 3.12 environment. The preparation tool downloads pinned
upstream source/weights, exports the models, checks export predictions against
the originals, and generates independent phoneme/token/POS reference fixtures.

```powershell
py -3.12 -m venv build_g2p\venv
.\build_g2p\venv\Scripts\python.exe -m pip install -r tools\g2p\requirements.txt
.\build_g2p\venv\Scripts\python.exe tools\g2p\prepare.py build_g2p\assets
```

Deploy the JSON/ONNX resource files and accompanying license/model-card files
together. `reference`, `*.fixtures.json`, and `DerivedCoreProperties.txt` are
development/reference inputs and are not needed during inference. The manifest
records pinned versions and SHA-256 digests; source modules and Unicode data are
also checked against fixed digests before preparation uses them.

## Build

Configure the repository as usual with `OCOS_ENABLE_ENGLISH_G2P=ON` and a matching
ONNX Runtime SDK. Supply `ONNXRUNTIME_PKG_DIR` (with `include` and `lib`), or
`ONNXRUNTIME_INCLUDE_DIR` and `ONNXRUNTIME_LIB_DIR`.

The feature is off by default. It requires C++17 and exceptions, and adds a
separate static target `ortx_english_g2p`, linked to ONNX Runtime, PCRE2, and
utf8proc. Existing operator/tokenizer implementations are unchanged.

Link the target and include [ortx_g2p_english.h](../include/ortx_g2p_english.h):

```cpp
#include "ortx_g2p_english.h"

ort_extensions::EnglishG2POptions options;
options.british = false;
ort_extensions::EnglishG2P g2p(
    std::filesystem::u8path("build_g2p\\assets"), options);

auto result = g2p("The apple and the banana.");
// result.phonemes is UTF-8; result.tokens contains the final token records.
```

Initialization loads immutable resources once. Multiple calls on an initialized
instance may run concurrently; per-call token and decoding state is independent.

## Output fidelity

Both returns of the original G2P are represented:

- `phonemes`: the complete UTF-8 phoneme string, including stress, punctuation,
  and whitespace. No additional trimming is performed.
- `tokens`: the final Misaki records after retokenization/merging, not merely
  spaCy's initial tokens.

Each token exposes `text`, `tag`, `whitespace`, optional `phonemes`, `start_ts`,
`end_ts`, and `metadata`. The latter represents Misaki's `_` dictionary:
`is_head`, `alias`, `stress`, `currency`, `num_flags`, `prespace`, and `rating`.
A separate optional top-level `rating` preserves the dynamic attribute written
by the reference. `std::nullopt` represents unset values; empty strings remain
distinct. G2P does not populate timestamps.

`EnglishG2POptions` also supports `preprocess=false`, version-dependent phoneme
substitutions (`version="2.0"`), and a configurable unknown marker.
Defaults match the pinned source.

## Validation

After preparing resources, configure with `OCOS_ENABLE_CTEST=ON` and
`ORTX_ENGLISH_G2P_TEST_DATA` set to the absolute resource directory:

```powershell
cmake --build build --config Release --target english_g2p_test
ctest --test-dir build -C Release -R "^english_g2p_test$" --output-on-failure
```

Tests compare every returned field against the Python reference for both
accents, plus spaCy tokenization/POS/hash features including all tokenizer
exceptions. They cover numeric and contextual rules, overrides, Unicode,
whitespace, invalid input, empty/unset values, and concurrent calls.
Missing test resources cause an explicit failure, not a skipped parity check.
