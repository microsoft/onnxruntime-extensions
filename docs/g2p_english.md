# English G2P tokenizer

The English G2P core converts UTF-8 text into a phoneme string and ordered
Misaki token records. It does not perform Kokoro vocabulary mapping, boundary
insertion, inference-length chunking, truncation, or preprocessor/GenAI integration.

## Building and calling the core

The English G2P helper is always included in the normal Extensions build.
Its sources are part of `ocos_operators` and the normal `ortcustomops` /
`onnxruntime_extensions` dependency chain; there is no separate G2P library or
G2P-specific build selector. Operator presets do not remove this helper.

An application initializes the helper only when it needs English G2P. Model
files and runtime resources are needed for `Init`, not for building the library
or using unrelated operators. Resources remain separately prepared files.

The code requires C++17. Its sources enable exceptions locally, including when
`OCOS_ENABLE_CPP_EXCEPTIONS=OFF` or the host ORT build disables exceptions.
`Init` and `Compute` convert internal errors to `OrtxStatus`; existing operators'
exception settings are unchanged.

PCRE2 and utf8proc dependencies are configured through `cmake/externals`.
They are reused if their targets already exist; configuration does not force
changes to the parent project's cache.

Reused Unicode libraries must match Unicode 15.0.0; initialization reports an
incompatible version explicitly.

Include [ortx_g2p_english.h](../include/ortx_g2p_english.h). Initialize with the
host's `OrtApi` and a prepared resource directory:

```cpp
// api is the host's const OrtApi&.
ort_extensions::EnglishG2P tokenizer;
ort_extensions::EnglishG2POptions options;
options.british = false;
auto status = tokenizer.Init(api, resource_directory, options);
if (!status.IsOk()) {
  throw std::runtime_error(status.ToString());
}

ort_extensions::EnglishG2PResult result;
status = tokenizer.Compute("The apple and the banana.", result);
if (!status.IsOk()) {
  throw std::runtime_error(status.ToString());
}
```

`Init` and `Compute` return `OrtxStatus`, including an error message on failure.
An unsuccessful `Init` leaves a previously initialized tokenizer unchanged;
an unsuccessful `Compute` clears the output rather than returning partial data.
Concurrent `Compute` calls are supported after initialization; `Init` must not
run concurrently with them.

The host must keep its ORT API available for the tokenizer's lifetime. The core
uses that API directly, with one owned environment and RAII-managed sessions
per instance. It does not link another runtime library, initialize a process-global
C++ API pointer, require Python during inference, or download files at runtime.
This is a native core interface, not a newly registered ONNX operator or C ABI.

## Reference and resources

The reference configuration is Misaki source revision
`fba1236595f2d2bf21d414ba6e57d25256afada3`, spaCy 3.8.5, Thinc 8.3.6,
`en_core_web_sm` 3.8.0 (`trf=False`), and Unicode 15.0.0.
US and British English are supported.

The original learned POS network and pinned PeterReid neural OOV models execute
through ORT. This is Misaki's default neural fallback, not Kokoro's explicitly
supplied eSpeak fallback. Python callback preprocessors/fallbacks and spaCy's
transformer configuration are not supported.

Resource preparation uses Python 3.12 and downloads pinned upstream source and
weights. It verifies source/Unicode checksums and exported model predictions.
The manifest records versions and output checksums.

```powershell
py -3.12 -m venv build_g2p\venv
.\build_g2p\venv\Scripts\python.exe -m pip install -r tools\g2p\requirements.txt
.\build_g2p\venv\Scripts\python.exe tools\g2p\prepare.py build_g2p\assets
```

Deploy the JSON/ONNX resource files and accompanying licenses/model cards.
The reference source directory and original Unicode input file are preparation
inputs rather than runtime dependencies.

## Output

`Impl::Retokenize` mirrors Misaki's `G2P.retokenize()`. The separate
`Frontend::Regroup` pass applies spaCy tokenizer exceptions.

- `phonemes` is the complete UTF-8 string, including stress, punctuation, and
  Misaki's whitespace behavior; no extra trimming is added.
- `tokens` contains final merged/retokenized records. Each exposes `text`, `tag`,
  `whitespace`, optional `phonemes`, `start_ts`, `end_ts`, and `metadata`.
- `metadata` represents Misaki's `_` dictionary: `is_head`, `alias`, `stress`,
  `currency`, `num_flags`, `prespace`, and `rating`. A separate top-level `rating`
  preserves the reference's dynamic attribute.
- `std::nullopt` represents unset values and remains distinct from an empty
  string. G2P does not populate timestamps.

Options support British pronunciation, disabling annotation preprocessing,
the version-dependent phoneme substitutions (`version="2.0"`), and an unknown
marker. Defaults match the pinned source.

Inputs are assumed to fit the downstream model's single-pass phoneme limit.
The core only enforces spaCy's 1,000,000 processed-character limit and the neural
fallback's 64 input positions, including its two boundaries.

## Tests

Generate assets and reference fixtures under the normal test data tree:

```powershell
.\build_g2p\venv\Scripts\python.exe tools\g2p\prepare.py test\data\g2p_english
.\build_g2p\venv\Scripts\python.exe test\g2p_english\generate_fixtures.py
```

The fixture generator is test-only. Once data exists, running the native tests
does not require Python or the export toolchain. Configure with
`OCOS_ENABLE_CTEST=ON` and a matching test runtime through `ONNXRUNTIME_LIB_DIR`
or the existing `onnxruntime` target:

```powershell
cmake --build build --config Release --target g2p_english_test
ctest --test-dir build -C Release -R "^g2p_english_test$" --output-on-failure
```

Tests use the shared `add_test_target` harness and `data/g2p_english` fixtures,
including the harness's normal data copying and iOS/XCTest handling. There is
no G2P-specific test-data environment variable. The parity target is configured
only when the prepared fixtures and test runtime exist; CMake reports missing
prerequisites without blocking ordinary library builds or unrelated tests.
Once configured, missing/corrupt resources fail explicitly.

Checks cover both accents, all returned fields, all English tokenizer exceptions,
POS features/tags, malformed input, initialization/error semantics, and concurrency.
The ordinary `ocos_test` suite also checks the helper's uninitialized/error-output
behavior without model files or a linked ONNX Runtime library.
