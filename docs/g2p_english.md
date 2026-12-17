# G2P tokenizer

`G2PTokenizer` prepares linguistic features and converts externally supplied
POS results into a Kokoro input-ID tensor. It composes a language-specific
transformer with a configuration-driven vocabulary lookup.
English is the first supported language, using the existing Misaki-compatible
linguistic implementation. There is no chunking, truncation, inference of
Kokoro audio, or GenAI integration. Extensions does not create an ORT environment,
own an ORT session, or execute model inference.

## Building and calling the core

The helper is always included in the normal Extensions build. Transformer
sources in `operators/tokenizer/g2p_transformer` are part of `ocos_operators`.
The wrapper and vocabulary lookup in `shared/api` are part of `ortcustomops` /
`onnxruntime_extensions`, independently of the C-API build option. There is no
separate G2P library or G2P-specific build selector. Operator presets do not
remove this helper.

An application initializes the helper only when it needs English G2P.
Linguistic resources are needed for `Init`, not for building the library or
using unrelated operators. The host separately loads and executes the matching
POS model. The model file is not opened by Extensions initialization or preparation.

The code requires C++17. Its sources enable exceptions locally, including when
`OCOS_ENABLE_CPP_EXCEPTIONS=OFF` or the host ORT build disables exceptions.
`Init`, `PreparePOSFeatures`, and `Compute` convert internal errors to `OrtxStatus`; existing operators'
exception settings are unchanged.

PCRE2 and utf8proc dependencies are configured through `cmake/externals`.
They are reused if their targets already exist; configuration does not force
changes to the parent project's cache.

Reused Unicode libraries must match Unicode 15.0.0; initialization reports an
incompatible version explicitly.

Include [g2p_tokenizer.h](../shared/api/g2p_tokenizer.h) from the internal C++
integration surface. Initialize with the BCP-47 locale (`en-US` or `en-GB`,
case-insensitive), prepared G2P resources, and the deployed Kokoro checkpoint's
local `config.json`. The configuration supplies `vocab`, `n_token`, and
`plbert.max_position_embeddings`; no vocabulary IDs or vocabulary size are
hardcoded.

```cpp
#include "g2p_tokenizer.h"
#include "c_api_utils.hpp"

ort_extensions::G2PTokenizer tokenizer;
ort_extensions::G2PTokenizerOptions options;
auto status = tokenizer.Init("en-US",
                             resource_directory, model_config_path, options);
if (!status.IsOk()) {
  throw std::runtime_error(status.ToString());
}

ort_extensions::G2PPreparedInput prepared;
ortc::Tensor<int64_t> features(&ort_extensions::CppAllocator::Instance());
status = tokenizer.PreparePOSFeatures("The apple and the banana.", prepared, features);
if (!status.IsOk()) {
  throw std::runtime_error(status.ToString());
}
```

The host runs the matching `tagger.onnx` with `features` as its `int64[N, 6, 4]`
input. This step belongs to the host's ORT pipeline, not Extensions.
It then supplies CPU-readable `float32[N, 50]` scores:

```cpp
// score_data is the host-owned float32 output buffer. Keep it alive through Compute.
ortc::Tensor<float> scores({features.Shape()[0], 50}, score_data);
ortc::Tensor<int64_t> input_ids(&ort_extensions::CppAllocator::Instance());
status = tokenizer.Compute(prepared, scores, input_ids);
if (!status.IsOk()) {
  throw std::runtime_error(status.ToString());
}
// input_ids.Shape() is [1, M + 2]; input_ids.Data() contains the int64 IDs.
```

`N` counts linguistic tokens; `M` counts mapped phoneme IDs. For empty input,
`PreparePOSFeatures` emits `[0, 6, 4]`: skip inference and pass either an unallocated scores
tensor or an empty `[0, 50]` scores view to obtain an ID tensor of shape
`[1, 2]` containing `{0, 0}`.

`Init`, `PreparePOSFeatures`, and `Compute` return `OrtxStatus`, including an error message on failure.
An unsuccessful `Init` leaves a previously initialized tokenizer unchanged;
unsupported locales report an error rather than falling back to `en-US`.
Each output tensor requires unallocated CPU storage with a live allocator.
Reusing an already allocated tensor is rejected without changing its contents,
because the existing eager tensor storage does not resize allocations.
Discard tensor outputs on failure.

`G2PPreparedInput` is move-only, opaque per-request state containing the original
tokenization and annotation alignment information. It keeps its initialization
resources alive without exposing English token structures to the host.
Failed preparation clears this state. `Compute` rejects missing or moved-from
state, state from an independently initialized tokenizer, and state invalidated
by successful reinitialization. Failed reinitialization preserves existing state;
moving the tokenizer also preserves it.

This POS contract is English-specific. Other languages may need different
auxiliary inference or none at all.

The host must run the matching model on the features for that same request and
preserve row order. `Compute` validates the score shape, data pointer, and finite
values before pronunciation. It cannot verify the provenance of a same-shaped
score buffer. Scores produced on a device must be made CPU-readable first.
Prepared state is immutable during `Compute` and can be reused concurrently with
separate output tensors. Concurrent preparation uses separate state/feature outputs.
`Init` must not run concurrently with either stage.

The result is an Extensions tensor, not an ORT `OrtValue`. A future GenAI
preprocessor can allocate its ORT tensor and copy the data and shape using
the same adaptation pattern as existing processors.

No `OrtApi` argument, model session, or inference callback is needed by the
Extensions helper. It does not require Python or download files at runtime.
This is a native core interface, not a newly registered ONNX operator or C ABI.

The intended future GenAI sequence is:

```text
Extensions PreparePOSFeatures -> GenAI-owned POS inference -> Extensions Compute
```

GenAI adapts the feature/output buffers to its ORT tensor representation and
passes a scores view back. Linguistic preprocessing stays in Extensions; no
GenAI processor implementation is part of this change.

## Reference and resources

The reference configuration is Misaki source revision
`e820629b96334db28227df37f280e4836d46fadb`, spaCy 3.8.5, Thinc 8.3.6,
`en_core_web_sm` 3.8.0 (`trf=False`), and Unicode 15.0.0.
US and British English are supported.

The host executes the learned POS network through ORT. Unresolved words use native
eSpeak NG, with Misaki's punctuation, stress, accent, and phoneme substitutions,
matching Kokoro's usual English fallback. There is no pronunciation-network
encoder, decoder, or neural-fallback export. Python callback preprocessors and
spaCy's transformer configuration are not supported.

The reference revision precedes Misaki's addition of a default neural fallback;
its linguistic rules and dictionaries are unchanged from the previous source
pin. Fixtures explicitly supply Misaki's `EspeakFallback` from this revision.

### eSpeak runtime

Deploy the native eSpeak binary and its matching language data together with
`espeak.json`, which identifies the library/data paths and required engine
version. The binary must match the application's OS and architecture. This
adapter calls the external engine; it does not implement eSpeak's pronunciation
engine or synthesis algorithms. It handles library lifetime, synchronization,
punctuation preservation, and Misaki-compatible phoneme substitutions.
Neither Python nor the phonemizer Python package is required at runtime.
Missing libraries, data, voices, or incompatible versions fail initialization
explicitly. There is no alternative fallback silently selected on failure.
Only load trusted deployments: `espeak.json` currently selects native code,
and the engine version is checked after the library has been loaded.

The module is cached per resource location, and eSpeak voice selection and
phonemization are serialized because its C API uses global state. US and British
tokenizers can safely coexist. These calls produce phonemes, not audio.

eSpeak NG is GPL-3.0-or-later. Redistributing or linking it requires meeting its
license obligations, including corresponding-source requirements; using a
separate shared library is not an automatic licensing exemption. The prepared
bundle includes `espeak.COPYING`.

### POS ONNX model

`tagger.onnx` is 6,293,961 bytes (6.002 MiB), with 1,570,514 learned float32
parameters. Input `features` is `int64[N, 6, 4]`: one row per token, six feature
columns (`NORM`, `PREFIX`, `SUFFIX`, `SHAPE`, `SPACY`, `IS_SPACE`), and four hash
buckets per column. Output `scores` is `float32[N, 50]`, with an argmax selecting
the fine-grained POS label from `tokenizer.json`. These are classifier scores,
not normalized probabilities.

The 17 parameter-bearing layers are six hash embeddings, five maxout layers,
five layer normalizations, and one output classifier. The five maxout/norm
blocks consist of an initial projection plus four residual context blocks,
with width 96. The exported graph has 167 ONNX nodes, including six `MatMul`
nodes; graph-node count is not the neural-layer count. Python runs this small
network through Thinc's NumPy/Cython backend, not PyTorch.

The deployment boundary is a Kokoro model distribution containing the synthesis
graph, matching POS graph, linguistic JSON resources, manifest, voice resources,
and licenses. eSpeak must also be provided for the target platform. Extensions
does not download, export, or generate these assets.

The linguistic files are fixed data: `unicode.json`, `tokenizer.json`,
`numbers.json`, the selected accent's gold/silver dictionaries, `manifest.json`,
and `espeak.json`. The manifest identifies their compatible reference versions.
No Python installation, spaCy package, model exporter, or fixture generator is
required to build Extensions or load an already-prepared deployment.

Model export and package authoring are outside this repository. A deployment
need not contain upstream Python reference source or Unicode source-data files.

## Components and output

`G2PTokenizer::Init` selects and initializes both components:

- `G2PTransformer` defines language-specific preparation and pronunciation interfaces.
- `G2PTransformerEnglish` contains the English rules, POS feature/tag handling, and eSpeak fallback.
- `G2PVocabLookup` loads the checkpoint configuration and produces the final
  Extensions tensor. A different vocabulary table does not require another
  lookup subclass.

`g2p_utils.h/.cc` groups the shared UTF-8/JSON/status/string helpers in the
stateless `G2PUtils` class alongside the initialized `Unicode` and `Regex`
helpers. UTF-8 conversion delegates to utf8proc; normalization separately uses
its full NFKC support. Dictionary pronunciation rules and the native eSpeak
adapter remain separate components.

`PreparePOSFeatures` performs annotation preprocessing, lexical tokenization, exception
regrouping, and POS feature hashing. `Compute` selects POS labels from the supplied scores,
then continues annotation alignment, regrouping, pronunciation, and vocabulary
lookup. The English transformer keeps complete Misaki token records internally. For
the lookup input it follows Kokoro's token assembly: unset phonemes become
empty strings, a token with trailing whitespace contributes one space, and
outer whitespace is stripped. This is separate from the unchanged, complete
Misaki output retained for internal parity testing.

The lookup iterates Unicode code points, preserves configured IDs (including
zero), and omits symbols absent from the vocabulary, matching Kokoro. It adds
ID `0` at both ends and allocates an `int64` output of shape `[1, N + 2]`.
The mapped IDs plus boundaries must fit the configured context length; for
the standard 512-position checkpoint, 510 mapped content IDs are accepted and
511 are rejected. The length check happens after unknown-symbol filtering.
Empty or entirely unknown phoneme input produces shape `[1, 2]` with values
`{0, 0}`. Malformed UTF-8
is an error, not an unknown symbol.

No separate G2P-only public entrypoint is retained. The former
`EnglishG2P` API is replaced by `G2PTokenizer`.

`Impl::Retokenize` mirrors Misaki's `G2P.retokenize()`. The separate
`Frontend::Regroup` pass applies spaCy tokenizer exceptions.

- The internal Misaki `phonemes` string includes stress, punctuation, and
  Misaki's whitespace behavior.
- Internal `tokens` contain final merged/retokenized records with `text`, `tag`,
  `whitespace`, optional `phonemes`, `start_ts`, `end_ts`, and `metadata`.
- `metadata` represents Misaki's `_` dictionary: `is_head`, `alias`, `stress`,
  `currency`, `num_flags`, `prespace`, and `rating`. A separate top-level `rating`
  preserves the reference's dynamic attribute.
- `std::nullopt` represents unset values and remains distinct from an empty
  string. G2P does not populate timestamps.

Options control annotation preprocessing, the version-dependent phoneme
substitutions (`version="2.0"`), and the unknown marker. Accent is selected by
the locale, independently of these options. Linguistic JSON is loaded into
typed tables during initialization, not read during inference.

Inputs must fit the downstream model's single-pass mapped-ID limit.
Token-aware chunking is deferred.
The English transformer also enforces spaCy's 1,000,000 processed-character
limit. There is no former pronunciation-network word-length limit.

## Tests

Fixed reference input/output examples are checked into
`test/data/g2p_english_cases`: American and British phonemes/token records,
frontend tokens/feature hashes, and direct eSpeak cases. These are test inputs
and expected answers, not code that computes its own expected results.

Place the deployed linguistic/eSpeak resources from the model distribution (or
an existing local resource bundle) in `test/data/g2p_english`. Configure with
`OCOS_ENABLE_CTEST=ON`. The POS graph is not needed for Extensions tests, and
the G2P test target does not link to an ONNX Runtime library:

```powershell
cmake --build build --config Release --target g2p_english_test
ctest --test-dir build -C Release -R "^g2p_english_test$" --output-on-failure
```

Tests use the shared `add_test_target` harness and its normal test data,
including the harness's normal data copying and iOS/XCTest handling. There is
no G2P-specific test-data environment variable. The parity target is configured
only when the external linguistic/eSpeak resource configuration exists; CMake reports missing
prerequisites without blocking ordinary library builds or unrelated tests.
Once configured, missing/corrupt resources fail explicitly.

Checks cover both accents, all internal token fields, all English tokenizer
exceptions, POS features/tags, malformed input, initialization/error semantics,
and concurrency. The two-stage pipeline is also checked against IDs assembled
from the independent reference token fixtures and a standard Kokoro vocabulary.
Tests encode the fixed reference POS tags as one-hot scores and pass those
scores directly into the native API. No model is run to manufacture expected
answers or supply tags during an Extensions test. GenAI owns live POS inference
and end-to-end inference validation.
Additional cases check interleaved requests, moved/stale/foreign prepared state,
missing or malformed/nonfinite scores, empty-input inference skipping, and
completion from linguistic resources without the POS model file.
The ordinary `ocos_test` suite checks vocabulary lookup, configuration changes,
exact context limits, malformed input, and uninitialized use without model
files or a linked ONNX Runtime library.
