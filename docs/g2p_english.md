# G2P tokenizer

`G2PTokenizer` converts English text (`en-US` or `en-GB`) into Kokoro input IDs.
It is a C++ port of [Misaki](https://github.com/hexgrad/misaki) at
`e820629b96334db28227df37f280e4836d46fadb`, configured the way Kokoro uses it.
Misaki's spaCy POS tagger is a small neural network, so the host runs it between
the two Extensions calls:

```text
PreparePOSFeatures -> host runs tagger.onnx -> Compute
```

Extensions does not create an ORT session, download files, or need Python.

## Building

Configure with `-DOCOS_ENABLE_G2P=ON`. It is off by default and on in the
`ort_genai` preset. It adds PCRE2 10.44 and utf8proc 2.8.0; both must provide
Unicode 15.0.0. G2P sources compile with exceptions enabled even when
`OCOS_ENABLE_CPP_EXCEPTIONS=OFF`, and errors are returned as `OrtxStatus`.

## Usage

Include [g2p_tokenizer.h](../shared/api/g2p_tokenizer.h). `model_config` is the
Kokoro checkpoint's `config.json`, which supplies `vocab`, `n_token`, and
`plbert.max_position_embeddings`.

```cpp
ort_extensions::G2PTokenizer tokenizer;
auto status = tokenizer.Init("en-US", resource_directory, model_config_path);

ort_extensions::G2PPreparedInput prepared;
ortc::Tensor<int64_t> features(&ort_extensions::CppAllocator::Instance());
status = tokenizer.PreparePOSFeatures("The apple and the banana.", prepared, features);

// Run tagger.onnx on features (int64[N, 6, 4]) to get CPU-readable scores (float32[N, 50]).
ortc::Tensor<float> scores({features.Shape()[0], 50}, score_data);
ortc::Tensor<int64_t> input_ids(&ort_extensions::CppAllocator::Instance());
status = tokenizer.Compute(prepared, scores, input_ids);  // int64[1, M + 2]
```

- Output tensors must be unallocated. On failure, discard them.
- For empty text, features have shape `[0, 6, 4]`. Skip inference and pass an
  unallocated or `[0, 50]` scores tensor; the IDs are `{0, 0}`.
- `Compute` rejects missing or moved-from prepared input, input from another
  tokenizer, and input prepared before a later successful `Init`. A failed `Init`
  keeps the previous initialization.
- Prepared input is immutable during `Compute`, so requests can run concurrently.
  Do not call `Init` concurrently with the other methods.
- More than 510 mapped IDs is an error; there is no chunking or truncation.
  `PreparePOSFeatures` already rejects text with more than 510 non-whitespace
  tokens, so the host does not tag text that `Compute` would reject.

## Kokoro behavior

The phonemes match Kokoro's `KPipeline` with Misaki's default version,
`[word](/phonemes/)` annotation preprocessing, and `unk=''`. The vocabulary
lookup maps each code point, skips symbols missing from the vocabulary, and adds
ID `0` at both ends.

### Differences from Misaki

These Misaki bugs are fixed rather than reproduced:

- An annotation applies to its own word. Misaki shifts it one token left for
  each preceding whitespace token, so in `Say  hello [world](/…/)` it replaces
  "hello".
- A stress annotation must be exactly an integer or `±0.5`. Misaki also accepts
  a trailing newline. Integers beyond ±10 behave like ±10.
- Integers past num2words' range (about 306 digits) are read digit by digit
  instead of failing.
- Decimals are read from their written digits. Misaki converts them to `float`
  and drops digits beyond double precision.
- All-zero cents (`$5.000`) are read as currency. Misaki compares the characters
  with the integer `0`, so it never matches.

Tokenization matches spaCy, but a run of punctuation is linear rather than
quadratic: spaCy rescans the whole span for every suffix it strips.

## eSpeak fallback

Words that neither the dictionaries nor the rules resolve use eSpeak NG when
`Init` receives `espeak_library`, an absolute path to the native library that
the application trusts. Model resources never select the library: the bundle's
`espeak.json` supplies only the expected engine version and a data directory
inside the resource directory. Without `espeak_library`, those words produce no
phonemes, as in Kokoro without eSpeak.

eSpeak keeps process-global voice state, so voice selection and phonemization
are serialized and one library/data location is active at a time. Destroy the
tokenizers, then call `ort_extensions::ShutdownG2P()` during normal runtime
teardown to unload it. Do not call it from DLL detach.

eSpeak NG is GPL-3.0-or-later. Redistributing it carries that license's
obligations, including corresponding source; dynamic loading does not remove
them.

## Resources

The linguistic resources ship with the model, not with Extensions:
`manifest.json`, `unicode.json`, `tokenizer.json` (spaCy tokenizer rules, norms,
labels, and hash settings), `numbers.json`, and the accent's `*.gold.json` and
`*.silver.json` dictionaries. `Init` rejects a manifest that does not match the
pinned spaCy 3.8.5, `en_core_web_sm` 3.8.0, Unicode, and Misaki versions. The
matching `tagger.onnx` is loaded only by the host.

## Components

- `shared/api/g2p_tokenizer.*`: public wrapper and locale selection.
- `shared/api/g2p_vocab_lookup.*`: Kokoro vocabulary lookup.
- `operators/tokenizer/g2p_transformer/`: `G2PTransformer` interface and the
  English implementation (`frontend` for spaCy tokenization and POS features,
  `pronunciation` for dictionaries, numbers, and stress, `espeak_fallback` for
  unresolved words).

## Tests

`ocos_test` covers the vocabulary lookup and runs in CI without resources.

`g2p_english_test` needs the deployed resources in `test/data/g2p_english` and
is configured only when they exist. It checks:

- Every tokenizer exception in the deployed `tokenizer.json`.
- `test/data/g2p_english_cases/sentences.json`: one reference case per line with
  its POS tags, the 24 feature hashes per token, and the expected US and UK
  Kokoro phonemes. These were recorded from Misaki without eSpeak. The tags are
  passed as one-hot scores, so no model runs.
- The fixed Misaki bugs above, and long affix runs against spaCy's tokens.
- With `ORTX_TEST_ESPEAK_LIBRARY_PATH` set to the eSpeak NG library:
  `espeak_words.json` and `espeak_sentences.json`, recorded from Misaki's
  `EspeakFallback`, plus accent isolation under concurrent calls.

```powershell
cmake --build build --config Release --target g2p_english_test
ctest --test-dir build -C Release -R "^g2p_english_test$" --output-on-failure
```
