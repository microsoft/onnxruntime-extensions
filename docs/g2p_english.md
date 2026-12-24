# G2P tokenizer

`G2PTokenizer` converts English text (`en-US` or `en-GB`) into Kokoro input IDs.
It is a C++ port of [Misaki](https://github.com/hexgrad/misaki) at
`e820629b96334db28227df37f280e4836d46fadb`, configured the way Kokoro uses it.
Misaki's spaCy POS tagger is a small neural network. Extensions does not run
models, so the host passes `Init` a function that runs `tagger.onnx`, and
`Compute` calls it:

```text
Compute: text -> spaCy tokens and tagger features -> host runs tagger.onnx -> tags -> phonemes -> input IDs
```

Extensions does not create an ORT session, download files, or need Python.

## Building

Configure with `-DOCOS_ENABLE_G2P=ON`. It is off by default and on in the
`ort_genai` preset. It adds PCRE2 10.44 and utf8proc 2.8.0; both must provide
Unicode 15.0.0.

Like the other tokenizers, G2P requires C++ exceptions. When Extensions is built
inside an ONNX Runtime build with exceptions disabled, enabling G2P turns
exceptions on for Extensions, as the other tokenizers do. Invalid input (bad
UTF-8, text over spaCy's limit, invalid POS scores, too many phoneme IDs) is
returned as an `OrtxStatus` without throwing. Exceptions are used only for
corrupt resources and internal failures, and the public methods convert them to
`OrtxStatus`.

## Usage

Include [g2p_tokenizer.h](../shared/api/g2p_tokenizer.h). `model_config` is the
Kokoro checkpoint's `config.json`, which supplies `vocab`, `n_token`, and
`plbert.max_position_embeddings`.

```cpp
auto pos_tagger = [&](const ortc::Tensor<int64_t>& features, ortc::Tensor<float>& scores) -> OrtxStatus {
  // Run tagger.onnx on features (int64[N, 6, 4]), allocate scores with its output's shape (float32[N, 50]),
  // and copy the output in.
  return {};
};

ort_extensions::G2PTokenizer tokenizer;
auto status = tokenizer.Init("en-US", resource_directory, model_config_path, pos_tagger);

ortc::Tensor<int64_t> input_ids(&ort_extensions::CppAllocator::Instance());
status = tokenizer.Compute("The apple and the banana.", input_ids);  // int64[1, M + 2]
```

- English requires the tagger; `Init` without one fails with
  `kOrtxErrorInvalidArgument`. A failed `Init` keeps the previous
  initialization.
- `Compute` calls the tagger once per request, possibly from several threads at
  once, so it must be thread-safe and outlive the tokenizer. An error the tagger
  returns or throws is returned from `Compute`. `Init` must not run concurrently
  with `Compute`.
- The output tensor must be unallocated. On failure, discard it.
- Empty text skips the tagger; the IDs are `{0, 0}`.
- More than 510 mapped IDs is an error; there is no chunking or truncation.

## Kokoro behavior

The phonemes match Kokoro's `KPipeline` with Misaki's default version,
`[word](/phonemes/)` annotation preprocessing, and `unk=''`. The vocabulary
lookup maps each code point, skips symbols missing from the vocabulary, and adds
ID `0` at both ends.

There is no eSpeak fallback: words that neither the dictionaries nor the rules
resolve produce no phonemes. Kokoro behaves the same way when eSpeak is not
installed.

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

## Resources

The linguistic resources ship with the model, not with Extensions:
`manifest.json`, `unicode.json`, `tokenizer.json` (spaCy tokenizer rules, norms,
labels, and hash settings), `numbers.json`, and the accent's `*.gold.json` and
`*.silver.json` dictionaries. `Init` rejects a manifest that does not match the
pinned spaCy 3.8.5, `en_core_web_sm` 3.8.0, Unicode, and Misaki versions. The
matching `tagger.onnx` is loaded only by the host.

The tokenizer regexes come from `tokenizer.json`. Each search is limited to
10,000 + 16 × (searched bytes) match steps and 4 MiB of heap, over 5× what the
pinned patterns need. A pattern that exceeds either limit fails the request with
`kOrtxErrorOutOfRange` instead of running for minutes.

## Components

- `shared/api/g2p_tokenizer.*`: public wrapper and the `POSTagger` function type.
- `shared/api/g2p_vocab_lookup.*`: Kokoro vocabulary lookup (`ToVocabInputIds`).
- `operators/tokenizer/g2p_transformer/`:
  - `g2p_transformer.*`: the `G2PTransformer` interface (`Phonemize`) and
    `CreateG2PTransformer`, which picks the language for a locale.
  - `g2p_transformer_english.cc`: the English pipeline, in Misaki's order.
  - `pos_tokenizer.*`: spaCy tokenization, tagger features, and tags.
  - `pronunciation.*`: dictionaries, numbers, and stress.
  - `g2p_utils.*`: UTF-8, Python string semantics, regexes, and JSON loading.

## Tests

`ocos_test` covers the vocabulary lookup and the missing-tagger check, and runs
in CI without resources.

`g2p_english_test` needs the deployed resources in `test/data/g2p_english` and
is configured only when they exist. It checks:

- Every tokenizer exception in the deployed `tokenizer.json`.
- `test/data/g2p_english_cases/sentences.json`: one reference case per line with
  its POS tags, the 24 feature hashes per token, and the expected US and UK
  Kokoro phonemes. These were recorded from Misaki without eSpeak. A test tagger
  checks the features and returns one-hot scores for the recorded tags, so no
  model runs.
- The fixed Misaki bugs above, and long affix runs against spaCy's tokens.

```powershell
cmake --build build --config Release --target g2p_english_test
ctest --test-dir build -C Release -R "^g2p_english_test$" --output-on-failure
```
