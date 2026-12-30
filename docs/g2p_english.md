# G2P tokenizer

`G2PTokenizer` converts English text (`en-US` or `en-GB`) into Kokoro input IDs.
It is specific to Kokoro, not a general text-to-speech front end: the IDs, the
vocabulary, and the length limit come from the Kokoro checkpoint's
`config.json`. It is a C++ port of [Misaki](https://github.com/hexgrad/misaki) at
`e820629b96334db28227df37f280e4836d46fadb`, configured the way Kokoro uses it.
Misaki's spaCy POS tagger is a small neural network. Extensions does not run
models, so the host passes `Init` a function that runs `tagger.onnx`, and
`Compute` calls it:

```text
Compute: text -> spaCy tokens and tagger features -> host runs tagger.onnx -> tags -> phonemes -> input IDs
```

Extensions does not create an ORT session, download files, or need Python.

## Building

G2P is on by default; configure with `-DOCOS_ENABLE_G2P=OFF` to leave it out.
Presets and selected-operator builds start with every operator off, so they
include G2P only if they turn it on, as the `ort_genai` preset does. G2P adds
PCRE2 10.50 and utf8proc 2.8.0. utf8proc's normalization data and the resources
are Unicode 15.0.0. PCRE2's tables are Unicode 17.0; for the properties the
patterns use, they differ only in characters assigned after Unicode 15.0 and in
U+0295 (ʕ), which is no longer a lowercase letter. Text with those characters
follows Unicode 17 by design, so it can tokenize differently from spaCy on
Python 3.12: a URL whose scheme contains U+2EBF0 (CJK Extension I) stays one
token here, while spaCy splits it.

Like the other tokenizers, G2P requires C++ exceptions. When Extensions is built
inside an ONNX Runtime build with exceptions disabled, enabling G2P turns
exceptions on for Extensions, as the other tokenizers do. Invalid input (bad
UTF-8, text over spaCy's limit or the work budget below, invalid POS scores, too
many phoneme IDs) is returned as an `OrtxStatus` without throwing. Exceptions are
used only for corrupt resources and internal failures, and the public methods
convert them, and anything the tagger throws, to `OrtxStatus`.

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
- More than 510 mapped IDs (Kokoro's `plbert.max_position_embeddings` minus
  the two pad IDs) is an error; there is no chunking or truncation.
- Each word is normalized and looked up in the dictionaries. Text joined
  without spaces, such as `state-of-the-art` or a URL, is pronounced by trying
  runs of its pieces, longest first, so the work grows with the cube of the
  piece count. Each request may pass the dictionaries 64 code points per code
  point of text, and at least 1,048,576, counting every word and run looked up
  after Unicode normalization (which can make text up to 18 times longer). Past
  that, `Compute` fails with `kOrtxErrorOutOfRange` instead of stalling.
  Ordinary sentences use a few hundred to a few thousand, and a 233-character
  URL about 480,000.
- A `#flags#` number annotation keeps only the letters that change how the
  number is read: `&`, `a`, and `n`.

## Kokoro behavior

The phonemes match Kokoro's `KPipeline` with Misaki's default version,
`[word](/phonemes/)` annotation preprocessing, and `unk=''`. The vocabulary
lookup maps each code point, skips symbols missing from the vocabulary, and adds
ID `0` at both ends.

Words that neither the dictionaries nor the rules resolve are dropped: they
produce no phonemes and no IDs. If nothing in the text resolves, `Compute`
returns only the pad IDs `{0, 0}`, and Kokoro produces no audio. Misaki can fall
back to eSpeak for such words; that fallback is not implemented yet and will be
added later. Kokoro behaves the same way when eSpeak is not installed.

### Reading numbers

Number words come from the rules below, written for this port.

- 0–19 have their own names. Tens join units with a hyphen ("forty-two"), and
  hundreds join the rest with "and" ("three hundred and five").
- Larger numbers are split into groups of three digits, counting from the
  right, and each nonzero group is read with its scale name: thousand, then
  names built from Latin number prefixes. Million through nonillion have their
  own prefixes; decillion through novemnonagintillion join a units prefix to a
  tens root; centillion is 10^303. Groups are joined with ", ", except that a
  final group below 100 is joined with "and" ("one million and five"). Numbers
  of 10^306 and above are read digit by digit.
- An ordinal changes the cardinal's last word. First, second, third, fifth,
  eighth, ninth, and twelfth are irregular; a final "y" becomes "ieth"; other
  words add "th".
- A four-digit year is read as a cardinal when its century is 0, or when the
  century ends in 0 and the last two digits are below 10 (2000–2009). Otherwise
  it is the century followed by "hundred" (1900), "oh-" and a digit (1905), or
  the last two digits (1984).

### Differences from Misaki

These Misaki bugs are fixed rather than reproduced:

- An annotation applies to its own word. Misaki shifts it one token left for
  each preceding whitespace token, so in `Say  hello [world](/…/)` it replaces
  "hello". When one spaCy token spans two annotated words, it keeps the first
  annotation, as in Misaki, but Misaki also moves the second annotation onto
  the next word: in `[foo](/x/)[bar](/y/) cat`, it replaces "cat" with `y`.
- A stress annotation must be exactly an integer or `±0.5`. Misaki also accepts
  a trailing newline. Integers beyond ±10 behave like ±10.
- Integers past num2words' range (about 306 digits) are read digit by digit
  instead of failing.
- Decimals are read from their written digits. Misaki converts them to `float`
  and drops digits beyond double precision.
- All-zero cents (`$5.000`) are read as currency. Misaki compares the characters
  with the integer `0`, so it never matches.

Tokenization matches spaCy, but a run of punctuation is linear rather than
quadratic: spaCy rescans the whole span for every suffix it strips. Likewise,
link parsing, annotation alignment, and folding annotated spans are linear here
and quadratic in Misaki.

## Resources

The linguistic resources ship with the model, not with Extensions:
`manifest.json`, `unicode.json`, `tokenizer.json` (spaCy tokenizer rules, norms,
labels, and hash settings), and the accent's `*.gold.json` and `*.silver.json`
dictionaries. Older bundles also contain `numbers.json`, which is no longer
read. `Init` rejects a manifest that does not match the pinned spaCy 3.8.5,
`en_core_web_sm` 3.8.0, Unicode, and Misaki versions. The matching
`tagger.onnx` is loaded only by the host.

spaCy's prefix, suffix, infix, and URL patterns are compiled into Extensions
([spacy_patterns.h](../operators/tokenizer/g2p_tokenizer/spacy_patterns.h),
about 21 KB), so a model package cannot change them; `tokenizer.json`'s
`prefix`, `suffix`, `infix`, and `url` keys are ignored. PCRE2 limits each match
attempt to 10,000 + 16 × (searched bytes) steps and 4 MiB of heap, over 5× what
these patterns need, and a search past either limit fails the request with
`kOrtxErrorOutOfRange`. PCRE2 applies the step limit at each start position, so
it bounds backtracking rather than a whole search; the patterns keep searches
linear (prefix and URL patterns are anchored, and suffix searches use a fixed
window).

## Components

- `shared/api/g2p_tokenizer.*`: public wrapper and the `POSTagger` function type.
- `shared/api/g2p_vocab_lookup.*`: Kokoro vocabulary lookup (`ToVocabInputIds`).
- `operators/tokenizer/g2p_tokenizer/`:
  - `g2p_transformer.*`: the `G2PTransformer` interface (`Phonemize`) and
    `CreateG2PTransformer`, which picks the language for a locale.
  - `g2p_transformer_english.cc`: the English pipeline, in Misaki's order.
  - `pos_tokenizer.*`: spaCy tokenization, tagger features, and tags.
  - `spacy_patterns.h`: spaCy's tokenizer patterns.
  - `pronunciation.*`: dictionaries, numbers, and stress.
  - `g2p_utils.*`: UTF-8, Python string semantics, regexes, and JSON loading.

## Tests

`ocos_test` covers the vocabulary lookup, the missing-tagger check, and status
conversion of exceptions, and runs in CI without resources.

`g2p_english_test` needs the deployed resources in `test/data/g2p_english` and
is configured only when they exist. It checks:

- Every tokenizer exception in the deployed `tokenizer.json`.
- `test/data/g2p_english_cases/sentences.json`: one reference case per line with
  its POS tags, the 24 feature hashes per token, and the expected US and UK
  Kokoro phonemes. These were recorded from Misaki without eSpeak. A test tagger
  checks the features and returns one-hot scores for the recorded tags, so no
  model runs.
- The fixed Misaki bugs above, and long affix runs against spaCy's tokens.
- Two annotations on one spaCy token; long compounds, annotations, flags, and
  links that used to take superlinear time; and a URL with a character added
  after Unicode 15.0.

```powershell
cmake --build build --config Release --target g2p_english_test
ctest --test-dir build -C Release -R "^g2p_english_test$" --output-on-failure
```
