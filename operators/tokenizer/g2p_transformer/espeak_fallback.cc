// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Phoneme conversion follows Misaki's Apache-2.0 EspeakFallback.

#include "espeak_fallback.h"

#include <mutex>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

namespace ort_extensions::english_g2p {
namespace {

std::mutex& EspeakMutex() {
  static std::mutex mutex;
  return mutex;
}

std::filesystem::path CanonicalPath(const std::filesystem::path& path) {
  std::error_code error;
  auto resolved = std::filesystem::canonical(path, error);
  if (error) throw std::ios_base::failure("English G2P: cannot resolve " + path.u8string() + ": " + error.message());
  return resolved;
}

void CloseLibrary(void* library) {
#ifdef _WIN32
  FreeLibrary(static_cast<HMODULE>(library));
#else
  dlclose(library);
#endif
}

void* OpenLibrary(const std::filesystem::path& path) {
#ifdef _WIN32
  auto* library =
      LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!library)
    throw std::runtime_error("English G2P: cannot load eSpeak library, Windows error " +
                             std::to_string(GetLastError()));
#else
  auto* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!library) throw std::runtime_error(std::string("English G2P: cannot load eSpeak library: ") + dlerror());
#endif
  return library;
}

template <typename Function>
Function LoadFunction(void* library, const char* name) {
#ifdef _WIN32
  auto address = GetProcAddress(static_cast<HMODULE>(library), name);
#else
  auto address = dlsym(library, name);
#endif
  if (!address) throw std::runtime_error(std::string("English G2P: missing eSpeak function ") + name);
  return reinterpret_cast<Function>(address);
}

constexpr View Punctuation = U";:,.!?\u00a1\u00bf\u2014\u2026\"\u00ab\u00bb\u201c\u201d(){}[]";

}  // namespace

struct EspeakFallback::Library {
  struct Voice {
    const char* name = nullptr;
    const char* languages = nullptr;
    const char* identifier = nullptr;
    unsigned char gender = 0, age = 0, variant = 0, reserved = 0;
    int score = 0;
    void* spare = nullptr;
  };
  using Initialize = int (*)(int, int, const char*, int);
  using SetVoice = int (*)(Voice*);
  using Phonemize = const char* (*)(const void**, int, int);
  using Info = const char* (*)(const char**);
  using Terminate = int (*)();

  Library(const std::filesystem::path& path, std::filesystem::path data, std::string version_string)
      : data_directory(std::move(data)), expected_version(std::move(version_string)) {
    handle.reset(OpenLibrary(path));
    set_voice = LoadFunction<SetVoice>(handle.get(), "espeak_SetVoiceByProperties");
    phonemize = LoadFunction<Phonemize>(handle.get(), "espeak_TextToPhonemes");
    auto info = LoadFunction<Info>(handle.get(), "espeak_Info");
    terminate = LoadFunction<Terminate>(handle.get(), "espeak_Terminate");
    auto initialize = LoadFunction<Initialize>(handle.get(), "espeak_Initialize");
    // Synchronous mode avoids audio playback; DONT_EXIT keeps missing data an error.
    if (initialize(2, 0, data_directory.u8string().c_str(), 0x8000) <= 0)
      throw std::runtime_error("English G2P: eSpeak initialization failed");
    initialized = true;
    const auto* version = info(nullptr);
    if (!version || expected_version != version) {
      terminate();
      initialized = false;
      throw std::invalid_argument("English G2P: eSpeak library version differs from the prepared resources");
    }
  }

  ~Library() {
    if (initialized) terminate();
  }

  int SelectVoice(bool british) const {
    Voice voice;
    voice.languages = british ? "en-gb" : "en-us";
    return set_voice(&voice);
  }

  Text Run(View input) const {
    if (input.empty()) return {};
    const auto bytes = G2PUtils::ToUtf8(input);
    if (bytes.find('\0') != std::string::npos)
      throw std::invalid_argument("English G2P: eSpeak input contains a null character");
    const void* position = bytes.c_str();
    Text result;
    while (position) {
      const auto* previous = position;
      // Match phonemizer's IPA mode with U+0361 ties, converted to '^' below.
      const auto* value = phonemize(&position, 1, 0x82 | (0x361 << 8));
      if (position == previous) throw std::runtime_error("English G2P: eSpeak did not advance its input");
      if (value && *value) {
        if (!result.empty()) result += U' ';
        result += G2PUtils::FromUtf8(value);
      }
    }
    return result;
  }

  std::unique_ptr<void, decltype(&CloseLibrary)> handle{nullptr, &CloseLibrary};
  std::filesystem::path data_directory;
  std::string expected_version;
  SetVoice set_voice = nullptr;
  Phonemize phonemize = nullptr;
  Terminate terminate = nullptr;
  bool initialized = false;
};

struct EspeakFallback::Runtime {
  std::filesystem::path path;
  std::shared_ptr<Library> library;
};

EspeakFallback::Runtime*& EspeakFallback::ActiveRuntime() {
  // No static destructor: unloading native code during Windows DLL detach is unsafe.
  static Runtime* runtime = nullptr;
  return runtime;
}

void EspeakFallback::Shutdown() {
  std::lock_guard<std::mutex> lock(EspeakMutex());
  auto*& runtime = ActiveRuntime();
  delete runtime;
  runtime = nullptr;
}

EspeakFallback::EspeakFallback(const std::filesystem::path& directory, const std::filesystem::path& library,
                               bool british, std::string version, const Unicode& unicode)
    : british_(british), version_(std::move(version)), unicode_(unicode) {
  if (!library.is_absolute())
    throw std::invalid_argument("English G2P: eSpeak fallback requires an absolute library path from the runtime");
  const auto key = CanonicalPath(library);
  const auto config = G2PUtils::LoadJson(directory / "espeak.json");
  const auto root = CanonicalPath(directory);
  const auto data_path = std::filesystem::u8path(config.at("data").get<std::string>());
  if (data_path.empty() || data_path.has_root_path())
    throw std::invalid_argument("English G2P: eSpeak data must be relative to the resource directory");
  const auto data = CanonicalPath(root / data_path);
  const auto relative = data.lexically_relative(root);
  if (relative.empty() || *relative.begin() == "..")
    throw std::invalid_argument("English G2P: eSpeak data must stay inside the resource directory");
  const auto version_string = config.at("version").get<std::string>();
  // eSpeak has process-global state; serialize loading, voice selection, and teardown.
  std::lock_guard<std::mutex> lock(EspeakMutex());
  auto*& runtime = ActiveRuntime();
  std::unique_ptr<Runtime> pending;
  if (!runtime)
    pending = std::make_unique<Runtime>(Runtime{key, std::make_shared<Library>(key, data, version_string)});
  else if (runtime->path != key || runtime->library->data_directory != data ||
           runtime->library->expected_version != version_string)
    throw std::invalid_argument("English G2P: conflicting eSpeak library or data for the active runtime");
  const auto& engine = (pending ? pending.get() : runtime)->library;
  if (engine->SelectVoice(british_) != 0)
    throw std::runtime_error("English G2P: eSpeak English voice is unavailable");
  library_ = engine;
  if (pending) runtime = pending.release();
}

Text EspeakFallback::Pronounce(View word) const {
  Text phones;
  {
    std::lock_guard<std::mutex> lock(EspeakMutex());
    const auto engine = library_.lock();
    if (!engine) throw std::runtime_error("English G2P: eSpeak runtime has been shut down");
    if (engine->SelectVoice(british_) != 0)
      throw std::runtime_error("English G2P: cannot select the eSpeak English voice");
    size_t start = 0;
    for (size_t i = 0; i < word.size();) {
      if (!G2PUtils::Has(Punctuation, word[i])) {
        ++i;
        continue;
      }
      size_t left = i;
      while (left > start && unicode_.Space(word[left - 1])) --left;
      while (i < word.size() && (G2PUtils::Has(Punctuation, word[i]) || unicode_.Space(word[i]))) ++i;
      phones += unicode_.Trim(engine->Run(word.substr(start, left - start)));
      phones += word.substr(left, i - left);
      start = i;
    }
    phones += unicode_.Trim(engine->Run(word.substr(start)));
  }
  phones = unicode_.Trim(phones);
  phones = G2PUtils::Replace(G2PUtils::Replace(phones, U"\n", U" "), U"  ", U" ");
  phones = G2PUtils::Replace(phones, U"\u0361", U"^");
  static const auto mappings = [] {
    std::vector<std::pair<Text, Text>> ordered{{U"\u0294\u02ccn\u0329", U"\u0294n"},
                                               {U"\u0294n\u0329", U"\u0294n"},
                                               {U"a^\u026a", U"I"},
                                               {U"a^\u028a", U"W"},
                                               {U"d^\u0292", U"\u02a4"},
                                               {U"e^\u026a", U"A"},
                                               {U"e", U"A"},
                                               {U"t^\u0283", U"\u02a7"},
                                               {U"\u0254^\u026a", U"Y"},
                                               {U"\u0259^l", U"\u1d4al"},
                                               {U"\u02b2o", U"jo"},
                                               {U"\u02b2\u0259", U"j\u0259"},
                                               {U"\u02b2", U""},
                                               {U"\u025a", U"\u0259\u0279"},
                                               {U"r", U"\u0279"},
                                               {U"x", U"k"},
                                               {U"\u00e7", U"k"},
                                               {U"\u0250", U"\u0259"},
                                               {U"\u026c", U"l"},
                                               {U"\u0303", U""}};
    // Python's stable length sort preserves the original replacement order for ties.
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return ordered;
  }();
  for (const auto& mapping : mappings) phones = G2PUtils::Replace(std::move(phones), mapping.first, mapping.second);
  Text syllables;
  for (auto c : phones) {
    if (c == U'\u0329' && !syllables.empty() && !unicode_.Space(syllables.back())) {
      const auto previous = syllables.back();
      syllables.back() = U'\u1d4a';
      syllables += previous;
    } else if (c != U'\u0329')
      syllables += c;
  }
  phones = std::move(syllables);
  if (british_) {
    phones = G2PUtils::Replace(std::move(phones), U"e^\u0259", U"\u025b\u02d0");
    phones = G2PUtils::Replace(std::move(phones), U"i\u0259", U"\u026a\u0259");
    phones = G2PUtils::Replace(std::move(phones), U"\u0259^\u028a", U"Q");
  } else {
    phones = G2PUtils::Replace(std::move(phones), U"o^\u028a", U"O");
    phones = G2PUtils::Replace(std::move(phones), U"\u025c\u02d0\u0279", U"\u025c\u0279");
    phones = G2PUtils::Replace(std::move(phones), U"\u025c\u02d0", U"\u025c\u0279");
    phones = G2PUtils::Replace(std::move(phones), U"\u026a\u0259", U"i\u0259");
    phones = G2PUtils::Replace(std::move(phones), U"\u02d0", U"");
  }
  phones = G2PUtils::Replace(std::move(phones), U"o", U"\u0254");
  if (version_ != "2.0") {
    phones = G2PUtils::Replace(std::move(phones), U"\u027e", U"T");
    phones = G2PUtils::Replace(std::move(phones), U"\u0294", U"t");
  }
  return G2PUtils::Replace(std::move(phones), U"^", U"");
}

}  // namespace ort_extensions::english_g2p
