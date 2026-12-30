//===- TextContainerTest.cpp ----------------------------------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// This is the text container test file.
//
//===----------------------------------------------------------------------===//

// RUN: buddy-text-container-test 2>&1 | FileCheck %s

#include <buddy/Core/Container.h>
#include <buddy/LLM/TextContainer.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace buddy;

int main() {
  const char *sourceDir = std::getenv("BUDDY_SRC_ROOT");
  std::string testDir =
      std::string(sourceDir ? sourceDir : ".") + "/tests/Interface/core/";

  // The map of string-to-id used in the test cases:
  // buddy: 8937, compiler: 21624, is: 2003, a: 1037, domain: 5884
  // specific: 3563, ":": 1024, "!": 999 ,",":1989
  // 我:1855, 中:1746, 国:1799, 北:1781, 京:1755, 人:1756
  // it:2009, colour:6120, ##less:3238
  //
  // Lit sets BUDDY_SRC_ROOT to the source tree root.
  std::string vocabDir = testDir + "vocab_bert.txt";
  //===--------------------------------------------------------------------===//
  // Test text constructor for pure string.
  //===--------------------------------------------------------------------===//
  std::string pureStr = "buddy compiler is a domain specific compiler";
  Text<size_t, 2> pureStrBertContainer(pureStr);
  pureStrBertContainer.tokenizeBert(vocabDir, 12);
  // CHECK: 101
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[0]);
  // CHECK: 8937
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[1]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[2]);
  // CHECK: 2003
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[3]);
  // CHECK: 1037
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[4]);
  // CHECK: 5884
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[5]);
  // CHECK: 3563
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[6]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[7]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[8]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[9]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[10]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", pureStrBertContainer.getData()[11]);

  //===--------------------------------------------------------------------===//
  // Test text constructor for punctuation.
  //===--------------------------------------------------------------------===//
  std::string puncStr = "buddy compiler: a domain specific compiler!";
  Text<size_t, 2> puncStrBertContainer(puncStr);
  puncStrBertContainer.tokenizeBert(vocabDir, 12);
  // CHECK: 101
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[0]);
  // CHECK: 8937
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[1]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[2]);
  // CHECK: 1024
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[3]);
  // CHECK: 1037
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[4]);
  // CHECK: 5884
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[5]);
  // CHECK: 3563
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[6]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[7]);
  // CHECK: 999
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[8]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[9]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[10]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", puncStrBertContainer.getData()[11]);

  //===--------------------------------------------------------------------===//
  // Test text constructor for corner cases.
  //===--------------------------------------------------------------------===//
  std::string cornerStr = "  buddy compiler : a domain specific compiler!!  ";
  Text<size_t, 2> cornerStrContainer(cornerStr);
  cornerStrContainer.tokenizeBert(vocabDir, 12);
  // CHECK: 101
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[0]);
  // CHECK: 8937
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[1]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[2]);
  // CHECK: 1024
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[3]);
  // CHECK: 1037
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[4]);
  // CHECK: 5884
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[5]);
  // CHECK: 3563
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[6]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[7]);
  // CHECK: 999
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[8]);
  // CHECK: 999
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[9]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[10]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", cornerStrContainer.getData()[11]);

  //===--------------------------------------------------------------------===//
  // Test text constructor for mutibyteschar cases.
  // Specially, the Chinese characters are included.
  // Select Chinese characters for testing.
  //===--------------------------------------------------------------------===//
  std::string chineseStr = "我，中国北京人！";
  Text<size_t, 2> chineseStrBertContainer(chineseStr);
  chineseStrBertContainer.tokenizeBert(vocabDir, 12);
  // CHECK: 101
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[0]);
  // CHECK: 1855
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[1]);
  // CHECK: 1989
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[2]);
  // CHECK: 1746
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[3]);
  // CHECK: 1799
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[4]);
  // CHECK: 1781
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[5]);
  // CHECK: 1755
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[6]);
  // CHECK: 1756
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[7]);
  // CHECK: 1986
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[8]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[9]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[10]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", chineseStrBertContainer.getData()[11]);
  //===--------------------------------------------------------------------===//
  // Test text constructor for lower cases.
  //===--------------------------------------------------------------------===//
  std::string toLowerStr = "BUDDY COMPILER IS A DOMAIN SPECIFIC COMPILER";
  Text<size_t, 2> toLowerStrBertContainer(toLowerStr);
  toLowerStrBertContainer.tokenizeBert(vocabDir, 12, true);
  // CHECK: 101
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[0]);
  // CHECK: 8937
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[1]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[2]);
  // CHECK: 2003
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[3]);
  // CHECK: 1037
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[4]);
  // CHECK: 5884
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[5]);
  // CHECK: 3563
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[6]);
  // CHECK: 21624
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[7]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[8]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[9]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[10]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", toLowerStrBertContainer.getData()[11]);
  //===--------------------------------------------------------------------===//
  // Test text constructor for root and affix process.
  //===--------------------------------------------------------------------===//
  std::string affixStr = "it is colourless";
  Text<size_t, 2> affixStrBertContainer(affixStr);
  affixStrBertContainer.tokenizeBert(vocabDir, 12, false, true);
  // CHECK: 101
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[0]);
  // CHECK: 2009
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[1]);
  // CHECK: 2003
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[2]);
  // CHECK: 6120
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[3]);
  // CHECK: 3238
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[4]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[5]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[6]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[7]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[8]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[9]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[10]);
  // CHECK: 102
  fprintf(stderr, "%ld\n", affixStrBertContainer.getData()[11]);
  // The map of string-to-id used in the test cases:
  // bud: 8619, dy:4518, compiler: 6516, is: 338, a: 263, domain: 5354
  // specific: 2702, ":": 29901, "!": 29991
  //
  // Lit sets BUDDY_SRC_ROOT to the source tree root.
  vocabDir = testDir + "vocab_llama.txt";
  //===--------------------------------------------------------------------===//
  // Test text constructor for pure string using Llama tokenizer.
  //===--------------------------------------------------------------------===//
  std::string pureStrLlama = "buddy compiler is a domain specific compiler";
  Text<size_t, 2> pureStrLlamaContainer(pureStrLlama);
  pureStrLlamaContainer.tokenizeLlama(vocabDir, 12);
  std::string pureStrLlamaResult = pureStrLlamaContainer.revertLlama();
  // CHECK: 1
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[0]);
  // CHECK: 8619
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[1]);
  // CHECK: 4518
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[2]);
  // CHECK: 6516
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[3]);
  // CHECK: 338
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[4]);
  // CHECK: 263
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[5]);
  // CHECK: 5354
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[6]);
  // CHECK: 2702
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[7]);
  // CHECK: 6516
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[8]);
  // CHECK: 2
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[9]);
  // CHECK: 2
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[10]);
  // CHECK: 2
  fprintf(stderr, "%ld\n", pureStrLlamaContainer.getData()[11]);
  // CHECK: buddy compiler is a domain specific compiler
  fprintf(stderr, "%s\n", pureStrLlamaResult.c_str());
  //===--------------------------------------------------------------------===//
  // Test text constructor for punctuation.
  //===--------------------------------------------------------------------===//
  std::string puncStrLlama = "buddy compiler: a domain specific compiler!";
  Text<size_t, 2> puncStrLlamaContainer(puncStrLlama);
  puncStrLlamaContainer.tokenizeLlama(vocabDir, 12);
  std::string puncStrLlamaResult = puncStrLlamaContainer.revertLlama();
  // CHECK: 1
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[0]);
  // CHECK: 8619
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[1]);
  // CHECK: 4518
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[2]);
  // CHECK: 6516
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[3]);
  // CHECK: 29901
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[4]);
  // CHECK: 263
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[5]);
  // CHECK: 5354
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[6]);
  // CHECK: 2702
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[7]);
  // CHECK: 6516
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[8]);
  // CHECK: 29991
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[9]);
  // CHECK: 2
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[10]);
  // CHECK: 2
  fprintf(stderr, "%ld\n", puncStrLlamaContainer.getData()[11]);
  // CHECK: buddy compiler: a domain specific compiler!
  fprintf(stderr, "%s\n", puncStrLlamaResult.c_str());

  //===--------------------------------------------------------------------===//
  // Test the Qwen4 tokenizer.
  //===--------------------------------------------------------------------===//
  // A vocabulary of Qwen4's size (248070 ids) with the tokens of the prompt
  // at their ids (byte-level BPE forms) and the tokens their merges go
  // through; the other ids are empty lines.
  std::vector<std::string> qwen4Vocab(248070);
  // The ASCII bytes but "?", at their ids
  for (char c = '!'; c <= '~'; c++)
    if (c != '?')
      qwen4Vocab[c - '!'] = c;
  // The merges, from left to right. An id is the rank of its merge.
  size_t qwen4Merge = 256;
  for (const char *token :
       {"in", "\xC4\xA0t", "\xC4\xA0i", "\xC4\xA0s", "\xC4\xA0se", "us", "use",
        "\xC4\xA0o", "\xC4\xA0of", "\xC4\xA0h", "\xC4\xA0hi", "\xC4\xA0hig"})
    qwen4Vocab[qwen4Merge++] = token;
  qwen4Merge = 1004;
  for (const char *token :
       {"Hel", "Hell",
        "\xC4\xA0"
        "effo",
        "\xC4\xA0"
        "effor",
        "sy", "sys", "syst", "syste", "Re", "Rea", "Reas", "Reaso", "as", "ass",
        "assi", "assis", "assist", "assista", "assistan",
        // the bytes of 世, then with those of 界
        "\xC3\xA4\xC2\xB8", "\xC3\xA4\xC2\xB8\xC4\xB8",
        "\xC3\xA4\xC2\xB8\xC4\xB8\xC3\xA7",
        "\xC3\xA4\xC2\xB8\xC4\xB8\xC3\xA7\xC4\xB7",
        // "ISC" is merged before "RIS", which is as long
        "IS", "ISC", "RI", "RIS"})
    qwen4Vocab[qwen4Merge++] = token;
  qwen4Vocab[2000] = "qxz";
  qwen4Vocab[2001] = "xz";
  qwen4Vocab[2002] = "-V";
  const std::pair<size_t, const char *> qwen4Tokens[] = {
      {0, "!"},
      {10, "+"},
      {11, ","},
      {13, "."},
      {16, "1"},
      {17, "2"},
      {28, "="},
      {198, "\xC4\x8A"},
      {220, "\xC4\xA0"},
      {286, "ing"},
      {310, "\xC4\xA0to"},
      {369, "\xC4\xA0is"},
      {716, "\xC4\xA0set"},
      {846, "user"},
      {974, "\xC4\xA0off"},
      {1496, "\xC4\xA0high"},
      {4879, "\xC4\xA0"
             "effort"},
      {8678, "system"},
      {9419, "Hello"},
      {24342, "Reason"},
      {74455, "assistant"},
      // 世界 in the byte-level BPE form
      {96748, "\xC3\xA4\xC2\xB8\xC4\xB8\xC3\xA7\xC4\xB7\xC4\xAE"},
      // the bytes of 世界
      {160, "\xC3\xA4"},
      {116, "\xC2\xB8"},
      {244, "\xC4\xB8"},
      {163, "\xC3\xA7"},
      {243, "\xC4\xB7"},
      {234, "\xC4\xAE"},
      {268, "\xC4\xA0"
            "e"},
      {269, "\xC4\xA0"
            "ef"},
      {1000, "He"},
      {1001, "llo"}, // no pair of tokens gives it
      {1002, "\xC4\xA0"
             "eff"},
      {248044, "<|endoftext|>"},
      {248045, "<|im_start|>"},
      {248046, "<|im_end|>"},
      {248068, "<think>"},
      {248069, "</think>"}};
  for (const auto &[id, token] : qwen4Tokens)
    qwen4Vocab[id] = token;
  std::string qwen4VocabPath =
      (std::filesystem::temp_directory_path() /
       ("buddy-qwen4-vocab-" + std::to_string(std::random_device{}()) + ".txt"))
          .string();
  {
    std::ofstream out(qwen4VocabPath);
    for (const std::string &token : qwen4Vocab)
      out << token << "\n";
  }
  // HF's Qwen4 chat template and tokenizer give these ids.
  const std::vector<size_t> qwen4Off = {
      248045, 8678,  198,    24342, 286,    4879,   369,   716,  310,
      974,    13,    248046, 198,   248045, 846,    198,   9419, 11,
      220,    96748, 0,      220,   16,     10,     16,    28,   17,
      248046, 198,   248045, 74455, 198,    248068, 248069};
  std::vector<size_t> qwen4High(qwen4Off.begin(), qwen4Off.end() - 1);
  qwen4High[9] = 1496; // " high"
  auto qwen4Ids = [](Text<size_t, 2> &t) {
    return std::vector<size_t>(t.getData(), t.getData() + t.getTokenCnt());
  };
  auto qwen4Padded = [](Text<size_t, 2> &t, size_t length) {
    for (size_t i = t.getTokenCnt(); i < length; i++)
      if (t.getData()[i] != 248044)
        return false;
    return true;
  };
  Text<size_t, 2> qwen4Container("Hello, 世界! 1+1=2");
  qwen4Container.tokenizeQwen4(qwen4VocabPath, 40, "off");
  // CHECK: qwen4 off as HF: 1 padded: 1
  fprintf(stderr, "qwen4 off as HF: %d padded: %d\n",
          qwen4Ids(qwen4Container) == qwen4Off,
          qwen4Padded(qwen4Container, 40));
  // The decoding gives the text back, special tokens included.
  // CHECK-NEXT: <|im_start|>system
  // CHECK-NEXT: Reasoning effort is set to off.<|im_end|>
  // CHECK-NEXT: <|im_start|>user
  // CHECK-NEXT: Hello, 世界! 1+1=2<|im_end|>
  // CHECK-NEXT: <|im_start|>assistant
  // CHECK-NEXT: <think></think>
  fprintf(stderr, "%s\n", qwen4Container.revertQwen4().c_str());

  // Refused calls leave the container's tokens as they were.
  auto qwen4Refused = [&](const char *effort, size_t length) {
    try {
      qwen4Container.tokenizeQwen4(qwen4VocabPath, length, effort);
      fprintf(stderr, "qwen4 %s %zu: accepted\n", effort, length);
    } catch (const std::exception &e) {
      bool kept = qwen4Ids(qwen4Container) == qwen4Off &&
                  qwen4Container.getSizes()[1] == 40;
      fprintf(stderr, "qwen4 %s %zu: refused, tokens kept: %d\n", effort,
              length, kept);
      fprintf(stderr, "  %s\n", e.what());
    }
  };
  // CHECK-NEXT: qwen4 medium 40: refused, tokens kept: 1
  // CHECK-NEXT: Qwen4 reasoning effort must be off, low, high or xhigh
  qwen4Refused("medium", 40);
  // CHECK-NEXT: qwen4 off 20: refused, tokens kept: 1
  // CHECK-NEXT: Qwen4 prompt of 34 tokens exceeds 20
  qwen4Refused("off", 20);

  // A second call on the same container (the vocabulary loaded again).
  qwen4Container.tokenizeQwen4(qwen4VocabPath, 36, "high");
  // CHECK-NEXT: qwen4 high as HF: 1 padded: 1
  fprintf(stderr, "qwen4 high as HF: %d padded: %d\n",
          qwen4Ids(qwen4Container) == qwen4High,
          qwen4Padded(qwen4Container, 36));

  // A system prompt is its own turn between the reasoning effort turn and
  // the user turn; an empty one adds no turn (qwen4Off above).
  std::vector<size_t> qwen4SystemExpected(qwen4Off.begin(),
                                          qwen4Off.begin() + 13);
  qwen4SystemExpected.insert(qwen4SystemExpected.end(), {248045, 8678, 198});
  qwen4SystemExpected.insert(qwen4SystemExpected.end(), qwen4Off.begin() + 16,
                             qwen4Off.begin() + 27);
  qwen4SystemExpected.insert(qwen4SystemExpected.end(), {248046, 198});
  qwen4SystemExpected.insert(qwen4SystemExpected.end(), qwen4Off.begin() + 13,
                             qwen4Off.end());
  qwen4Container.tokenizeQwen4(qwen4VocabPath, 56, "off", "Hello, 世界! 1+1=2");
  // CHECK-NEXT: qwen4 system turn: 1 padded: 1
  fprintf(stderr, "qwen4 system turn: %d padded: %d\n",
          qwen4Ids(qwen4Container) == qwen4SystemExpected,
          qwen4Padded(qwen4Container, 56));
  // CHECK-NEXT: <|im_start|>system
  // CHECK-NEXT: Reasoning effort is set to off.<|im_end|>
  // CHECK-NEXT: <|im_start|>system
  // CHECK-NEXT: Hello, 世界! 1+1=2<|im_end|>
  // CHECK-NEXT: <|im_start|>user
  // CHECK-NEXT: Hello, 世界! 1+1=2<|im_end|>
  // CHECK-NEXT: <|im_start|>assistant
  // CHECK-NEXT: <think></think>
  fprintf(stderr, "%s\n", qwen4Container.revertQwen4().c_str());

  // A refused call with another vocabulary keeps the earlier one: the
  // earlier tokens still decode.
  std::string qwen4Before = qwen4Container.revertQwen4();
  std::string qwen4EmptyPath = qwen4VocabPath + ".empty";
  std::ofstream(qwen4EmptyPath).close();
  try {
    qwen4Container.tokenizeQwen4(qwen4EmptyPath, 36, "high");
  } catch (const std::runtime_error &) {
    // CHECK-NEXT: qwen4 other vocabulary: refused, decodes as before: 1
    fprintf(stderr, "qwen4 other vocabulary: refused, decodes as before: %d\n",
            qwen4Container.revertQwen4() == qwen4Before &&
                !qwen4Before.empty());
  }
  std::filesystem::remove(qwen4EmptyPath);

  // A first call refused: no tokens.
  Text<size_t, 2> qwen4First("Hello, 世界! 1+1=2");
  try {
    qwen4First.tokenizeQwen4(qwen4VocabPath, 20, "off");
  } catch (const std::length_error &) {
    // CHECK-NEXT: qwen4 first call refused: tokens 0
    fprintf(stderr, "qwen4 first call refused: tokens %zu\n",
            qwen4First.getTokenCnt());
  }

  // The merges are applied in the order of their ranks, not for the longest
  // tokens: R + ISC, not RIS + C. "qxz" is merged from "q" and "xz", a token
  // with a later id than its own. "llo" has no merge: only a whole word is it.
  // CHECK-NEXT: qwen4 merges of RISC: R ISC
  // CHECK-NEXT: qwen4 merges of aqxz: a qxz
  // CHECK-NEXT: qwen4 merges of llo: llo
  // CHECK-NEXT: qwen4 merges of allo: a l l o
  for (const char *text : {"RISC", "aqxz", "llo", "allo"}) {
    Text<size_t, 2> qwen4Merges(text);
    qwen4Merges.tokenizeQwen4(qwen4VocabPath, 40, "off");
    fprintf(stderr, "qwen4 merges of %s:", text);
    for (size_t i = 16; qwen4Merges.getData()[i] != 248046; i++)
      fprintf(stderr, " %s", qwen4Vocab[qwen4Merges.getData()[i]].c_str());
    fprintf(stderr, "\n");
  }

  Text<size_t, 2> qwen4SystemMerges("Hello");
  qwen4SystemMerges.tokenizeQwen4(qwen4VocabPath, 48, "off", "RISC-V");
  // CHECK-NEXT: qwen4 system merges of RISC-V: R ISC -V
  fprintf(stderr, "qwen4 system merges of RISC-V:");
  for (size_t i = 16; qwen4SystemMerges.getData()[i] != 248046; i++)
    fprintf(stderr, " %s", qwen4Vocab[qwen4SystemMerges.getData()[i]].c_str());
  fprintf(stderr, "\n");

  // Text the vocabulary cannot encode ("?" has no token here) is refused,
  // not dropped.
  Text<size_t, 2> qwen4Unknown("Hello?Hello");
  try {
    qwen4Unknown.tokenizeQwen4(qwen4VocabPath, 40, "off");
    fprintf(stderr, "qwen4 unknown: accepted\n");
  } catch (const std::runtime_error &e) {
    // CHECK-NEXT: qwen4 unknown: byte-level BPE: the vocabulary has no token
    fprintf(stderr, "qwen4 unknown: %s\n", e.what());
  }
  std::filesystem::remove(qwen4VocabPath);
}
