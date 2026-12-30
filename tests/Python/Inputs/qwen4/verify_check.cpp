// Compare verification and ordinary decode through the Qwen4-MoE session.
#include "buddy/runtime/models/ModelSession.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using buddy::runtime::ModelSession;

namespace {

struct Reference {
  std::vector<int> tokens;
  std::vector<float> logits;
  std::vector<std::vector<float>> states;
};

void compare(const float *a, const float *b, size_t n,
             const std::string &where) {
  if (std::memcmp(a, b, n * sizeof(float)) == 0)
    return;
  for (size_t i = 0; i < n; ++i) {
    if (std::memcmp(a + i, b + i, sizeof(float)) == 0)
      continue;
    uint32_t lhs, rhs;
    std::memcpy(&lhs, a + i, sizeof(lhs));
    std::memcpy(&rhs, b + i, sizeof(rhs));
    std::cerr << where << " first different element " << i << " (0x" << std::hex
              << lhs << " != 0x" << rhs << std::dec << ")\n";
    throw std::runtime_error("bitwise comparison failed");
  }
}

size_t stateSize(int index) {
  const auto &shape = ModelSession::stateShapes[index];
  return (size_t)shape[0] * shape[1] * shape[2] * shape[3];
}

void compareStates(const std::string &phase, const ModelSession &session,
                   const Reference &ref) {
  for (int i = 0; i < BUDDY_QWEN4_MOE_NUM_STATES; ++i) {
    std::string state = phase + " state " + std::to_string(i);
    const float *a = session.stateData(i);
    const float *b = ref.states[i].data();
    if (ModelSession::stateIsKV[i]) {
      const auto &shape = ModelSession::stateShapes[i];
      const size_t headSize = (size_t)shape[2] * shape[3];
      const size_t committed = (size_t)session.position() * shape[3];
      for (intptr_t h = 0; h < shape[0] * shape[1]; ++h)
        compare(a + h * headSize, b + h * headSize, committed,
                state + " head " + std::to_string(h));
    } else {
      compare(a, b, stateSize(i), state);
    }
  }
}

void prefill(ModelSession &session, const std::vector<int> &ids) {
  buddy::Text<size_t, 2> prompt;
  for (int token : ids)
    prompt.appendTokenIdx(token);
  session.prefill(prompt);
}

Reference reference(ModelSession &session, const std::vector<int> &ids,
                    int steps) {
  prefill(session, ids);
  Reference ref;
  const int vocab = session.vocabSize();
  ref.logits.reserve((size_t)steps * vocab);
  for (int i = 0; i < steps; ++i) {
    const float *logits = session.logitsData();
    const int token = std::max_element(logits, logits + vocab) - logits;
    ref.tokens.push_back(token);
    session.decode(token);
    logits = session.logitsData();
    ref.logits.insert(ref.logits.end(), logits, logits + vocab);
  }
  for (int i = 0; i < BUDDY_QWEN4_MOE_NUM_STATES; ++i) {
    const float *data = session.stateData(i);
    ref.states.emplace_back(data, data + stateSize(i));
  }
  return ref;
}

template <typename F> void requireRejected(F fn) {
  try {
    fn();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("invalid session operation accepted");
}

void replay(ModelSession &session, const std::vector<int> &ids,
            const Reference &ref, unsigned seed, bool mixed) {
  prefill(session, ids);
  const int vocab = session.vocabSize();
  const int width = session.maxDrafts() + 1;
  const int steps = ref.tokens.size();
  const std::string phase = mixed ? "mixed" : "verify";
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> accepted(1, width);
  int verified = 0, boundary = 0, round = 0;
  for (int i = 0; i < steps; ++round) {
    const std::string where = phase + " round " + std::to_string(round) +
                              " position " + std::to_string(session.position());
    if (i + width > steps || (mixed && (rng() & 1))) {
      session.decode(ref.tokens[i]);
      compare(session.logitsData(), ref.logits.data() + (size_t)i * vocab,
              vocab, where + " decode logits");
      ++i;
      continue;
    }

    const int rows = accepted(rng);
    std::vector<int> candidates(ref.tokens.begin() + i,
                                ref.tokens.begin() + i + width);
    if (rows < width)
      candidates[rows] = (candidates[rows] + 1) % vocab;
    const int position = session.position();
    session.verify(candidates);
    if (position != session.position())
      throw std::runtime_error(where + " verify advanced position");
    for (int r = 0; r < rows; ++r)
      compare(session.verifyLogits(r),
              ref.logits.data() + (size_t)(i + r) * vocab, vocab,
              where + " verify logits row " + std::to_string(r));
    if (!verified) {
      requireRejected([&] { session.verify(candidates); });
      requireRejected([&] { session.decode(candidates.front()); });
      requireRejected([&] { session.commit(0); });
    }
    session.commit(rows);
    if (session.position() != position + rows)
      throw std::runtime_error(where + " commit advanced by the wrong prefix");
    compare(session.logitsData(), session.verifyLogits(rows - 1), vocab,
            where + " committed logits");
    if (position + width == BUDDY_QWEN4_MOE_MAX_TOKEN_LEN)
      ++boundary;
    ++verified;
    i += rows;
  }
  compareStates(phase, session, ref);
  std::cout << phase << " identical (rounds=" << round
            << ", verify_calls=" << verified << ", boundary=" << boundary
            << ")\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 8) {
    std::cerr << "usage: verify_check MODEL_SO F32 INT4 NGRAM IDS.txt STEPS "
                 "SEED\n";
    return 2;
  }
  try {
    ModelSession::Config config;
    config.modelSoPath = argv[1];
    auto session = ModelSession::create(config);
    session->loadWeights({argv[2], argv[3], argv[4]});
    int steps = std::stoi(argv[6]);
    unsigned seed = std::stoul(argv[7]);
    std::ifstream input(argv[5]);
    std::vector<int> ids;
    for (int token; input >> token;) {
      if (token < 0 || token >= session->vocabSize())
        throw std::out_of_range("prompt token outside vocabulary");
      ids.push_back(token);
    }
    if (!input.eof() || ids.empty() || steps < 1 ||
        ids.size() + steps > BUDDY_QWEN4_MOE_MAX_TOKEN_LEN)
      throw std::invalid_argument("invalid prompt or decode length");
    requireRejected([&] { session->commit(1); });
    auto ref = reference(*session, ids, steps);
    std::cout << "decode reference recorded (steps=" << steps << ")\n";
    replay(*session, ids, ref, seed, false);
    replay(*session, ids, ref, seed, true);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
