//===- CompletionTransport.cpp - ABI completion events to HTTP/SSE ---===//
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

#include "CompletionTransport.h"
#include "JsonCodec.h"
#include "SimpleHttpServer.h"
#include "buddy/runtime/core/ServerModelABIConversion.h"

namespace buddy::server {
namespace {
using namespace buddy::runtime;
std::string copyView(BuddyServerStringViewV1 view) {
  return server_abi::copy(view);
}
CompletionChunk
completionChunkFromAbi(const BuddyServerCompletionChunkV1 &source) {
  CompletionChunk result;
  result.id = copyView(source.id);
  result.model = copyView(source.model);
  result.delta = copyView(source.delta);
  result.tokenId = source.tokenId;
  result.done = source.done != 0;
  result.finishReason = static_cast<FinishReason>(source.finishReason);
  result.usage = {source.usage.promptTokens, source.usage.completionTokens,
                  source.usage.totalTokens};
  result.timings = {source.timings.prefillMs, source.timings.decodeMs,
                    source.timings.tokensPerSecond};
  return result;
}

CompletionResult
completionResultFromAbi(const BuddyServerCompletionResultV1 &source) {
  CompletionResult result;
  result.id = copyView(source.id);
  result.model = copyView(source.model);
  result.content = copyView(source.content);
  result.finishReason = static_cast<FinishReason>(source.finishReason);
  result.usage = {source.usage.promptTokens, source.usage.completionTokens,
                  source.usage.totalTokens};
  result.timings = {source.timings.prefillMs, source.timings.decodeMs,
                    source.timings.tokensPerSecond};
  return result;
}

} // namespace

BuddyServerEmitResultV1 emitCompletion(void *userData,
                                       const BuddyServerEventV1 *event) {
  auto &context = *static_cast<CompletionEmitContext *>(userData);
  if (!event || context.gotResult)
    return BUDDY_SERVER_EMIT_ERROR;
  if (event->kind == BUDDY_SERVER_EVENT_FINAL) {
    if (context.serving && context.writer && !context.gotSummary)
      return BUDDY_SERVER_EMIT_ERROR;
    context.result = completionResultFromAbi(event->completion);
    context.gotResult = true;
    if (context.writer) {
      if (!context.writer->isSse() && !context.writer->startSse())
        return BUDDY_SERVER_EMIT_CANCEL;
      if (context.serving && context.chat && context.includeUsage &&
          !context.writer->writeSseData(toOpenAIChatUsageJson(context.result)))
        return BUDDY_SERVER_EMIT_CANCEL;
      // ABI FINAL is distinct from the controller summary and supplies the
      // single transport sentinel. It never becomes another content chunk.
      if (!context.writer->writeSseData("[DONE]"))
        return BUDDY_SERVER_EMIT_CANCEL;
    }
    return BUDDY_SERVER_EMIT_CONTINUE;
  }
  if (event->kind != BUDDY_SERVER_EVENT_CHUNK || !context.writer ||
      context.gotSummary)
    return BUDDY_SERVER_EMIT_ERROR;
  const auto chunk = completionChunkFromAbi(event->completionChunk);
  if (!context.writer->isSse() && !context.writer->startSse())
    return BUDDY_SERVER_EMIT_CANCEL;
  if (context.serving && context.chat && !context.sentRole) {
    context.sentRole = true;
    if (!context.writer->writeSseData(toOpenAIChatRoleJson(chunk)))
      return BUDDY_SERVER_EMIT_CANCEL;
  }
  context.gotSummary = chunk.done;
  const std::string json = context.chat
                               ? toOpenAIChatChunkJson(chunk, context.serving)
                               : toCompletionChunkJson(chunk);
  return context.writer->writeSseData(json) ? BUDDY_SERVER_EMIT_CONTINUE
                                            : BUDDY_SERVER_EMIT_CANCEL;
}
} // namespace buddy::server
