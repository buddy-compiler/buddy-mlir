#!/usr/bin/env python3
# ===- OpenAISDK.py - Official Python SDK integration -------===//
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------===//

import sys

import httpx
import openai
from HttpFixture import MODEL, USAGE, fixture


def check(client, host):
    models = client.models.list().data
    assert [item.id for item in models] == [MODEL]
    model = models[0].id
    for chat in (False, True):
        if chat:
            create = client.chat.completions.create
            inputs = {"messages": [{"role": "user", "content": "Hello"}]}
        else:
            create = client.completions.create
            inputs = {"prompt": "Hello"}

        result = create(model=model, **inputs)
        choice = result.choices[0]
        if chat:
            assert choice.message.role == "assistant"
        text = choice.message.content if chat else choice.text
        assert (
            result.model == model
            and text == "你好"
            and choice.finish_reason == "stop"
        )
        assert result.usage.model_dump(exclude_none=True) == USAGE

        for include in (False, True):
            buddy = {"top_k": 12, "min_p": 0.25, "include_token_id": True}
            with create(
                model=model,
                stream=True,
                stream_options={"include_usage": include},
                extra_body={"buddy": buddy},
                **inputs,
            ) as stream:
                chunks = list(stream)
            assert len(chunks) == 3 + include, chunks
            assert len({chunk.id for chunk in chunks}) == 1
            assert all(chunk.model == model for chunk in chunks)
            choices = [chunk.choices[0] for chunk in chunks if chunk.choices]
            assert [choice.finish_reason for choice in choices] == [
                None,
                None,
                "stop",
            ]
            values = [c.delta.content if chat else c.text for c in choices]
            assert "".join(v or "" for v in values) == text
            assert chunks[0].buddy == {"token_id": 42}
            assert not hasattr(chunks[1], "buddy")
            assert all(chunk.usage is None for chunk in chunks[:3])
            if include:
                assert chunks[-1].choices == []
                assert chunks[-1].usage.model_dump(exclude_none=True) == USAGE
            assert host.records()[-1]["payload"]["generation"] == {
                "top_k": 12,
                "min_p": 0.25,
            }

    try:
        client.completions.create(model="unknown", prompt="Hello")
    except openai.APIStatusError as e:
        assert e.status_code == 404 and e.code == "model_not_found"
    else:
        raise AssertionError("SDK missed HTTP error")

    with client.completions.create(
        model=model, prompt="partial", stream=True
    ) as stream:
        assert next(stream).choices[0].text == "你"
        try:
            next(stream)
        except openai.APIError as e:
            assert (
                not isinstance(e, openai.APIStatusError)
                and e.code == "model_error"
            ), e
        else:
            raise AssertionError("SDK missed error after a partial result")
    assert len(host.records()) == 7


def check_chat_history(client):
    chat = client.chat.completions
    for mode in ("hello", "only-final", "blank", "empty"):
        messages = [{"role": "user", "content": mode}]
        result = chat.create(model=MODEL, messages=messages)
        with chat.stream(model=MODEL, messages=messages) as stream:
            reply = stream.get_final_completion().choices[0].message
        message = reply.model_dump(exclude_none=True)
        assert message == {
            "role": "assistant",
            "content": result.choices[0].message.content,
        }, (mode, message)
        history = [*messages, message, {"role": "user", "content": "continue"}]
        followup = chat.create(model=MODEL, messages=history)
        assert followup.choices[0].message.content == "你好"


if __name__ == "__main__":
    print("OpenAI Python SDK", openai.__version__)
    with (
        fixture(sys.argv[1:]) as host,
        openai.OpenAI(
            base_url=f"http://127.0.0.1:{host.port}/v1",
            api_key="local",
            max_retries=0,
            timeout=6,
            http_client=httpx.Client(trust_env=False),
        ) as client,
    ):
        check(client, host)
        check_chat_history(client)
