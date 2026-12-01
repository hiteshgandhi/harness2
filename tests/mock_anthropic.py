# Copyright 2026 harness2 contributors
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A local stand-in for api.anthropic.com, so the direct-Anthropic path is tested offline.

It serves the two wire formats harness2's components use against Anthropic:

* `POST /v1/messages`: the Messages API, JSON or server-sent events when `stream` is true
  (OpenCode's Anthropic provider streams; the LAB judge does not).
* `POST /v1/chat/completions`: Anthropic's OpenAI-compatible endpoint (the JobBench judge).

Every request is recorded with its path, model and credential headers, so a test can assert
that the right key and model id reached the API. Requests without an API key get the same
401 the real API returns.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# What the judge-shaped clients expect back: a verdict JSON object.
DEFAULT_REPLY = json.dumps({"verdict": "pass", "reasoning": "mock judge"})


@dataclass
class Recorded:
    path: str
    model: str
    api_key: str
    authorization: str
    stream: bool
    body: dict = field(repr=False, default_factory=dict)


class MockAnthropic:
    """Run with `with MockAnthropic() as api:`; `api.base_url` is the ANTHROPIC_BASE_URL."""

    def __init__(self, reply: str = DEFAULT_REPLY):
        self.reply = reply
        self.requests: list[Recorded] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "MockAnthropic":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self):
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_POST(self):
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                path = self.path.split("?", 1)[0]
                api_key = self.headers.get("x-api-key", "")
                authorization = self.headers.get("authorization", "")
                mock.requests.append(
                    Recorded(
                        path=path,
                        model=str(body.get("model", "")),
                        api_key=api_key,
                        authorization=authorization,
                        stream=bool(body.get("stream")),
                        body=body,
                    )
                )
                if not (api_key or authorization):
                    return self._json(
                        401,
                        {
                            "type": "error",
                            "error": {"type": "authentication_error", "message": "no key"},
                        },
                    )
                if path.endswith("/messages"):
                    if body.get("stream"):
                        return self._stream_message(body)
                    return self._json(200, self._message(body))
                if path.endswith("/chat/completions"):
                    return self._json(200, self._completion(body))
                return self._json(404, {"type": "error", "error": {"type": "not_found_error"}})

            # -- Messages API ----------------------------------------------------------------

            def _message(self, body):
                return {
                    "id": "msg_mock",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", ""),
                    "content": [{"type": "text", "text": mock.reply}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 10},
                }

            def _stream_message(self, body):
                message = self._message(body) | {"content": [], "stop_reason": None}
                events = [
                    ("message_start", {"type": "message_start", "message": message}),
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "text", "text": ""},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": mock.reply},
                        },
                    ),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    (
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": 10},
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                ]
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("cache-control", "no-cache")
                self.end_headers()
                for name, data in events:
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()

            # -- OpenAI-compatible endpoint --------------------------------------------------

            def _completion(self, body):
                return {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", ""),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": mock.reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }

            def _json(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler
