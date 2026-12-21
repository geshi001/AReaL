# SPDX-License-Identifier: Apache-2.0

import json

import orjson
import pytest
from aiohttp import web

from areal.infra.utils.http import arequest_with_retry


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_decoder", [False, True])
async def test_response_decoder_preserves_json_fields(custom_decoder):
    """The opt-in decoder consumes bytes; ordinary requests retain JSON parsing."""
    expected = {
        "choices": [{"routed_experts": "AAECAw==", "token_ids": [1, 2]}],
        "metrics": {"cached_prompt_tokens": 1152, "prefill_time_ms": 1.25},
        "kv_transfer_params": {"do_remote_prefill": True, "remote_block_ids": [[3]]},
        "text": "中文",
    }
    body = json.dumps(expected).encode("utf-8")
    decoded = []

    def loads(raw):
        decoded.append(raw)
        return orjson.loads(raw)

    async def handler(request):
        return web.Response(body=body, content_type="application/json")

    app = web.Application()
    app.router.add_post("/generate", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    try:
        await site.start()
        addr = f"127.0.0.1:{runner.addresses[0][1]}"
        result = await arequest_with_retry(
            addr,
            "/generate",
            payload={},
            json_loads=loads if custom_decoder else None,
        )
    finally:
        await runner.cleanup()
    assert result == expected
    assert decoded == ([body] if custom_decoder else [])
