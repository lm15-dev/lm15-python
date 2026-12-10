"""Unit and end-to-end tests for OpenRouterExtractionsLM and AsyncOpenRouterExtractionsLM."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import pytest

import lm15
from lm15 import (
    AsyncLMRouter,
    AsyncOpenRouterExtractionsLM,
    AudioPart,
    AuthError,
    CacheConfig,
    Config,
    DataPart,
    DocumentPart,
    ImagePart,
    InvalidRequestError,
    LMRouter,
    Message,
    OpenRouterExtractionsLM,
    ProviderError,
    RateLimitError,
    Reasoning,
    Request,
    RouterConfig,
    ServerError,
    TextPart,
    TimeoutError as LM15TimeoutError,
    UnsupportedFeatureError,
    UnsupportedModelError,
)
from lm15.providers.base import HttpResponse
from tests.test_router import FakeAsyncResponse, FakeAsyncTransport


class _SyncResponse:
    def __init__(self, status: int, body: bytes, headers: tuple[tuple[str, str], ...] = ()) -> None:
        self.status = status
        self.reason = "OK" if status < 400 else "ERR"
        self.headers = [("content-type", "application/json"), *headers]
        self.http_version = "HTTP/1.1"
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self) -> bytes:
        return self._body

    def __iter__(self):
        yield self._body


class _SyncTransport:
    def __init__(self, responses: list[_SyncResponse]) -> None:
        self.responses = list(responses)
        self.requests = []

    def stream(self, request):
        self.requests.append(request)
        return self.responses.pop(0)


def _http(status: int, body: dict | str, headers: tuple[tuple[str, str], ...] = ()) -> HttpResponse:
    raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body.encode("utf-8")
    return HttpResponse(
        status=status,
        reason="OK" if status < 400 else "ERR",
        headers=headers,
        body=raw,
        http_version="1.1",
        provider="openrouter-extractions",
    )


def _sample_body(*, truncated: bool = False) -> dict:
    return {
        "id": "gen-ext-1",
        "model": "cloudflare/clairic",
        "provider": "Cloudflare",
        "answers": {
            "invoice_number": {
                "type": "text",
                "value": "INV-2291",
                "span": [8, 16],
                "p_null": 0.001,
                "confidence": 0.99,
            },
            "po": {"type": "text", "value": None, "p_null": 0.999},
        },
        "truncated": truncated,
        "usage": {"input_tokens": 120, "output_tokens": 5, "cost": 0.00012, "passes": 1},
    }


def test_build_request_text_data_user_id_and_options():
    adapter = OpenRouterExtractionsLM(api_key="or-test-key", base_url="https://example.test")
    req = Request(
        model="cloudflare/clairic",
        messages=(
            Message.user(
                (
                    TextPart("Invoice INV-2291 total $1080.50."),
                    DataPart(value={"currency": "USD", "items": 2}),
                )
            ),
        ),
        config=Config(
            user_id="user-42",
            extensions={
                "fields": {
                    "invoice_number": {"type": "text"},
                    "total": {"type": "number", "decimals": 2, "unit": "USD"},
                },
                "reference_date": "2026-10-28",
                "provider": {"options": {"cloudflare": {"return_state_text": True}}},
                "session_id": "sess-1",
                "trace": {"env": "test"},
            },
        ),
    )
    wire = adapter.build_request(req, stream=False)
    assert wire.method == "POST"
    assert wire.url == "https://example.test/api/alpha/extractions"
    headers = dict(wire.headers)
    assert headers["Authorization"] == "Bearer or-test-key"
    assert headers["Content-Type"] == "application/json"
    body = json.loads(wire.body)
    assert body == {
        "model": "cloudflare/clairic",
        "state": 'Invoice INV-2291 total $1080.50.\n{"currency":"USD","items":2}',
        "fields": {
            "invoice_number": {"type": "text"},
            "total": {"type": "number", "decimals": 2, "unit": "USD"},
        },
        "reference_date": "2026-10-28",
        "provider": {"options": {"cloudflare": {"return_state_text": True}}},
        "session_id": "sess-1",
        "trace": {"env": "test"},
        "user": "user-42",
    }


def test_build_request_mixed_image_file_only_pdf_and_data_uri_base64(tmp_path: Path):
    adapter = OpenRouterExtractionsLM(api_key="or-test-key")
    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    png_b64 = base64.b64encode(png_bytes).decode("ascii")
    pdf_bytes = b"%PDF-1.4\nfake"
    pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

    # INV-012: data URI prefix and whitespace-wrapped base64 normalize to raw base64.
    data_uri = f"data:image/png;base64,{png_b64[:4]}\n{png_b64[4:]}"
    req_mixed = Request(
        model="cloudflare/clairic",
        messages=(
            Message.user(
                (
                    TextPart("Read invoice from photo: "),
                    ImagePart(data=data_uri, media_type="image/png; charset=binary"),
                )
            ),
        ),
        config=Config(extensions={"fields": {"invoice_number": {"type": "text"}}}),
    )
    body_mixed = json.loads(adapter.build_request(req_mixed, stream=False).body)
    assert body_mixed["state"] == "Read invoice from photo: <lm15-asset-1>"
    assert body_mixed["assets"] == {
        "<lm15-asset-1>": {"type": "image", "format": "png", "data_base64": png_b64},
    }

    # Both image/jpeg and image/jpg normalize to canonical wire format "jpeg".
    jpg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0fake").decode("ascii")
    for mime in ("image/jpeg", "image/jpg"):
        req_jpg = Request(
            model="cloudflare/clairic",
            messages=(Message.user((ImagePart(data=jpg_b64, media_type=mime),)),),
            config=Config(extensions={"fields": {"invoice_number": {"type": "text"}}}),
        )
        body_jpg = json.loads(adapter.build_request(req_jpg, stream=False).body)
        assert body_jpg["assets"]["<lm15-asset-1>"]["format"] == "jpeg"

    # Path-addressed PDF reads disk bytes once and omits `state` in file-only mode.
    pdf_path = tmp_path / "invoice.pdf"
    pdf_path.write_bytes(pdf_bytes)
    read_count = 0
    orig_read_bytes = Path.read_bytes

    def counting_read_bytes(self: Path) -> bytes:
        nonlocal read_count
        if self == pdf_path:
            read_count += 1
        return orig_read_bytes(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "read_bytes", counting_read_bytes)
        req_pdf = Request(
            model="scaledown/extract",
            messages=(Message.user((DocumentPart(path=pdf_path, media_type="application/pdf"),)),),
            config=Config(extensions={"fields": {"invoice_number": {"type": "text"}}}),
        )
        body_pdf = json.loads(adapter.build_request(req_pdf, stream=False).body)

    assert read_count == 1
    assert "state" not in body_pdf
    assert body_pdf["assets"] == {
        "<lm15-asset-1>": {"type": "document", "format": "pdf", "data_base64": pdf_b64},
    }


def test_asset_placeholder_avoids_collision_with_user_text():
    adapter = OpenRouterExtractionsLM(api_key="or-test-key")
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    req = Request(
        model="cloudflare/clairic",
        messages=(
            Message.user(
                (
                    TextPart("User wrote literal <lm15-asset-1> here: "),
                    ImagePart(data=png_b64, media_type="image/png"),
                )
            ),
        ),
        config=Config(extensions={"fields": {"invoice_number": {"type": "text"}}}),
    )
    body = json.loads(adapter.build_request(req, stream=False).body)
    assert body["state"] == "User wrote literal <lm15-asset-1> here: <lm15-asset-2>"
    assert list(body["assets"].keys()) == ["<lm15-asset-2>"]


def test_parse_response_preserves_raw_and_normalized_provider_data():
    adapter = OpenRouterExtractionsLM(api_key="or-test-key")
    req = Request(
        model="cloudflare/clairic",
        messages=(Message.user("Invoice INV-2291."),),
        config=Config(extensions={"fields": {"invoice_number": {"type": "text"}, "po": {"type": "text"}}}),
    )
    raw_body = _sample_body(truncated=True)
    raw_body["extra_alpha_field"] = "keep-me"
    resp = adapter.parse_response(req, _http(200, raw_body))
    assert resp.id == "gen-ext-1"
    assert resp.model == "cloudflare/clairic"
    assert resp.finish_reason == "length"
    assert resp.usage.input_tokens == 120
    assert resp.usage.output_tokens == 5
    assert resp.usage.total_tokens == 125
    assert resp.message.parts[0].value == {"invoice_number": "INV-2291", "po": None}
    assert resp.provider_data is not None
    # Verbatim wire response stays under provider key only (MAP-19 rule 1; no premature neutral envelope).
    assert resp.provider_data == {"openrouter-extractions": raw_body}


def test_end_to_end_complete_sync_and_async_with_adaptations():
    raw_body = _sample_body()
    req = Request(
        model="openrouter-extractions:cloudflare/clairic",
        messages=(Message.user("Invoice INV-2291."),),
        config=Config(
            temperature=0.3,
            stop=("END",),
            probabilities="if_available",
            extensions={"fields": {"invoice_number": {"type": "text"}, "po": {"type": "text"}}},
        ),
    )

    wire = _SyncTransport([_SyncResponse(200, json.dumps(raw_body).encode(), headers=(("x-request-id", "req-hdr"),))])
    router = LMRouter(RouterConfig(api_keys={"openrouter-extractions": "or-key"}, transport=wire))
    resp = router.complete(req)
    assert resp.message.parts[0].value == {"invoice_number": "INV-2291", "po": None}
    adapted = {a.field: (a.action, a.asked) for a in resp.adaptations}
    assert adapted["config.temperature"] == ("dropped", 0.3)
    assert adapted["config.stop"] == ("dropped", ["END"])
    assert adapted["config.probabilities"] == ("dropped", "if_available")

    # Silent policy records nothing.
    wire_silent = _SyncTransport([_SyncResponse(200, json.dumps(raw_body).encode())])
    lm_silent = OpenRouterExtractionsLM(api_key="or-key", transport=wire_silent, adaptations="silent")
    resp_silent = lm_silent.complete(
        Request(
            model="cloudflare/clairic",
            messages=(Message.user("Invoice INV-2291."),),
            config=req.config,
        )
    )
    assert resp_silent.adaptations == ()

    # Async end-to-end complete + list_models.
    awire = FakeAsyncTransport([FakeAsyncResponse(200, json.dumps(raw_body).encode())])
    arouter = AsyncLMRouter(RouterConfig(api_keys={"openrouter-extractions": "or-key"}, transport=awire))
    aresp = asyncio.run(arouter.complete(req))
    assert aresp.message.parts[0].value == {"invoice_number": "INV-2291", "po": None}
    assert aresp.provider_data is not None
    assert aresp.provider_data["openrouter-extractions"] == raw_body

    models_payload = json.dumps({"data": [{"id": "cloudflare/clairic"}, {"id": "scaledown/extract"}]}).encode()
    am_wire = FakeAsyncTransport([FakeAsyncResponse(200, models_payload)])
    alm = AsyncOpenRouterExtractionsLM(api_key="or-key", transport=am_wire)
    assert alm.access == OpenRouterExtractionsLM.manifest
    models = asyncio.run(alm.list_models())
    assert [m.id for m in models] == ["cloudflare/clairic", "scaledown/extract"]


@pytest.mark.parametrize(
    "cfg_kwargs,expected_feature",
    [
        ({"probabilities": "required"}, "config.probabilities"),
        ({"store": False}, "config.store"),
        ({"max_tokens": 100}, "config.max_tokens"),
        ({"logprobs": 5}, "config.logprobs"),
        ({"service_tier": "priority"}, "config.service_tier"),
        ({"reasoning": Reasoning(effort="low")}, "config.reasoning"),
        ({"cache": CacheConfig(mode="auto")}, "config.cache"),
        ({"response_format": {"type": "json_object"}}, "config.response_format"),
    ],
)
def test_hard_refused_config_knobs(cfg_kwargs, expected_feature):
    adapter = OpenRouterExtractionsLM(api_key="k", adaptations="note")
    req = Request(
        model="cloudflare/clairic",
        messages=(Message.user("hello"),),
        config=Config(extensions={"fields": {"a": {"type": "text"}}}, **cfg_kwargs),
    )
    with pytest.raises(UnsupportedFeatureError) as exc_info:
        adapter.plan(req)
    assert exc_info.value.feature == expected_feature
    assert "MAP-13" in str(exc_info.value) or "MAP-14" in str(exc_info.value)


def test_adaptations_and_structural_refusals():
    req_temp = Request(
        model="cloudflare/clairic",
        messages=(Message.user("hello"),),
        config=Config(temperature=0.3, extensions={"fields": {"a": {"type": "text"}}}),
    )
    note_adapter = OpenRouterExtractionsLM(api_key="k", adaptations="note")
    plan = note_adapter.plan(req_temp)
    assert any(a.field == "config.temperature" and a.action == "dropped" for a in plan)

    refuse_adapter = OpenRouterExtractionsLM(api_key="k", adaptations="refuse")
    with pytest.raises(UnsupportedFeatureError, match="config.temperature"):
        refuse_adapter.plan(req_temp)

    with pytest.raises(UnsupportedFeatureError, match="stream"):
        note_adapter.build_request(req_temp, stream=True)

    with pytest.raises(UnsupportedFeatureError, match="system"):
        note_adapter.build_request(
            Request(
                model="cloudflare/clairic",
                system="Be strict",
                messages=(Message.user("hello"),),
                config=Config(extensions={"fields": {"a": {"type": "text"}}}),
            ),
            stream=False,
        )

    with pytest.raises(UnsupportedFeatureError, match="one user message"):
        note_adapter.build_request(
            Request(
                model="cloudflare/clairic",
                messages=(Message.user("a"), Message.assistant("b")),
                config=Config(extensions={"fields": {"a": {"type": "text"}}}),
            ),
            stream=False,
        )

    with pytest.raises(UnsupportedFeatureError, match="audio"):
        note_adapter.build_request(
            Request(
                model="cloudflare/clairic",
                messages=(Message.user((AudioPart(data=base64.b64encode(b"abc").decode(), media_type="audio/wav"),)),),
                config=Config(extensions={"fields": {"a": {"type": "text"}}}),
            ),
            stream=False,
        )

    with pytest.raises(UnsupportedFeatureError, match="inline asset bytes"):
        note_adapter.build_request(
            Request(
                model="cloudflare/clairic",
                messages=(Message.user((ImagePart(url="https://example.com/a.png", media_type="image/png"),)),),
                config=Config(extensions={"fields": {"a": {"type": "text"}}}),
            ),
            stream=False,
        )

    with pytest.raises(UnsupportedFeatureError, match="PNG, JPEG, or WebP"):
        note_adapter.build_request(
            Request(
                model="cloudflare/clairic",
                messages=(Message.user((ImagePart(data="R0lGODlhAQABAAAAACw=", media_type="image/gif"),)),),
                config=Config(extensions={"fields": {"a": {"type": "text"}}}),
            ),
            stream=False,
        )

    with pytest.raises(UnsupportedFeatureError, match="unsupported extraction options"):
        note_adapter.build_request(
            Request(
                model="cloudflare/clairic",
                messages=(Message.user("hello"),),
                config=Config(extensions={"fields": {"a": {"type": "text"}}, "user": "dup"}),
            ),
            stream=False,
        )

    with pytest.raises(UnsupportedFeatureError, match="requires a non-empty `fields`"):
        note_adapter.build_request(
            Request(model="cloudflare/clairic", messages=(Message.user("hello"),)),
            stream=False,
        )

    with pytest.raises(UnsupportedFeatureError, match="tools"):
        note_adapter.build_request(
            Request(
                model="cloudflare/clairic",
                messages=(Message.user("hello"),),
                tools=(lm15.FunctionTool(name="f", description="d", parameters={"type": "object"}),),
                config=Config(extensions={"fields": {"a": {"type": "text"}}}),
            ),
            stream=False,
        )


def test_errors_map_15_auth_1_504_and_malformed_replies():
    adapter = OpenRouterExtractionsLM(api_key="k")
    err400 = adapter.normalize_error(
        400, json.dumps({"error": {"message": "Perplexity returns text spans only", "code": 400}})
    )
    assert isinstance(err400, InvalidRequestError)
    assert "Perplexity returns text spans only" in str(err400)

    # MAP-15: OpenRouter Extractions unknown model form -> UnsupportedModelError.
    err_mnf = adapter.normalize_error(
        400, json.dumps({"error": {"message": "Model nonexistent/model does not exist", "code": 400}})
    )
    assert isinstance(err_mnf, UnsupportedModelError)

    err422 = adapter.normalize_error(
        422, json.dumps({"error": {"message": "field po: unknown options ['null_threshold']", "code": 422}})
    )
    assert isinstance(err422, InvalidRequestError)

    err401 = adapter.normalize_error(401, '{"error":{"message":"User not found.","code":401}}')
    assert isinstance(err401, AuthError)
    assert err401.credential_origin is not None

    assert isinstance(adapter.normalize_error(429, '{"error":{"message":"rate limit"}}'), RateLimitError)
    assert isinstance(adapter.normalize_error(502, '{"error":{"message":"bad gateway"}}'), ServerError)
    assert isinstance(adapter.normalize_error(504, '{"error":{"message":"gateway timeout"}}'), LM15TimeoutError)

    req = Request(
        model="cloudflare/clairic",
        messages=(Message.user("hello"),),
        config=Config(extensions={"fields": {"a": {"type": "text"}}}),
    )
    with pytest.raises(ProviderError, match="keys must match"):
        adapter.parse_response(req, _http(200, {"model": "cloudflare/clairic", "answers": {}, "usage": {}}))

    with pytest.raises(ProviderError, match="answers.a.type"):
        adapter.parse_response(
            req,
            _http(200, {"model": "cloudflare/clairic", "answers": {"a": {"type": "number", "value": 1}}, "usage": {}}),
        )

    with pytest.raises(ProviderError, match="id"):
        adapter.parse_response(
            req,
            _http(200, {"id": "", "model": "cloudflare/clairic", "answers": {"a": {"type": "text", "value": "x"}}}),
        )

    with pytest.raises(ProviderError, match="truncated"):
        adapter.parse_response(
            req,
            _http(
                200,
                {
                    "model": "cloudflare/clairic",
                    "truncated": "yes",
                    "answers": {"a": {"type": "text", "value": "x"}},
                },
            ),
        )


def test_router_resolution_shared_openrouter_key_and_underscore_alias():
    router = LMRouter(RouterConfig(api_keys={"openrouter": "shared-or-key"}))
    res = router.resolve("openrouter_extractions:cloudflare/clairic")
    assert res.provider == "openrouter-extractions"
    assert res.model == "cloudflare/clairic"
    lm = router.lm("openrouter-extractions:cloudflare/clairic")
    assert isinstance(lm, OpenRouterExtractionsLM)
    assert lm.api_key == "shared-or-key"

    arouter = AsyncLMRouter(RouterConfig(api_keys={"openrouter-extractions": "or-key"}))
    assert isinstance(arouter.lm("openrouter-extractions:cloudflare/clairic"), AsyncOpenRouterExtractionsLM)
    assert lm15.OpenRouterExtractionsLM is OpenRouterExtractionsLM
    assert lm15.AsyncOpenRouterExtractionsLM is AsyncOpenRouterExtractionsLM


def test_models_request_and_parsing():
    adapter = OpenRouterExtractionsLM(api_key="or-key", base_url="https://example.test")
    wire = adapter._models_request()
    assert wire.method == "GET"
    assert wire.url == "https://example.test/api/v1/models?endpoints=/api/alpha/extractions"
    models = adapter._models_from_body(json.dumps({"data": [{"id": "cloudflare/clairic"}, {"id": "liquid/d1.2"}]}))
    assert [m.id for m in models] == ["cloudflare/clairic", "liquid/d1.2"]
    assert all(m.provider == "openrouter-extractions" for m in models)
