"""OpenRouter Extractions (`POST /api/alpha/extractions`) — provider ``openrouter-extractions``.

Typed-field extraction from text, JSON data, images (PNG/JPEG/WebP), and PDFs.
One ``POST /api/alpha/extractions`` per Request (normative rules: MAP-19 §9 & MAP-25):
- ``messages`` (one user message) become ``state`` (omitted for file-only asset
  requests) and top-level ``assets`` keyed by collision-safe deterministic
  ``<lm15-asset-N>`` references inserted where each media part appears when text
  or data is present.
- ``config.extensions["fields"]`` declares the typed fields map, alongside
  optional ``reference_date``, ``provider``, ``session_id``, and ``trace``.
  ``Config.user_id`` maps to wire ``"user"`` (INV-049).
- Answers come back as one assistant ``DataPart`` with ``{field: value}``.
  ``provider_data["openrouter-extractions"]`` preserves the verbatim wire body
  (MAP-19 rule 1 / ``spec/vocabularies.md``).
- Sampling hints (``temperature``, ``top_p``, ``top_k``, ``seed``, ``stop``,
  ``frequency_penalty``, ``presence_penalty``) and ``probabilities="if_available"``
  follow MAP-13 ``adaptations`` policy (``note`` / ``silent`` / ``refuse``).
- Contractual/privacy knobs (``store``, ``cache``, ``max_tokens``, ``logprobs``,
  ``service_tier``, ``reasoning``, ``tool_choice``, ``response_format``,
  ``probabilities="required"``), ``tools``, ``system``, streaming, multi-turn
  conversations, and unsupported media parts are refused before sending.

Wire facts: ``changes/2026-12-10-openrouter-extractions.md`` and
``receipts/2026-12-10-openrouter-extractions/``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields as dataclass_fields
from datetime import datetime
from typing import Any, Callable, ClassVar, Iterator, Mapping

from ..access import OPENROUTER_EXTRACTIONS
from ..adaptation import AdaptationPolicy, adapt, check_policy
from ..errors import (
    AuthError,
    ProviderError,
    UnsupportedFeatureError,
    UnsupportedModelError,
    is_pinned_auth_failure,
    is_pinned_model_not_found,
    map_http_error,
)
from ..features import ProviderManifest
from ..sse import SSEEvent
from ..transports import TransportRequest
from ..types import (
    Config,
    DataPart,
    DocumentPart,
    ImagePart,
    Message,
    Request,
    Response,
    StreamEvent,
    TextPart,
)
from .base import (
    BaseProviderLM,
    Credential,
    HttpResponse,
    SyncTransport,
    _attach_error_metadata,
    default_transport,
)
from .common import (
    data_part_text,
    media_base64,
    model_infos_from_entries,
    settle_usage,
    wire_count,
)

__all__ = ["DEFAULT_OPENROUTER_EXTRACTIONS_BASE_URL", "OpenRouterExtractionsLM"]

DEFAULT_OPENROUTER_EXTRACTIONS_BASE_URL: str = OPENROUTER_EXTRACTIONS.base_url or "https://openrouter.ai"

# Sampling hints with no slot on `/api/alpha/extractions` (MAP-13).
_DROPPED_SAMPLING_KNOBS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "stop",
        "seed",
        "frequency_penalty",
        "presence_penalty",
    }
)

_IMAGE_FORMATS: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/webp": "webp",
}
_DOCUMENT_FORMATS: dict[str, str] = {
    "application/pdf": "pdf",
}
_ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {"fields", "reference_date", "provider", "session_id", "trace"}
)

# MAP-13 rule 4 condition cited for each refused Config knob (CONTRIBUTING.md #7).
_REFUSED_KNOB_CONDITIONS: dict[str, str] = {
    "store": "MAP-13 rule 4(d) (privacy/storage setting cannot be silently dropped)",
    "max_tokens": "MAP-13 rule 4(d) (token/cost ceiling cannot be silently dropped; /api/alpha/extractions rejects max_tokens)",
    "cache": "MAP-13 rule 4(b) (program depends on explicit cache control)",
    "logprobs": "MAP-13 rule 4(b) (program depends on returned token logprobs)",
    "service_tier": "MAP-13 rule 4(b) (program depends on requested service tier)",
    "tool_choice": "MAP-13 rule 4(b) (program depends on tool routing)",
    "response_format": "MAP-13 rule 4(b) (pass extraction schemas in config.extensions['fields'])",
    "reasoning": "MAP-13 rule 4(c) (no sensible adaptation for reasoning controls on /api/alpha/extractions)",
}


def _asset_reference(n: int) -> str:
    """Deterministic 1-based reference closed by `>`, so `<lm15-asset-1>`
    never matches inside `<lm15-asset-10>`."""
    return f"<lm15-asset-{n}>"


def _normalize_mime(media_type: str) -> str:
    return media_type.split(";", 1)[0].strip().lower()


@dataclass
class OpenRouterExtractionsLM(BaseProviderLM):
    """OpenRouter Extractions dialect (``POST /api/alpha/extractions``)."""

    api_key: Credential | None = field(default=None, repr=False)
    transport: SyncTransport = field(default_factory=default_transport)
    base_url: str = DEFAULT_OPENROUTER_EXTRACTIONS_BASE_URL
    access: ProviderManifest = field(default=OPENROUTER_EXTRACTIONS, repr=False, kw_only=True)
    credentials_path: "str | os.PathLike[str] | None" = field(default=None, repr=False, kw_only=True)
    settings: "Mapping[str, str] | None" = field(default=None, kw_only=True)
    clock: "Callable[[], datetime] | None" = field(default=None, repr=False, kw_only=True)
    adaptations: AdaptationPolicy = field(default="note", kw_only=True)
    provider: str = field(default="openrouter-extractions", init=False)
    manifest: ClassVar[ProviderManifest] = OPENROUTER_EXTRACTIONS

    def __post_init__(self) -> None:
        check_policy(self.adaptations)
        self._bind_access(
            self.access,
            credentials_path=self.credentials_path,
            default_base_url=DEFAULT_OPENROUTER_EXTRACTIONS_BASE_URL,
            settings=self.settings,
        )

    # ─── Request building (pure) ────────────────────────────────────

    def _refuse(self, feature: str, why: str) -> UnsupportedFeatureError:
        return UnsupportedFeatureError(f"{self.provider}: {why}", provider=self.provider, feature=feature)

    def _validate_asset(self, part: ImagePart | DocumentPart, where: str) -> tuple[str, str]:
        if part.url is not None or part.file_id is not None:
            how = "a URL" if part.url is not None else "a file_id"
            raise self._refuse(
                where,
                f"openrouter-extractions takes inline asset bytes, not {how}; "
                "pass data=... or path=... (lm15 never fetches remote media)",
            )
        media_type = _normalize_mime(part.media_type)
        if isinstance(part, ImagePart):
            fmt = _IMAGE_FORMATS.get(media_type)
            if fmt is None:
                raise self._refuse(
                    where,
                    f"openrouter-extractions reads PNG, JPEG, or WebP images, got {part.media_type!r}",
                )
            return ("image", fmt)
        fmt = _DOCUMENT_FORMATS.get(media_type)
        if fmt is None:
            raise self._refuse(
                where,
                f"openrouter-extractions reads PDF documents, got {part.media_type!r}",
            )
        return ("document", fmt)

    def _validate_fields_spec(self, fields: Any) -> dict[str, Any]:
        if not isinstance(fields, dict) or not fields:
            raise self._refuse(
                "config.extensions.fields",
                "openrouter-extractions requires a non-empty `fields` mapping in config.extensions",
            )
        for name, spec in fields.items():
            if not isinstance(name, str) or not name or not isinstance(spec, dict):
                raise self._refuse(
                    "config.extensions.fields",
                    f"field {name!r} spec must be a JSON object with a non-empty string key",
                )
        return fields

    def _state_and_assets(self, request: Request) -> tuple[str | None, dict[str, dict[str, str]]]:
        if request.system is not None:
            raise self._refuse(
                "system",
                "openrouter-extractions has no system prompt; put framing in the user state or field instructions",
            )
        if len(request.messages) != 1:
            raise self._refuse(
                "messages",
                f"openrouter-extractions reads one user message, got {len(request.messages)} messages",
            )
        message = request.messages[0]
        if message.role != "user":
            raise self._refuse("messages[0].role", f"expected role 'user', got {message.role!r}")
        if not message.parts:
            raise self._refuse("messages[0].parts", "expected text, JSON data, or at least one image/PDF asset")

        # Validate every part before reading or base64-encoding any asset bytes.
        validated_assets: dict[int, tuple[str, str]] = {}
        rendered_text: dict[int, str] = {}
        for p_index, part in enumerate(message.parts):
            where = f"messages[0].parts[{p_index}]"
            if isinstance(part, TextPart):
                rendered_text[p_index] = part.text
            elif isinstance(part, DataPart):
                rendered_text[p_index] = data_part_text(part)
            elif isinstance(part, (ImagePart, DocumentPart)):
                validated_assets[p_index] = self._validate_asset(part, where)
            else:
                raise self._refuse(
                    where,
                    f"a {part.type} part has no slot on /api/alpha/extractions (MAP-10); "
                    "send text, JSON data, PNG/JPEG/WebP images, or PDFs",
                )

        has_text = any(text != "" for text in rendered_text.values())
        all_user_text = "\n".join(rendered_text.values())

        assets: dict[str, dict[str, str]] = {}
        chunks: list[str] = []
        prev_was_text = False
        next_asset_index = 1

        for p_index, part in enumerate(message.parts):
            if p_index in rendered_text:
                text = rendered_text[p_index]
                if text != "":
                    if prev_was_text:
                        chunks.append("\n")
                    chunks.append(text)
                    prev_was_text = True
            elif isinstance(part, (ImagePart, DocumentPart)):
                kind, fmt = validated_assets[p_index]
                ref = _asset_reference(next_asset_index)
                while ref in all_user_text or ref in assets:
                    next_asset_index += 1
                    ref = _asset_reference(next_asset_index)
                next_asset_index += 1
                assets[ref] = {"type": kind, "format": fmt, "data_base64": media_base64(part)}
                if has_text:
                    chunks.append(ref)
                    prev_was_text = False

        state = "".join(chunks) if has_text else None
        if state is None and not assets:
            raise self._refuse("messages[0].parts", "expected non-empty text or an image/PDF asset")
        return state, assets

    def _payload(self, request: Request) -> dict[str, Any]:
        if request.tools:
            raise self._refuse("tools", "tools have no slot on /api/alpha/extractions")
        cfg = request.config
        if cfg.probabilities == "required":
            raise self._refuse(
                "config.probabilities",
                "MAP-14: /api/alpha/extractions does not return judgment probability distributions",
            )
        if cfg.probabilities == "if_available":
            adapt(
                "config.probabilities",
                "dropped",
                "MAP-14: /api/alpha/extractions does not return judgment probability distributions",
                asked="if_available",
                provider=self.provider,
            )

        defaults = Config()
        for item in dataclass_fields(cfg):
            name = item.name
            if name in {"extensions", "probabilities", "user_id"}:
                continue
            value = getattr(cfg, name)
            if value == getattr(defaults, name):
                continue
            if name in _DROPPED_SAMPLING_KNOBS:
                asked = list(value) if name == "stop" else value
                adapt(
                    f"config.{name}",
                    "dropped",
                    "MAP-13: /api/alpha/extractions extracts typed fields rather than sampling text",
                    asked=asked,
                    provider=self.provider,
                )
            else:
                reason = _REFUSED_KNOB_CONDITIONS.get(
                    name,
                    f"MAP-13 rule 4(c): config.{name} has no sensible adaptation on /api/alpha/extractions",
                )
                raise self._refuse(f"config.{name}", reason)

        extensions = cfg.extensions or {}
        unknown = sorted(set(extensions) - _ALLOWED_EXTENSIONS)
        if unknown:
            raise self._refuse(
                "config.extensions",
                f"unsupported extraction options: {unknown}; accepted: {sorted(_ALLOWED_EXTENSIONS)}",
            )
        fields = self._validate_fields_spec(extensions.get("fields"))

        state, assets = self._state_and_assets(request)
        payload: dict[str, Any] = {"model": request.model, "fields": fields}
        if state is not None:
            payload["state"] = state
        if assets:
            payload["assets"] = assets
        for opt in ("reference_date", "provider", "session_id", "trace"):
            if opt in extensions and extensions[opt] is not None:
                payload[opt] = extensions[opt]
        if cfg.user_id is not None:
            payload["user"] = cfg.user_id
        return payload

    def build_request(self, request: Request, stream: bool) -> TransportRequest:
        request = self._wire_request(request)
        if stream:
            raise self._refuse("stream", "openrouter-extractions answers in one piece; streaming is not supported")
        payload = self._payload(request)
        return self._emit(
            method="POST",
            url=f"{self.base_url.rstrip('/')}/api/alpha/extractions",
            endpoint="extractions",
            model=request.model,
            headers={"Content-Type": "application/json"},
            payload=payload,
        )

    # ─── Response parsing (pure) ────────────────────────────────────

    def parse_response(self, request: Request, response: HttpResponse) -> Response:
        request = self._wire_request(request)
        data = response.json()

        def invalid(path: str, detail: str) -> ProviderError:
            error = ProviderError(
                f"malformed openrouter-extractions reply at {path}: {detail}",
                provider=self.provider,
                status=response.status,
                request_id=self._request_id(response),
            )
            _attach_error_metadata(error, response.headers)
            return error

        if not isinstance(data, dict):
            raise invalid("$", "expected an object")
        raw_fields = (request.config.extensions or {}).get("fields")
        if not isinstance(raw_fields, dict) or not raw_fields:
            raise invalid("request.config.extensions.fields", "expected non-empty requested fields mapping")
        expected_fields: dict[str, Any] = raw_fields
        answers = data.get("answers")
        if not isinstance(answers, dict):
            raise invalid("answers", "expected an object containing every requested field")
        if set(answers) != set(expected_fields):
            raise invalid("answers", "keys must match the requested fields exactly")

        values: dict[str, Any] = {}
        for name, spec in expected_fields.items():
            answer = answers[name]
            path = f"answers.{name}"
            if not isinstance(answer, dict):
                raise invalid(path, "expected an answer object")
            ans_type = answer.get("type")
            if not isinstance(ans_type, str) or not ans_type:
                raise invalid(f"{path}.type", "expected a non-empty string field type")
            expected_type = spec.get("type") if isinstance(spec, dict) else None
            if isinstance(expected_type, str) and expected_type and ans_type != expected_type:
                raise invalid(f"{path}.type", f"expected {expected_type!r}, got {ans_type!r}")
            if "value" not in answer:
                raise invalid(f"{path}.value", "missing 'value' key")
            values[name] = answer["value"]

        try:
            part = DataPart(value=values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise invalid("answers", str(exc)) from exc

        usage_raw = data.get("usage")
        if usage_raw is None:
            usage_raw = {}
        if not isinstance(usage_raw, dict):
            raise invalid("usage", "expected an object or null")
        try:
            usage = settle_usage(
                input_tokens=wire_count(usage_raw.get("input_tokens"), "input_tokens"),
                output_tokens=wire_count(usage_raw.get("output_tokens"), "output_tokens"),
                total_tokens=wire_count(usage_raw.get("total_tokens"), "total_tokens"),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise invalid("usage", str(exc)) from exc

        model = data.get("model")
        if model is not None and (not isinstance(model, str) or not model):
            raise invalid("model", "expected a non-empty string")

        raw_id = data.get("id")
        if raw_id is not None and (not isinstance(raw_id, str) or not raw_id):
            raise invalid("id", "expected a non-empty string")
        response_id = raw_id if isinstance(raw_id, str) else self._request_id(response)

        truncated = data.get("truncated")
        if truncated is not None and not isinstance(truncated, bool):
            raise invalid("truncated", "expected a boolean or null")

        # Preserve verbatim wire body under provider key (MAP-19 rule 1 / spec/vocabularies.md).
        try:
            return Response(
                id=response_id,
                model=model if model is not None else request.model,
                message=Message(role="assistant", parts=(part,)),
                finish_reason="length" if truncated is True else "stop",
                usage=usage,
                provider_data={self.provider: data},
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise invalid("$", str(exc)) from exc

    @staticmethod
    def _request_id(response: HttpResponse) -> str | None:
        return response.header("x-request-id") or response.header("request-id") or None

    def parse_stream_events(self, request: Request, raw_event: SSEEvent) -> Iterator[StreamEvent]:
        raise self._refuse("stream", "openrouter-extractions has no stream")

    # ─── Errors ─────────────────────────────────────────────────────

    def normalize_error(self, status: int, body: str) -> ProviderError:
        message = body.strip()[:500] or f"HTTP {status}"
        code: str | None = None
        try:
            payload = json.loads(body)
        except (ValueError, TypeError):
            payload = None
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            if isinstance(err.get("message"), str) and err["message"]:
                message = err["message"]
            if err.get("code") is not None:
                code = str(err["code"])
        if is_pinned_auth_failure(code, message):
            return self._with_login_hint(
                AuthError(
                    message,
                    provider=self.provider,
                    env_keys=self.access.env_keys,
                    provider_code=code,
                    status=status,
                )
            )
        if is_pinned_model_not_found(code, message):
            return UnsupportedModelError(
                message,
                provider=self.provider,
                provider_code=code,
                status=status,
            )
        return self._with_login_hint(
            map_http_error(
                status,
                message,
                provider=self.provider,
                env_keys=self.access.env_keys,
                provider_code=code,
            )
        )

    # ─── Models ─────────────────────────────────────────────────────

    def _models_request(self) -> TransportRequest:
        # OpenRouter expects literal unencoded slashes in the endpoints query parameter.
        return self._emit(
            method="GET",
            url=f"{self.base_url.rstrip('/')}/api/v1/models?endpoints=/api/alpha/extractions",
            headers={"Content-Type": "application/json"},
        )

    def _models_from_body(self, body: str):
        data = json.loads(body)
        entries = data.get("data") if isinstance(data, dict) else None
        return model_infos_from_entries(
            entries,
            provider=self.provider,
            api_family="openrouter_extractions",
            id_of=lambda e: e.get("id"),
        )
