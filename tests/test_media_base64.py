"""Tests for INV-012 inline base64 normalization in media_base64 and media_data_uri."""

from __future__ import annotations

import base64

from lm15 import DocumentPart, ImagePart
from lm15.providers.common import media_base64, media_data_uri


def test_media_base64_strips_data_uri_prefix_and_whitespace() -> None:
    raw_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    wrapped_uri = f"data:image/png;base64,{raw_b64[:4]}\n  {raw_b64[4:]}\r\n"

    img = ImagePart(data=wrapped_uri, media_type="image/png")
    assert media_base64(img) == raw_b64
    assert media_data_uri(img) == f"data:image/png;base64,{raw_b64}"

    pdf_b64 = base64.b64encode(b"%PDF-1.4\nfake").decode("ascii")
    doc = DocumentPart(data=f"data:application/pdf;base64,{pdf_b64[:4]}\n{pdf_b64[4:]}", media_type="application/pdf")
    assert media_base64(doc) == pdf_b64
    assert media_data_uri(doc) == f"data:application/pdf;base64,{pdf_b64}"


def test_media_base64_leaves_clean_base64_unchanged() -> None:
    raw_b64 = base64.b64encode(b"hello world").decode("ascii")
    img = ImagePart(data=raw_b64, media_type="image/png")
    assert media_base64(img) == raw_b64
