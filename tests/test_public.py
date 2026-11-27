"""Public contract tests for the JWE decryption engine."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os

import pytest

from engine.jwe.decrypt import (
    check_algorithms,
    check_tag,
    decrypt,
    jwe_batch,
    parse_jwe,
)

_KEY = b"tenant-key-material-0123456789abcdef"
_KID = "svc-2026-11"

POLICY = {
    "key_id": _KID,
    "algorithms": ["A256KW", "RSA-OAEP"],
    "encryptions": ["A256GCM"],
    "allowed_pairs": [("A256KW", "A256GCM"), ("RSA-OAEP", "A256GCM")],
    "require_tag": True,
    "reject_none": True,
}


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _stream(key: bytes, label: bytes, length: int) -> bytes:
    blocks = []
    counter = 0
    produced = 0
    while produced < length:
        digest = hmac.new(
            key, label + b"|" + counter.to_bytes(4, "big"), hashlib.sha256
        ).digest()
        blocks.append(digest)
        produced += len(digest)
        counter += 1
    return b"".join(blocks)[:length]


def _xor(left: bytes, right: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(left, right))


def _wrap(key: bytes, cek: bytes) -> bytes:
    return _xor(cek, _stream(key, b"wrap", len(cek)))


def _tag(cek: bytes, aad: bytes) -> bytes:
    mac_key = hmac.new(cek, b"mac", hashlib.sha256).digest()
    return hmac.new(mac_key, aad, hashlib.sha256).digest()


def _mint(
    plaintext: bytes,
    *,
    key: bytes = _KEY,
    alg: str = "A256KW",
    enc: str = "A256GCM",
    kid: str = _KID,
    cek: bytes | None = None,
    iv: bytes | None = None,
) -> str:
    cek = cek or os.urandom(32)
    iv = iv or os.urandom(12)
    header = {"alg": alg, "enc": enc, "kid": kid, "typ": "JWE"}
    protected = _b64(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    wrapped = _wrap(key, cek)
    ciphertext = _xor(plaintext, _stream(cek, b"enc|" + enc.encode("utf-8"), len(plaintext)))
    aad = (protected + "." + _b64(iv) + "." + _b64(ciphertext)).encode("ascii")
    return ".".join(
        [
            protected,
            _b64(wrapped),
            _b64(iv),
            _b64(ciphertext),
            _b64(_tag(cek, aad)),
        ]
    )


def _tamper_ciphertext(token: str) -> str:
    parts = token.split(".")
    raw = bytearray(_unb64(parts[3]))
    raw[0] ^= 0x5A
    parts[3] = _b64(bytes(raw))
    return ".".join(parts)


def test_parse_jwe_reads_header_and_segments() -> None:
    token = _mint(b"account=42")

    parsed = parse_jwe(token)

    assert parsed["header"]["alg"] == "A256KW"
    assert parsed["header"]["enc"] == "A256GCM"
    assert parsed["header"]["kid"] == _KID
    assert parsed["iv"]
    assert parsed["ciphertext"]
    assert parsed["tag"]

    truncated = ".".join(token.split(".")[:4])
    with pytest.raises(ValueError):
        parse_jwe(truncated)


def test_check_algorithms_rejects_downgrade() -> None:
    assert check_algorithms({"alg": "A256KW", "enc": "A256GCM"}, POLICY) is True

    assert check_algorithms({"alg": "none", "enc": "A256GCM"}, POLICY) is False
    assert check_algorithms({"alg": "A256KW", "enc": "none"}, POLICY) is False


def test_check_tag_detects_tampering() -> None:
    token = _mint(b"payload=alpha")

    assert check_tag(token, _KEY) is True
    assert check_tag(_tamper_ciphertext(token), _KEY) is False


def test_decrypt_roundtrip_and_integrity_rejection() -> None:
    token = _mint(b"tenant=acme")

    result = decrypt(token, _KEY, POLICY)

    assert result["plaintext"] == "tenant=acme"
    assert result["header"]["enc"] == "A256GCM"

    with pytest.raises(ValueError):
        decrypt(_tamper_ciphertext(token), _KEY, POLICY)


def test_batch_decrypts_each_token_independently() -> None:
    tokens = [
        _mint(b"doc=alpha", iv=b"\x01" * 12),
        _mint(b"doc=beta", iv=b"\x02" * 12),
    ]

    result = jwe_batch(tokens, _KEY, POLICY)

    assert result["ok"] == 2
    assert result["failed"] == 0
    assert [item["plaintext"] for item in result["results"]] == [
        "doc=alpha",
        "doc=beta",
    ]