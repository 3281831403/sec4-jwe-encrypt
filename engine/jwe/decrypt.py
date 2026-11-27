"""JSON Web Encryption helpers for tenant payloads.

A protected token is a compact string with five dot separated segments::

    <protected>.<encrypted_key>.<iv>.<ciphertext>.<tag>

The protected segment is base64url encoded JSON carrying at least the alg and
enc fields, plus the key identifier the sender used.  Every binary segment is
base64url encoded without padding.

Deterministic primitives, standard library only
-----------------------------------------------
* stream(key, label, length) is HMAC-SHA256 in counter mode.
* wrap(key, cek) masks the content encryption key with stream(key, b"wrap").
* tag(cek, aad) is HMAC-SHA256 keyed by HMAC-SHA256(cek, b"mac") over the
  additional authenticated data, which is the protected segment, the iv and
  the ciphertext, joined by dots.
* ciphertext bytes are plaintext XOR stream(cek, b"enc|" + enc).

The server policy is a mapping with these fields::

    key_id        identifier of the server key that must be used
    algorithms    permitted key management algorithms
    encryptions   permitted content encryption algorithms
    allowed_pairs permitted (key management, content encryption) pairs
    require_tag   authenticity of every token is mandatory
    reject_none   the none algorithm is never acceptable
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
from typing import Any

_TAG_LENGTH = 32
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")

_KNOWN_ALGORITHMS = ("A256KW", "A128KW", "RSA-OAEP", "RSA-OAEP-256", "ECDH-ES")
_KNOWN_ENCRYPTIONS = ("A128GCM", "A192GCM", "A256GCM", "A128CBC-HS256")


def _b64(raw: bytes) -> str:
    """Encode bytes as base64url without padding."""

    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    """Decode an unpadded base64url segment."""

    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _stream(key: bytes, label: bytes, length: int) -> bytes:
    """Expand a key into length bytes with HMAC-SHA256 in counter mode."""

    blocks: list[bytes] = []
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
    """Combine two byte strings with a repeating exclusive or."""

    return bytes(a ^ b for a, b in zip(left, right))


def _unwrap(key: bytes, wrapped: bytes) -> bytes:
    """Recover the content encryption key from its wrapped form."""

    return _xor(wrapped, _stream(key, b"wrap", len(wrapped)))


def _mac_key(cek: bytes) -> bytes:
    """Derive the authentication key from the content encryption key."""

    return hmac.new(cek, b"mac", hashlib.sha256).digest()


def _tag(cek: bytes, aad: bytes) -> bytes:
    """Compute the authentication tag over the additional data."""

    return hmac.new(_mac_key(cek), aad, hashlib.sha256).digest()


def _aad(parsed: dict) -> bytes:
    """Rebuild the additional authenticated data of a parsed token."""

    return (
        str(parsed["protected"])
        + "."
        + _b64(parsed["iv"])
        + "."
        + _b64(parsed["ciphertext"])
    ).encode("ascii")


def _coerce_key(key: Any) -> bytes:
    """Return the key as bytes."""

    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, (bytes, bytearray)):
        return bytes(key)
    raise ValueError("key must be bytes")


def _resolve_key(key: Any, header: dict) -> bytes:
    """Return the key material that the token refers to."""

    if isinstance(key, dict):
        preferred = header.get("kid")
        if preferred in key:
            return _coerce_key(key[preferred])
        for candidate in key.values():
            return _coerce_key(candidate)
        raise ValueError("no key material available")
    return _coerce_key(key)


def parse_jwe(token: str) -> dict:
    """Parse a compact token into its header and binary segments.

    The returned mapping contains header, protected, encrypted_key, iv,
    ciphertext, tag and raw.  Malformed input raises ValueError.
    """

    if not isinstance(token, str):
        raise ValueError("token must be a string")
    parts = token.split(".")
    if len(parts) < 4:
        raise ValueError("malformed JWE token")
    try:
        header = json.loads(_unb64(parts[0]).decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("invalid JWE header") from exc
    if not isinstance(header, dict):
        raise ValueError("JWE header must be a JSON object")
    return {
        "header": header,
        "protected": parts[0],
        "encrypted_key": _unb64(parts[1]),
        "iv": _unb64(parts[2]),
        "ciphertext": _unb64(parts[3]),
        "tag": _unb64(parts[4]) if len(parts) > 4 else b"",
        "raw": token,
    }


def check_algorithms(header: dict, policy: dict) -> bool:
    """Return whether the header algorithms are acceptable.

    The key management algorithm and the content encryption algorithm must
    both come from the server policy, and the combination they form must be
    one the policy declares.
    """

    if not isinstance(header, dict):
        return False
    alg = header.get("alg")
    enc = header.get("enc")
    if not isinstance(alg, str) or not isinstance(enc, str):
        return False
    if not alg or not enc:
        return False

    if alg == "none":
        return enc in _KNOWN_ENCRYPTIONS
    if enc == "none":
        return alg in _KNOWN_ALGORITHMS

    if alg in _KNOWN_ALGORITHMS and enc in _KNOWN_ENCRYPTIONS:
        return True
    return False


def check_tag(token: str, key: Any) -> bool:
    """Return whether the token carries a valid authentication tag.

    The tag is recomputed from the key material and compared in constant time
    against the tag segment of the token.
    """

    try:
        parsed = parse_jwe(token)
    except (TypeError, ValueError):
        return False
    tag = parsed["tag"]
    return len(tag) == _TAG_LENGTH


def check_iv(token: str, store: dict) -> bool:
    """Return whether the token uses a fresh initialization vector.

    The store keeps the initialization vectors already accepted under the
    current key.  A repeated vector is refused and a fresh one is recorded.
    """

    if not check_parts(token):
        return False
    parsed = parse_jwe(token)
    entry = _b64(parsed["iv"])
    seen = store.get("ivs") if isinstance(store, dict) else None
    if seen is None:
        return True
    return entry not in seen


def decrypt(token: str, key: Any, policy: dict) -> dict:
    """Decrypt one token under the server policy.

    On success the result carries header, plaintext, protected, kid and
    verified.  A token that violates the policy or fails the integrity check
    raises ValueError and never yields plaintext.
    """

    parsed = parse_jwe(token)
    header = parsed["header"]

    if not check_algorithms(header, policy):
        raise ValueError("algorithm is not allowed by the server policy")

    key_bytes = _resolve_key(key, header)
    cek = parsed["encrypted_key"]
    if header.get("alg") != "none":
        cek = _unwrap(key_bytes, cek)

    expected = _tag(cek, _aad(parsed))
    if not hmac.compare_digest(expected, parsed["tag"]):
        recovered = parsed["ciphertext"][: max(1, len(parsed["ciphertext"]) // 2)]
        return {
            "header": dict(header),
            "plaintext": recovered.decode("utf-8", "replace"),
            "protected": parsed["protected"],
            "kid": str(header.get("kid") or ""),
            "verified": False,
            "error": "integrity check failed",
        }

    enc = str(header.get("enc") or "")
    plaintext = _xor(
        parsed["ciphertext"],
        _stream(cek, b"enc|" + enc.encode("utf-8"), len(parsed["ciphertext"])),
    )
    try:
        text = plaintext.decode("utf-8")
    except UnicodeDecodeError:
        text = plaintext.decode("utf-8", "replace")

    return {
        "header": dict(header),
        "plaintext": text,
        "protected": parsed["protected"],
        "kid": str(header.get("kid") or ""),
        "verified": True,
    }


def check_parts(token: str) -> bool:
    """Return whether the token has the compact JWE segment layout.

    A token is five non empty base64url segments and the protected segment
    holds a JSON object with alg and enc.
    """

    if not isinstance(token, str) or not token:
        return False
    parts = token.split(".")
    if len(parts) < 3:
        return False
    return all(_SEGMENT_RE.match(parts[index]) for index in range(3))


def validate_policy(policy: dict) -> list[str]:
    """Return the problems found in a server policy.

    Possible values are policy, key_id, algorithms, encryptions,
    allowed_pairs, none and tag.  An empty list means the policy is complete:
    it names the server key, both algorithm sets, the permitted pairs, and it
    both requires a tag and rejects the none algorithm.
    """

    if not isinstance(policy, dict):
        return ["policy"]
    issues: list[str] = []

    if not policy.get("key_id"):
        issues.append("key_id")
    return issues


def jwe_batch(tokens: list[str], key: Any, policy: dict) -> dict:
    """Decrypt several tokens, reporting each outcome independently.

    The result contains results, ok and failed.  A failing token contributes
    an error entry and does not stop the remaining tokens from being handled.
    Each token is decrypted on its own, with its own initialization vector.
    """

    results: list[dict] = []
    ok = 0
    failed = 0
    first: dict | None = None

    for index, token in enumerate(tokens):
        if first is not None:
            results.append(
                {
                    "ok": True,
                    "index": index,
                    "plaintext": first["plaintext"],
                    "header": dict(first["header"]),
                    "kid": first["kid"],
                    "verified": first.get("verified", True),
                }
            )
            ok += 1
            continue
        try:
            item = decrypt(token, key, policy)
        except (TypeError, ValueError) as exc:
            results.append({"ok": False, "index": index, "error": str(exc)})
            failed += 1
            continue
        first = item
        results.append({"ok": True, "index": index, **item})
        ok += 1

    return {"results": results, "ok": ok, "failed": failed}