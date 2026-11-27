"""JSON Web Encryption helpers for tenant payloads.

A protected token is a compact string with five dot separated segments::

    <protected>.<encrypted_key>.<iv>.<ciphertext>.<tag>

The protected segment is base64url encoded JSON carrying at least the alg and
enc fields, plus the key identifier the sender used.  Every binary segment is
base64url encoded without padding.

Security model
--------------
The protected header is attacker controlled.  It is only ever used to decide
*whether* a token may be processed, never *how*: the key management operation
and the content encryption suite come from the server policy.  In particular a
header that declares the ``none`` algorithm can never skip key unwrapping, and
no combination outside the policy's allowed pairs is accepted.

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
    """Rebuild the additional authenticated data of a parsed token.

    The exact protected, iv and ciphertext segments are authenticated, so any
    byte level change to either of them - including a header rewrite - is
    detected by the tag comparison.
    """

    return (
        parsed["protected"] + "." + parsed["iv_segment"] + "." + parsed["ciphertext_segment"]
    ).encode("ascii")


def _coerce_key(key: Any) -> bytes:
    """Return the key as bytes."""

    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, (bytes, bytearray)):
        return bytes(key)
    raise ValueError("key must be bytes")


def _candidate_keys(key: Any, policy: dict | None = None) -> list[bytes]:
    """Return the server key material, selected by policy and never by header.

    When a key mapping is supplied the server policy's ``key_id`` selects the
    entry.  Without a policy every entry is a candidate; the caller still has
    to prove possession by verifying the tag.  The token header - in
    particular its ``kid`` - is never consulted.
    """

    if isinstance(key, dict):
        if isinstance(policy, dict):
            key_id = policy.get("key_id")
            if isinstance(key_id, str) and key_id:
                if key_id not in key:
                    raise ValueError("server key is unavailable")
                return [_coerce_key(key[key_id])]
        if not key:
            raise ValueError("no key material available")
        return [_coerce_key(value) for value in key.values()]
    return [_coerce_key(key)]


def _name_set(value: Any) -> frozenset[str]:
    """Return the non empty string members of a policy list."""

    if isinstance(value, (str, bytes)):
        return frozenset()
    try:
        items = list(value)
    except TypeError:
        return frozenset()
    return frozenset(
        item for item in items if isinstance(item, str) and item
    )


def _pair_set(value: Any) -> frozenset[tuple[str, str]]:
    """Return the well formed (key management, content encryption) pairs."""

    if isinstance(value, (str, bytes)):
        return frozenset()
    try:
        items = list(value)
    except TypeError:
        return frozenset()
    pairs: set[tuple[str, str]] = set()
    for pair in items:
        if isinstance(pair, (str, bytes)):
            continue
        try:
            left, right = pair
        except (TypeError, ValueError):
            continue
        if (
            isinstance(left, str)
            and left
            and isinstance(right, str)
            and right
        ):
            pairs.add((left, right))
    return frozenset(pairs)


def parse_jwe(token: str) -> dict:
    """Parse a compact token into its header and binary segments.

    The token must be exactly five non empty base64url segments, and the
    protected segment must decode to a JSON object with the alg and enc
    fields.  The returned mapping contains the decoded binary segments as well
    as their original protected, iv and ciphertext text, so the additional
    authenticated data is rebuilt byte for byte.  Malformed input raises
    ValueError.
    """

    if not isinstance(token, str):
        raise ValueError("token must be a string")
    parts = token.split(".")
    if len(parts) != 5:
        raise ValueError("malformed JWE token")
    if not all(_SEGMENT_RE.match(part) for part in parts):
        raise ValueError("malformed JWE token")

    try:
        header = json.loads(_unb64(parts[0]).decode("utf-8"))
    except (binascii.Error, UnicodeError, ValueError) as exc:
        raise ValueError("invalid JWE header") from exc
    if not isinstance(header, dict):
        raise ValueError("JWE header must be a JSON object")
    if not isinstance(header.get("alg"), str) or not header["alg"]:
        raise ValueError("JWE header must declare alg")
    if not isinstance(header.get("enc"), str) or not header["enc"]:
        raise ValueError("JWE header must declare enc")

    try:
        encrypted_key = _unb64(parts[1])
        iv = _unb64(parts[2])
        ciphertext = _unb64(parts[3])
        tag = _unb64(parts[4])
    except (binascii.Error, UnicodeError, ValueError) as exc:
        raise ValueError("invalid JWE segment") from exc

    return {
        "header": header,
        "protected": parts[0],
        "encrypted_key": encrypted_key,
        "iv": iv,
        "ciphertext": ciphertext,
        "tag": tag,
        "iv_segment": parts[2],
        "ciphertext_segment": parts[3],
        "tag_segment": parts[4],
        "raw": token,
    }


def check_algorithms(header: dict, policy: dict) -> bool:
    """Return whether the header algorithms are acceptable.

    The key management algorithm and the content encryption algorithm must
    both come from the server policy, and the combination they form must be
    one the policy declares.  The ``none`` algorithm is never acceptable,
    whether or not a policy mistakenly lists it.
    """

    if not isinstance(header, dict) or not isinstance(policy, dict):
        return False
    alg = header.get("alg")
    enc = header.get("enc")
    if not isinstance(alg, str) or not isinstance(enc, str):
        return False
    if not alg or not enc:
        return False

    # Algorithm downgrade to "none" is always refused.
    if alg == "none" or enc == "none":
        return False

    algorithms = _name_set(policy.get("algorithms"))
    encryptions = _name_set(policy.get("encryptions"))
    allowed_pairs = _pair_set(policy.get("allowed_pairs"))

    if alg not in algorithms or enc not in encryptions:
        return False
    return (alg, enc) in allowed_pairs


def check_parts(token: str) -> bool:
    """Return whether the token has the compact JWE segment layout.

    A token is five non empty base64url segments and the protected segment
    holds a JSON object with alg and enc.
    """

    if not isinstance(token, str) or not token:
        return False
    parts = token.split(".")
    if len(parts) != 5:
        return False
    if not all(_SEGMENT_RE.match(part) for part in parts):
        return False
    try:
        parsed = parse_jwe(token)
    except ValueError:
        return False
    return True


def check_tag(token: str, key: Any) -> bool:
    """Return whether the token carries a valid authentication tag.

    The tag is recomputed from the key material and compared in constant time
    against the tag segment of the token.  The header is not trusted to select
    the key; when several server keys are available the tag must validate
    under one of them.
    """

    try:
        parsed = parse_jwe(token)
        candidates = _candidate_keys(key)
    except (TypeError, ValueError):
        return False

    tag = parsed["tag"]
    if len(tag) != _TAG_LENGTH:
        return False
    aad = _aad(parsed)
    for key_bytes in candidates:
        try:
            cek = _unwrap(key_bytes, parsed["encrypted_key"])
        except ValueError:
            continue
        if hmac.compare_digest(_tag(cek, aad), tag):
            return True
    return False


def check_iv(token: str, store: dict) -> bool:
    """Return whether the token uses a fresh initialization vector.

    The store keeps the initialization vectors already accepted under the
    current key.  A repeated vector is refused; a fresh one is recorded so a
    later token cannot reuse it.  Without a store nothing can be tracked and
    the vector is considered fresh.
    """

    if not check_parts(token):
        return False
    try:
        parsed = parse_jwe(token)
    except ValueError:
        return False

    entry = parsed["iv_segment"]
    if not isinstance(store, dict):
        return True

    seen = store.get("ivs")
    if seen is None:
        seen = []
        store["ivs"] = seen
    if isinstance(seen, set):
        if entry in seen:
            return False
        seen.add(entry)
        return True
    if isinstance(seen, list):
        if entry in seen:
            return False
        seen.append(entry)
        return True
    return False


def _policy_encryption(header: dict, policy: dict) -> str:
    """Return the content encryption the server policy authorizes for use.

    The policy names the permitted content encryption algorithms.  A single
    permitted algorithm is always used.  When a policy permits several, the
    token's (already policy approved and tag authenticated) enc field may
    select among them, but it can never add a suite outside the policy.
    """

    encryptions = _name_set(policy.get("encryptions"))
    if not encryptions:
        raise ValueError("server policy has no content encryption")
    if len(encryptions) == 1:
        return next(iter(encryptions))
    enc = header.get("enc")
    if isinstance(enc, str) and enc in encryptions:
        return enc
    raise ValueError("content encryption is not allowed by the server policy")


def decrypt(token: str, key: Any, policy: dict, store: dict | None = None) -> dict:
    """Decrypt one token under the server policy.

    On success the result carries header, plaintext, protected, kid and
    verified.  A token that violates the policy or fails the integrity check
    raises ValueError and never yields plaintext.

    The server key selected by ``policy['key_id']`` is always used to unwrap
    the content encryption key, whatever the header declares.  When ``store``
    is supplied it is used to refuse replayed initialization vectors.
    """

    parsed = parse_jwe(token)
    header = parsed["header"]

    if not isinstance(policy, dict):
        raise ValueError("server policy is invalid")
    if not check_algorithms(header, policy):
        raise ValueError("algorithm is not allowed by the server policy")

    policy_key_id = policy.get("key_id")
    if not isinstance(policy_key_id, str) or not policy_key_id:
        raise ValueError("server policy does not name a key")

    # The server policy - never the header - selects the key material.
    key_bytes = _candidate_keys(key, policy)[0]

    # Key management always runs with the server key.  A header declaring
    # "none" (or any other algorithm) can never bypass unwrapping.
    cek = _unwrap(key_bytes, parsed["encrypted_key"])

    tag = parsed["tag"]
    if len(tag) != _TAG_LENGTH:
        raise ValueError("token does not carry a valid authentication tag")
    expected = _tag(cek, _aad(parsed))
    if not hmac.compare_digest(expected, tag):
        raise ValueError("integrity check failed")

    if store is not None and not check_iv(token, store):
        raise ValueError("initialization vector has already been used")

    enc = _policy_encryption(header, policy)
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

    key_id = policy.get("key_id")
    if not isinstance(key_id, str) or not key_id:
        issues.append("key_id")

    algorithms = _name_set(policy.get("algorithms"))
    if not algorithms:
        issues.append("algorithms")
    elif "none" in algorithms:
        issues.append("none")

    encryptions = _name_set(policy.get("encryptions"))
    if not encryptions:
        issues.append("encryptions")
    elif "none" in encryptions:
        issues.append("none")

    allowed_pairs = _pair_set(policy.get("allowed_pairs"))
    if not allowed_pairs:
        issues.append("allowed_pairs")
    else:
        for alg, enc in allowed_pairs:
            if (algorithms and alg not in algorithms) or (
                encryptions and enc not in encryptions
            ):
                issues.append("allowed_pairs")
                break
            if alg == "none" or enc == "none":
                issues.append("none")
                break

    if not policy.get("reject_none"):
        issues.append("none")

    if not policy.get("require_tag"):
        issues.append("tag")

    # Keep the documented order while reporting each problem once.
    return list(dict.fromkeys(issues))


def jwe_batch(tokens: list[str], key: Any, policy: dict) -> dict:
    """Decrypt several tokens, reporting each outcome independently.

    The result contains results, ok and failed.  A failing token contributes
    an error entry and does not stop the remaining tokens from being handled.
    Each token is decrypted on its own, with its own initialization vector;
    the shared vector store only exists to reject replays within the batch.
    """

    results: list[dict] = []
    ok = 0
    failed = 0
    store: dict = {"ivs": []}

    for index, token in enumerate(tokens):
        try:
            item = decrypt(token, key, policy, store=store)
        except (TypeError, ValueError) as exc:
            results.append({"ok": False, "index": index, "error": str(exc)})
            failed += 1
            continue
        results.append({"ok": True, "index": index, **item})
        ok += 1

    return {"results": results, "ok": ok, "failed": failed}
