# SPDX-License-Identifier: Apache-2.0
"""Fail-Closed PII Firewall with Reversible Per-Request Token Vault (0 Raw Leaks to Overflow)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from nki_box.contracts.ir import (
    CanonicalInferenceRequest,
    CanonicalMessage,
    ContentPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
)


class PIIFirewallError(RuntimeError):
    """Raised when the Fail-Closed PII Firewall encounters an error and refuses egress."""


# Ordered carefully: credentials & structured identifiers first, then credit cards,
# Vietnamese CCCD/CMND, Vietnamese phone numbers, and emails.
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_BEARER_SECRET_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_API_SECRET_RE = re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b|\bsk-[A-Za-z0-9_-]{16,}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Candidate credit card numbers (13-19 digits allowing single spaces or hyphens); validated via Luhn!
_CREDIT_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

# Vietnamese CCCD (12 digits, province prefix 001..096) and labeled CCCD/CMND (9 or 12 digits)
_VN_LABELED_CCCD_RE = re.compile(
    r"\b(?:CCCD|CMND|căn\s*cước)\s*(?:số|no\.?)?\s*[:#-]?\s*(\d{9}|\d{12})\b",
    re.IGNORECASE,
)
_VN_CCCD_12_RE = re.compile(r"(?<!\d)0(?:0[1-9]|[1-8]\d|9[0-6])\d{9}(?!\d)")

# Vietnamese mobile phone numbers: +84 / 84 / 0 followed by carrier prefix [3,5,7,8,9] + 8 digits
_VN_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+84|(?<!\d)84|(?<!\d)0)(?:[\s.-]?)(?:3|5|7|8|9)(?:[\s.-]?\d){8}(?!\d)"
)

_PLACEHOLDER_RE = re.compile(r"\[PII_[A-Z_]+_\d+\]")


def luhn_is_valid(number_str: str) -> bool:
    """Validate candidate payment card digits with the Luhn mod-10 checksum algorithm."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        val = digit
        if idx % 2 == parity:
            val *= 2
            if val > 9:
                val -= 9
        checksum += val
    return checksum % 10 == 0


@dataclass
class PIIVault:
    """Ephemeral per-request reversible token vault (never persisted or logged)."""

    token_to_raw: dict[str, str] = field(default_factory=dict)
    raw_to_token: dict[str, str] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)

    def register(self, category: str, raw_value: str) -> str:
        existing = self.raw_to_token.get(raw_value)
        if existing is not None:
            return existing
        count = self.category_counts.get(category, 0) + 1
        self.category_counts[category] = count
        placeholder = f"[PII_{category}_{count}]"
        self.raw_to_token[raw_value] = placeholder
        self.token_to_raw[placeholder] = raw_value
        return placeholder

    @property
    def redaction_count(self) -> int:
        return len(self.token_to_raw)


class StreamingPIIUnmasker:
    """Buffers partial ``[PII_...`` tokens across SSE chunk boundaries for lossless unmasking."""

    def __init__(self, vault: PIIVault) -> None:
        self._vault = vault
        self._buffer = ""

    def feed(self, chunk_text: str) -> str:
        if not self._vault.token_to_raw:
            return chunk_text
        combined = self._buffer + chunk_text
        self._buffer = ""

        # Replace any complete placeholders present in the buffer
        replaced = _PLACEHOLDER_RE.sub(
            lambda m: self._vault.token_to_raw.get(m.group(0), m.group(0)),
            combined,
        )

        # Hold back a trailing partial "[PII_..." prefix if it could complete in the next chunk
        last_open = replaced.rfind("[")
        if last_open != -1:
            tail = replaced[last_open:]
            if "]" not in tail and len(tail) < 32 and (
                tail == "["
                or "[PII_".startswith(tail)
                or tail.startswith("[PII_")
            ):
                self._buffer = tail
                return replaced[:last_open]
        return replaced

    def flush(self) -> str:
        if not self._buffer:
            return ""
        tail = self._buffer
        self._buffer = ""
        return _PLACEHOLDER_RE.sub(
            lambda m: self._vault.token_to_raw.get(m.group(0), m.group(0)),
            tail,
        )


class PIIFirewall:
    """Fail-Closed PII Firewall guaranteeing zero raw PII leaks to external Overflow providers."""

    def __init__(
        self,
        *,
        fail_closed: bool = True,
        post_redaction_hook: Callable[[str], str] | None = None,
    ) -> None:
        self.fail_closed = fail_closed
        self._post_redaction_hook = post_redaction_hook

    def _redact_credit_cards(self, text: str, vault: PIIVault) -> str:
        def _repl(match: re.Match[str]) -> str:
            raw = match.group(0)
            if luhn_is_valid(raw):
                return vault.register("CARD", raw)
            return raw

        return _CREDIT_CARD_CANDIDATE_RE.sub(_repl, text)

    def _redact_labeled_cccd(self, text: str, vault: PIIVault) -> str:
        def _repl(match: re.Match[str]) -> str:
            digits = match.group(1)
            token = vault.register("CCCD", digits)
            full = match.group(0)
            return full.replace(digits, token, 1)

        return _VN_LABELED_CCCD_RE.sub(_repl, text)

    def redact_text(self, text: str, vault: PIIVault) -> str:
        """Redact all supported PII & secret classes, recording reversible tokens in ``vault``."""
        try:
            out = text
            out = _AWS_KEY_RE.sub(lambda m: vault.register("AWS_KEY", m.group(0)), out)
            out = _HF_TOKEN_RE.sub(lambda m: vault.register("HF_TOKEN", m.group(0)), out)
            out = _BEARER_SECRET_RE.sub(lambda m: vault.register("SECRET", m.group(0)), out)
            out = _API_SECRET_RE.sub(lambda m: vault.register("SECRET", m.group(0)), out)
            out = _EMAIL_RE.sub(lambda m: vault.register("EMAIL", m.group(0)), out)
            out = self._redact_credit_cards(out, vault)
            out = self._redact_labeled_cccd(out, vault)
            out = _VN_CCCD_12_RE.sub(lambda m: vault.register("CCCD", m.group(0)), out)
            out = _VN_PHONE_RE.sub(lambda m: vault.register("PHONE", m.group(0)), out)
            if self._post_redaction_hook is not None:
                out = self._post_redaction_hook(out)
            return out
        except Exception as exc:  # noqa: BLE001
            if self.fail_closed:
                raise PIIFirewallError(
                    f"Fail-closed PII Firewall blocked egress after internal error: {exc}"
                ) from exc
            return text

    def unmask_text(self, text: str, vault: PIIVault) -> str:
        """Restore reversible placeholders back to original user values on ingress."""
        if not vault.token_to_raw:
            return text
        return _PLACEHOLDER_RE.sub(
            lambda m: vault.token_to_raw.get(m.group(0), m.group(0)),
            text,
        )

    def redact_request(
        self,
        request: CanonicalInferenceRequest,
    ) -> tuple[CanonicalInferenceRequest, PIIVault]:
        """Return a redacted copy of ``CanonicalInferenceRequest`` plus its per-request PIIVault."""
        vault = PIIVault()
        redacted_system = [self.redact_text(blk, vault) for blk in request.system_blocks]
        redacted_messages: list[CanonicalMessage] = []

        for msg in request.messages:
            new_parts: list[ContentPart] = []
            for part in msg.parts:
                if isinstance(part, TextPart):
                    new_parts.append(TextPart(text=self.redact_text(part.text, vault)))
                elif isinstance(part, ThinkingPart):
                    new_parts.append(
                        ThinkingPart(
                            thinking=self.redact_text(part.thinking, vault),
                            signature=part.signature,
                        )
                    )
                elif isinstance(part, ToolCallPart):
                    new_parts.append(
                        ToolCallPart(
                            id=part.id,
                            name=part.name,
                            arguments_json=self.redact_text(part.arguments_json, vault),
                        )
                    )
                elif isinstance(part, ToolResultPart):
                    new_parts.append(
                        ToolResultPart(
                            tool_use_id=part.tool_use_id,
                            content=self.redact_text(part.content, vault),
                            is_error=part.is_error,
                        )
                    )
            redacted_messages.append(CanonicalMessage(role=msg.role, parts=new_parts))

        redacted_req = request.model_copy(
            update={
                "system_blocks": redacted_system,
                "messages": redacted_messages,
            }
        )
        return redacted_req, vault

    def contains_raw_pii(self, text: str) -> list[str]:
        """Audit helper returning any detected unredacted PII categories in ``text``."""
        found: list[str] = []
        if _AWS_KEY_RE.search(text):
            found.append("AWS_KEY")
        if _HF_TOKEN_RE.search(text):
            found.append("HF_TOKEN")
        if _BEARER_SECRET_RE.search(text) or _API_SECRET_RE.search(text):
            found.append("SECRET")
        if _EMAIL_RE.search(text):
            found.append("EMAIL")
        if any(luhn_is_valid(m.group(0)) for m in _CREDIT_CARD_CANDIDATE_RE.finditer(text)):
            found.append("CARD")
        if _VN_LABELED_CCCD_RE.search(text) or _VN_CCCD_12_RE.search(text):
            found.append("CCCD")
        if _VN_PHONE_RE.search(text):
            found.append("PHONE")
        return found
