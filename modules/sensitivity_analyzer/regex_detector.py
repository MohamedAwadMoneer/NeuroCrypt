from bisect import bisect_left
import re
import unicodedata
from typing import Literal


PatternLabel = Literal[
    "CREDIT_CARD",
    "API_KEY",
    "PASSWORD",
    "SECRET_TOKEN",
    "PRIVATE_KEY",
    "NATIONAL_ID",
    "EMAIL",
    "PHONE_NUMBER",
    "IBAN",
]
PatternSeverity = Literal["HIGH", "MEDIUM"]

PATTERN_SEVERITY: dict[PatternLabel, PatternSeverity] = {
    "CREDIT_CARD": "HIGH",
    "API_KEY": "HIGH",
    "PASSWORD": "HIGH",
    "SECRET_TOKEN": "HIGH",
    "PRIVATE_KEY": "HIGH",
    "NATIONAL_ID": "HIGH",
    "EMAIL": "MEDIUM",
    "PHONE_NUMBER": "MEDIUM",
    "IBAN": "HIGH",
}

# --------------------------------------------------------------------------
# Normalisation: defeats fullwidth forms (＝, ０-９) and zero-width/soft-hyphen
# insertion inside keywords. Applied once, before every pattern.
# --------------------------------------------------------------------------
_INVISIBLE_RE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")


def _normalize(text: str) -> str:
    return _INVISIBLE_RE.sub("", unicodedata.normalize("NFKC", text))


# --------------------------------------------------------------------------
# Shared building blocks.
# _L/_R replace \b so that ENV-style names (DB_PASSWORD, SERVICE_TOKEN) match,
# while still rejecting PASSWORDS / TOKENS-style longer words.
# _SEP accepts an optional closing quote before the separator (JSON/YAML) and
# also the "=>" form.
# --------------------------------------------------------------------------
_L = r"(?<![A-Za-z0-9])"
_R = r"(?![A-Za-z0-9])"
_SEP = r"[\"']?\s*(?:[:=]|=>)\s*"

# --- Credit cards: 13-19 digits, optional single space/dot/dash separators.
_CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ .-]?){12,18}\d(?!\d)")
_CARD_SEPARATOR_RE = re.compile(r"[ .-]")

# --- Phones. The first form needs separators; the other two catch compact forms.
_PHONE_NUMBER_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?"
    r"(?:\(?\d{2,4}\)?[\s.-]+)\d{3,4}[\s.-]+\d{3,4}"
    r"(?![\w-])"
)
_EG_MOBILE_RE = re.compile(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}(?!\d)")
_E164_RE = re.compile(r"(?<![\w+])\+[1-9]\d{7,14}(?!\d)")

# --- Email: every quantifier is bounded, so scanning is O(64 * n), not O(n^2).
_EMAIL_RE = re.compile(
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+"
)
_CREDENTIAL_SECRET_VALUE = (
    r"(?P<value>"
    r"(?=[A-Za-z0-9!@#$%^&*+-]{8,128}(?:$|[\s.,;]))"
    r"(?=[A-Za-z0-9!@#$%^&*+-]{0,128}[A-Z])"
    r"(?=[A-Za-z0-9!@#$%^&*+-]{0,128}[a-z])"
    r"(?=[A-Za-z0-9!@#$%^&*+-]{0,128}[0-9!@#$%^&*+-])"
    r"[A-Za-z0-9][A-Za-z0-9!@#$%^&*+-]{7,127})"
)
_LOGIN_EMAIL_SECRET_RE = re.compile(
    r"(?i:login)[ \t]*:[ \t]*"
    + _EMAIL_RE.pattern
    + r"[ \t]*/[ \t]*"
    + _CREDENTIAL_SECRET_VALUE
)
_CREDENTIALS_EMAIL_PASSWORD_RE = re.compile(
    r"(?i:credentials?)[^\r\n;]{0,80}?\bemail\b[ \t]*[:=]?[ \t]*"
    + _EMAIL_RE.pattern
    + r"[ \t]*[,;][ \t]*(?i:password)[ \t]*"
    + r"(?:(?i:is)[ \t]+|[:=][ \t]*)?"
    + _CREDENTIAL_SECRET_VALUE
)
_CREDENTIAL_PAIR_HINTS = ("login", "credential")

# --- National identifiers: Egyptian 14-digit ID (century, YYMMDD) and US SSN.
_NATIONAL_ID_RES = (
    re.compile(
        r"(?<!\d)[23]\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{7}(?!\d)"
    ),
    re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"),
)
_NATIONAL_ID_RE = re.compile(
    "(?:" + "|".join(pattern.pattern for pattern in _NATIONAL_ID_RES) + ")"
)

# --- API keys: vendor-specific formats plus keyword=value (JSON-aware).
_API_KEY_RES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(
        _L
        + r"(?:api[_-]?key|client[_-]?secret|secret[_-]?key)"
        + _R
        + _SEP
        + r"[\"']?[A-Za-z0-9/+=._-]{12,}",
        re.IGNORECASE,
    ),
)
_API_KEY_HINTS = (
    "akia",
    "asia",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "ghe_",
    "sk_live_",
    "sk_test_",
    "aiza",
    "xoxa-",
    "xoxb-",
    "xoxp-",
    "xoxr-",
    "xoxs-",
    "api_key",
    "api-key",
    "apikey",
    "client_secret",
    "client-secret",
    "clientsecret",
    "secret_key",
    "secret-key",
    "secretkey",
)

# --- Passwords. `open` covers an unterminated quote (password="abc).
_PASSWORD_PATTERN = re.compile(
    _L
    + r"(?:password|passwd|pwd|passphrase)"
    + _R
    + _SEP
    + r"(?:'(?P<single>[^']*)'"
    r"|\"(?P<double>[^\"]*)\""
    r"|(?P<bare>[^\s&,;'\"]+)"
    r"|(?P<open>['\"][^\s&,;]+))",
    re.IGNORECASE,
)
# Fail-closed choice: bare runs of "x" are NOT treated as masks any more,
# because "xxxxxxxx" is a legal password.
_MASKED_PASSWORD_PATTERN = re.compile(
    r"(?:[*\u2022\u25cf#_]+|<redacted>|\[redacted\]|redacted|masked|<hidden>)",
    re.IGNORECASE,
)

# Natural-language password values are bounded to 32 words of at most 128
# characters each. Arabic-Indic numerals remain valid value characters.
_PASSWORD_PHRASE_VALUE = (
    r"""["']?(?P<value>[^\s,;.!?'"]{1,128}"""
    r"""(?:[ \t]+[^\s,;.!?'"]{1,128}){0,31})["']?"""
)
_NATURAL_PASSWORD_RES = (
    re.compile(
        _L
        + r"(?:(?:my|the)[ \t]+)?(?:password|pass|passcode|pwd)"
        + _R
        + r"(?:[ \t]+(?:is|was)(?![A-Za-z0-9])|[ \t]*=)[ \t]*"
        + _PASSWORD_PHRASE_VALUE,
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?:"
        r"الباسورد[ \t]+بتاعي[ \t]+"
        r"|(?:كلمة[ \t]+(?:السر|المرور)|الباسورد|الرقم[ \t]+السري)"
        r"[ \t]*(?:(?:هي|هو)(?!\w)|[:=])[ \t]*"
        r")"
        + _PASSWORD_PHRASE_VALUE
    ),
    re.compile(
        r"(?<!\w)الرقم[ \t]+السري[ \t]+بتاع[ \t]+"
        r"(?:[\u0600-\u06FF]{1,32}[ \t]+){1,3}"
        r"هو(?!\w)[ \t]*"
        + _PASSWORD_PHRASE_VALUE
    ),
)
_NATURAL_PASSWORD_WORD_HINTS = (
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "passcode",
    "pass",
)
_NATURAL_PASSWORD_ARABIC_HINTS = (
    "كلمة السر",
    "كلمة المرور",
    "الباسورد",
    "الرقم السري",
)

# --- Tokens.
_SECRET_TOKEN_RES = (
    re.compile(
        _L
        + r"(?:secret[_-]?token|access[_-]?token|auth[_-]?token|"
        r"refresh[_-]?token|id[_-]?token|session[_-]?id|token)"
        + _R
        + _SEP
        + r"[\"']?[A-Za-z0-9._~+/-]{8,}",
        re.IGNORECASE,
    ),
    re.compile(r"\bbearer\s+[A-Za-z0-9._~+/-]{12,}", re.IGNORECASE),
    # JWT: header.payload.signature (signature may be empty for alg=none).
    re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*"),
)
_SECRET_TOKEN_ASSIGNMENT_HINTS = (
    "secret_token",
    "secret-token",
    "secrettoken",
    "access_token",
    "access-token",
    "accesstoken",
    "auth_token",
    "auth-token",
    "authtoken",
    "refresh_token",
    "refresh-token",
    "refreshtoken",
    "id_token",
    "id-token",
    "idtoken",
    "session_id",
    "session-id",
    "sessionid",
    "token",
)

# --- PEM / OpenSSH / PGP private key blocks.
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
)

# --- IBAN: ISO 13616 length limits, then MOD-97 validation.
_IBAN_RE = re.compile(
    r"(?<![A-Z0-9])(?P<candidate>[A-Z]{2}[0-9]{2}(?:[ \t]?[A-Z0-9]){11,30})"
    r"(?![A-Z0-9])",
    re.IGNORECASE | re.ASCII,
)


def _passes_luhn(number: str) -> bool:
    """Return whether the supplied digit sequence passes the Luhn checksum."""
    digits = [int(character) for character in number if character.isdigit()]
    checksum = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return bool(digits) and checksum % 10 == 0


def _passes_iban_checksum(candidate: str) -> bool:
    """Validate an IBAN candidate using the streaming MOD-97 algorithm."""
    compact = candidate.replace(" ", "").replace("\t", "").upper()
    if not 15 <= len(compact) <= 34:
        return False

    rearranged = compact[4:] + compact[:4]
    remainder = 0
    for character in rearranged:
        if "0" <= character <= "9":
            remainder = (remainder * 10 + ord(character) - ord("0")) % 97
        elif "A" <= character <= "Z":
            remainder = (remainder * 100 + ord(character) - ord("A") + 10) % 97
        else:
            return False
    return remainder == 1


def _card_candidate_is_valid(candidate: str) -> bool:
    """Check the whole candidate and every run of whole digit groups.

    Group-aligned sub-runs defeat prefix padding such as "12 4111111111111111"
    without the false-positive explosion of testing every digit window.
    """
    groups = [g for g in _CARD_SEPARATOR_RE.split(candidate) if g]
    digit_groups = [
        "".join(character for character in group if character.isdigit())
        for group in groups
    ]
    if not digit_groups:
        return False

    group_bounds: list[tuple[int, int]] = []
    position = 0
    for group in digit_groups:
        group_bounds.append((position, position + len(group)))
        position += len(group)
    digits = "".join(digit_groups)

    plain_prefix = [0]
    doubled_even_prefix = [0]
    doubled_odd_prefix = [0]
    for index, character in enumerate(digits):
        digit = int(character)
        doubled = digit * 2
        if doubled > 9:
            doubled -= 9
        difference = doubled - digit
        plain_prefix.append(plain_prefix[-1] + digit)
        doubled_even_prefix.append(
            doubled_even_prefix[-1] + (difference if index % 2 == 0 else 0)
        )
        doubled_odd_prefix.append(
            doubled_odd_prefix[-1] + (difference if index % 2 == 1 else 0)
        )

    for start_group, (start, _) in enumerate(group_bounds):
        for end_group in range(start_group, len(group_bounds)):
            _, end = group_bounds[end_group]
            length = end - start
            if length > 19:
                break
            if length < 13:
                continue

            last_digit_parity = (end - 1) % 2
            doubled_prefix = (
                doubled_odd_prefix
                if last_digit_parity == 0
                else doubled_even_prefix
            )
            checksum = (
                plain_prefix[end]
                - plain_prefix[start]
                + doubled_prefix[end]
                - doubled_prefix[start]
            )
            if checksum % 10 == 0:
                return True
    return False


def _has_natural_password_hint(lowered_text: str) -> bool:
    for hint in _NATURAL_PASSWORD_WORD_HINTS:
        start = 0
        while True:
            index = lowered_text.find(hint, start)
            if index < 0:
                break
            end = index + len(hint)
            left_is_word = (
                index > 0
                and lowered_text[index - 1].isascii()
                and lowered_text[index - 1].isalnum()
            )
            right_is_word = (
                end < len(lowered_text)
                and lowered_text[end].isascii()
                and lowered_text[end].isalnum()
            )
            if not left_is_word and not right_is_word:
                return True
            start = index + 1
    return any(hint in lowered_text for hint in _NATURAL_PASSWORD_ARABIC_HINTS)


def _contains_unmasked_password(text: str, lowered_text: str) -> bool:
    """Find populated password assignments while ignoring fully masked values."""
    if not _has_natural_password_hint(lowered_text):
        return False

    for match in _PASSWORD_PATTERN.finditer(text):
        if match.group("single") is not None:
            raw = match.group("single")
        elif match.group("double") is not None:
            raw = match.group("double")
        elif match.group("bare") is not None:
            raw = match.group("bare")
        else:
            raw = (match.group("open") or "")[1:]
        value = raw.strip()
        if value and not _MASKED_PASSWORD_PATTERN.fullmatch(value):
            return True

    for pattern in _NATURAL_PASSWORD_RES:
        for match in pattern.finditer(text):
            value = match.group("value").strip()
            if value and not _MASKED_PASSWORD_PATTERN.fullmatch(value):
                return True
    return False


def _contains_email_credential_pair(text: str, lowered_text: str) -> bool:
    """Detect a populated password alongside an email in a login record."""
    if "@" not in text or not any(
        hint in lowered_text for hint in _CREDENTIAL_PAIR_HINTS
    ):
        return False
    return bool(
        _LOGIN_EMAIL_SECRET_RE.search(text)
        or _CREDENTIALS_EMAIL_PASSWORD_RE.search(text)
    )


def _overlaps_any(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    start, end = span
    # `spans` comes from finditer, so it is ordered and non-overlapping.
    index = bisect_left(spans, (end,))
    return index > 0 and spans[index - 1][1] > start


def detect_patterns(text: str) -> list[PatternLabel]:
    """Return the unique sensitive pattern labels detected in text."""
    if not isinstance(text, str) or not text:
        return []

    text = _normalize(text)
    lowered_text = text.lower()
    found: set[PatternLabel] = set()

    card_matches = list(_CREDIT_CARD_RE.finditer(text))
    card_spans = [match.span() for match in card_matches]
    card_validity_cache: dict[str, bool] = {}
    for match in card_matches:
        candidate = match.group()
        if candidate not in card_validity_cache:
            card_validity_cache[candidate] = _card_candidate_is_valid(candidate)
        if card_validity_cache[candidate]:
            found.add("CREDIT_CARD")
            break

    if any(
        _passes_iban_checksum(match.group("candidate"))
        for match in _IBAN_RE.finditer(text)
    ):
        found.add("IBAN")

    if any(hint in lowered_text for hint in _API_KEY_HINTS) and any(
        pattern.search(text) for pattern in _API_KEY_RES
    ):
        found.add("API_KEY")

    if _contains_unmasked_password(text, lowered_text) or _contains_email_credential_pair(
        text,
        lowered_text,
    ):
        found.add("PASSWORD")

    has_token_assignment = any(
        hint in lowered_text for hint in _SECRET_TOKEN_ASSIGNMENT_HINTS
    )
    has_bearer_hint = "bearer" in lowered_text
    has_jwt_hint = ".eyj" in lowered_text
    if (
        (has_token_assignment and _SECRET_TOKEN_RES[0].search(text))
        or (has_bearer_hint and _SECRET_TOKEN_RES[1].search(text))
        or (has_jwt_hint and _SECRET_TOKEN_RES[2].search(text))
    ):
        found.add("SECRET_TOKEN")

    if _PRIVATE_KEY_RE.search(text):
        found.add("PRIVATE_KEY")

    if _NATIONAL_ID_RE.search(text):
        found.add("NATIONAL_ID")

    if _EMAIL_RE.search(text):
        found.add("EMAIL")

    # Card-shaped numbers are excluded so a failed Luhn check cannot become a phone hit.
    for phone_re in (_PHONE_NUMBER_RE, _EG_MOBILE_RE, _E164_RE):
        if any(
            not _overlaps_any(match.span(), card_spans)
            for match in phone_re.finditer(text)
        ):
            found.add("PHONE_NUMBER")
            break

    return [label for label in PATTERN_SEVERITY if label in found]