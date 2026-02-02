"""Strip decorative symbols; allow letters, digits, and normal Indonesian punctuation."""
import re
import unicodedata


# Allowed: letters, digits, space, and these punctuation for Indonesian
_ALLOWED_PUNCT = set(".,?!:;()\"'\"'- \t\n\r")
# Unicode categories we keep: Letter (L), Number (N), Punctuation (P), Symbol (S) only for allowed
# We strip: emoji, decorative bullets (•, ├─), warning symbols, etc.


def clean_for_display_and_tts(text: str) -> str:
    """Return text with only letters, digits, allowed punctuation; no emojis/decorative symbols."""
    if not text:
        return ""
    result = []
    for c in text:
        cat = unicodedata.category(c)
        if cat in ("Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Nl", "No"):
            result.append(c)
            continue
        if c in _ALLOWED_PUNCT:
            result.append(c)
            continue
        if cat == "Zs":
            result.append(" ")
            continue
        if cat in ("Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po"):
            if c in _ALLOWED_PUNCT:
                result.append(c)
            continue
        if cat == "Cf":
            continue
        try:
            name = unicodedata.name(c, "")
            if "EMOJI" in name or "BULLET" in name or "BOX DRAWING" in name or "WARNING" in name or "VARIATION SELECTOR" in name:
                continue
        except ValueError:
            pass
        if cat in ("So", "Sm", "Sk", "Sc"):
            continue
    out = "".join(result)
    out = re.sub(r"\s+", " ", out)
    return out.strip() if out != text else out
