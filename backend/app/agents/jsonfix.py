"""Tolerant parsing of small-model JSON output.

Three failure modes were seen with 3B-7B models: output cut off at the token limit, trailing commas / stray prose, and
the right content in the wrong shape (a claim given as a bare string, evidence_ids as "E1, E2"). `parse_lenient` repairs
the first two and `coerce` normalises the third. Neither invents content: a truncated item is dropped, never completed,
and Pydantic validation plus the citation checker still decide what is accepted.
"""
import json
import re
from typing import Any, List

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _clean(text: str) -> str:
    text = _THINK.sub("", text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.M).strip()
    return text


def _close_truncated(s: str) -> str:
    """Output cut off at the token limit: keep everything up to the last COMPLETE element (a finished value followed by a
    comma, or a closed object/array) and add the missing closers. The unfinished element is dropped, never completed."""
    stack, in_str, esc = [], False, False
    cut, cut_stack = 0, []
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            if len(stack) <= 2:                  # element boundaries only: never keep a half-filled nested item
                cut, cut_stack = i + 1, list(stack)
        elif ch == "," and len(stack) <= 2:
            cut, cut_stack = i, list(stack)
    if cut <= 0:
        raise ValueError("could not repair truncated JSON")
    cand = _TRAILING_COMMA.sub(r"", s[:cut] + "".join(reversed(cut_stack)))
    return json.dumps(json.loads(cand))


def parse_lenient(text: str) -> Any:
    text = _clean(text)
    try:
        return json.loads(text)
    except ValueError:
        pass
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON in model output")
    body = text[start:]
    end = max(body.rfind("}"), body.rfind("]"))
    for cand in ([body[:end + 1]] if end >= 0 else []) + [body]:
        cand = _TRAILING_COMMA.sub(r"\1", cand)
        try:
            return json.loads(cand)
        except ValueError:
            continue
    return json.loads(_close_truncated(body))


# ---- shape normalisation ------------------------------------------------------------------------------------

_EID = re.compile(r"\bE?\s*(\d+)\b", re.I)


def _ids(v: Any) -> List[str]:
    if v is None:
        return []
    items = v if isinstance(v, list) else re.split(r"[,;\s]+", str(v))
    out = []
    for x in items:
        m = _EID.search(str(x))
        if m and f"E{m.group(1)}" not in out:
            out.append(f"E{m.group(1)}")
    return out


def _as_list(v: Any) -> list:
    if v is None or v == "":
        return []
    return v if isinstance(v, list) else [v]


def _pick(d: dict, *names: str, default: Any = None) -> Any:
    for n in names:
        if n in d and d[n] not in (None, ""):
            return d[n]
    return default


def _claim(c: Any) -> Any:
    if isinstance(c, str):
        return {"text": c}
    if not isinstance(c, dict):
        return None
    q = _pick(c, "quote", "quotation", "evidence_quote", default="")
    return {**c, "text": _pick(c, "text", "claim", "statement", default=""),
            "evidence_ids": _ids(_pick(c, "evidence_ids", "evidence_id", "evidence", "sources", "source", default=[])),
            "quote": " ".join(map(str, q)) if isinstance(q, list) else q}


def _objection(o: Any) -> Any:
    if isinstance(o, str):
        return {"issue": o}
    if not isinstance(o, dict):
        return None
    sev = str(_pick(o, "severity", "level", default="low")).strip().lower()
    return {**o, "issue": _pick(o, "issue", "objection", "text", "description", default=""),
            "severity": sev if sev in ("low", "medium", "high") else "low",
            "evidence_ids": _ids(_pick(o, "evidence_ids", "evidence_id", "evidence", default=[]))}


def coerce(data: Any) -> Any:
    """Fix common shape mistakes for the agents' output schemas. Unknown shapes are returned unchanged."""
    if isinstance(data, list):                                 # a bare list: the model dropped the wrapper
        data = {"claims": data} if data and (isinstance(data[0], str) or "text" in data[0] or "claim" in data[0]) \
            else {"objections": data}
    if not isinstance(data, dict):
        return data
    d = dict(data)
    if "claims" in d:
        d["claims"] = [c for c in map(_claim, _as_list(d["claims"])) if c and str(c.get("text", "")).strip()]
    if "objections" in d:
        d["objections"] = [o for o in map(_objection, _as_list(d["objections"])) if o and str(o.get("issue", "")).strip()]
    for k in ("caveats", "topics", "sub_questions"):
        if k in d:
            d[k] = [str(x) for x in _as_list(d[k]) if x]
    if "explanation" in d and not isinstance(d["explanation"], str):
        e = d["explanation"]
        d["explanation"] = "\n".join(map(str, e)) if isinstance(e, list) else json.dumps(e, ensure_ascii=False)
    return d
