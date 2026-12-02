from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng "preference" được cộng dồn (giữ vài phát biểu gần nhất, bỏ trùng) thay vì ghi đè,
# vì người dùng thường bổ sung dần style mong muốn chứ không đính chính nó.
ACCUMULATING_FIELDS = {"response_style": 3}
MAX_FACT_CHARS = 120


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ~4 ký tự/token sau khi chuẩn hoá khoảng trắng.

    Chuỗi rỗng hoặc chỉ có khoảng trắng → 0; mọi chuỗi có nội dung → ít nhất 1.
    Đây là ước lượng để so sánh hai agent trên cùng cách đếm, không phải tokenizer thật.
    """

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


# ---------------------------------------------------------------------------
# Persistent profile (User.md)
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"[\w-]{1,64}")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_PROFILE_LINE = re.compile(r"^- (?P<key>[a-z_]+) \((?P<label>[^)]*)\): (?P<value>.*)$", re.MULTILINE)


def render_profile(facts: dict[str, str]) -> str:
    """Render dict fact thành markdown `User.md` (thứ tự ổn định theo PROFILE_FIELDS)."""

    if not facts:
        return ""
    keys = [k for k in PROFILE_FIELDS if k in facts] + sorted(k for k in facts if k not in PROFILE_FIELDS)
    lines = ["# User Profile", ""]
    for key in keys:
        label = PROFILE_FIELDS.get(key, key)
        lines.append(f"- {key} ({label}): {facts[key]}")
    return "\n".join(lines) + "\n"


def parse_profile(text: str) -> dict[str, str]:
    """Đọc lại dict fact từ markdown do `render_profile` tạo ra."""

    return {m.group("key"): m.group("value").strip() for m in _PROFILE_LINE.finditer(text or "")}


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: mỗi user một file `<root_dir>/<user>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        """Trả về đường dẫn `User.md` của user; từ chối ID có thể thoát khỏi `root_dir`.

        Chỉ chấp nhận chữ/số/`_`/`-` (không có `/`, `\\`, `:`, `.`), nên không thể tạo
        `..`, đường dẫn tuyệt đối hay ổ đĩa Windows. ID có chữ hoa được thêm hậu tố hash để
        `Alice` và `alice` không dùng chung file trên hệ thống file không phân biệt hoa/thường.
        """

        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        uid = unicodedata.normalize("NFC", user_id.strip())
        if not _SAFE_USER_ID.fullmatch(uid) or uid.casefold() in _WINDOWS_RESERVED:
            raise ValueError(f"unsafe user_id: {user_id!r}")
        folder = uid
        if uid != uid.casefold():
            digest = hashlib.sha1(uid.encode("utf-8")).hexdigest()[:8]
            folder = f"{uid.casefold()}-{digest}"
        root = self.root_dir.resolve()
        path = (root / folder / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ thêm một lớp
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" để không đổi "\n" thành "\r\n" trên Windows → file_size nhất quán mọi OS.
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc -------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_fact(self, user_id: str, key: str, value: str) -> bool:
        """Ghi một fact; thay đúng dòng cũ bằng `edit_text` nếu đã có. Trả về True khi đổi."""

        facts = self.facts(user_id)
        if facts.get(key) == value:
            return False
        if key in facts:
            label = PROFILE_FIELDS.get(key, key)
            old_line = f"- {key} ({label}): {facts[key]}"
            new_line = f"- {key} ({label}): {value}"
            if self.edit_text(user_id, old_line, new_line):
                return True
        facts[key] = value
        self.write_text(user_id, render_profile(facts))
        return True

    def apply_updates(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        """Áp dụng kết quả `extract_profile_updates` vào `User.md`; trả về các field đã đổi."""

        if not updates:
            return {}
        facts = self.facts(user_id)
        merged = merge_facts(facts, updates)
        changed = {k: v for k, v in merged.items() if facts.get(k) != v}
        if changed:
            self.write_text(user_id, render_profile(merged))
        return changed


def merge_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Gộp fact mới vào fact cũ: fact thường bị ghi đè (correction), preference được cộng dồn."""

    merged = dict(current)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        limit = ACCUMULATING_FIELDS.get(key)
        if limit and merged.get(key):
            items = [x for x in merged[key].split(" | ") if x and x.casefold() != value.casefold()]
            items.append(value)
            merged[key] = " | ".join(items[-limit:])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Fact extraction
# ---------------------------------------------------------------------------

_QUESTION_END = re.compile(r"(?:\b(?:là gì|gì|ở đâu|đâu|nào|bao nhiêu|không|chưa|phải không)\s*[.!…]*)$")
_QUESTION_START = re.compile(r"^(?:bạn có (?:biết|nhớ)|có phải|liệu)\b", re.IGNORECASE)
_CONDITIONAL_START = re.compile(r"^(?:nếu|giả sử|lỡ|khi nào|lúc đó|lát nữa|sau (?:đó|này))\b", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s+(?:nhưng|chứ|dù|mặc dù|tuy nhiên|song)\s+", re.IGNORECASE)

# Dấu hiệu clause KHÔNG mô tả fact hiện tại: phủ định, quá khứ, nhiễu, đùa, ví dụ.
_NEGATIVE_MARKERS = (
    "không còn", "không sống", "không phải", "không làm", "không ở", "chưa từng", "đã từng", "từng là",
    "lúc đầu", "trước đó", "trước đây", "hồi trước", "ngày xưa", "thông tin cũ", "nghề cũ",
    "đi họp", "họp", "công tác", "du lịch", "ghé", "chỉ là", "đùa", "giỡn", "ví dụ", "nhắc", "đừng",
)

_NAME_PATTERN = re.compile(r"(?:\b(?:mình|tôi|em|tớ)\s+tên(?:\s+là)?|tên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+là)\s+(.+)", re.IGNORECASE)
_LOCATION_CUE = re.compile(r"(?:\bở|\bsống|\btại|\bsang|\bvề|\bđến|\btới|nơi ở(?: hiện tại)?\s+(?:là|vẫn là))\s*$", re.IGNORECASE)
_ROLE_NOUNS = (
    r"engineer|developer|dev|manager|scientist|designer|analyst|researcher|architect|consultant|"
    r"tester|intern|lead|founder|admin|kỹ sư(?:\s+\w+)?|lập trình viên|giáo viên|giảng viên|bác sĩ|"
    r"sinh viên|nhà nghiên cứu|thiết kế"
)
_PROFESSION_PATTERN = re.compile(
    r"(?:\blàm|\blà|\bsang|\bnghề(?:\s+nghiệp)?(?:\s+(?:của\s+)?(?:mình|tôi))?(?:\s+(?:thì\s+)?(?:vẫn\s+|hiện tại\s+)?là)?)\s+"
    r"(?:(?:một|1)\s+)?((?:[A-Za-z0-9+/.#-]+\s+){0,3}?(?:" + _ROLE_NOUNS + r"))\b",
    re.IGNORECASE,
)
_DRINK_PATTERN = re.compile(
    r"(?:đồ uống|thức uống|nước uống)(?:\s+(?:yêu thích|ưa thích|ruột|quen thuộc))?(?:\s+(?:của\s+)?(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+([^,;.!?]+)",
    re.IGNORECASE,
)
_FOOD_PATTERN = re.compile(
    r"(?:món ăn|món)(?:\s+(?:yêu thích|ưa thích|ruột|khoái))(?:\s+(?:của\s+)?(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+([^,;.!?]+)",
    re.IGNORECASE,
)
_PET_PATTERN = re.compile(
    r"\bnuôi\s+(?:một|1|hai|2)?\s*(?:bé|con|chú|em|cô)?\s*([^\s,;.!?]+(?:\s+tên\s+[^\s,;.!?]+)?)",
    re.IGNORECASE,
)
_STYLE_ANCHOR = re.compile(r"(?:trả lời|giải thích|style)", re.IGNORECASE)
_STYLE_KEYWORDS = ("ngắn", "gọn", "bullet", "chi tiết", "ví dụ", "cấu trúc", "từng bước", "dài", "súc tích")
_INTEREST_PATTERN = re.compile(r"(?<!không )(?:thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới))?)\s+(.+)", re.IGNORECASE)
_TECH_TERM = re.compile(r"\b[A-Z][A-Za-z0-9+#.-]*\b")
_BAD_VALUES = {"gì", "đâu", "nào", "ai", "đó", "này", "kia"}


def _is_question(sentence: str) -> bool:
    s = sentence.strip()
    return s.endswith("?") or bool(_QUESTION_START.search(s)) or bool(_QUESTION_END.search(s))


def _is_negative(clause: str) -> bool:
    low = clause.casefold()
    return any(marker in low for marker in _NEGATIVE_MARKERS)


def _clean_value(value: str) -> str:
    value = normalize_text(value).strip(" .,:;!-")
    if len(value) > MAX_FACT_CHARS:
        value = value[:MAX_FACT_CHARS].rsplit(" ", 1)[0]
    return value


def _valid(value: str) -> bool:
    return bool(value) and value.casefold() not in _BAD_VALUES


def _extract_name(clause: str) -> str | None:
    match = _NAME_PATTERN.search(clause)
    if not match:
        return None
    words = []
    for token in match.group(1).split():
        token = token.strip(".,;:!?\"'()")
        if not token or not token[0].isupper():
            break
        words.append(token)
        if len(words) == 4:
            break
    return " ".join(words) or None


def _extract_location(clause: str) -> str | None:
    if _is_negative(clause):
        return None
    found = None
    for name, start in find_known_locations(clause):
        prefix = normalize_text(clause)[:start]
        if _LOCATION_CUE.search(prefix):
            found = name
    return found


def _extract_profession(clause: str) -> str | None:
    if _is_negative(clause):
        return None
    matches = list(_PROFESSION_PATTERN.finditer(clause))
    return _clean_value(matches[-1].group(1)) if matches else None


def _extract_style(sentence: str) -> str | None:
    anchors = list(_STYLE_ANCHOR.finditer(sentence))
    for anchor in reversed(anchors):
        tail = sentence[anchor.start():]
        if any(k in tail.casefold() for k in _STYLE_KEYWORDS):
            return _clean_value(tail)
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định theo `PROFILE_FIELDS`.

    Quy tắc:
    1. Tách câu; bỏ câu hỏi và câu điều kiện/giả định ("Nếu...", "Lát nữa...").
    2. Tách clause theo dấu phẩy và liên từ đối lập ("nhưng", "chứ", "dù") để một câu
       đính chính như "giờ ở Huế chứ không còn ở Đà Nẵng" chỉ giữ vế khẳng định.
    3. Clause có dấu hiệu phủ định/quá khứ/nhiễu ("không còn", "đi họp", "chỉ là câu đùa")
       không được ghi nơi ở/nghề.
    4. Câu sau trong cùng message ghi đè câu trước → correction mới nhất thắng.
    """

    facts: dict[str, str] = {}
    for sentence in split_sentences(message or ""):
        if _is_question(sentence) or _CONDITIONAL_START.search(sentence):
            continue
        low = sentence.casefold()

        for clause in (c.strip() for c in _CLAUSE_SPLIT.split(sentence)):
            if not clause:
                continue
            name = _extract_name(clause)
            if name and _valid(name):
                facts["name"] = name
            location = _extract_location(clause)
            if location:
                facts["location"] = location
            profession = _extract_profession(clause)
            if profession and _valid(profession):
                facts["profession"] = profession

        for key, pattern in (("favorite_drink", _DRINK_PATTERN), ("favorite_food", _FOOD_PATTERN)):
            match = pattern.search(sentence)
            if match:
                value = _clean_value(match.group(1))
                if _valid(value):
                    facts[key] = value

        pet = _PET_PATTERN.search(sentence)
        if pet and "không nuôi" not in low:
            value = _clean_value(pet.group(1))
            if _valid(value):
                facts["pet"] = value

        if "không thích câu trả lời" not in low or "hãy" in low:
            style = _extract_style(sentence)
            if style:
                facts["response_style"] = style

        interest = _INTEREST_PATTERN.search(sentence)
        if interest and not _STYLE_ANCHOR.match(interest.group(1)):
            value = _clean_value(interest.group(1))
            if _TECH_TERM.search(value):
                facts["interests"] = value
    return facts


# ---------------------------------------------------------------------------
# Recall helpers (dùng chung cho Baseline và Advanced để trả lời offline xác định)
# ---------------------------------------------------------------------------

_FIELD_CUES: dict[str, re.Pattern[str]] = {
    "name": re.compile(r"\btên\b", re.IGNORECASE),
    "location": re.compile(r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở|ở [A-ZĐ]", re.IGNORECASE),
    "profession": re.compile(r"nghề|làm gì|công việc", re.IGNORECASE),
    "response_style": re.compile(r"style|kiểu trả lời|cách trả lời|trả lời (?:mình|như)", re.IGNORECASE),
    "interests": re.compile(r"quan tâm|sở thích", re.IGNORECASE),
    "favorite_drink": re.compile(r"đồ uống|thức uống|uống gì", re.IGNORECASE),
    "favorite_food": re.compile(r"món ăn|ăn gì", re.IGNORECASE),
    "pet": re.compile(r"\bnuôi\b|thú cưng|con gì", re.IGNORECASE),
}
_PROFILE_OVERVIEW = re.compile(r"là ai|tóm tắt (?:ngắn )?về mình|giới thiệu về mình", re.IGNORECASE)
_RECALL_VERBS = re.compile(r"nhắc lại|nhớ lại|tóm tắt|cho (?:mình )?biết|là gì|là ai", re.IGNORECASE)


def requested_fields(message: str) -> list[str]:
    """Các field hồ sơ mà câu hỏi/yêu cầu nhắc lại đang hỏi tới (theo thứ tự PROFILE_FIELDS)."""

    text = normalize_text(message)
    fields = [key for key, cue in _FIELD_CUES.items() if cue.search(text)]
    if _PROFILE_OVERVIEW.search(text):
        fields = list(dict.fromkeys(["name", "profession", "interests", *fields]))
    return [k for k in PROFILE_FIELDS if k in fields]


def is_recall_request(message: str) -> bool:
    """True khi message là câu hỏi/yêu cầu nhắc lại fact, không phải câu khẳng định để ghi nhớ."""

    text = normalize_text(message)
    if not requested_fields(text):
        return False
    return any(_is_question(s) for s in split_sentences(text)) or bool(_RECALL_VERBS.search(text))


def facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    """Gộp fact từ các message của user theo thứ tự thời gian (correction sau thắng)."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role", "user") == "user":
            facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
    return facts


def compose_recall_answer(facts: dict[str, str], fields: list[str]) -> str:
    """Câu trả lời xác định chỉ dùng giá trị hiện tại của từng field (không liệt kê fact cũ)."""

    known = [f"{PROFILE_FIELDS[k]}: {facts[k].replace(' | ', '; ')}" for k in fields if facts.get(k)]
    missing = [PROFILE_FIELDS[k].lower() for k in fields if not facts.get(k)]
    parts = []
    if known:
        parts.append("Theo những gì mình nhớ — " + ". ".join(known) + ".")
    if missing:
        parts.append("Mình chưa có thông tin về " + ", ".join(missing) + ".")
    return " ".join(parts) or "Mình chưa có thông tin để trả lời câu này."


# ---------------------------------------------------------------------------
# Summary + compact memory
# ---------------------------------------------------------------------------

NOTE_CHARS = 60


def _snippet(text: str, limit: int = NOTE_CHARS) -> str:
    text = normalize_text(text)
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def _note_lines(messages: list[dict[str, str]], max_items: int) -> list[str]:
    notes = [f"{m.get('role', 'user')}: {_snippet(m.get('content', ''))}" for m in messages if normalize_text(m.get("content", ""))]
    return notes[-max_items:] if max_items > 0 else []


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts: list[str] = []
    if facts:
        parts.append("Facts: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()))
    if notes:
        parts.append("Earlier: " + " / ".join(notes))
    return "\n".join(parts)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic, xác định: fact ổn định trích từ lời user + vài ghi chú ngắn gần nhất.

    Không ghép nguyên văn toàn bộ lịch sử: mỗi ghi chú bị cắt còn ~60 ký tự và chỉ giữ
    `max_items` ghi chú cuối, nên độ dài summary bị chặn dù lịch sử dài bao nhiêu.
    """

    return _render_summary(facts_from_messages(messages), _note_lines(messages, max_items))


@dataclass
class CompactMemoryManager:
    """Compact memory theo thread: giữ nguyên `keep_messages` message gần nhất, nén phần cũ.

    Khi (summary + messages) vượt `threshold_tokens` và có message cũ hơn phần recent, phần cũ
    được chuyển vào summary. Fact trong summary trước được gộp với fact mới (không tóm tắt lại
    từ đầu), nên fact sớm như tên người dùng vẫn sống sót qua nhiều lần compact.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_summary_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []}
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        ctx = self.context(thread_id)
        return estimate_tokens(ctx["summary"]) + sum(estimate_tokens(m["content"]) for m in ctx["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        if self.context_tokens(thread_id) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        keep = max(0, int(self.keep_messages))
        cut = len(messages) - keep
        if cut <= 0:
            return  # không có lịch sử cũ để nén → không tính là một lần compact
        older, recent = messages[:cut], messages[cut:]

        facts: dict[str, str] = dict(thread["facts"])  # type: ignore[arg-type]
        for message in older:
            if message["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(message["content"]))
        notes = (list(thread["notes"]) + _note_lines(older, self.max_summary_notes))[-self.max_summary_notes:]  # type: ignore[arg-type]

        thread["facts"] = facts
        thread["notes"] = notes
        thread["summary"] = _render_summary(facts, notes)
        thread["messages"] = list(recent)
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
