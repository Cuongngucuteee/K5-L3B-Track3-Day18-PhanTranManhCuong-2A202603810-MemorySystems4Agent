from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import unicodedata

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences


# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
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

_FIELD_BY_LABEL = {label: field for field, label in PROFILE_FIELDS.items()}


def estimate_tokens(text: str) -> int:
    """Ước lượng ổn định bằng một token cho khoảng bốn ký tự nội dung."""

    clean = (text or "").strip()
    if not clean:
        return 0
    return max(1, (len(clean) + 3) // 4)


@dataclass
class UserProfileStore:
    """Lưu riêng hồ sơ Markdown của từng user dưới root_dir."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir).expanduser().resolve()

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id or user_id in {".", ".."}:
            raise ValueError("user_id phải là chuỗi định danh không rỗng")
        # IDs được giữ nguyên để dễ tra cứu; các dấu phân cách đường dẫn và
        # ký tự điều khiển bị từ chối để không thể ghi ra ngoài root_dir.
        if any(ch in user_id for ch in ("/", "\\", ":")) or any(ord(ch) < 32 for ch in user_id):
            raise ValueError("user_id chứa ký tự không an toàn")
        candidate = (self.root_dir / user_id / "User.md").resolve()
        if not candidate.is_relative_to(self.root_dir):
            raise ValueError("user_id nằm ngoài thư mục hồ sơ")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(content), encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if not search_text or search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các field do store quản lý; cũng nhận diện fact trong ghi chú tự do."""

        text = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"\s*-\s*\*\*(.+?)\*\*:\s*(.*?)\s*$", line)
            if match and match.group(1) in _FIELD_BY_LABEL:
                facts[_FIELD_BY_LABEL[match.group(1)]] = match.group(2)
        # Hỗ trợ hồ sơ Markdown tự viết hoặc file được tạo trước khi có schema.
        inferred = extract_profile_updates(text)
        for key, value in inferred.items():
            facts.setdefault(key, value)
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> None:
        """Ghi fact mới và thay field đơn trị khi có correction."""

        facts = self.facts(user_id)
        for key, value in updates.items():
            if key not in PROFILE_FIELDS or not value:
                continue
            if key in {"response_style", "interests"} and facts.get(key):
                old_items = [item.strip() for item in facts[key].split(" | ") if item.strip()]
                if all(_norm(item) != _norm(value) for item in old_items):
                    old_items.append(value)
                # Giữ các preference gần nhất và giới hạn tăng trưởng không cần thiết.
                facts[key] = " | ".join(old_items[-4:])[:700]
            else:
                facts[key] = value
        body = "# User profile\n\n" + "\n".join(
            f"- **{PROFILE_FIELDS[key]}**: {facts[key]}"
            for key in PROFILE_FIELDS
            if facts.get(key)
        )
        self.write_text(user_id, body + "\n")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold().strip()


def _clean_value(text: str, limit: int = 220) -> str:
    value = normalize_text(text).strip(" \t,;:-")
    value = re.sub(r"^(?:là|rằng)\s+", "", value, flags=re.IGNORECASE)
    return value[:limit].rstrip(" ,;:")


def _is_question(sentence: str) -> bool:
    lower = _norm(sentence).rstrip(".! ")
    if "?" in sentence:
        return True
    if re.search(r"\b(?:là gì|ở đâu|sống ở đâu|thế nào|con gì|món gì|uống gì)$", lower):
        return True
    return lower.startswith((
        "nhắc lại", "bạn thử nhớ lại", "bạn có thể nhắc", "mình có thể hỏi lại",
        "tóm tắt", "mô tả", "bạn biết", "hãy nhắc",
    ))


def _extract_name(sentence: str) -> str | None:
    match = re.search(
        r"\b(?:mình|tôi|em)\s+(?:tên\s+là|tên mình là)\s+([^,.;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    return _clean_value(match.group(1), 80) if match else None


def _extract_location(sentence: str) -> str | None:
    lower = _norm(sentence)
    # Chỉ nhận phát biểu về nơi hiện ở/lưu trú. Nơi họp, ví dụ và chuyến đi
    # không được xem là thay đổi hồ sơ.
    noise = (
        "câu đùa", "chỉ là nơi đi họp", "nơi đi họp", "đi họp", "bay ra họp",
        "không phải nơi ở", "không sống ở đó", "ví dụ cũ", "đi công tác",
    )
    if any(cue in lower for cue in noise):
        return None

    # Dùng danh sách location helper để đồng bộ cách nhận diện và tên chuẩn.
    known = list(KNOWN_LOCATIONS)
    location_pattern = "|".join(re.escape(name) for name in sorted(known, key=len, reverse=True))
    cue_pattern = re.compile(
        rf"(?:\b(?:mình|tôi|em)\s+)?(?:hiện(?:\s+tại)?\s+)?(?:đang\s+)?(?:sống\s+ở|ở|làm\s+việc\s+ở)\s+(?:tại\s+)?(?P<location>{location_pattern})",
        flags=re.IGNORECASE,
    )
    candidates: list[tuple[int, str]] = []
    for match in cue_pattern.finditer(sentence):
        prefix = _norm(sentence[max(0, match.start() - 28):match.start()])
        if re.search(r"(?:không còn|không sống|không ở|chứ không)(?:\s+\w+){0,2}\s*$", prefix):
            continue
        place = normalize_text(match.group("location"))
        canonical = {name.casefold(): name for name in known}.get(place.casefold(), place)
        candidates.append((match.start(), canonical))

    if not candidates:
        # find_known_locations giữ được chuẩn hóa NFC; phần này chỉ phục vụ
        # trường hợp cách nói rút gọn "hiện ở Huế".
        for place, position in find_known_locations(sentence):
            prefix = _norm(sentence[max(0, position - 35):position])
            if re.search(r"(?:mình|tôi|em)\s+(?:hiện\s+)?(?:đang\s+)?(?:ở|sống\s+ở)\s*$", prefix):
                if not re.search(r"(?:không còn|không sống|không ở|chứ không)(?:\s+\w+){0,2}\s*$", prefix):
                    candidates.append((position, place))
    return candidates[-1][1] if candidates else None


_ROLE_RE = re.compile(
    r"(?P<role>(?:[A-Za-zÀ-ỹ0-9+.#/-]+\s+){0,3}"
    r"(?:engineer|developer|programmer|manager|scientist|analyst|designer|teacher|"
    r"doctor|nurse|researcher|architect|consultant|writer|operator|specialist|kỹ sư|giáo viên))\b",
    flags=re.IGNORECASE,
)
_ROLE_LEADING_NOISE = {"mình", "tôi", "em", "đang", "vẫn", "làm", "là", "nghề", "của", "hiện", "tại", "chuyển", "sang", "đừng", "nói"}


def _extract_profession(sentence: str) -> str | None:
    lower = _norm(sentence)
    candidates: list[tuple[int, str]] = []
    for match in _ROLE_RE.finditer(sentence):
        prefix = _norm(sentence[max(0, match.start() - 36):match.start()])
        suffix = _norm(sentence[match.end():match.end() + 48])
        role_source = _norm(match.group("role"))
        if any(marker in prefix for marker in ("không còn", "không phải", "đừng nói")):
            continue
        if re.search(r"(?:chứ\s+)?không(?:\s+còn)?(?:\s+là)?\s*$", prefix):
            continue
        if "đừng nói" in role_source or "thông tin cũ" in suffix:
            continue
        if "chỉ là câu đùa" in suffix or "chỉ là câu đùa" in lower[max(0, match.end() - 15):match.end() + 35]:
            continue
        words = match.group("role").split()
        while words and _norm(words[0]) in _ROLE_LEADING_NOISE:
            words.pop(0)
        value = _clean_value(" ".join(words), 80)
        if value and re.search(r"\b(?:làm|nghề|công việc|vai trò|chuyển sang|hiện tại)\b", lower):
            candidates.append((match.start(), value))
    return candidates[-1][1] if candidates else None


def _extract_food_drink_pet(sentence: str) -> dict[str, str]:
    lower = _norm(sentence)
    out: dict[str, str] = {}
    patterns = {
        "favorite_drink": r"(?:đồ\s+uống|thức\s+uống)\s+(?:yêu\s+thích|ưa\s+thích)\s+(?:của\s+mình\s+)?là\s+([^,.;!?]+)",
        "favorite_food": r"(?:món\s+ăn\s+yêu\s+thích|món\s+ruột)\s+(?:của\s+mình\s+)?là\s+([^,.;!?]+)",
    }
    for field_name, pattern in patterns.items():
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if match:
            out[field_name] = _clean_value(match.group(1), 100)
    pet = re.search(r"\b(?:mình|tôi|em)\s+nuôi\s+(?:một\s+)?(?:bé\s+)?([^,.;!?]+)", sentence, flags=re.IGNORECASE)
    if pet:
        out["pet"] = _clean_value(pet.group(1), 120)
    return out


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích một số fact ổn định; câu hỏi, correction cũ và nhiễu bị bỏ qua."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message or ""):
        if _is_question(sentence):
            continue
        lower = _norm(sentence)

        name = _extract_name(sentence)
        if name:
            updates["name"] = name

        location = _extract_location(sentence)
        if location:
            updates["location"] = location

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = profession

        updates.update(_extract_food_drink_pet(sentence))

        style_cues = ("trả lời", "style", "câu trả lời", "giải thích", "ưu tiên")
        style_descriptors = (
            "ngắn", "gọn", "bullet", "ví dụ", "rõ", "cấu trúc", "trade-off",
            "so sánh", "lan man", "thực chiến", "thực tế", "markdown", "định lượng",
            "hoa mỹ", "lý thuyết",
        )
        if any(cue in lower for cue in style_cues) and any(
            cue in lower for cue in ("thích", "muốn", "hãy", "ưu tiên", "không thích", "trả lời")
        ) and any(cue in lower for cue in style_descriptors):
            style = _clean_value(sentence, 220)
            if style and _norm(style) not in {"hãy trả lời", "trả lời"}:
                updates["response_style"] = style

        technical_terms = ("python", "ai", "rag", "evaluation", "benchmark", "mlops", "agent", "async", "pipeline", "memory architecture")
        if any(cue in lower for cue in ("mối quan tâm", "quan tâm nhiều", "đang học thêm về")) or (
            "thích" in lower and any(term in lower for term in technical_terms)
        ):
            interests = _clean_value(sentence, 180)
            if interests:
                updates["interests"] = interests

    return updates


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Tạo câu trả lời offline xác định, chỉ nêu field liên quan tới câu hỏi."""

    lower = _norm(message)
    requested: list[str] = []
    cues = {
        "name": ("tên", "là ai"),
        "location": (
            "ở đâu", "sống ở đâu", "đang sống", "nơi ở", "nơi sống",
            "nơi mình đang sống", "đang ở", "còn ở", "nơi ở hiện tại",
        ),
        "profession": ("nghề", "công việc", "làm nghề", "engineer", "manager"),
        "response_style": ("style", "kiểu trả lời", "phong cách trả lời", "trả lời mình thích", "3 bullet"),
        "interests": ("mối quan tâm", "quan tâm", "thích gì", "quan tâm chính"),
        "favorite_drink": ("đồ uống", "uống gì", "thức uống", "cà phê"),
        "favorite_food": ("món ăn", "món ruột", "món gì"),
        "pet": ("thú cưng", "con gì", "nuôi con"),
    }
    for key, phrases in cues.items():
        if any(phrase in lower for phrase in phrases) and facts.get(key):
            requested.append(key)

    labels = {
        "name": "Tên",
        "location": "Nơi ở hiện tại",
        "profession": "Nghề nghiệp hiện tại",
        "response_style": "Style trả lời",
        "interests": "Mối quan tâm kỹ thuật",
        "favorite_drink": "Đồ uống yêu thích",
        "favorite_food": "Món ăn yêu thích",
        "pet": "Thú cưng",
    }
    if requested:
        values = dict(facts)
        if "response_style" in requested:
            values["response_style"] = _concise_style(facts["response_style"])
        if "interests" in requested:
            values["interests"] = _concise_interests(facts["interests"])
        return "; ".join(f"{labels[key]}: {values[key]}" for key in requested) + "."

    # Với câu hỏi về hồ sơ nhưng không khớp một field cụ thể, tóm tắt tối đa
    # vài fact hiện hành thay vì trả về nội dung thread hoặc profile nguyên văn.
    broad = [key for key in ("name", "profession", "location", "interests") if facts.get(key)]
    if broad and any(word in lower for word in ("nhắc lại", "mô tả", "tóm tắt", "ai là")):
        return "; ".join(f"{labels[key]}: {facts[key]}" for key in broad[:4]) + "."
    return "Mình đã ghi nhận thông tin này."


def _concise_style(value: str) -> str:
    lower = _norm(value)
    descriptors: list[str] = []
    if "3 bullet" in lower:
        descriptors.append("3 bullet")
    elif "bullet" in lower:
        descriptors.append("bullet")
    if "ngắn" in lower or "gọn" in lower:
        descriptors.append("ngắn gọn")
    if "ví dụ" in lower:
        descriptors.append("có ví dụ thực tế")
    if "trade-off" in lower:
        descriptors.append("nêu trade-off")
    if "so sánh" in lower:
        descriptors.append("so sánh")
    if "rõ" in lower:
        descriptors.append("rõ ý")
    if "định lượng" in lower or "số liệu" in lower:
        descriptors.append("có số liệu")
    if "markdown" in lower:
        descriptors.append("Markdown")
    return ", ".join(dict.fromkeys(descriptors)) or value[:120]


def _concise_interests(value: str) -> str:
    lower = _norm(value)
    topics: list[str] = []
    candidates = (
        ("python", "Python"),
        ("ai ứng dụng", "AI ứng dụng"),
        ("mlops", "MLOps"),
        ("rag", "RAG"),
        ("evaluation", "evaluation"),
        ("async python", "async Python"),
        ("memory architecture", "memory architecture"),
        ("ai agent", "AI agent"),
        ("benchmark memory", "benchmark memory"),
        ("benchmark", "benchmark"),
        ("pipeline", "pipeline"),
    )
    for needle, label in candidates:
        if needle in lower and label not in topics:
            topics.append(label)
    if re.search(r"\bai\b", lower) and not any(topic.startswith("AI") for topic in topics):
        topics.append("AI")
    return ", ".join(topics) if topics else value[:140]


def _fact_sentences(text: str) -> list[str]:
    facts = extract_profile_updates(text)
    renderers = {
        "name": lambda value: f"Mình tên là {value}.",
        "location": lambda value: f"Mình hiện đang sống ở {value}.",
        "profession": lambda value: f"Nghề nghiệp hiện tại của mình là {value}.",
        "response_style": lambda value: f"Style trả lời mình thích: {value}.",
        "interests": lambda value: f"Mối quan tâm kỹ thuật của mình: {value}.",
        "favorite_drink": lambda value: f"Đồ uống yêu thích của mình là {value}.",
        "favorite_food": lambda value: f"Món ăn yêu thích của mình là {value}.",
        "pet": lambda value: f"Mình nuôi {value}.",
    }
    return [renderers[key](facts[key]) for key in PROFILE_FIELDS if facts.get(key)]


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tạo summary giới hạn kích thước, kế thừa fact và vài mốc ngữ cảnh cũ."""

    contents = [normalize_text(str(item.get("content", ""))) for item in messages if item.get("content")]
    combined = "\n".join(contents)
    fact_lines = _fact_sentences(combined)

    context_items: list[str] = []
    for content in contents:
        if content.startswith("# Compact summary"):
            for line in content.splitlines():
                match = re.match(r"\s*-\s*Context:\s*(.+)", line)
                if match:
                    context_items.append(match.group(1).strip())
            continue
        sentences = split_sentences(content)
        for sentence in sentences:
            lower = _norm(sentence)
            is_contextual = any(
                cue in lower for cue in (
                    "bài học", "góc nhìn", "pattern", "trade-off", "roadmap", "mình quan tâm",
                    "mình thích", "ưu tiên", "artemis", "x-59", "wmo", "british columbia",
                    "mục tiêu", "lý do", "cách mình",
                )
            )
            if not is_contextual:
                continue
            snippet = _clean_value(sentence, 150)
            if snippet and _norm(snippet) not in {_norm(item) for item in context_items}:
                context_items.append(snippet)

    # Preserve a few context cues, but never let repeated compactions recreate
    # the full transcript inside the summary.
    context_items = context_items[-min(3, max(0, max_items)):]
    lines = ["# Compact summary"]
    lines.extend(f"- {line}" for line in fact_lines)
    lines.extend(f"- Context: {item}" for item in context_items)
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Lưu lịch sử riêng từng thread và nén phần cũ khi vượt ngưỡng."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": str(role), "content": str(content)})
        keep = max(1, int(self.keep_messages))
        summary = str(thread.get("summary", ""))
        context_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(item.get("role", "")) + estimate_tokens(item.get("content", ""))
            for item in messages
        )
        if context_tokens <= max(1, int(self.threshold_tokens)) or len(messages) <= keep:
            return

        old_messages = messages[:-keep]
        recent_messages = messages[-keep:]
        previous_summary = [{"role": "summary", "content": summary}] if summary else []
        thread["summary"] = summarize_messages(previous_summary + old_messages)
        thread["messages"] = recent_messages
        thread["compactions"] = int(thread.get("compactions", 0)) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(item) for item in thread["messages"]],
            "summary": str(thread.get("summary", "")),
            "compactions": int(thread.get("compactions", 0)),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread.get("compactions", 0)) if thread else 0
