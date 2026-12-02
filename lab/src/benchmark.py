from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Heuristic quality (0–5), chỉ dựa trên chuỗi — KHÔNG phải đánh giá ngữ nghĩa của model:
#   coverage   : 3 × tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời
#   concise    : +1 nếu câu trả lời không rỗng và ≤ QUALITY_MAX_CHARS ký tự
#   no_hedging : +1 nếu không chứa cụm né tránh (EVASIVE_MARKERS)
# Giới hạn: không phát hiện fact cũ sai lẫn trong câu trả lời, không chấm văn phong/độ đúng ý.
QUALITY_MAX_CHARS = 400
EVASIVE_MARKERS = ("chưa có thông tin", "không biết", "không nhớ")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) and _norm(item) in normalized)


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation `{id, user_id, turns, recall_questions}`); chỉ đọc."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of conversations")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (expected rỗng = 0)."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm 0–5 = coverage (0–3) + ngắn gọn (0/1) + không né tránh (0/1); xem công thức ở trên."""

    answer = (answer or "").strip()
    if not answer:
        return 0.0
    coverage = 3 * _hits(answer, expected) / len(expected) if expected else 0.0
    concise = 1.0 if len(answer) <= QUALITY_MAX_CHARS else 0.0
    no_hedging = 0.0 if any(marker in _norm(answer) for marker in EVASIVE_MARKERS) else 1.0
    return round(min(5.0, max(0.0, coverage + concise + no_hedging)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ conversation theo giao thức trong docs/contracts.md.

    Mỗi conversation: training thread riêng, ngay sau đó mỗi câu recall một thread mới.
    Token/prompt/compaction cộng trên mọi thread (gồm cả recall); memory growth = sau − trước
    trên toàn bộ user của suite. Agent chỉ nhận câu hỏi, không bao giờ nhận `expected_contains`.
    """

    users = sorted({str(conv["user_id"]) for conv in conversations})
    memory_before = sum(agent.memory_file_size(user) for user in users)
    prefix = agent_name.casefold().replace(" ", "-")

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for ci, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        base = f"{prefix}-c{ci}-{conv.get('id', ci)}"

        train_thread = f"{base}-train"
        threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for qi, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{base}-recall{qi}"
            threads.append(recall_thread)
            response = str(agent.reply(user_id, recall_thread, item["question"]).get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(response, expected))
            quality_scores.append(heuristic_quality(response, expected))

    def average(values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=average(recall_scores),
        response_quality=average(quality_scores),
        memory_growth_bytes=sum(agent.memory_file_size(user) for user in users) - memory_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown đủ sáu chỉ số cho từng agent."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
    for row in rows:
        cells = [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _suite_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c.get("turns", [])) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation · {turns} lượt · {recalls} câu recall"


def main() -> None:
    """Chạy hai suite Standard và Stress, mỗi suite so Baseline với Advanced trên state tạm sạch."""

    try:
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không phải UTF-8
    except (AttributeError, ValueError):
        pass

    config = load_config(Path(__file__).resolve().parents[2])
    suites = [
        ("Standard benchmark", config.data_dir / "conversations.json"),
        ("Long-context stress benchmark", config.data_dir / "advanced_long_context.json"),
    ]
    agents = [("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)]

    for index, (title, path) in enumerate(suites):
        conversations = load_conversations(path)
        rows = []
        for name, agent_cls in agents:
            # State tạm riêng cho từng suite × agent; tự dọn khi xong nên lần chạy sau luôn sạch.
            with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
                suite_config = dataclasses.replace(config, state_dir=Path(tmp))
                agent = agent_cls(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
        if index:
            print()
        print(f"## {title} ({_suite_stats(conversations)})")
        print()
        print(format_rows(rows))


if __name__ == "__main__":
    main()
