from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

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


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON và kiểm tra cấu trúc tối thiểu trước khi chạy."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Dataset phải là một list: {path}")
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("turns"), list):
            raise ValueError(f"Conversation không đúng cấu trúc: {item!r}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """0 khi không tìm thấy fact, 0.5 khi tìm thấy một phần, 1 khi đủ hết."""

    if not expected:
        return 0.0
    normalized_answer = unicodedata.normalize("NFC", answer or "").casefold()
    found = sum(
        unicodedata.normalize("NFC", str(item)).casefold() in normalized_answer
        for item in expected
    )
    if found == len(expected):
        return 1.0
    return 0.5 if found else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic có thể giải thích: 0 cho câu rỗng; còn lại 1 + 4 * recall."""

    if not (answer or "").strip():
        return 0.0
    return min(5.0, 1.0 + 4.0 * recall_points(answer, expected))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    users = list(dict.fromkeys(str(item["user_id"]) for item in conversations))
    before_bytes = sum(agent.memory_file_size(user_id) for user_id in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation in conversations:
        user_id = str(conversation["user_id"])
        conversation_id = str(conversation.get("id", len(threads)))
        training_thread = f"{user_id}:{conversation_id}:training"
        threads.append(training_thread)
        for message in conversation.get("turns", []):
            agent.reply(user_id, training_thread, str(message))

        # Đo recall ngay sau mỗi conversation; từng câu hỏi bắt đầu thread mới.
        for index, item in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{user_id}:{conversation_id}:recall:{index}"
            threads.append(recall_thread)
            question = str(item.get("question", ""))
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            expected = [str(value) for value in item.get("expected_contains", [])]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_bytes = sum(agent.memory_file_size(user_id) for user_id in users)
    thread_ids = list(dict.fromkeys(threads))
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=after_bytes - before_bytes,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Định dạng bảng Markdown có đủ sáu chỉ số theo contracts.md."""

    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append(
            "| " + " | ".join((
                row.agent_name,
                str(row.agent_tokens_only),
                str(row.prompt_tokens_processed),
                f"{row.recall_score:.2f}",
                f"{row.response_quality:.2f}",
                str(row.memory_growth_bytes),
                str(row.compactions),
            )) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    """Run both benchmark suites and print the required comparison tables.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    suites = (
        ("Standard", config.data_dir / "conversations.json"),
        ("Long-Context Stress", config.data_dir / "advanced_long_context.json"),
    )
    for suite_name, dataset_path in suites:
        conversations = load_conversations(dataset_path)
        with tempfile.TemporaryDirectory(prefix="memory-lab-") as state_root:
            suite_config = replace(config, state_dir=Path(state_root))
            baseline = BaselineAgent(suite_config, force_offline=True)
            advanced = AdvancedAgent(suite_config, force_offline=True)
            rows = [
                run_agent_benchmark("Baseline", baseline, conversations, suite_config),
                run_agent_benchmark("Advanced", advanced, conversations, suite_config),
            ]
        print(f"## {suite_name} ({len(conversations)} conversations)\n")
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
