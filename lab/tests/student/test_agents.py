from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Tạo config offline và state riêng để test chạy độc lập."""

    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("student") == ""
    path = store.write_text("student", "Name: Lan Anh\nLocation: Huế")
    assert path.name == "User.md"
    assert store.read_text("student") == "Name: Lan Anh\nLocation: Huế"
    assert store.edit_text("student", "Lan Anh", "Ngọc An") is True
    assert store.read_text("student") == "Name: Ngọc An\nLocation: Huế"
    assert store.edit_text("student", "unknown", "value") is False
    assert store.file_size("student") == len("Name: Ngọc An\nLocation: Huế".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    for index in range(8):
        manager.append("thread-a", "user", (f"Bối cảnh cũ {index} " * 20))
    context = manager.context("thread-a")
    assert context["compactions"] > 0
    assert len(context["messages"]) <= 2
    assert context["summary"].strip()
    assert estimate_tokens(context["summary"]) < sum(
        estimate_tokens(f"Bối cảnh cũ {index} " * 20) for index in range(6)
    )


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("student", "old", "Mình tên là Lan Anh.")
    assert "lan anh" in baseline.reply("student", "old", "Mình tên gì?")["response"].casefold()
    assert "lan anh" not in baseline.reply("student", "new", "Mình tên gì?")["response"].casefold()

    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("student", "learn", "Mình tên là Lan Anh. Mình đang sống ở Huế.")
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("student", "fresh", "Mình tên gì và đang ở đâu?")["response"].casefold()
    assert "lan anh" in answer and "huế" in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(30):
        message = (f"Tin tức kỹ thuật và bối cảnh dài {index}. " * 8)
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
