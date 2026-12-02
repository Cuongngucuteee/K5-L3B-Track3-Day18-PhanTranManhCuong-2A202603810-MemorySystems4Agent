from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: short-term, persistent profile, and compact memory.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_ids: dict[str, str] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to the required offline path (live is an optional extension).

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        if self.langchain_agent is not None and not self.force_offline:
            # Live execution is optional; the required benchmark stays offline.
            result = self.langchain_agent.invoke({"messages": [{"role": "user", "content": message}]}, config={"configurable": {"thread_id": thread_id}})
            response = str(result.get("response", result.get("output", ""))) if isinstance(result, dict) else str(result)
            return {"response": response, "mode": "live"}
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(value for key, value in self.thread_tokens.items() if self._thread_ids.get(key) == thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(value for key, value in self.thread_prompt_tokens.items() if self._thread_ids.get(key) == thread_id)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(key)
            for key, raw_thread_id in self._thread_ids.items()
            if raw_thread_id == thread_id
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Run deterministic extraction, persistence, prompt counting, and reply.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        key = self._context_key(user_id, thread_id)
        self._thread_ids[key] = thread_id
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        key = self._context_key(user_id, thread_id)
        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(key)
        total = estimate_tokens(profile)
        total += estimate_tokens(str(context.get("summary", "")))
        for item in context.get("messages", []):
            total += estimate_tokens(str(item.get("role", "")))
            total += estimate_tokens(str(item.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        facts = self.profile_store.facts(user_id)
        if not facts:
            context = self.compact_memory.context(self._context_key(user_id, thread_id))
            messages = context.get("messages", [])
            history = "\n".join(
                str(item.get("content", "")) for item in messages if item.get("role") == "user"
            )
            facts = extract_profile_updates(str(context.get("summary", "")) + "\n" + history)
        return answer_from_facts(message, facts)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        # Live provider integrations are explicitly optional for this offline lab.
        return None

    @staticmethod
    def _context_key(user_id: str, thread_id: str) -> str:
        """Namescope thread storage by user to prevent cross-user collisions."""

        return json.dumps([user_id, thread_id], ensure_ascii=False, separators=(",", ":"))
