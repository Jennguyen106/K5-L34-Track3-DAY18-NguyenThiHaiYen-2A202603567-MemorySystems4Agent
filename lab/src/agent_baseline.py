from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    compose_recall_answer,
    estimate_tokens,
    facts_from_messages,
    is_recall_request,
    requested_fields,
)
from model_provider import build_chat_model

SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Chỉ dùng lịch sử của thread hiện tại; trả lời ngắn gọn."
ACK_RESPONSE = "Mình đã ghi nhận trong cuộc trò chuyện này."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        # Live mode là bonus và chưa nối; core luôn đi đường offline xác định.
        # `user_id` cố ý không dùng để tra nhớ: Baseline không mang fact sang thread khác.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Tổng token user + assistant của thread (mỗi message đếm đúng một lần)."""

        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng context đã xử lý: mỗi lượt gửi lại system + toàn bộ lịch sử thread + user hiện tại."""

        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt của lượt này = system + toàn bộ lịch sử thread (đã gồm user hiện tại đúng 1 lần).
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(
            estimate_tokens(m["content"]) for m in session.messages
        )

        if is_recall_request(message):
            facts = facts_from_messages(session.messages[:-1])
            response = compose_recall_answer(facts, requested_fields(message))
        else:
            response = ACK_RESPONSE

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
