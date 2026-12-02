from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    compose_recall_answer,
    estimate_tokens,
    extract_profile_updates,
    is_recall_request,
    requested_fields,
)
from model_provider import build_chat_model

SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt có bộ nhớ dài hạn. Dùng hồ sơ User.md cho fact ổn định, "
    "summary cho lịch sử cũ và các message gần nhất cho ngữ cảnh hiện tại; trả lời ngắn gọn."
)
ACK_RESPONSE = "Mình đã ghi nhận."


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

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
        # Compact memory được khoá theo (user, thread) để hai user trùng tên thread không
        # dùng chung lịch sử; counter công khai vẫn tra theo `thread_id` như interface yêu cầu.
        self._thread_keys: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: route between offline mode and live mode.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        # Live mode là bonus và chưa nối; core luôn đi đường offline xác định.
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}{thread_id}"
        self._thread_keys.setdefault(thread_id, set()).add(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: implement the deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        key = self._memory_key(user_id, thread_id)

        # 1–2. Trích fact ổn định và ghi vào User.md (câu hỏi/nhiễu trả về {} nên không ghi đè).
        changed = self.profile_store.apply_updates(user_id, extract_profile_updates(message))

        # 3. Đưa message vào compact memory (có thể kích hoạt compact).
        self.compact_memory.append(key, "user", message)

        # 4. Đo context thực sự mang vào lượt này.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        recent = self.compact_memory.context(key)["messages"]
        if not recent or recent[-1] != {"role": "user", "content": message}:
            # keep_messages = 0: message hiện tại đã bị nén, vẫn phải tính nó đúng một lần.
            prompt_tokens += estimate_tokens(message)

        # 5. Sinh response từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message)
        if not is_recall_request(message) and changed:
            updated = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v.split(' | ')[-1]}" for k, v in changed.items())
            response = f"{ACK_RESPONSE} Đã cập nhật hồ sơ — {updated}."

        # 6. Lưu câu trả lời và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline", "profile_updates": changed}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        context = self.compact_memory.context(self._memory_key(user_id, thread_id))
        return (
            estimate_tokens(SYSTEM_PROMPT)
            + estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(m["content"]) for m in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """TODO CP3: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        if is_recall_request(message):
            # Chỉ đọc giá trị hiện tại trong User.md → correction thay fact cũ, không liệt kê cả hai.
            return compose_recall_answer(self.profile_store.facts(user_id), requested_fields(message))
        return ACK_RESPONSE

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

        raise NotImplementedError
