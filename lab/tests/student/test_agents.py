from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    return dataclasses.replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def _long_turn(i: int) -> str:
    return (
        f"Ghi chú số {i}: hôm nay nhóm mình rà lại pipeline dữ liệu, so sánh chi phí lưu trữ, "
        f"độ trễ truy vấn và cách giám sát mô hình sau khi triển khai; còn vài việc cần làm tiếp."
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    # Chưa có file → chuỗi rỗng, kích thước 0.
    assert store.read_text("yen") == ""
    assert store.file_size("yen") == 0

    # Create + read: nằm đúng trong root, đọc lại nguyên văn.
    path = store.write_text("yen", "# User Profile\n\n- location (Nơi ở hiện tại): Đà Nẵng\n")
    assert path.name == "User.md"
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())
    assert store.facts("yen") == {"location": "Đà Nẵng"}

    # Edit: thay đúng một lần; chuỗi không có → False và file không đổi.
    assert store.edit_text("yen", "Đà Nẵng", "Huế") is True
    assert store.facts("yen") == {"location": "Huế"}
    before = store.read_text("yen")
    assert store.edit_text("yen", "Hà Nội", "Sài Gòn") is False
    assert store.read_text("yen") == before

    # Update có cấu trúc: correction ghi đè, không giữ giá trị cũ.
    store.apply_updates("yen", {"location": "Đà Lạt", "name": "Yến"})
    text = store.read_text("yen")
    assert "Đà Lạt" in text and "Huế" not in text and "Yến" in text
    assert store.file_size("yen") == len(text.encode("utf-8"))

    # Hai user không dùng chung file; ID thoát thư mục bị từ chối.
    store.write_text("an", "# User Profile\n\n- name (Tên): An\n")
    assert store.path_for("an") != store.path_for("yen")
    assert "An" not in store.read_text("yen")
    for unsafe in ("../escape", "..", "a/b", "C:evil", ""):
        with pytest.raises(ValueError):
            store.path_for(unsafe)
    assert not (tmp_path / "escape").exists()


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    memory = CompactMemoryManager(
        threshold_tokens=config.compact_threshold_tokens,
        keep_messages=config.compact_keep_messages,
    )

    memory.append("long", "user", "Mình tên Yến, đang làm data analyst ở Huế.")
    memory.append("long", "assistant", "Mình đã ghi nhận.")
    turns = [_long_turn(i) for i in range(12)]
    for turn in turns:
        memory.append("long", "user", turn)
        memory.append("long", "assistant", "Mình đã ghi nhận.")

    ctx = memory.context("long")
    assert ctx["compactions"] > 1, "thread dài phải compact nhiều lần"
    assert memory.compaction_count("long") == ctx["compactions"]
    # Giữ nguyên chính xác keep_messages message gần nhất.
    assert ctx["messages"] == [
        {"role": "user", "content": turns[-1]},
        {"role": "assistant", "content": "Mình đã ghi nhận."},
    ]
    # Summary có nội dung, kế thừa fact từ lượt đầu tiên qua nhiều lần compact, và ngắn hơn lịch sử gốc.
    summary = ctx["summary"]
    assert "Yến" in summary and "Huế" in summary and "data analyst" in summary
    full_history = sum(len(t) for t in turns)
    assert len(summary) < full_history / 2

    # Thread khác không dùng chung message hay counter; thread ngắn không bị compact.
    memory.append("short", "user", "Xin chào")
    assert memory.compaction_count("short") == 0
    assert memory.context("short")["messages"] == [{"role": "user", "content": "Xin chào"}]
    assert memory.compaction_count("missing") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    profile_root = config.state_dir / "profiles"
    learn = [
        "Chào bạn, mình tên Yến, làm data analyst và sống ở Đà Nẵng.",
        "Giờ mình ở Huế chứ không còn ở Đà Nẵng nữa.",  # correction
        "Tuần sau mình đi công tác Sài Gòn.",  # nhiễu: chuyến công tác
        "Đùa thôi, mình là phi hành gia.",  # nhiễu: câu đùa
        "Mình có ở Hà Nội không?",  # nhiễu: câu hỏi
    ]
    question = "Mình tên gì, làm nghề gì và hiện sống ở đâu?"

    baseline = BaselineAgent(config, force_offline=True)
    for turn in learn:
        baseline.reply("yen", "train", turn)
    # Baseline nhớ trong cùng thread...
    same_thread = baseline.reply("yen", "train", question)["response"]
    assert "Yến" in same_thread and "Huế" in same_thread
    # ...nhưng quên ở thread mới và không tạo hồ sơ.
    new_thread = baseline.reply("yen", "recall", question)["response"]
    assert "Yến" not in new_thread and "Huế" not in new_thread
    assert baseline.memory_file_size("yen") == 0
    assert not profile_root.exists() or not any(profile_root.rglob("User.md"))

    writer = AdvancedAgent(config, force_offline=True)
    for turn in learn:
        writer.reply("yen", "train", turn)
    writer.reply("an", "train", "Mình tên An, làm tester ở Hà Nội.")

    # Instance mới (RAM trống) + thread mới: phải đọc lại từ User.md trên đĩa.
    reader = AdvancedAgent(config, force_offline=True)
    answer = reader.reply("yen", "recall", question)["response"]
    for expected in ("Yến", "data analyst", "Huế"):
        assert expected in answer
    # Correction thay fact cũ; nhiễu không ghi đè; không lẫn user khác.
    for wrong in ("Đà Nẵng", "Sài Gòn", "phi hành gia", "Hà Nội", "An", "tester"):
        assert wrong not in answer, f"không được trả lời fact sai/cũ: {wrong}"
    profile = reader.profile_store.read_text("yen")
    assert "Huế" in profile and "Đà Nẵng" not in profile and "phi hành gia" not in profile
    assert reader.memory_file_size("yen") > 0

    other = reader.reply("an", "recall-an", "Mình tên gì và sống ở đâu?")["response"]
    assert "An" in other and "Hà Nội" in other and "Yến" not in other


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    turns = ["Mình tên Yến, làm data analyst ở Huế."] + [_long_turn(i) for i in range(30)]
    base_per_turn, adv_per_turn = [], []
    for turn in turns:
        before_b = baseline.prompt_token_usage("long")
        before_a = advanced.prompt_token_usage("long")
        baseline.reply("yen", "long", turn)
        advanced.reply("yen", "long", turn)
        base_per_turn.append(baseline.prompt_token_usage("long") - before_b)
        adv_per_turn.append(advanced.prompt_token_usage("long") - before_a)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    # Tổng prompt load của Advanced nhỏ hơn hẳn Baseline trên thread dài.
    assert advanced.prompt_token_usage("long") < 0.6 * baseline.prompt_token_usage("long")
    # Baseline tăng tuyến tính theo lịch sử; Advanced bị chặn quanh ngưỡng compact.
    assert base_per_turn[-1] > 3 * base_per_turn[5]
    assert max(adv_per_turn[10:]) < 0.5 * base_per_turn[-1]
    # Token hội thoại (user + assistant) vẫn được đếm đủ, không bị compact "giấu" đi.
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0

    # Compact không làm mất fact: hỏi lại ngay trong thread dài vẫn nhớ tên và nơi ở.
    answer = advanced.reply("yen", "long", "Nhắc lại tên và nơi ở của mình?")["response"]
    assert "Yến" in answer and "Huế" in answer
