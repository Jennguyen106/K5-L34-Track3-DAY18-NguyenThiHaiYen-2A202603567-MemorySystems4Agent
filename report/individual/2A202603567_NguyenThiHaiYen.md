# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Thị Hải Yến
- MSSV: 2A202603567
- Repo: https://github.com/Jennguyen106/K5-L34-Track3-DAY18-NguyenThiHaiYen-2A202603567-MemorySystems4Agent
- Commit code đã chạy để tạo log: `c783d14` (log được lưu ở commit `55c6b05`; hai commit này không thay đổi code).
- Môi trường: Python 3.12.10, Windows 11 Home (10.0.26200). Không có phụ thuộc riêng của Windows: chỉ dùng `pathlib`, User.md ghi bằng `newline=""` để kích thước file như nhau trên macOS/Linux.
- Cài đặt và chạy (Bash; PowerShell dùng `Tee-Object` như `docs/SUBMISSION.md`):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
```

Mọi lệnh trên trả exit code 0. Toàn bộ `python lab/tools/test_lab.py -q`: 51 passed. Không dùng API key; mọi kết quả là offline, xác định.

## Thiết kế CP1–CP3

Ba lớp memory, tất cả nằm trong `lab/src/memory_store.py` và được hai agent dùng chung:

| Lớp | Vai trò | Hàm chính |
|---|---|---|
| Short-term (trong thread) | Các message gần nhất của thread hiện tại | `CompactMemoryManager.append/context` |
| Compact (thread dài) | Khi context vượt ngưỡng, nén phần cũ thành summary, giữ nguyên `keep_messages` message cuối | `CompactMemoryManager._compact`, `summarize_messages` |
| Persistent `User.md` | Fact ổn định của từng user, sống qua instance và thread mới | `UserProfileStore`, `extract_profile_updates`, `merge_facts` |

- **Estimator** (`estimate_tokens`): chuẩn hóa khoảng trắng rồi `ceil(len/4)`; chuỗi rỗng = 0, chuỗi có nội dung ≥ 1. Cả hai agent và benchmark dùng chung một hàm nên số liệu so sánh được với nhau (nhưng không phải số token của tokenizer thật).
- **Định dạng hồ sơ**: markdown, mỗi fact một dòng `- key (Nhãn): giá trị` (`render_profile` / `parse_profile`), thứ tự theo `PROFILE_FIELDS`. Đọc được bằng mắt và sửa được bằng `edit_text` (thay đúng một lần).
- **Trích fact và chống nhiễu** (`extract_profile_updates`): tách câu, bỏ câu hỏi (`_is_question`) và câu giả định ("Nếu…", "Lát nữa…"); tách clause theo dấu phẩy và "nhưng/chứ/dù" để "giờ ở Huế chứ không còn ở Đà Nẵng" chỉ giữ vế khẳng định; clause có dấu hiệu phủ định/quá khứ/nhiễu (`_NEGATIVE_MARKERS`: "không còn", "trước đây", "đi họp", "công tác", "đùa"…) không được ghi nơi ở/nghề.
- **Correction** (`merge_facts`): fact thường bị **ghi đè** bởi giá trị mới nhất, nên câu trả lời chỉ chứa giá trị hiện tại (`compose_recall_answer`). Riêng `response_style` được cộng dồn tối đa 3 phát biểu (`ACCUMULATING_FIELDS`) vì người dùng thường bổ sung dần style.
- **Tách user/thread**: mỗi user một thư mục `profiles/<user>/User.md`. Compact memory của Advanced khóa theo `user_id + "\x1f" + thread_id` (`AdvancedAgent._memory_key`) để hai user trùng tên thread không dùng chung lịch sử. Baseline không đọc `user_id` khi tra nhớ, nên thread mới luôn trống.
- **Bảo vệ đường dẫn** (`UserProfileStore.path_for`): chỉ nhận `[\w-]{1,64}`, từ chối tên thiết bị Windows (`con`, `nul`…), kiểm tra thêm `is_relative_to(root)`. ID có chữ hoa được thêm hậu tố hash để `Alice`/`alice` không dùng chung file trên hệ thống file không phân biệt hoa thường.
- **Luồng `AdvancedAgent._reply_offline`**: trích fact → `apply_updates` vào `User.md` → append message user → đo prompt (system + `User.md` + summary + recent, message hiện tại đúng một lần) → trả lời từ hồ sơ → append assistant → cộng counter.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (commit `c783d14`).

**Standard benchmark** (10 conversation · 101 lượt · 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3059 | 16010 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3054 | 31050 | 1.00 | 5.00 | 655 | 0 |

**Long-context stress benchmark** (1 conversation · 16 lượt · 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2816 | 23075 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2976 | 10680 | 1.00 | 5.00 | 666 | 13 |

**Phép đo** (`lab/src/benchmark.py`):

- **Giao thức**: mỗi conversation chạy trên training thread riêng; ngay sau đó mỗi câu recall dùng một thread mới chưa có message. Agent chỉ nhận `question`, không bao giờ nhận `expected_contains`. Token, prompt và compaction được cộng trên **mọi** thread (training + recall). Memory growth = tổng `memory_file_size` của các user trong suite sau − trước.
- **State sạch**: mỗi cặp suite × agent có một `tempfile.TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=...)`) và instance agent mới, thư mục tự xóa khi xong.
- **Recall**: chuẩn hóa Unicode NFC + `casefold()`; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0, expected rỗng = 0.
- **Response quality (0–5)**, `heuristic_quality`:
  `quality = 3 × (số chuỗi kỳ vọng có trong câu trả lời / số chuỗi kỳ vọng) + 1[câu trả lời không rỗng và ≤ 400 ký tự] + 1[không chứa "chưa có thông tin" / "không biết" / "không nhớ"]`, rỗng = 0, kẹp trong [0, 5].
  Đây là heuristic so khớp chuỗi, **không phải đánh giá ngữ nghĩa** của model. Baseline được 1.00 chỉ nhờ điểm ngắn gọn (câu "Mình chưa có thông tin…" ngắn nhưng né tránh, không có fact).
- **Lặp lại**: chạy `python lab/src/benchmark.py` lần hai và `diff` với `benchmark.txt` → giống hệt từng byte.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced ghi fact xuống `User.md` trên đĩa; instance mới có RAM trống nhưng đọc lại file nên trả lời đúng ở thread mới (recall 1.00 ở cả hai suite). Baseline chỉ có lịch sử của thread hiện tại, nên ở thread recall nó không có gì để dùng (recall 0.00). Đây là khác biệt cốt lõi giữa *nhớ trong phiên* và *nhớ bền vững*.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 31050 so với 16010, ≈ 1.9×).** Mỗi thread Standard chỉ khoảng 10 lượt, tổng context chưa bao giờ vượt ngưỡng compact 600 token, nên compact không xảy ra (0 lần) và Advanced chỉ phải trả thêm chi phí: mỗi lượt mang theo toàn bộ `User.md` của user (tăng dần theo số fact), system prompt dài hơn, và câu xác nhận "Đã cập nhật hồ sơ — …" dài hơn của Baseline rồi nằm lại trong lịch sử. Persistent memory không miễn phí; nó chỉ có lời khi cần nhớ qua phiên.

**Compact thay đổi prompt load ở thread dài (Stress: 10680 so với 23075, ≈ 46%).** Baseline gửi lại toàn bộ lịch sử mỗi lượt nên prompt tăng gần như bậc hai theo số lượt. Advanced compact 13 lần: phần cũ được thay bằng summary ngắn (fact + tối đa 6 ghi chú ~60 ký tự), nên prompt mỗi lượt bị chặn quanh ngưỡng. Agent tokens only gần như bằng nhau (2816 so với 2976) vì chỉ số này chỉ đếm user + assistant một lần, không đếm lịch sử lặp lại; chênh lệch nhỏ (−5 ở Standard, +160 ở Stress) chỉ đến từ độ dài câu trả lời khác nhau, ví dụ câu xác nhận "Đã cập nhật hồ sơ — …" và câu recall style dài của Advanced so với câu "chưa có thông tin" của Baseline.

**Memory growth.** 655 byte cho 10 conversation và 666 byte cho stress test: hồ sơ chỉ lưu fact có cấu trúc, không lưu nguyên văn hội thoại, nên tăng chậm. Baseline = 0 vì không có file.

**Rủi ro và giới hạn còn lại:**

- **Fact sai được ghi vĩnh viễn**: extractor là luật regex. Nếu một câu nhiễu lọt qua `_NEGATIVE_MARKERS` thì nó sẽ ghi đè fact thật và không có cơ chế confidence/xác nhận.
- **Summary mất thông tin**: summary chỉ giữ fact trong `PROFILE_FIELDS` và 6 ghi chú cắt ngắn. Nội dung như bốn tin tức trong stress test chỉ còn lại mẩu đầu câu; hỏi chi tiết về chúng sau compact sẽ không trả lời được.
- **Style bị cộng dồn dài dòng**: ở stress test, câu trả lời về style ghép 3 phát biểu gần nhất, có mảnh như "trả lời cũng vẫn giữ nguyên: …". Recall vẫn = 1 vì có chuỗi "3 bullet", nhưng câu trả lời lặp ý.
- **Giới hạn so khớp chuỗi**: recall/quality chỉ kiểm tra chuỗi có xuất hiện. Một câu trả lời liệt kê cả "Đà Nẵng" lẫn "Huế" vẫn đạt điểm nếu kỳ vọng là "Huế". Vì vậy test cá nhân kiểm tra thêm rằng giá trị cũ **không** xuất hiện.
- **Counter theo `thread_id`**: interface frozen tra `token_usage(thread_id)`, nên hai user trùng tên thread sẽ cộng chung counter (lịch sử vẫn tách riêng). Benchmark đặt tên thread duy nhất nên không bị ảnh hưởng.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`: 4 passed; core `lab/results/pytest-core.txt`: 27 passed):

1. `test_user_markdown_read_write_edit`: tạo/đọc/sửa `User.md`, `edit_text` không tìm thấy thì trả False và giữ nguyên file, correction không giữ giá trị cũ, hai user khác file, ID `../escape`, `a/b`, `C:evil`, rỗng bị từ chối.
2. `test_compact_trigger`: thread dài compact nhiều lần, giữ đúng 2 message cuối, summary còn tên/nghề/nơi ở từ **lượt đầu tiên** sau nhiều lần compact và ngắn hơn một nửa lịch sử gốc; thread khác counter = 0.
3. `test_cross_session_recall` (**ca ngoài dataset**): "tên Yến, data analyst, Đà Nẵng" → correction "giờ ở Huế chứ không còn ở Đà Nẵng" → nhiễu (đi công tác Sài Gòn, câu đùa "phi hành gia", câu hỏi "có ở Hà Nội không?") + một user khác (An, tester, Hà Nội). Instance Advanced **mới** ở thread mới phải trả lời Yến/data analyst/Huế và **không** chứa Đà Nẵng, Sài Gòn, phi hành gia, Hà Nội, An, tester. Baseline nhớ trong cùng thread nhưng quên ở thread mới và không tạo `User.md`.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài, tổng prompt của Advanced < 60% Baseline; prompt mỗi lượt của Baseline ở cuối > 3 lần lượt thứ 6, của Advanced ở cuối < một nửa Baseline; sau compact vẫn nhớ tên và nơi ở.

Để chứng minh test bắt được hành vi sai, mình chạy test trên **bản sao** của `lab/src` có gài lỗi (repo không bị sửa). Mỗi lỗi đều làm ít nhất một test fail:

| Lỗi gài vào | Test bắt được |
|---|---|
| Correction không ghi đè fact cũ | 1, 3 |
| Compact xóa summary | 2 |
| Regex tên bắt buộc "là" (lỗi cũ) | 2, 3, 4 |
| Advanced không bao giờ compact | 4 |
| Hồ sơ chỉ sống trong một instance | 3 |
| Baseline mang lịch sử sang thread mới | 3, 4 |

**Một lỗi đã tìm được và sửa.** Khi kiểm tra thủ công CP3, câu "Mình tên Yến, làm data analyst…" ghi được nghề và nơi ở nhưng **không ghi tên**, nên thread mới trả lời "Mình chưa có thông tin về tên". Nguyên nhân: `_NAME_PATTERN` chỉ khớp "mình tên **là** X". Sửa: cho "là" thành tùy chọn (`(mình|tôi|em|tớ)\s+tên(?:\s+là)?`), vẫn an toàn vì câu hỏi bị loại trước và `_extract_name` chỉ nhận từ viết hoa ("Mình tên gì?", "Tôi tên hơi lạ" không bị ghi). Commit `97cf8b4`. Bằng chứng kiểm lại: test 3 dùng đúng cách nói này, và khi gài lại lỗi cũ thì test 2, 3, 4 đều fail. Autograder không bắt được lỗi này vì dataset dùng "tên là".

## Bonus và tự đánh giá

Không thực hiện bonus (B1–B3: 0/10). Live mode chưa được nối; `_maybe_build_langchain_agent` vẫn để `NotImplementedError` và hai agent luôn chạy offline.

**[Yến xem lại]** Tự chấm phần bắt buộc dựa trên bằng chứng ở trên:

| Mã | Tiêu chí | Tự chấm | Ghi chú |
|---|---|---:|---|
| C1 | Estimator | 5/5 | dùng chung một hàm, test `cp1` pass |
| C2 | CRUD hồ sơ và đường dẫn | 10/10 | test CRUD/isolation/path + test cá nhân 1 |
| C3 | Compact | 14/15 | giữ recent, summary kế thừa fact, giảm prompt; summary làm mất chi tiết nội dung ngoài fact |
| C4 | Baseline | 10/10 | test `cp2` + test cá nhân 3 |
| C5 | Persistent recall | 15/15 | instance mới đọc lại file; recall 1.00 cả hai suite |
| C6 | Correction, nhiễu, tách user | 9/10 | extractor dựa trên luật; style cộng dồn còn lặp ý |
| C7 | Định nghĩa chỉ số | 10/10 | công thức quality và phạm vi đo ghi ở trên |
| C8 | Giao thức benchmark | 10/10 | test spy pass, hai lần chạy giống hệt |
| C9 | Test cá nhân | 5/5 | 4 test có assertion, đã kiểm bằng lỗi gài |
| C10 | Báo cáo và bằng chứng | 9/10 | phần cá nhân cần tự bổ sung thêm |
| | **Tổng** | **97/100** | Bonus: 0/10 |

## AI, tài liệu tham khảo và khó khăn

**Công cụ AI**: Claude Code (model Claude Opus 5.5) được dùng xuyên suốt CP1–CP5. Claude viết phần lớn code của `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, test cá nhân, script gài lỗi và bản nháp báo cáo này; các commit có dòng `Co-Authored-By: Claude`. Cách tự kiểm chứng: chạy autograder và `check_frozen.py` sau mỗi checkpoint, chạy kịch bản thủ công ngoài dataset (correction, nhiễu, hai user, instance mới), chạy benchmark hai lần để so, và gài lỗi vào bản sao code để xác nhận test cá nhân thật sự bắt lỗi. Không sửa test autograder, dataset hay file trong `FROZEN.sha256`.

**Tài liệu tham khảo**: `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `docs/student_guide.md`, và các ví dụ trong `docs/references/examples/` (LangGraph memory, mem0) để tham khảo cách tách short-term/long-term memory.

**[Yến xem lại — viết lại bằng lời của mình]** Khó khăn và quyết định:

- Tiếng Việt khó trích fact bằng luật: cùng một từ "ở" có thể là nơi sống, nơi đi họp hay nơi ở cũ. Quyết định: tách clause theo "chứ/nhưng" và chặn clause có dấu hiệu phủ định/quá khứ/nhiễu, chấp nhận bỏ sót còn hơn ghi sai fact.
- Correction phải **thay** chứ không **thêm**: nếu lưu cả giá trị cũ thì recall theo chuỗi vẫn đạt điểm nhưng câu trả lời sai ý. Vì vậy fact thường bị ghi đè và test kiểm tra giá trị cũ không xuất hiện.
- Advanced tốn prompt hơn ở hội thoại ngắn: lúc đầu tưởng là lỗi đếm, nhưng kiểm tra thì hai agent đếm cùng một cách; đó là chi phí thật của việc mang hồ sơ vào mỗi lượt khi chưa đến ngưỡng compact.
- Autograder pass không có nghĩa là đúng: lỗi "Mình tên X" chỉ lộ ra khi tự viết kịch bản ngoài dataset.
