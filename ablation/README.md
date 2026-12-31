# E2E ablation với bốn model IRAC

Ablation dùng pipeline và system prompt nền của E2E-IRAC, dữ liệu `e2e/input/e2e_latest.jsonl`, công cụ tra cứu và Judge CMDRS. Các bước bàn giao kết quả đã hoàn thành.

| Bước | Context đầu vào | Nhiệm vụ |
| --- | --- | --- |
| I | Tình tiết | Xác định vấn đề pháp lý |
| R | Tình tiết, kết quả I và lịch sử riêng của R | Tra corpus và bàn giao căn cứ |
| A | Tình tiết, kết quả I và bản bàn giao R | Áp dụng quy định |
| C | Tình tiết, kết quả I, bản bàn giao R và kết quả A | Tổng hợp kết luận để Judge chấm |

R tự viết bản bàn giao gồm tên, số hiệu, Document ID, điều khoản, tóm tắt quy định, hiệu lực và ngoại lệ liên quan. Bản bàn giao và câu trả lời `ask_irac` của R tuân theo ngân sách token và context đã cấu hình. Toàn văn, tool calls, tool responses và reasoning của R nằm trong lịch sử riêng và audit. A và C có context riêng kể cả khi dùng chung endpoint và model.

Bất kỳ bước nào cũng có thể gọi `ask_irac` bằng `target_stage` và `question`. Runner lưu lượt đang chờ và chuyển riêng câu trả lời về đúng lượt đó. Khi được hỏi, R dùng lại lịch sử tra cứu và có thể gọi thêm công cụ corpus. Câu hỏi có thể lồng nhau và dùng chung ngân sách `MAX_STEPS`. Judge chấm kết luận ở lượt C chính.

Trước khi sinh, runner thử embedding một truy vấn, tìm bằng FAISS và đọc một văn bản. Lỗi hạ tầng retrieval trong lúc sinh được ghi là lỗi kỹ thuật của mẫu. Tool sai quyền, tham số sai và ID không tồn tại trả lỗi cho model để sửa lượt gọi. Khi nội dung trả về rỗng, runner thử lại cùng vai trò tối đa hai lần. Hội thoại lưu lý do repair, lượt gọi và token usage.

## Chạy thử

Điền tên model đúng như server đã serve. Có thể sửa mặc định trong script hoặc ghi đè bằng biến môi trường.

```bash
I_BASE_URL=http://127.0.0.1:8101/v1 I_MODEL='model-I' \
R_BASE_URL=http://127.0.0.1:8102/v1 R_MODEL='model-R' \
A_BASE_URL=http://127.0.0.1:8103/v1 A_MODEL='model-A' \
C_BASE_URL=http://127.0.0.1:8104/v1 C_MODEL='model-C' \
CORPUS_DIR="$PWD/RuleRecall/input/vietnamese-legal-corpus" \
EMBEDDING_BASE_URL=http://127.0.0.1:8002/v1 EMBEDDING_MODEL='Nemotron-3-Embed-8B-BF16' \
JUDGE_BASE_URL=http://172.29.116.48:8000/v1 JUDGE_MODEL='DeepSeek-V4.1-Flash-1017' \
LIMIT=10 WORKERS=5 RUN_ID=irac-cascade-smoke \
bash ablation/scripts/evaluate_ablation.sh
```

- `MODE=full` sinh và chấm trong cùng run. Hãy dùng cùng Judge và cùng mẫu với baseline E2E-IRAC để đối chiếu `e2e_score` và `score_coverage`.
- `MODE=generate-only` sinh bằng bốn endpoint và dịch vụ embedding cho R. Để chấm sau, chuyển dataset gốc cùng `generations.jsonl` và `config.json` đặt cạnh nhau.
- `MODE=validate-only` kiểm tra input. `LIMIT=all` dùng toàn bộ dataset.
- Dùng `I_API_KEY`, `R_API_KEY`, `A_API_KEY`, `C_API_KEY` và `JUDGE_API_KEY` cho các endpoint yêu cầu xác thực. Các bước kế thừa `GENERATOR_CONCURRENCY`, `GENERATOR_CONTEXT_WINDOW`, `GENERATOR_MAX_OUTPUT_TOKENS` và `GENERATOR_EXTRA_BODY`. Đặt biến theo bước để ghi đè, ví dụ `I_MAX_OUTPUT_TOKENS=4096` hoặc `R_EXTRA_BODY='{"reasoning_effort":"low"}'`.
- `WORKERS` và `GENERATOR_CONCURRENCY` giới hạn số mẫu đang sinh. `I_CONCURRENCY` đến `C_CONCURRENCY` giới hạn số request đồng thời của từng bước. `JUDGE_CONCURRENCY` giới hạn request Judge.
- Cả bốn endpoint cần hỗ trợ native tool calls. `CORPUS_DIR` mặc định lấy corpus E2E nếu có, hoặc corpus trong `RuleRecall/input`. `MAX_STEPS` là ngân sách lượt agent cho cả vụ việc, mặc định 64 và tối thiểu 6. `TOKEN_COUNT_MODE`, `TOKEN_COUNT_URL` và `EMBEDDING_*` có cùng cách dùng như E2E. Khi endpoint thiếu `/tokenize`, dùng `TOKEN_COUNT_MODE=estimate` và đặt context window cho các model nếu `/v1/models` thiếu thông tin.

Kết quả nằm trong `ablation/outputs/<RUN_ID>/`. `conversations/` lưu audit đầy đủ, kết quả bàn giao trong `irac_handoffs` và các lượt hỏi đáp trong `irac_consultations`. `private_stage_message_indices` trỏ tới các tin nhắn riêng của từng bước trong audit. `trajectories/` lưu context thực gửi theo từng request khi bật `SAVE_TRAJECTORIES`. Khi chạy lại với `RESUME=1`, giữ cùng `RUN_ID`, dữ liệu và cấu hình. Runner giữ các mẫu đã có kết luận và chạy lại các mẫu còn thiếu kết luận. Dùng `RUN_ID` mới khi chuyển từ pipeline ablation cũ sang pipeline này.

## Chấm generation đã lưu

```bash
MODE=judge-only RUN_ID=irac-cascade-smoke-judge \
GENERATION_JSONL="$PWD/ablation/outputs/irac-cascade-smoke/generations.jsonl" \
JUDGE_BASE_URL=http://172.29.116.48:8000/v1 JUDGE_MODEL='DeepSeek-V4.1-Flash-1017' \
bash ablation/scripts/evaluate_ablation.sh
```

Để cô lập tác động của việc chọn model theo bước, chạy thêm cùng pipeline với một model cho cả I, R, A và C trên cùng tập mẫu, corpus và Judge.
