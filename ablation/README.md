# E2E ablation với bốn model IRAC

Ablation dùng pipeline và system prompt nền của E2E-IRAC, dữ liệu `e2e/input/e2e_latest.jsonl`, công cụ tra cứu và Judge CMDRS. Runner chỉ gửi `facts_clean` ở đầu vụ việc và chọn model theo thứ tự I → R → A → C.

- `ABLATION_CONTEXT_MODE=shared` là mặc định. Các lượt dùng một context, gồm output của các bước trước và kết quả công cụ thực tế. Khi R nhận một đoạn đã qua chunk scoring, A và C tiếp tục từ đoạn đó. Runner dùng tokenizer, context window và ngân sách đầu ra của model đang hoạt động, rồi chạy compaction của E2E khi cần.
- `ABLATION_CONTEXT_MODE=private` dùng context riêng và các bản bàn giao của ablation cũ. A và C nhận bản tóm tắt của R, còn lịch sử retrieval riêng được dùng lại khi hỏi R. Chế độ này giữ preflight embedding/FAISS và chính sách repair theo bước của ablation cũ.

Bất kỳ bước nào cũng có thể gọi `ask_irac` bằng `target_stage` và `question`. Runner xác nhận tool call trước khi chuyển lượt, hỗ trợ câu hỏi lồng nhau và tiếp tục đúng lượt đang chờ. Trong `shared`, các bước sau tiếp tục thấy lượt hỏi đáp và kết quả xác minh có trong context. Chỉ R được trực tiếp truy xuất corpus. Judge chấm kết luận ở lượt C chính.

E2E-IRAC baseline dùng một model tự điều phối công việc. Ablation thêm chỉ dẫn chuyển vai, giới hạn quyền tra cứu cho R và dành một phần ngân sách lượt cho các bước còn lại. `MAX_STEPS` đếm lượt agent chính trên toàn vụ việc, gồm các lượt hỏi lại. API retries và các request phụ như compaction được thống kê riêng. `shared` dùng cùng cách trả lỗi retrieval cho model, xử lý generation lỗi và chấm điểm như baseline. Reasoning mặc định dùng `GENERATOR_REASONING_FIELD=omit`. Các trường reasoning cũng được loại khỏi active context khi chuyển sang model hoặc endpoint khác.

## Chạy thử

Đặt tên model và endpoint theo cấu hình server. Dùng cùng tập mẫu, corpus, embedding, cấu hình Judge và ngân sách inference với baseline khi so sánh.

```bash
QWEN38_URL=http://127.0.0.1:8101/v1
QWEN38_MODEL=Qwen3.8
QWEN4_URL=http://127.0.0.1:8102/v1
QWEN4_MODEL=Qwen4
export CORPUS_DIR="$PWD/RuleRecall/input/vietnamese-legal-corpus"
export EMBEDDING_BASE_URL=http://127.0.0.1:8002/v1 EMBEDDING_MODEL=Nemotron-3-Embed-8B-BF16
export JUDGE_BASE_URL=http://172.29.116.48:8000/v1 JUDGE_MODEL=DeepSeek-V4.1-Flash-1017

ABLATION_CONTEXT_MODE=shared MODE=full LIMIT=all RUN_ID=shared-qwen38-ir-qwen4-ac \
I_BASE_URL="$QWEN38_URL" I_MODEL="$QWEN38_MODEL" \
R_BASE_URL="$QWEN38_URL" R_MODEL="$QWEN38_MODEL" \
A_BASE_URL="$QWEN4_URL" A_MODEL="$QWEN4_MODEL" \
C_BASE_URL="$QWEN4_URL" C_MODEL="$QWEN4_MODEL" \
bash ablation/scripts/evaluate_ablation.sh

ABLATION_CONTEXT_MODE=shared MODE=full LIMIT=all RUN_ID=shared-qwen38-control \
I_BASE_URL="$QWEN38_URL" I_MODEL="$QWEN38_MODEL" \
R_BASE_URL="$QWEN38_URL" R_MODEL="$QWEN38_MODEL" \
A_BASE_URL="$QWEN38_URL" A_MODEL="$QWEN38_MODEL" \
C_BASE_URL="$QWEN38_URL" C_MODEL="$QWEN38_MODEL" \
bash ablation/scripts/evaluate_ablation.sh
```

Control Qwen3.8 đo ảnh hưởng của điều phối theo bước ngay cả khi cả bốn bước dùng cùng model. Báo cáo điểm control riêng với điểm E2E-IRAC baseline.

- `MODE=full` sinh và chấm trong cùng run. Hãy dùng cùng Judge và cùng mẫu với baseline E2E-IRAC để đối chiếu `e2e_score` và `score_coverage`.
- `MODE=generate-only` sinh bằng bốn endpoint và dịch vụ embedding cho R. Để chấm sau, chuyển dataset gốc cùng `generations.jsonl` và `config.json` đặt cạnh nhau.
- `MODE=validate-only` kiểm tra input. `LIMIT=all` dùng toàn bộ dataset.
- Dùng `I_API_KEY`, `R_API_KEY`, `A_API_KEY`, `C_API_KEY` và `JUDGE_API_KEY` cho các endpoint yêu cầu xác thực. Các bước kế thừa `GENERATOR_CONCURRENCY`, `GENERATOR_CONTEXT_WINDOW`, `GENERATOR_MAX_OUTPUT_TOKENS` và `GENERATOR_EXTRA_BODY`. Đặt biến theo bước để ghi đè, ví dụ `I_MAX_OUTPUT_TOKENS=4096` hoặc `R_EXTRA_BODY='{"reasoning_effort":"low"}'`.
- `WORKERS` và `GENERATOR_CONCURRENCY` giới hạn số mẫu đang sinh. `I_CONCURRENCY` đến `C_CONCURRENCY` giới hạn số request đồng thời của từng bước. `JUDGE_CONCURRENCY` giới hạn request Judge.
- Cả bốn endpoint cần hỗ trợ native tool calls. `CORPUS_DIR` mặc định lấy corpus E2E nếu có, hoặc corpus trong `RuleRecall/input`. `MAX_STEPS` là ngân sách lượt agent cho cả vụ việc, mặc định 64 và tối thiểu 6. `TOKEN_COUNT_MODE`, `TOKEN_COUNT_URL` và `EMBEDDING_*` có cùng cách dùng như E2E. Khi endpoint thiếu `/tokenize`, dùng `TOKEN_COUNT_MODE=estimate` và đặt context window cho các model nếu `/v1/models` thiếu thông tin.

Kết quả nằm trong `ablation/outputs/<RUN_ID>/`. `config.json` lưu context mode, routing, prompt hashes, corpus, embedding và các cấu hình inference trong fingerprint. `conversations/` lưu audit, kết quả truy xuất, chuyển bước, các lượt hỏi đáp, compaction và kết luận. `trajectories/` lưu context thực gửi, model và số token input của từng request khi bật `SAVE_TRAJECTORIES` (mặc định bật). `summary.json` ghi số lượt model, tool, consultation, repair, compaction, token usage từng bước và toàn run, số mẫu đã chấm, coverage và lỗi.

Với `RESUME=1`, dùng cùng `RUN_ID`, context mode và cấu hình tương thích. Dùng ID mới khi đổi mode hoặc chuyển từ bản cũ. `judge-only` kế thừa context mode từ run nguồn và ghi `private` cho các artifact cũ chưa có trường này.

## Chấm generation đã lưu

```bash
MODE=judge-only RUN_ID=irac-cascade-smoke-judge \
GENERATION_JSONL="$PWD/ablation/outputs/irac-cascade-smoke/generations.jsonl" \
JUDGE_BASE_URL=http://172.29.116.48:8000/v1 JUDGE_MODEL='DeepSeek-V4.1-Flash-1017' \
bash ablation/scripts/evaluate_ablation.sh
```
