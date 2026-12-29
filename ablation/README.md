# E2E ablation với bốn model IRAC

Pipeline dùng `e2e/input/e2e_latest.jsonl` và chấm kết luận cuối bằng cùng Judge protocol và rubric CMDRS của E2E.

| Bước | Đầu vào gửi đến model | Đầu ra |
| --- | --- | --- |
| I | Tình tiết `facts_clean` | Danh sách vấn đề pháp lý |
| R | Tình tiết và vấn đề từ I | Danh sách quy định pháp luật |
| A | Tình tiết, vấn đề từ I và quy định từ R | Lập luận áp dụng luật |
| C | Tình tiết và đầu ra của I, R, A | Kết luận cuối được chấm |

Các trường tham chiếu và rubric chỉ được gửi cho Judge. Bước R dùng kiến thức của model qua Chat Completions. Bốn bước sinh chỉ cần bốn endpoint OpenAI-compatible, không yêu cầu corpus, embedding hay tokenizer riêng. Có thể dùng cùng một URL cho nhiều bước nếu server phục vụ các model tương ứng.

## Chạy thử

Điền tên model đúng như server đã serve. Có thể sửa mặc định trong script hoặc ghi đè bằng biến môi trường.

```bash
I_BASE_URL=http://127.0.0.1:8101/v1 I_MODEL='model-I' \
R_BASE_URL=http://127.0.0.1:8102/v1 R_MODEL='model-R' \
A_BASE_URL=http://127.0.0.1:8103/v1 A_MODEL='model-A' \
C_BASE_URL=http://127.0.0.1:8104/v1 C_MODEL='model-C' \
JUDGE_BASE_URL=http://172.29.116.48:8000/v1 JUDGE_MODEL='DeepSeek-V4.1-Flash-1017' \
LIMIT=10 WORKERS=5 RUN_ID=irac-cascade-smoke \
bash ablation/scripts/evaluate_ablation.sh
```

- `MODE=full` sinh và chấm trong cùng run. Hãy dùng cùng Judge và cùng mẫu với baseline E2E-IRAC để đối chiếu `e2e_score` và `score_coverage`.
- `MODE=generate-only` sinh bằng bốn endpoint. Để chấm sau, chuyển dataset gốc cùng `generations.jsonl` và `config.json` đặt cạnh nhau.
- `MODE=validate-only` kiểm tra input. `LIMIT=all` dùng toàn bộ dataset.
- Dùng `I_API_KEY`, `R_API_KEY`, `A_API_KEY`, `C_API_KEY` và `JUDGE_API_KEY` cho các endpoint yêu cầu xác thực. Các bước kế thừa `GENERATOR_CONCURRENCY`, `GENERATOR_CONTEXT_WINDOW`, `GENERATOR_MAX_OUTPUT_TOKENS` và `GENERATOR_EXTRA_BODY`. Đặt biến theo bước để ghi đè, ví dụ `I_MAX_OUTPUT_TOKENS=4096` hoặc `R_EXTRA_BODY='{"reasoning_effort":"low"}'`.
- `WORKERS` và `GENERATOR_CONCURRENCY` giới hạn số mẫu đang sinh. `I_CONCURRENCY` đến `C_CONCURRENCY` giới hạn từng endpoint và `JUDGE_CONCURRENCY` giới hạn request Judge. `STAGE_JSON_RETRIES` điều khiển số lần thử lại cho JSON của I và R.

Kết quả nằm trong `ablation/outputs/<RUN_ID>/`. `irac_stages.jsonl` lưu đầu ra và metadata của từng bước. Khi chạy lại với `RESUME=1`, giữ cùng `RUN_ID`, dữ liệu và cấu hình. Runner tiếp tục từ bước chưa hoàn tất của từng mẫu.

## Chấm generation đã lưu

```bash
MODE=judge-only RUN_ID=irac-cascade-smoke-judge \
GENERATION_JSONL="$PWD/ablation/outputs/irac-cascade-smoke/generations.jsonl" \
JUDGE_BASE_URL=http://172.29.116.48:8000/v1 JUDGE_MODEL='DeepSeek-V4.1-Flash-1017' \
bash ablation/scripts/evaluate_ablation.sh
```

Để cô lập tác động của việc chọn model theo bước, chạy thêm cùng pipeline với một model cho cả I, R, A và C trên cùng tập mẫu. So với E2E-IRAC chuẩn, pipeline này cũng thay đổi cấu trúc lời gọi và nguồn căn cứ pháp luật của bước R.
