# VT Legal Reasoning Benchmark

Thư viện đánh giá năm tác vụ đoán định tư pháp Việt Nam, chạy qua lệnh `vt-legal-reasoning`.

| Lệnh điều phối | Task | Đầu vào của model | Metric |
| --- | --- | --- | --- |
| `issue` | MCQIssue | `question`, `options` | Sample-averaged F1 |
| `recall` | RuleRecall | Chuỗi `input` từ dataset Lebench | Macro F1 theo trích dẫn, thêm điểm cấp văn bản |
| `application` | LegalApplication | `facts_clean`, `issues`, `rules` | IMRS (rubric v4) |
| `conclusion` | LegalConclusion | `facts_clean`, `issues`, `rules`, `application` | CMDRS |
| `e2e` | End-to-End Judicial Conclusion | `facts_clean` và kết quả từ công cụ trong phiên | CMDRS |

## Bố cục và cài đặt

Mỗi task có `src/`, `scripts/` và `tests/`. `shared/evaluation/` chứa cấu hình, API, retry và lưu checkpoint. Rule Recall và E2E dùng chung native tool calling, workspace, client embedding và tiến trình FAISS trong `shared/legal_harness/`. Rule Conclusion và E2E dùng chung schema, kiểm tra criterion và hàm tính CMDRS. CLI cài bằng pip gọi các runner này qua entry point hiện có.

Từ thư mục gốc của checkout, dùng Python 3.10 trở lên trên Linux. Có thể dùng lại môi trường đã có hoặc tạo `.venv` để cách ly dependency.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
vt-legal-reasoning --help
```

Có thể cài trực tiếp bằng `python -m pip install /path/to/vt_legal_reasoning_bench-0.2.0-py3-none-any.whl`. Bản cài chứa code, prompt, schema và config mẫu. Dataset và corpus đọc từ thư mục runtime của bạn. Dùng `pip install -e '.[test]'` và `python -m pytest` khi phát triển trong checkout.

## Cấu hình CLI

Tạo file cấu hình từ mẫu đi kèm package.

```bash
vt-legal-reasoning --print-config-template > vt-legal-reasoning.toml
```

Các khóa TOML trùng tên biến `export` trong script. `[common]` áp dụng cho mọi task. `[issue]`, `[recall]`, `[application]`, `[conclusion]` và `[e2e]` áp dụng cho từng task. `[e2e.free]` và `[e2e.irac]` áp dụng riêng cho từng mode và kế thừa `[e2e]`.

```toml
[common]
BENCHMARK_ROOT = "/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench"
GENERATOR_MODEL = "Qwen/Qwen3-4B"

[issue]
EXPECTED_COUNT = 524

[e2e]
E2E_STRATEGY = "free"
WORKERS = 100

[e2e.irac]
GENERATOR_CONTEXT_WINDOW = "auto"
```

CLI chọn file đầu tiên theo thứ tự `--config FILE`, `VT_LEGAL_REASONING_CONFIG`, `./vt-legal-reasoning.toml`, rồi `~/.config/vt-legal-reasoning/config.toml` (hoặc `$XDG_CONFIG_HOME/vt-legal-reasoning/config.toml`). File ở thư mục config người dùng cho phép chạy từ bất kỳ working directory nào. Nên dùng đường dẫn tuyệt đối cho runtime paths vì đường dẫn tương đối tính từ working directory.

Thứ tự ghi đè từ thấp đến cao là mặc định trong code → `[common]` → task → mode E2E → biến môi trường → cờ CLI. Có thể dùng số và boolean TOML, chẳng hạn `MAX_STEPS = 64` và `RESUME = true`. `*_EXTRA_BODY` nhận bảng TOML hoặc chuỗi JSON. Khai báo API key qua biến môi trường. CLI truyền các giá trị tới bộ kiểm tra cấu hình của từng runner.

## Dữ liệu runtime

`BENCHMARK_ROOT` mặc định là `/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench`. Đây là thư mục runtime. Dữ liệu được mở ở chế độ chỉ đọc.

```text
BENCHMARK_ROOT/
├── MCQIssue/input/mcq.jsonl
├── RuleRecall/input/
│   ├── rule_recall_latest.jsonl
│   └── vietnamese-legal-corpus/
├── LegalApplication/input/rule_application_latest.jsonl
├── LegalConclusion/input/rule_conclusion_latest.jsonl
└── e2e/input/
    ├── e2e_latest.jsonl
    └── vietnamese-legal-corpus/
        ├── manifest.json
        ├── index.faiss
        ├── id_map.jsonl
        └── data/train-*.jsonl.gz
```

`BENCHMARK_ROOT`, `INPUT_JSONL`, `OUTPUT_DIR` và `CORPUS_DIR` có thể được truyền qua môi trường. `PROJECT_ROOT` mặc định là thư mục runtime của task. `OUTPUT_DIR` là thư mục cha của `RUN_ID`. MCQ mặc định kiểm tra 524 record, với `EXPECTED_COUNT` có thể cấu hình cho một input khác. Mỗi task đều kiểm tra toàn bộ JSONL trước khi chọn các dòng theo `LIMIT`.

## Endpoints và thinking

Khai báo `GENERATOR_BASE_URL`, `GENERATOR_MODEL` và `GENERATOR_API_KEY` theo server OpenAI-compatible đã triển khai. Ba task dùng rubric có nhóm `JUDGE_*` độc lập. Rule Recall và E2E thêm `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` và `EMBEDDING_API_KEY`. Model phải khớp tên được endpoint phục vụ. Các URL có thể có hậu tố `/v1`. Lấy API key từ môi trường triển khai.

| Vai trò | URL mặc định | Model mặc định |
| --- | --- | --- |
| Generator | `http://127.0.0.1:8001/v1` | `Qwen/Qwen3-4B` |
| Judge của Application | `http://172.29.62.173:8000/v1` | `DeepSeek-V4.1-Flash-1017` |
| Judge của Conclusion và E2E | `http://172.29.116.48:8000/v1` | `DeepSeek-V4.1-Flash-1017` |
| Embedding của Rule Recall và E2E | `http://172.29.131.136:8000/v1` | `Nemotron-3-Embed-8B-BF16` |

Các mặc định trên lấy từ cấu hình tham chiếu hoặc là địa chỉ mẫu. Hãy đặt URL theo từng dịch vụ thực tế, đặc biệt nếu chat và embedding được phục vụ trên hai port khác nhau.

- `GENERATOR_EXTRA_BODY` áp dụng cho cả năm task. Điền các tham số thinking theo chat template của model đang serve. Chuỗi trống hoặc `{}` dùng mặc định endpoint. Các file `.sh` export biến này dưới dạng JSON, ví dụ `export GENERATOR_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":true,"force_nonempty_content":true}}'`. Trong TOML có thể dùng `GENERATOR_EXTRA_BODY = { chat_template_kwargs = { enable_thinking = true, force_nonempty_content = true } }`. Các trường protocol như `messages`, `tools`, `model` và `max_tokens` do runner đặt.
- Với Judge của E2E, runner mặc định bật thinking với effort `75` (`xhigh`). Đặt `JUDGE_THINKING_MODE=default` để dùng mặc định endpoint hoặc `JUDGE_REASONING_EFFORT` để chọn mức khác. DeepSeek V4 trên vLLM hỗ trợ `on`, `off`, `low`, `high`, `xhigh`, `max` và effort từ 1–100. Qwen3 hỗ trợ `qwen3_on` và `qwen3_off` với effort trống. Khi dùng `JUDGE_EXTRA_BODY` để điều khiển thinking, để trống hai biến thinking của Judge.
- `GENERATOR_MAX_OUTPUT_TOKENS` của E2E và Rule Recall và `JUDGE_MAX_OUTPUT_TOKENS` của E2E mặc định là 131072 token (128k) mỗi request. Các task còn lại dùng mặc định 65536 token.
- `JUDGE_RESPONSE_FORMAT` mặc định là `json_schema`. Dùng `json_object` hoặc `none` nếu đó là dạng endpoint hỗ trợ. Cả ba chế độ đều kiểm tra cục bộ. `JUDGE_JSON_RETRIES` mặc định là `5`, tương ứng tối đa sáu lượt trả kết quả có cấu trúc cho Legal Conclusion và E2E, tính cả lượt đầu. Rule Application dùng các giới hạn riêng theo từng bước phục hồi mô tả bên dưới. Có thể ghi đè qua TOML hoặc biến môi trường. Retry HTTP dùng chính sách riêng.
- `API_TIMEOUT_SECONDS`, `API_MAX_RETRIES` và `RETRY_BACKOFF_SECONDS` điều khiển mỗi lời gọi. `GENERATOR_CONCURRENCY` giới hạn số mẫu đang sinh và `JUDGE_CONCURRENCY` giới hạn số mẫu đang chấm. Với Rule Recall và E2E, generation còn chịu giới hạn `WORKERS`. Các giá trị mặc định là 100 cho Rule Recall và E2E, 30 cho các task còn lại. `BATCH_SIZE` điều khiển nhịp ghi summary và sức chứa hàng đợi chờ Judge ở task có Judge. Có thể override từng biến độc lập với `LIMIT`.

### Context theo endpoint

`GENERATOR_CONTEXT_WINDOW` và `JUDGE_CONTEXT_WINDOW` mặc định là `auto`. Runner đọc `max_model_len` của model tương ứng từ `/v1/models` trên từng endpoint và lưu giới hạn đã nhận vào `config.json` và `run.log`. Với vLLM, đây là giới hạn do server cấu hình khi serve, tính cả prompt và output. [vLLM](https://docs.vllm.ai/en/latest/configuration/engine_args/#max-model-len)

Endpoint thiếu thông tin context sẽ tự kiểm tra giới hạn của request. Khi biết chính xác giới hạn đang serve, có thể khai báo số token cho từng role. `CONTEXT_WINDOW` là tên cũ của cấu hình Generator và có hiệu lực khi chưa đặt `GENERATOR_CONTEXT_WINDOW`. Nếu endpoint từ chối vì tổng ngân sách vượt context và trả về số token prompt cụ thể, runner có thể thử lại một lần với `max_tokens` vừa phần còn lại. Runner gửi nguyên prompt và lưu ngân sách thực tế trong metadata của lần gọi. Nếu prompt đã chiếm hết context, mẫu được ghi nhận là `context_overflow`.

## Chạy tác vụ

```bash
vt-legal-reasoning --task issue --limit 10
vt-legal-reasoning --task recall --limit 10
vt-legal-reasoning --task application --limit 10
vt-legal-reasoning --task conclusion --limit 10
vt-legal-reasoning --task e2e --strategy free --limit 10
vt-legal-reasoning --task irac --limit 10
```

Mỗi lệnh chạy một task. Dùng `--limit all` để chọn toàn bộ input. `--task irac` tương đương `--task e2e --strategy irac`. Dùng `--mode validate-only` để kiểm tra dữ liệu và ghi summary mà không gọi endpoint hoặc mở index. Nếu run trả về exit code 1 do điểm chưa đủ, đọc `summary.json` để xem điểm hiện có, độ phủ và trạng thái từng nhóm lỗi.

```bash
vt-legal-reasoning --config /path/to/benchmark.toml --task issue --mode validate-only
GENERATOR_CONTEXT_WINDOW=auto JUDGE_CONTEXT_WINDOW=auto vt-legal-reasoning --task irac --run-id irac-auto
```

Các script `.sh` vẫn dùng được từ checkout, ví dụ `LIMIT=10 bash scripts/evaluate.sh issue`. Chúng nạp source từ checkout và chọn Python theo thứ tự `PYTHON_BIN`, `VIRTUAL_ENV/bin/python`, `.venv/bin/python` của checkout, rồi `python3` trên `PATH`.

Runner cấp mẫu mới ngay khi có slot trống. Với Application, Conclusion và E2E, mỗi câu trả lời đã ghi checkpoint được đưa vào hàng đợi Judge ngay. Hàng đợi chứa tối đa `BATCH_SIZE` mẫu chưa vào Judge. Khi hàng đợi đầy, Generator chờ có chỗ trước khi lấy thêm mẫu. Với `judge-only`, Judge lấy trực tiếp từ các generation đã lưu và lấp slot trống theo `JUDGE_CONCURRENCY`. Nếu Generator và Judge dùng chung backend, các request của hai vai trò có thể chạy đồng thời trên backend đó.

## Rule Recall

Dataset `RuleRecall/input/rule_recall_latest.jsonl` theo định dạng Lebench. Mỗi record có `id` hoặc `doc_name`, chuỗi `input` và mảng trích dẫn `expected_answer`. `category` và `difficulty` là metadata tùy chọn. Agent nhận `input` và có thể truy xuất corpus ở `RuleRecall/input/vietnamese-legal-corpus`. Skill Lebench ưu tiên căn cứ trực tiếp giải quyết vấn đề pháp lý của vụ việc và chỉ đưa căn cứ về thủ tục, án phí hoặc thi hành án khi chúng cần thiết để giải quyết vấn đề đang xét. Agent nộp trích dẫn bằng `submit_rules`, ví dụ `Điều 114 Luật Tố tụng hành chính 2010`. Runner giữ tool nộp bài đến lượt `MAX_STEPS`, mặc định 64.

Scorer Lebench cho điểm cấp Điều và cấp văn bản theo phần thông tin có trong tham chiếu. Summary có macro và micro precision, recall, F1, số lượt gọi tool và thống kê theo category. `rule_recall_score` là alias của macro F1 cấp Điều. Theo cách tính của Lebench, case có tham chiếu hợp lệ mà agent chưa nộp được trích dẫn được chấm như nộp danh sách rỗng. Case thiếu tham chiếu có thể so khớp được ghi nhận riêng. `RESUME=1` tiếp tục các case còn thiếu và thử lại case gặp lỗi kỹ thuật.

Mỗi run lưu `rule_recall_results.jsonl`, `summary.json`, `config.json`, `run.log` và trace trong `conversations/`. Có thể chấm lại file kết quả của runner này hoặc của Lebench bằng scorer cục bộ.

```bash
vt-legal-reasoning --task recall --mode validate-only
vt-legal-reasoning --task recall --limit 10 --run-id recall-b200
vt-legal-reasoning --task recall --limit 10 --run-id recall-b200 --resume
RESULTS_JSONL="${BENCHMARK_ROOT:-/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench}/RuleRecall/outputs/recall-b200/rule_recall_results.jsonl" \
  vt-legal-reasoning --task recall --mode score-only --run-id recall-rescore
```

## E2E-Free và E2E-IRAC

Thử nghiệm [IRAC ablation](ablation/README.md) dùng chung pipeline E2E-IRAC và chọn endpoint theo lượt I, R, A và C trong cùng hội thoại. Bước R tra cứu legal corpus, và Judge chấm kết luận C theo rubric CMDRS.

Cả hai chế độ dùng `skill_judicial_conclusion_free.md` làm system prompt nền, gồm nguyên tắc pháp lý, mô tả công cụ và yêu cầu về câu trả lời cuối. Free tự chọn cách giải và quyết định khi nào cần tra cứu. IRAC nối thêm `skill_judicial_conclusion_irac.md`, hướng dẫn xác định vấn đề, truy xuất và đọc căn cứ pháp luật, áp dụng luật vào tình tiết rồi kết luận. Bước R yêu cầu tra cứu khi công cụ còn khả dụng. Hai chế độ chạy cùng agent loop, Judge, tool schemas, corpus, retry và ngân sách khi dùng cùng cấu hình. Thứ tự lấy mẫu theo JSONL, còn artifacts được ghi khi từng worker hoàn thành. Judge chấm kết luận cuối theo cùng rubric CMDRS và dùng gold issues, rules, application làm tham chiếu.

Rule Recall và E2E dùng định dạng snapshot FAISS-only version 4 của Lebench, với ID map và các shard được đánh số liên tục. Runner kiểm tra manifest và hash các file corpus để xác minh resume. Mỗi run có một tiến trình corpus nạp FAISS và ID map dùng chung cho các worker. Mỗi văn bản được đọc từ shard và kiểm tra ID theo vị trí khi truy xuất. Embedding giữ query prefix và phép chuẩn hóa L2 từ Lebench. Corpus tham chiếu có index khoảng 2,8 GB. Cấp thêm RAM cho ID map, các worker và các phản hồi công cụ lớn.

`EMBEDDING_MODEL` là tên model được gửi đến API. `EMBEDDING_INDEX_MODEL` là tên checkpoint đã tạo các vector trong `index.faiss`. Tên checkpoint phải khớp trường `embedding_model` trong `manifest.json`. Cấu hình B200 mặc định ghép alias `Nemotron-3-Embed-8B-BF16` với checkpoint `nvidia/Nemotron-3-Embed-8B-BF16`. Nếu dùng alias khác, đặt `EMBEDDING_INDEX_MODEL` theo manifest và phục vụ cùng trọng số. Đặt `EMBEDDING_MODEL=""` để gửi trực tiếp tên trong manifest. Runner xác minh tên checkpoint và hình dạng vector, còn trọng số được cấu hình trên embedding server.

Chat endpoint phải hỗ trợ native OpenAI tool calls và trả `tool_calls` có ID. Bật tool-call parser phù hợp với model khi serve và bật reasoning parser phù hợp nếu endpoint có trường reasoning riêng. `GENERATOR_REASONING_FIELD=omit` dùng hành vi Lebench. Nếu protocol của endpoint yêu cầu gửi lại reasoning của lượt gọi tool, đặt `reasoning_content` hoặc `reasoning` theo protocol. `SAVE_REASONING_CONTENT` điều khiển lưu trường reasoning trong assistant trace.

`SEARCH_THREADS` mặc định là 1 và `MAX_STEPS` mặc định là 64 cho E2E và Rule Recall. Ở lượt `MAX_STEPS` của E2E, runner gỡ tools khỏi request và thêm một tin nhắn yêu cầu agent hoàn thành các bước còn lại theo system prompt và trả câu trả lời cuối cùng. Hướng dẫn này dùng chung cho Free và IRAC.

### Văn bản dài và quản lý context

Rule Recall, E2E-Free và E2E-IRAC dùng `POST /tokenize` của vLLM để đếm token sau khi render messages và tool schemas với cùng chat template của generator. Context thực tế là giá trị nhỏ nhất trong các giới hạn có sẵn từ `GENERATOR_CONTEXT_WINDOW` (hoặc `/v1/models` ở chế độ `auto`) và `max_model_len` của tokenizer. Harness dự trữ `GENERATOR_MAX_OUTPUT_TOKENS` và một khoảng đệm bằng giá trị lớn hơn giữa 512 token và 2% context. Ngưỡng xử lý là 80% ngân sách input còn lại. Ước tính UTF-8 chỉ dùng để đề xuất ranh giới chia đoạn, rồi tokenizer xác nhận từng request. [Giao thức tokenizer vLLM](https://docs.vllm.ai/en/v0.34.0/api/vllm/entrypoints/serve/tokenize/protocol/)

Mặc định `GENERATOR_BASE_URL=http://host:8000/v1` dùng `http://host:8000/tokenize`. Nếu generator đi qua gateway, cấu hình `TOKEN_COUNT_URL` hoặc cờ `--token-count-url` bằng URL trực tiếp đến tokenizer phục vụ cùng model và template. Runner thử đếm prompt trước khi chạy full và báo lỗi nếu endpoint đếm token không hoạt động. Nếu server không công bố giới hạn context ở cả hai endpoint, đặt `GENERATOR_CONTEXT_WINDOW` để bật kiểm tra ngân sách chủ động. `TOKEN_COUNT_API_KEY` đặt key riêng cho tokenizer hoặc dùng chuỗi trống cho tokenizer không yêu cầu xác thực. Khi bỏ qua biến này, tokenizer dùng cùng key với generator.

Với gateway không có `/tokenize`, đặt `TOKEN_COUNT_MODE=estimate` để ước lượng prompt bằng số byte UTF-8 của request kèm phần đệm định dạng. Nếu `/v1/models` thiếu context window, đặt `GENERATOR_CONTEXT_WINDOW` làm ngân sách cục bộ. Trace đánh dấu số ước lượng bằng `token_count_source=estimated_utf8`. Số token thực tế do API báo vẫn nằm trong `usage`.

```bash
vt-legal-reasoning --task recall --limit 10 --token-count-url http://host:8000/tokenize
```

- Khi kết quả `get_legal_rule` vượt ngưỡng, harness chia văn bản thành đoạn chồng lấn và dùng cùng model generator để chấm mức liên quan từ 0 đến 10. Model chấm đoạn thấy lịch sử trước lần đọc và các điểm trước đó trong giới hạn context. Agent nhận đoạn có điểm cao nhất, kèm `partial_document`, `selected_chunk`, `total_chunks` và `character_span`. Nếu server báo quá context trong lúc chấm, harness thử chia nhỏ. JSON điểm sai định dạng được thử lại một lần.
- Khi lịch sử công cụ gần đầy context, harness dùng cùng model generator để tóm tắt các lượt đã hoàn tất. Request tiếp theo giữ system prompt, đề bài gốc và các lượt gần nhất còn phù hợp. Log hội thoại lưu nội dung các lượt gốc của agent và tool, thông tin tóm tắt trong `compactions` và điểm các đoạn trong `document_scoring`.
- Hai loại request phụ chạy với tools rỗng, được tính vào số lượt gọi API và token usage, và có ngân sách riêng `CHUNK_SCORE_MAX_TOKENS` và `COMPACTION_MAX_TOKENS` (mặc định 2048 mỗi loại). `VERBOSITY=1` hiển thị điểm đoạn và mức giảm context. Ba trạng thái kỹ thuật là `context_error` khi prompt vẫn vượt ngân sách, `auxiliary_error` khi model phụ thất bại, và `token_count_error` khi tokenizer gặp lỗi trong lúc xử lý mẫu.
- Mỗi lượt chạy mẫu lưu một file `trajectories/<workspace-id>.jsonl.gz`. Mỗi dòng được ghi trước request, gồm ID mẫu, loại lượt gọi, step, messages, wire messages, tools, giới hạn output, `prompt_tokens` và `token_count_source`. Có thể tắt ghi file bằng `SAVE_TRAJECTORIES=0`. Trace dùng redaction của benchmark và tuân theo `SAVE_REASONING_CONTENT`. Đọc bằng `gzip.open(path, "rt", encoding="utf-8")`.

Có thể đặt riêng `EMBEDDING_TIMEOUT_SECONDS`. Workspace mới cho mỗi lần chạy sample chỉ chứa ghi chú của phiên đó.

## Resume, judge-only và score-only

Dùng `RUN_ID` cũ và giữ dataset, tập sample, model settings, prompt và phiên bản code tương thích. E2E kiểm tra cả corpus, embedding, tool schemas, resource budgets và strategy. Lỗi resume do fingerprint cần một run mới. Từng generation hoàn tất được checkpoint trước khi chấm.

```bash
vt-legal-reasoning --task conclusion --resume --run-id conclusion-b200 --limit 10
vt-legal-reasoning --task irac --resume --run-id irac-b200 --limit 10
```

Dùng `GENERATION_JSONL` trỏ tới `generations.jsonl` của một run tương thích có `config.json` bên cạnh. Run mới đọc artifacts nguồn ở chế độ chỉ đọc, kế thừa tập sample của nguồn và có thể chọn ít hơn bằng `LIMIT`. Judge-only (alias `rejudge`) chấm lại final answer bằng Judge mới. E2E rejudge chỉ dùng dataset, generation và config của run nguồn, nên có thể chạy ở môi trường chỉ truy cập Judge. Trace và workspace của agent nằm trong run nguồn.

```bash
GENERATION_JSONL="$BENCHMARK_ROOT/LegalApplication/outputs/application-b200/generations.jsonl" \
  vt-legal-reasoning --task application --mode judge-only --run-id application-rejudge

GENERATION_JSONL="$BENCHMARK_ROOT/LegalConclusion/outputs/conclusion-b200/generations.jsonl" \
  vt-legal-reasoning --task conclusion --mode judge-only --run-id conclusion-rejudge

GENERATION_JSONL="$BENCHMARK_ROOT/e2e/outputs/irac/irac-b200/generations.jsonl" \
  vt-legal-reasoning --task irac --mode rejudge --run-id irac-rejudge

GENERATION_JSONL="$BENCHMARK_ROOT/MCQIssue/outputs/issue-b200/generations.jsonl" \
  vt-legal-reasoning --task issue --mode score-only --run-id issue-rescore
```

Score-only dùng parser xác định và tính lại điểm MCQ tại chỗ. Lỗi endpoint hoặc envelope không đưa vào mẫu số MCQ. Bài làm sai định dạng, rỗng hoặc hết ngân sách được ghi là lỗi model và có F1 bằng 0 theo chính sách MCQ.

### Rule Application và evidence theo ID

Protocol `imrs_evidence_v5` lập chỉ mục toàn bộ `model_answer` theo câu, dòng, mục Markdown và hàng bảng. Judge trả `evidence_ids` từ các đoạn của mẫu hiện tại. Schema được sinh riêng cho từng request, với các khóa bắt buộc là đúng những criterion cần chấm. Trình kiểm tra cục bộ xác minh score 0–2, giải thích và evidence, rồi dùng offset ký tự để trích nguyên văn `model_answer[start:end]`. ID xác nhận nguồn của evidence. Judge vẫn phải đánh giá mức độ hỗ trợ điểm theo rubric. Matcher cũ tiếp tục phục vụ dữ liệu trích dẫn của protocol trước.

Runner giữ từng tiêu chí hợp lệ và chỉ gửi các tiêu chí còn thiếu hoặc lỗi ở các lượt sau.

1. Chấm toàn mẫu.
2. Chấm nhóm tiêu chí còn thiếu, tối đa `JUDGE_TARGETED_RETRIES` lần. Mặc định là giá trị nhỏ hơn giữa 2 và `JUDGE_JSON_RETRIES`.
3. Chấm từng tiêu chí còn thiếu, tối đa `JUDGE_CRITERION_ATTEMPTS` lần mỗi tiêu chí, mặc định 1.
4. Nếu cấu hình cả `SECONDARY_JUDGE_BASE_URL` và `SECONDARY_JUDGE_MODEL`, chấm từng tiêu chí còn thiếu bằng Judge dự phòng, tối đa `SECONDARY_JUDGE_ATTEMPTS` lần mỗi tiêu chí, mặc định 1. Đặt `SECONDARY_JUDGE_API_KEY` qua môi trường khi cần xác thực.

Lượt chỉ sửa evidence giữ điểm, giải thích và các ID đã hợp lệ. Nếu bằng chứng hợp lệ buộc phải đổi điểm, Judge trả giải thích mới và `rescore_reason` theo rubric. Lỗi kỹ thuật kéo dài được ghi là `unresolved_criteria` trong `errors.jsonl` và danh sách cần xem xét trong `summary.json`. Mẫu đó chưa có điểm IMRS và khác trường hợp tham chiếu `needs_review`.

`judge_progress.jsonl` lưu từng lần gọi và phản hồi gốc, kết quả xác minh tiêu chí, phase và hash của schema. `evaluations.jsonl` ghi kết quả đầy đủ, nguồn mỗi evidence và phản hồi Judge cuối. Resume kiểm tra fingerprint và phát lại các phản hồi trong checkpoint để giữ chính xác các tiêu chí hợp lệ. Các giới hạn retry áp dụng mỗi lần chạy hoặc resume. Nếu endpoint hết context kể cả khi chấm từng tiêu chí, xem các lỗi trong summary và kiểm tra context của Judge.

Để chấm lại từ generation cũ, giữ nguyên dataset, dùng `RUN_ID` mới và giữ `config.json` của run nguồn bên cạnh `generations.jsonl`. Runner đọc câu trả lời đã lưu và gọi Judge cho các generation hợp lệ được chọn.

```bash
INPUT_JSONL='/path/to/original/rule_application_latest.jsonl' \
MODE=judge-only RUN_ID=application-v5 \
GENERATION_JSONL='/path/to/old-run/generations.jsonl' \
bash scripts/evaluate.sh application
```

Để tiếp tục run `judge-only` v5, chạy lại cùng lệnh và thêm `RESUME=1`. Để tiếp tục run full v5, dùng `RESUME=1` cùng `RUN_ID` và cấu hình của run đó.

## Điểm và artifacts

- **Issue Spotting.** `issue_score` là trung bình theo sample của \(2TP / (2TP + FP + FN)\). Summary còn có macro precision, macro recall, exact match và breakdown theo category, độ khó (`muc_do`), số đáp án đúng và loại câu hỏi.
- **IMRS.** Điểm issue bằng tổng điểm criterion chia cho hai lần số criterion. `reference_verdict` giúp Judge đối chiếu. Judge vẫn chấm đủ tiêu chí ở issue có `needs_review` và ghi lý do trong `review_reason`. Điểm case bằng trung bình các issue có tiêu chí. Nếu toàn bộ issue có rubric rỗng, điểm case là `null` và case được đánh dấu `needs_review`. `application_score` là trung bình các case có điểm.
- **CMDRS.** Điểm case bằng tổng điểm criterion chia cho hai lần số criterion. Judge luôn cho 0, 1 hoặc 2 cho mỗi criterion và ghi `reference_problem` khi tham chiếu cần xem lại. `conclusion_score` là trung bình các case có điểm. `e2e_score` là alias của cùng số điểm.
- **Coverage.** `score_denominator` là số case có điểm và `score_coverage` là tỷ lệ trên tập đã chọn. Case có điểm và được đánh dấu `needs_review` được tính vào cả `scored_count` và `needs_review_count`. `score_complete` có thể là `true` với trạng thái `completed_with_needs_review` khi toàn bộ case đã có điểm. `score_partial` đánh dấu khi có điểm hợp lệ và còn case chưa chấm được. Điểm tổng hợp là `null` khi mẫu số bằng 0.

Run được lưu tại `$BENCHMARK_ROOT/<task>/outputs/$RUN_ID/` hoặc `$BENCHMARK_ROOT/e2e/outputs/$E2E_STRATEGY/$RUN_ID/`. Các artifacts chính gồm `config.json` cho provenance, `generations.jsonl` cho response của model, `evaluations.jsonl` cho kết quả từng case, `errors.jsonl` cho lỗi và retry, `summary.json` cho điểm và coverage, và `run.log` cho tiến độ. E2E bổ sung `conversations/` và `workspaces/`, cùng telemetry về công cụ, steps, token usage, latency và lỗi theo giai đoạn.

Khi `RUN_ID` để trống, CLI và shell script tự ghép timestamp UTC tới microsecond với `GENERATOR_MODEL`. Ví dụ `Qwen/Qwen3-4B` cho `20261208T042007.123456Z-Qwen-Qwen3-4B`. Ký tự như `/` được thay bằng `-` để tên nằm trong một thư mục. Đặt `RUN_ID` hoặc `--run-id` để dùng tên riêng. Khi resume, truyền lại đúng `RUN_ID` của run đã có.

## Deploy lên B200

Đồng bộ code vào thư mục tách khỏi dữ liệu. Ví dụ `b200` là SSH host alias và thư mục cài code trên server là `~/vt-legal-reasoning-bench-code`.

```bash
rsync -av --exclude='.git/' --exclude='.venv/' --exclude='input/' \
  --exclude='outputs/' --exclude='.env*' --exclude='__pycache__/' \
  --exclude='.pytest_cache/' --exclude='build/' --exclude='dist/' \
  ./ b200:~/vt-legal-reasoning-bench-code/
```

Trên B200, cài môi trường một lần rồi cấu hình các endpoint đã chạy. Có thể chuyển riêng wheel sang server và cài bằng `pip install /path/to/wheel.whl`. Ví dụ cài từ checkout, kiểm tra input rồi chạy thử 10 sample.

```bash
cd ~/vt-legal-reasoning-bench-code
export BENCHMARK_ROOT=/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
vt-legal-reasoning --task e2e --mode validate-only
vt-legal-reasoning --task irac --limit 10 --run-id irac-b200
```
