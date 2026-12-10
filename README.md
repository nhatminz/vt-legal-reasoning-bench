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
- `JUDGE_RESPONSE_FORMAT` mặc định là `json_schema`. Dùng `json_object` hoặc `none` nếu đó là dạng endpoint hỗ trợ. Cả ba chế độ đều kiểm tra schema cục bộ. `JUDGE_JSON_RETRIES` mặc định là `5`, tương ứng tối đa sáu lượt trả kết quả có cấu trúc cho mỗi mẫu, tính cả lượt đầu. Có thể ghi đè qua TOML hoặc biến môi trường. Retry HTTP dùng chính sách riêng.
- `API_TIMEOUT_SECONDS`, `API_MAX_RETRIES` và `RETRY_BACKOFF_SECONDS` điều khiển mỗi lời gọi. Với Rule Recall và E2E, `BATCH_SIZE`, `GENERATOR_CONCURRENCY` và `WORKERS` mặc định là 100. Để chạy trên 100 mẫu đồng thời, tăng cả ba biến. Generation lấy giới hạn nhỏ nhất trong ba biến và số mẫu còn lại. E2E mặc định `JUDGE_CONCURRENCY=100`. Các task còn lại dùng batch và concurrency mặc định 30. Có thể override từng biến độc lập với `LIMIT`.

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

Application, Conclusion và E2E ghi checkpoint của từng câu trả lời. Khi một batch đã sinh xong, Judge chấm batch đó trong lúc Generator xử lý batch tiếp theo. Hàng đợi giữ tối đa một batch chờ chấm và tạo backpressure khi Judge chậm hơn. Nếu cả hai vai trò dùng chung backend, các request từ hai pha có thể chạy đồng thời trên backend đó.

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

Cả hai chế độ dùng `skill_judicial_conclusion_free.md` làm system prompt nền, gồm nguyên tắc pháp lý, mô tả công cụ và yêu cầu về câu trả lời cuối. Free tự chọn cách giải và quyết định khi nào cần tra cứu. IRAC nối thêm `skill_judicial_conclusion_irac.md`, hướng dẫn xác định vấn đề, truy xuất và đọc căn cứ pháp luật, áp dụng luật vào tình tiết rồi kết luận. Bước R yêu cầu tra cứu khi công cụ còn khả dụng. Hai chế độ chạy cùng agent loop, Judge, tool schemas, corpus, retry và ngân sách khi dùng cùng cấu hình. Thứ tự lấy mẫu theo JSONL, còn artifacts được ghi khi từng worker hoàn thành. Judge chấm kết luận cuối theo cùng rubric CMDRS và dùng gold issues, rules, application làm tham chiếu.

Rule Recall và E2E dùng định dạng snapshot FAISS-only version 4 của Lebench, với ID map và các shard được đánh số liên tục. Runner kiểm tra manifest và hash các file corpus để xác minh resume. Mỗi run có một tiến trình corpus nạp FAISS và ID map dùng chung cho các worker. Mỗi văn bản được đọc từ shard và kiểm tra ID theo vị trí khi truy xuất. Embedding giữ query prefix và phép chuẩn hóa L2 từ Lebench. Corpus tham chiếu có index khoảng 2,8 GB. Cấp thêm RAM cho ID map, các worker và các phản hồi công cụ lớn.

`EMBEDDING_MODEL` là tên model được gửi đến API. `EMBEDDING_INDEX_MODEL` là tên checkpoint đã tạo các vector trong `index.faiss`. Tên checkpoint phải khớp trường `embedding_model` trong `manifest.json`. Cấu hình B200 mặc định ghép alias `Nemotron-3-Embed-8B-BF16` với checkpoint `nvidia/Nemotron-3-Embed-8B-BF16`. Nếu dùng alias khác, đặt `EMBEDDING_INDEX_MODEL` theo manifest và phục vụ cùng trọng số. Đặt `EMBEDDING_MODEL=""` để gửi trực tiếp tên trong manifest. Runner xác minh tên checkpoint và hình dạng vector, còn trọng số được cấu hình trên embedding server.

Chat endpoint phải hỗ trợ native OpenAI tool calls và trả `tool_calls` có ID. Bật tool-call parser phù hợp với model khi serve và bật reasoning parser phù hợp nếu endpoint có trường reasoning riêng. `GENERATOR_REASONING_FIELD=omit` dùng hành vi Lebench. Nếu protocol của endpoint yêu cầu gửi lại reasoning của lượt gọi tool, đặt `reasoning_content` hoặc `reasoning` theo protocol. `SAVE_REASONING_CONTENT` điều khiển lưu trường reasoning trong assistant trace.

`SEARCH_THREADS` mặc định là 1 và `MAX_STEPS` mặc định là 64 cho E2E và Rule Recall. Ở lượt `MAX_STEPS` của E2E, runner gỡ tools khỏi request và thêm một tin nhắn yêu cầu agent hoàn thành các bước còn lại theo system prompt và trả câu trả lời cuối cùng. Hướng dẫn này dùng chung cho Free và IRAC.

### Văn bản dài và quản lý context

Rule Recall, E2E-Free và E2E-IRAC dùng chung cơ chế quản lý context của Lebench. Khi biết context từ endpoint hoặc cấu hình, harness dự trữ `GENERATOR_MAX_OUTPUT_TOKENS` và thêm khoảng đệm bằng giá trị lớn hơn giữa 512 token và 2% context. Ngưỡng xử lý là 80% ngân sách input còn lại, ước tính từ số byte UTF-8 của request. Nếu dùng `auto` và endpoint thiếu thông tin, runner tiếp tục gửi request và dùng giới hạn do server báo. Có thể đặt rõ `GENERATOR_CONTEXT_WINDOW` để bật dự toán trong trường hợp này.

- Khi kết quả `get_legal_rule` vượt ngưỡng, harness chia văn bản thành đoạn chồng lấn và dùng cùng model generator để chấm mức liên quan từ 0 đến 10. Model chấm đoạn thấy lịch sử trước lần đọc và các điểm trước đó trong giới hạn context. Agent nhận đoạn có điểm cao nhất, kèm `partial_document`, `selected_chunk`, `total_chunks` và `character_span`. Nếu server báo quá context trong lúc chấm, harness thử chia nhỏ. JSON điểm sai định dạng được thử lại một lần.
- Khi lịch sử công cụ gần đầy context, harness dùng cùng model generator để tóm tắt các lượt đã hoàn tất. Request tiếp theo giữ system prompt, đề bài gốc và các lượt gần nhất còn phù hợp. Log hội thoại lưu nội dung các lượt gốc của agent và tool, thông tin tóm tắt trong `compactions` và điểm các đoạn trong `document_scoring`.
- Hai loại request phụ chạy với tools rỗng, được tính vào số lượt gọi API và token usage, và có ngân sách riêng `CHUNK_SCORE_MAX_TOKENS` và `COMPACTION_MAX_TOKENS` (mặc định 2048 mỗi loại). `VERBOSITY=1` hiển thị điểm đoạn và mức giảm context. Khi phần input vẫn vượt ngân sách, trạng thái là `context_error`. Khi model phụ trả nội dung lỗi hoặc request phụ thất bại vì lý do khác, trạng thái là `auxiliary_error`.
- Mỗi lượt chạy mẫu lưu một file `trajectories/<workspace-id>.jsonl.gz`. Mỗi dòng được ghi trước request, gồm ID mẫu, loại lượt gọi, step, messages, wire messages, tools, giới hạn output và ước tính input. Có thể tắt bằng `SAVE_TRAJECTORIES=0`. Trace dùng redaction của benchmark và tuân theo `SAVE_REASONING_CONTENT`. Đọc bằng `gzip.open(path, "rt", encoding="utf-8")`.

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

### Rule Application và lỗi evidence

Judge sao chép đoạn ngắn nhất đủ chứng minh điểm từ `model_answer`. Validator tìm lần lượt đoạn trích chính xác, đoạn khớp sau chuẩn hóa Unicode NFC và khoảng trắng, rồi đoạn khớp theo quy tắc định dạng. Các quy tắc định dạng nhận diện cặp nhấn Markdown và backtick nội dòng, ngoặc kép tương đương, dấu đầu dòng và blockquote có ngữ cảnh rõ ràng, escape Markdown và một số ký hiệu LaTeX tương đương trong công thức nội dòng. Evidence được lấy trực tiếp từ lát cắt liên tục `model_answer[start:end]`. Nếu cùng một cách chuẩn hóa dẫn đến các đoạn nguồn khác nhau, Judge sẽ được yêu cầu xác minh.

Khi chưa khớp, validator tìm đoạn liên tục quanh các từ chung ít lặp, kèm biên câu, mệnh đề và dòng. Đoạn evidence tối đa 512 ký tự và 80 token được dò tối đa 192 ứng viên từ tối đa 8 vị trí neo trong đoạn trích, với 12 lần xuất hiện nguồn cho mỗi neo. Chấp nhận tự động cần ít nhất 48 ký tự, 9 từ viết thường và 2 vị trí neo. Chỉ được khác một token, với ít nhất hai từ khớp ở mỗi phía, độ khớp token tối thiểu 0,89 và độ khớp ký tự tối thiểu 0,97. Điểm xếp hạng lấy giá trị nhỏ hơn giữa hai tỷ lệ và phải hơn các ứng viên ở đoạn nguồn khác ít nhất 0,04. Các ngưỡng yêu cầu ngữ cảnh đủ dài để xác định đoạn gốc và giữ chuỗi ngắn hoặc mơ hồ cho Judge kiểm tra.

Mọi ký tự ngoài token được sửa phải khớp sau chuẩn hóa định dạng. Quy tắc tự động hỗ trợ lỗi dấu theo cụm cố định như `yêu tố` thành `yếu tố`, một chữ cái ASCII bị lặp trong từ dài, hoặc một ký tự khác hệ chữ nằm giữa một từ Latin đủ dài. Cụm phủ định, nghĩa vụ, ngoại lệ, số liệu, điều khoản, toán tử và tên chủ thể được bảo vệ bằng yêu cầu khớp ngữ cảnh và các kiểm tra bổ sung. Lỗi đổi nhiều token, dịch thuật, paraphrase hoặc ghép đoạn rời cần Judge xác minh. Ví dụ `existencia` và `existence` có thể xuất hiện trong gợi ý cho Judge, còn evidence được lưu là đoạn nguyên văn từ nguồn.

`errors.jsonl` phân biệt `invalid_judge_json`, `invalid_judge_schema` và `invalid_judge_evidence`. Validator báo lỗi theo `issue_id`, `criterion_id`, `evidence_index`, nội dung và lý do. Vị trí `null` có thể chỉ cả trường evidence. Lượt sửa nhận phản hồi gốc của lượt trước, danh sách lỗi, tối đa ba gợi ý nguyên văn cho mỗi trích dẫn và `model_answer`. Tiêu chí đã hợp lệ được giữ qua các lượt retry. Với sửa evidence, runner giữ score, explanation và các đoạn đã hợp lệ. Judge có thể đổi điểm ở tiêu chí còn lỗi nếu cung cấp explanation mới theo rubric và evidence vượt qua kiểm tra. Với JSON có ký tự điều khiển chưa escape bên trong chuỗi, validator chỉ escape ký tự đó rồi chạy lại strict JSON, schema và evidence validation đầy đủ.

Protocol hiện tại là `imrs_evidence_v4` cho Rule Application và `cmdrs_scored_review_v1` cho Legal Conclusion và E2E. Version được ghi trong `config.json`, `evaluations.jsonl` và `summary.json`. Phản hồi cuối của Judge lưu trong `raw_judge_response`. Các phản hồi bị từ chối nằm trong metadata của lượt gọi và `errors.jsonl`. Kết quả đã kiểm tra và ghép nằm trong `issues_evaluation`. `evidence_recovery` ghi cách phục hồi, vị trí nguồn theo chỉ số ký tự bắt đầu từ 0, SHA-256 của phản hồi và thứ tự lượt kiểm tra. Resume replay các phản hồi theo thứ tự để kiểm tra lại kết quả đã lưu.

Trong `summary.json`, mỗi mẫu có điểm thuộc một nhóm recovery theo thứ tự ưu tiên Judge retry, fuzzy, định dạng, Unicode và khoảng trắng, sửa cú pháp JSON, rồi không cần recovery. Số sự kiện evidence cho biết số lượt khôi phục đoạn trích theo phương pháp, với khả năng một mẫu có nhiều sự kiện. Số phản hồi JSON tính theo lượt gọi. Mẫu còn lỗi evidence nằm trong lỗi kỹ thuật và nằm ngoài `scored_count`.

Dùng lệnh sau để tiếp tục một run Application cùng protocol, cấu hình và tập mẫu. Runner lấy câu trả lời từ checkpoint và chỉ gọi Judge cho các mẫu có generation nhưng còn thiếu evaluation, kể cả mẫu hết retry trước đó.

```bash
RESUME=1 RUN_ID='<run-id>' bash scripts/evaluate.sh application
```

Để chấm theo protocol mới từ run cũ, tạo run `judge-only` với `RUN_ID` mới và dùng `generations.jsonl` đã lưu cùng dataset cũ. Mọi generation hợp lệ được chọn sẽ được chấm theo protocol hiện tại trong thư mục riêng. Để resume run `judge-only`, truyền lại `MODE`, `GENERATION_JSONL` và `RUN_ID` như cũ, rồi thêm `RESUME=1`.

```bash
MODE=judge-only RUN_ID=application-v4 \
  GENERATION_JSONL='/path/to/old-run/generations.jsonl' \
  bash scripts/evaluate.sh application
```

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
