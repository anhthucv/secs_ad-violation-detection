# T16 · Knowledge Graph VietRegGuard

T16 xây dựng kho bằng chứng Neo4j cho S4. Definition of Done là truy vấn được chuỗi **hoạt chất → công dụng được nghiên cứu → hành vi quảng cáo liên quan → điều khoản đã duyệt**, kèm bằng chứng khoa học và nguyên văn pháp luật. Một nghiên cứu hỗ trợ công dụng và việc một cách quảng cáo có được phép hay không là hai kết luận cần duyệt độc lập.

| Task | Điểm nối với T16 |
|---|---|
| T06 | T16 đọc Parquet đã lưu từ PhoBERT-NER. Tên nhận diện là đầu vào tra UNII |
| T07 | T16 dùng Neo4j local theo Compose. Runbook lab hiện mô tả MinIO và Qdrant |
| T11 | Cấp endpoint OpenAI-compatible và ID model vLLM cho trích xuất luật và PubMed |
| T15 | Cấp `law_chunks.jsonl` và export PubMed trước embedding |
| T17 | Dùng Cypher lấy bằng chứng, lọc theo snapshot và ghép với kết quả retriever qua ID nguồn |

CLI, adapter, review, Neo4j loader và truy vấn đã có. Kiểm thử local dùng fixture cho chuỗi bằng chứng và dùng API openFDA công khai để xác minh định danh. Nghiệm thu cần chạy vLLM trên dữ liệu thật, duyệt thủ công và đọc lại chuỗi từ Neo4j môi trường tích hợp.

## Luồng xử lý

```mermaid
flowchart LR
    N["Parquet PhoBERT-NER"] --> F["openFDA Substance"]
    F --> I["UNII và tên đồng nghĩa"]
    I --> G["Neo4j"]
    I --> SP["Ứng viên UNII theo tên trong đoạn"]
    L["Law chunks JSONL"] --> LA["Validate và audit"]
    LA --> V["vLLM"]
    V --> LR["Duyệt CSV luật"]
    LR --> G
    P["PubMed JSONL và mapping"] --> SP
    SP --> PV["vLLM"]
    PV --> PR["Duyệt CSV khoa học"]
    PR --> SE["StudyEvidence"]
    SE --> G
    U["Công dụng và cách diễn đạt quảng cáo"] --> C["Đề xuất ClaimApplicability"]
    LR --> C
    C --> CR["Duyệt CSV áp dụng luật"]
    CR --> G
    G --> Q["Cypher + snapshot"]
    Q --> R["T17 FastAPI RAG"]
```

## File chính

| File trong `ai/rag/` | Trách nhiệm |
|---|---|
| `kg/__main__.py` | CLI và điều phối |
| `kg/law.py`, `kg/legal_prompt.txt`, `kg/http.py` | Validate luật, audit, gọi vLLM, HTTP retry và lịch sử review |
| `kg/ner_input.py`, `kg/substance.py` | Đọc Parquet, tra openFDA, cache, chuẩn hóa và validate UNII |
| `kg/evidence.py`, `kg/study_prompt.txt` | Adapter PubMed, schema bằng chứng và duyệt áp dụng luật |
| `kg/neo4j_loader.py`, `kg/queries.cypher`, `kg/acceptance.cypher` | Nạp graph, snapshot, truy vấn T17 và nghiệm thu |
| `kg/mock_law.jsonl`, `kg/test_kg.py`, `kg/test_evidence.py` | Fixture và kiểm thử |
| `requirements-kg.txt` | Neo4j Python driver và PyArrow |

## Dữ liệu đầu vào

| Nguồn | Bắt buộc | Tùy chọn và ví dụ |
|---|---|---|
| Luật T15 | JSONL UTF-8. Các key `chunk_id`, `doc_id`, `so_hieu`, `kind`, `dieu`, `dieu_title`, `khoan`, `diem`, `product_scope`, `effective_from`, `amended_by`, `citation`, `text`, `index_text` | `khoan` và `diem` có thể là `null`, `amended_by` là mảng có thể rỗng. Ví dụ ID `luat-qc:d8:k11` với citation `Điều 8 khoản 11`. Dùng `text` để so trích dẫn. [Corpus T15](data/law_chunks.jsonl) |
| PhoBERT-NER | File hoặc thư mục Parquet. Có `ner_status`, `ner_model_version`, `entities[]` gồm `type`, `text`, `start`, `end`, `score`. Chỉ đọc entity `ACTIVE_INGREDIENT` ở dòng `success` | Nên xuất `normalized_text` để đối chiếu offset, cùng `post_id`, `platform`, `topic`, `partition`, `offset` để truy vết. Ví dụ span `{"type":"ACTIVE_INGREDIENT","text":"Ascorbic Acid","start":0,"end":13,"score":0.95}` |
| PubMed T15 | JSONL UTF-8 trước embedding, chứa PMID dạng số nguyên dương hoặc chuỗi chữ số, và đoạn nguyên văn không rỗng | Mapping `doc_id`, `chunk_id`, `version`, `withdrawn`. Nếu một PMID có nhiều đoạn thì cần `chunk_id` duy nhất. Nếu không có phiên bản, dùng hash văn bản. Nếu ánh xạ `withdrawn`, giá trị phải là boolean |
| openFDA | Danh sách UTF-8, một tên mỗi dòng, hoặc output NER từ bước 4 | Ví dụ `Ascorbic Acid`, `NIACINAMIDE`, `UNII:PQ6CK8PD0R`. `substances.json` do CLI tạo chứa UNII, tên ưu tiên, aliases, normalized keys và metadata nguồn. [API Substance](https://open.fda.gov/apis/other/substance/example-api-queries/) |
| Duyệt tay | CSV UTF-8, giữ header và metadata do CLI xuất | BOM hỗ trợ Excel. Các cột tùy luồng được mô tả ở [Duyệt tay](#duyệt-tay) |

Lấy PubMed từ thành viên phụ trách T15 dưới dạng file export trước embedding. Yêu cầu mẫu thật, mô tả field, phạm vi export, phiên bản và dấu hiệu thu hồi. T16 đọc file cục bộ, không phụ thuộc tên collection hoặc schema Qdrant. Nếu chỉ có trên lab, người có quyền lấy export và đối chiếu PMID, văn bản, ID trước khi chạy. Dùng mapping theo cú pháp đường dẫn key bằng dấu chấm của adapter. Ví dụ sau minh họa định dạng, tên key phía phải cần thay bằng tên trong export thật.

```json
{
  "pmid": "document.pmid",
  "text": "paragraph.original_text",
  "doc_id": "document.id",
  "chunk_id": "paragraph.id",
  "version": "document.version",
  "withdrawn": "document.withdrawn"
}
```

Nếu không có field tùy chọn, bỏ key tương ứng khỏi mapping. Nếu mapping chứa key thì mọi dòng cần cung cấp giá trị tương ứng, theo đúng kiểu. Text nên giữ nguyên dấu câu, xuống dòng và đủ bối cảnh để phân biệt kết quả nghiên cứu với mục tiêu hay đoạn tổng quan.

## Chạy từ thư mục gốc repository

### Bước 1. Cài đặt

**Mục đích và đầu vào.** Dùng Python 3.13, repository đã clone và một workspace ngoài cây Git. Giữ lại cùng workspace để tiếp tục review và load.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r ai/rag/requirements-kg.txt
python -m ai.rag.kg --help
export T16_WORKDIR=$(mktemp -d)
printf 'T16 workspace %s\n' "$T16_WORKDIR"
kg() { python -m ai.rag.kg --workdir "$T16_WORKDIR" "$@"; }
```

**Kiểm tra và chuyển bước.** Help hiện `audit`, `extract`, `load`, `snapshot` và các lệnh review. Ghi lại đường dẫn workspace nếu mở shell mới. Dữ liệu export, cache, CSV và state nằm ngoài Git.

### Bước 2. Kết nối Neo4j và vLLM

**Mục đích và đầu vào.** Chuẩn bị URI Bolt, tài khoản Neo4j, mật khẩu và endpoint vLLM do người vận hành cấp. Trên MacBook có Docker Desktop, chạy riêng dịch vụ Neo4j có sẵn trong cấu hình T07. Mật khẩu nhập từ shell và cần dùng lại cho cùng volume.

```bash
printf 'Neo4j local password: '; read -rs NEO4J_PASSWORD; printf '\n'
export NEO4J_PASSWORD
docker compose --env-file .env.example -p vietregguard-t16-local \
  -f infra/compose.storage.yaml --profile knowledge up -d --wait neo4j

printf 'Bolt URI dùng loopback và cổng vừa mở: '; read -r NEO4J_URI
printf 'Neo4j user: '; read -r NEO4J_USER
export NEO4J_URI NEO4J_USER
python - <<'PY'
import os
from neo4j import GraphDatabase
with GraphDatabase.driver(os.environ["NEO4J_URI"],
                          auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])) as driver:
    driver.verify_connectivity()
    print("Neo4j OK")
PY
```

Loader hiện dùng Bolt trực tiếp qua loopback và database `neo4j`. Tham khảo cổng publish trong [Compose T07](../../infra/compose.storage.yaml). Kiểm tra cổng trước nếu MacBook đã có Neo4j khác. Trên lab không giả định có Docker. [Runbook T07](../../infra/README.md) chỉ mô tả MinIO và Qdrant trên server không Docker, cùng SSH tunnel. Người tiếp quản cần xác nhận Neo4j được cấp riêng cho tích hợp và chạy CLI tại máy có Bolt local hoặc qua tunnel loopback được cấp phép. Dùng endpoint thực tế do nhóm xác nhận.

**vLLM.** Trên lab, dùng runtime đã được người vận hành xác nhận. `infra/server/start_vllm.sh` có trên ref Stage 3, còn `infra/server/start.sh` của T07 khởi chạy MinIO và Qdrant. T11 xác nhận model và khả năng structured output trước khi chạy theo lô. Model dự kiến là Qwen2.5-7B-Instruct-AWQ. Dùng đúng ID mà endpoint trả về.

```bash
printf 'OpenAI-compatible base URL gồm /v1: '; read -r VLLM_BASE_URL
printf 'Model ID: '; read -r VLLM_MODEL
printf 'API key nếu được yêu cầu: '; read -rs VLLM_API_KEY; printf '\n'
export VLLM_BASE_URL VLLM_MODEL VLLM_API_KEY
python - <<'PY'
import json
import os
from urllib.request import Request, urlopen
key = os.getenv("VLLM_API_KEY")
headers = {"Authorization": f"Bearer {key}"} if key else {}
url = os.environ["VLLM_BASE_URL"].rstrip("/") + "/models"
with urlopen(Request(url, headers=headers), timeout=10) as response:
    models = [item["id"] for item in json.load(response)["data"]]
assert os.environ["VLLM_MODEL"] in models, "Configured model not served"
print("vLLM model OK")
PY
```

**Kiểm tra và chuyển bước.** Bolt trả `Neo4j OK`. Trích xuất thật cần kiểm tra model thành công và chạy pilot JSON Schema ở bước 6. Nếu chỉ thử audit, FDA hoặc mock, có thể thực hiện các bước đó khi vLLM chưa sẵn sàng. `VLLM_TIMEOUT` mặc định 60 giây.

### Bước 3. Audit luật

**Đầu vào và mục đích.** Dùng corpus mặc định từ T15 hoặc truyền `--chunks` trước subcommand để chọn snapshot khác.

```bash
kg audit
# Với snapshot khác đã nhận từ T15:
# kg --chunks "$T16_WORKDIR/law-export.jsonl" audit
```

**Đầu ra và kiểm tra.** Xem `law-audit.json`, nhất là `quarantined` và `absent_tracked_ids`. Chỉ chunk hợp lệ và ngoài quarantine được trích xuất. Chốt snapshot trước khi duyệt. Dùng cùng tham số `--chunks` cho mọi lần audit, review và load nếu dùng nguồn thay thế.

### Bước 4. Đọc output NER

**Đầu vào và mục đích.** Nhận đường dẫn Parquet đã lưu. Lệnh đọc Parquet và thực hiện lookup openFDA trong cùng lượt, ở ngoài Spark.

```bash
printf 'File hoặc thư mục Parquet NER: '; read -r T16_NER_INPUT
kg ner-substances "$T16_NER_INPUT"
```

**Đầu ra và kiểm tra.** `ner-substances.json` giữ `mentions`, trạng thái lookup và provenance theo file/dòng, vị trí Kafka nếu có, offsets và phiên bản model. Kiểm tra tên mơ hồ trước khi dùng làm ứng viên. Nếu chưa có Parquet, có thể dùng danh sách tên có nguồn ở bước 5.

### Bước 5. Xác minh định danh openFDA

**Đầu vào và mục đích.** Bổ sung tên hoặc UNII cần dùng với luật và PubMed. Có thể đặt `OPENFDA_API_KEY` trong shell nếu được cấp. Ví dụ kiểm tra định danh công khai.

```bash
printf '%s\n' 'Ascorbic Acid' 'VITAMIN C' 'NIACINAMIDE' > "$T16_WORKDIR/ingredient-names.txt"
kg substances "$T16_WORKDIR/ingredient-names.txt"
```

**Đầu ra và kiểm tra.** CLI tích lũy định danh theo UNII vào `substances.json` và lưu phản hồi thành công trong `openfda-cache/`. Chỉ `MATCHED` được thêm vào danh mục ở lượt tra đó. `--refresh` yêu cầu gọi lại API. Cần danh mục hợp lệ trước khi trích xuất PubMed.

### Bước 6. Trích xuất luật

**Đầu vào và mục đích.** Corpus đã audit và vLLM đã kiểm tra model. Chạy pilot trước rồi mở rộng khi phản hồi đúng schema.

```bash
kg extract --limit 3
kg extract
```

**Đầu ra và kiểm tra.** Xem `extracted`, `unchanged`, `quarantined`, `errors` và đề xuất trong `state.json`. Kết quả `[]` hợp lệ khi thiếu căn cứ. Kiểm tra lỗi schema, context limit hoặc quote trước khi gửi tiếp cả corpus.

### Bước 7. Duyệt luật

**Đầu vào và mục đích.** Dùng cùng snapshot của bước 6 và kiểm tra phạm vi, chiều quy định, điều kiện, ngoại lệ.

```bash
kg review-export "$T16_WORKDIR/law-review.csv"
# Người duyệt lưu quyết định trong CSV UTF-8.
kg review-apply "$T16_WORKDIR/law-review.csv"
kg load --dry-run
```

**Đầu ra và kiểm tra.** `decisions` đếm quyết định mới, `approved` ở dry-run đếm bộ ba đủ điều kiện hiện tại. Việc đề xuất claim ở bước 11 cần ID assertion đã duyệt.

### Bước 8. Kiểm tra export PubMed

**Đầu vào và mục đích.** Nhận export thật, đặt tại `pubmed.jsonl` trong workspace cùng `mapping.json` như phần dữ liệu đầu vào. Đây là bước validate adapter. Graph chỉ được ghi ở bước load.

```bash
kg_pubmed() {
  python -m ai.rag.kg --workdir "$T16_WORKDIR" \
    --pubmed "$T16_WORKDIR/pubmed.jsonl" --mapping "$T16_WORKDIR/mapping.json" "$@"
}
kg_pubmed snapshot
```

**Đầu ra và kiểm tra.** Có giá trị `snapshot` nghĩa là nguồn, mapping, danh mục hoạt chất và kế hoạch đọc đã được validate ở lượt đó. Khi có lỗi, đối chiếu số dòng, PMID, text, khóa đoạn và field mapping với T15.

### Bước 9. Trích xuất bằng chứng khoa học

**Đầu vào và mục đích.** Dùng export hiện hành, danh mục UNII và vLLM. CLI tìm tên hoặc bí danh trong đoạn, đưa ứng viên cho model, rồi kiểm tra lại UNII và quote nguyên văn.

```bash
kg_pubmed study-extract --limit 5
kg_pubmed study-extract
```

**Đầu ra và kiểm tra.** Xem thống kê `extracted`, `unchanged`, `quarantined` và `errors`. Chunk rỗng đề xuất có thể do thiếu ứng viên, nghiên cứu không báo kết quả hoặc bằng chứng chưa đủ để đề xuất một quan hệ. Chuyển sang review khi có đề xuất hợp lệ.

### Bước 10. Duyệt bằng chứng khoa học

**Đầu vào và mục đích.** Kiểm tra mức `SUPPORTS`, `REFUTES` hoặc `INSUFFICIENT`, đúng hoạt chất, can thiệp và kết cục nghiên cứu.

```bash
kg_pubmed study-review-export "$T16_WORKDIR/study-review.csv"
# Người duyệt lưu quyết định trong CSV UTF-8.
kg_pubmed study-review-apply "$T16_WORKDIR/study-review.csv"
kg_pubmed load --with-substances --dry-run
```

**Đầu ra và kiểm tra.** Xem `decisions` và `studies`. Giữ các hướng bằng chứng trái chiều ở các dòng riêng. Công dụng dùng trong đề xuất áp dụng cần cùng tên sau chuẩn hóa với `use` của bằng chứng khoa học.

### Bước 11. Đề xuất và duyệt áp dụng luật

**Đầu vào và mục đích.** Cần `assertion_id` hiện hành của luật đã duyệt. Nếu graph chưa có ID để đối chiếu, công bố trước luật và bằng chứng đã duyệt lên Neo4j đích đã xác nhận, lấy snapshot rồi chạy truy vấn nhóm sản phẩm trong [queries.cypher](kg/queries.cypher).

```bash
kg_pubmed load --with-substances --dry-run
kg_pubmed load --with-substances
kg_pubmed snapshot
```

Chuẩn bị `claim-proposals.jsonl`, mỗi dòng có đúng bốn trường `assertion_id`, `use`, `advertised_claim`, `scope`. Ví dụ mô tả cấu trúc để thay các giá trị bằng dữ kiện đã đối chiếu.

```json
{"assertion_id":"<ID từ Cypher>","use":"<use trong bằng chứng đã duyệt>","advertised_claim":"<nguyên văn cách diễn đạt cần đối chiếu>","scope":"my_pham"}
```

```bash
kg_pubmed claim-propose "$T16_WORKDIR/claim-proposals.jsonl"
kg_pubmed claim-review-export "$T16_WORKDIR/claim-review.csv"
# Người duyệt kiểm tra phạm vi, hành vi, điều kiện và ngoại lệ.
kg_pubmed claim-review-apply "$T16_WORKDIR/claim-review.csv"
```

**Đầu ra và kiểm tra.** `proposed` đếm đề xuất mới, `decisions` đếm quyết định mới. ClaimApplicability cần đánh giá chính cách diễn đạt quảng cáo. Bằng chứng về hiệu quả của một chất không tự xác lập quyền quảng cáo cho sản phẩm.

### Bước 12. Dry-run và công bố graph

**Đầu vào và mục đích.** Dùng toàn bộ input hiện hành và cùng workspace đã duyệt. Kiểm tra `approved`, `studies`, `applicability`, `substances`, `revisions_to_deactivate` trước khi ghi.

```bash
kg_pubmed load --with-substances --dry-run
kg_pubmed load --with-substances
kg_pubmed snapshot
```

**Đầu ra và kiểm tra.** Dry-run validate đầu vào mà không kết nối Neo4j. Load ghi từng lô Cypher trong cùng transaction xuất bản. Giá trị `snapshot` từ lệnh cuối phải trùng `T16Publication.snapshot` trong graph. Dùng `kg load` nếu workspace chưa có nghiên cứu và chỉ nạp luật. Dùng `kg load --with-substances` khi nạp thêm danh mục hoạt chất độc lập.

### Bước 13. Nghiệm thu

**Đầu vào và mục đích.** Lấy mã snapshot vừa công bố, UNII thật và `scope` áp dụng. Chạy [acceptance.cypher](kg/acceptance.cypher) trong Neo4j Browser hoặc qua driver với tham số `$snapshot`, `$unii`, `$scope`.

**Đầu ra và kiểm tra.** Đối chiếu kết quả theo từng bằng chứng. Kết quả cần chứa UNII, tên, công dụng, PMID, nguyên văn khoa học, kết luận, cách quảng cáo, hành vi, văn bản pháp luật, điều/khoản/điểm, đoạn luật, điều kiện, ngoại lệ và các trạng thái duyệt. Chỉ nghiệm thu khi người có trách nhiệm xác minh dữ liệu thật ở cả hai đầu của chuỗi.

## Duyệt tay

Mở CSV bằng Excel với UTF-8 hoặc bằng trình soạn thảo CSV. Giữ thứ tự cột, header, ID và mã phiên bản. Khi sửa trường do model đề xuất, sửa ngay trên dòng cần duyệt rồi đặt `status`, `reviewer` và ghi chú nếu cần. `PENDING` giữ đề xuất chờ xử lý, `APPROVED` cho phép import nếu còn hợp lệ, `REJECTED` ghi quyết định từ chối. Để **thu hồi phê duyệt**, xuất CSV mới, đổi dòng đã duyệt sang `REJECTED`, áp dụng và nạp snapshot mới. Nếu nguồn thay đổi, audit hoặc trích xuất lại và dùng CSV mới, vì review cũ có thể trỏ đến phiên bản đã hết hiệu lực.

| Cột | Cách dùng |
|---|---|
| `proposal_id`, `review_version` | ID và số phiên bản quyết định. Giữ nguyên |
| `doc_id`, `chunk_id`, `citation` | Tham chiếu nguồn. Với khoa học, `citation` chứa PMID |
| `source_text`, `quote` | Đọc nguồn và đối chiếu quote là chuỗi nguyên văn liên tục. Có thể sửa quote của luật hoặc khoa học nếu trích mới hợp lệ. Quote của claim kế thừa assertion đã duyệt |
| Luật `subject`, `relation`, `object`, `condition`, `exception` | Xác nhận phạm vi, hành vi, loại quy định, điều kiện và ngoại lệ. Điều kiện và ngoại lệ có nội dung phải nằm nguyên văn trong quote |
| Khoa học `unii`, `mention`, `use`, `stance`, `context` | Kiểm tra alias đối chiếu đúng UNII, tên xuất hiện trong quote, công dụng đúng nghiên cứu, bối cảnh nguyên văn và chiều bằng chứng |
| Áp dụng `use`, `advertised_claim`, `scope`, `condition`, `exception` | So claim với đối tượng và loại quy định trong điều khoản nguồn. Điều kiện và ngoại lệ phải khớp assertion đã duyệt |
| `status`, `reviewer`, `note` | Chọn quyết định. `reviewer` bắt buộc với `APPROVED` và `REJECTED`. Ghi lý do nếu cần bàn giao |

Ví dụ fixture: đề xuất giả lập `REQUIRES` yêu cầu “hiển thị mã thử nghiệm”, nguồn `fixture:d1:k1`. Reviewer có thể chỉnh đối tượng để khớp ý của câu thử, xác nhận quote rồi đánh dấu `APPROVED` để kiểm tra dry-run. Workspace `--mock` chỉ cho dry-run. Dữ liệu thật cần quyết định của người phụ trách.

Đồng bộ nguồn luật bằng `chunk_id` và hash. Chunk giữ nguyên được tái sử dụng đề xuất. Chunk đổi phải trích xuất và duyệt lại. Với ID mất khỏi một snapshot luật đã được xác nhận là đầy đủ, dùng `kg extract --remove ID`, lặp tùy chọn cho các ID đã theo dõi cần nghỉ. Danh sách `absent_tracked_ids` giúp đối chiếu. Một tập con dùng để kiểm thử không phải cơ sở xác nhận xóa. Với PubMed, giữ export hiện hành và cờ thu hồi từ upstream. Đoạn đổi hash, vắng hoặc bị đánh dấu thu hồi sẽ rời tập bằng chứng đang phục vụ khi lấy và công bố mã snapshot mới.

## Schema Neo4j

```mermaid
flowchart LR
    D[LegalDocument] -->|HAS_CHUNK| L[LawChunk]
    A[LegalAssertion] -->|SUPPORTED_BY| L
    A -->|SUBJECT| P[ProductScope]
    A -->|OBJECT| H[AdvertisingPractice]
    S[Substance] -->|DESCRIBED_BY| O[SubstanceSource]
    O -->|RECORDS_NAME| N[SubstanceName]
    S -->|HAS_EVIDENCE| E[StudyEvidence]
    E -->|STUDIES_USE| U[StudiedUse]
    U -->|HAS_APPLICABILITY| C[ClaimApplicability]
    C -->|APPLIES_IN| P
    C -->|CONCERNS| H
    C -->|HAS_LEGAL_BASIS| A
    I[T16Publication]
```

| Label | Khóa duy nhất | Thuộc tính quan trọng |
|---|---|---|
| `LegalDocument` | `id` | `doc_id`, `so_hieu`, `kind`, `effective_from` |
| `LawChunk` | `revision_id` | `chunk_id`, `doc_id`, `dieu`, `khoan`, `diem`, `citation`, `text`, `amended_by`, `product_scope`, `content_hash` |
| `LegalAssertion` | `id` | `subject`, `relation` (`PROHIBITS`, `REQUIRES`, `PERMITS_IF`), `object`, `condition`, `exception`, `quote`, thông tin duyệt, `active`, `snapshot` |
| `ProductScope` | `code` | `chung`, `my_pham`, `thuc_pham` |
| `AdvertisingPractice` | `id` | `text` |
| `Substance` | `unii` | Mã định danh FDA |
| `SubstanceSource` | `id` | `provider`, `url`, `uuid`, `version`, `last_updated`, `retrieved_at`, `query`, `preferred_name`, `aliases` |
| `SubstanceName` | `key` | Tên hoặc bí danh chuẩn hóa |
| `StudyEvidence` | `id` | `unii`, `use`, `mention`, `pmid`, `quote`, `stance`, `context`, `doc_id`, `chunk_id`, `version`, `text`, `content_hash`, thông tin duyệt và snapshot |
| `StudiedUse` | `key` | Tên công dụng chuẩn hóa để nối các quan hệ |
| `ClaimApplicability` | `id` | `assertion_id`, `use`, `advertised_claim`, `scope`, `condition`, `exception`, `quote`, thông tin duyệt và snapshot |
| `T16Publication` | `id` | Node singleton `current`, thuộc tính `snapshot` |

Mỗi khóa trong bảng có uniqueness constraint. Có thêm index `LawChunk.chunk_id` và `LawChunk.doc_id`. Loader dùng `MERGE` theo khóa. ID đoạn luật của T15 ổn định qua lần nạp. Phiên bản riêng dùng `revision_id` và hash nội dung. Các truy vấn luật và khoa học kiểm tra mã snapshot hiện hành và quyết định duyệt. Đường từ hoạt chất đến luật đi qua bằng chứng và claim được duyệt. Điều khoản hạn chế cách quảng cáo sản phẩm không tự tạo quy định cấm hoạt chất.

## Tích hợp T17

Dùng [queries.cypher](kg/queries.cypher) để lấy dữ liệu theo tên/UNII, nhóm sản phẩm, hành vi, ID assertion hoặc `doc_id`/`chunk_id`. Tên chuẩn hóa theo Unicode NFKC, gộp khoảng trắng và casefold. Truy vấn tên có thể trả nhiều UNII, nên giữ ứng viên và nguồn. FDA cung cấp định danh. Căn cứ pháp lý đến từ điều khoản đã duyệt.

**Bằng chứng khoa học riêng** có thể lấy ngay khi chưa có liên kết áp dụng luật.

```cypher
MATCH (:T16Publication {id: 'current', snapshot: $snapshot})
MATCH (s:Substance {unii: $unii})-[:HAS_EVIDENCE]->(e:StudyEvidence)
WHERE e.snapshot = $snapshot AND e.status = 'APPROVED'
RETURN s.unii AS unii, e.use AS studied_use, e.pmid AS pmid, e.stance AS stance,
       e.quote AS scientific_quote, e.context AS context, e.version AS study_version,
       e.chunk_id AS study_chunk_id, e.status AS study_review
ORDER BY pmid, stance
```

**Kiểm tra mã snapshot.** T17 lấy mã từ `kg_pubmed snapshot` với source và workspace duyệt hiện hành, từ bước xuất bản hoặc dịch vụ cục bộ do nhóm kiểm soát. Mã trong database chỉ cho biết graph đang công bố phiên bản nào. Dùng cùng snapshot xuyên suốt truy vấn luật và khoa học.

```cypher
OPTIONAL MATCH (p:T16Publication {id: 'current'})
RETURN p.snapshot AS published_snapshot, coalesce(p.snapshot = $snapshot, false) AS matches
```

| Tín hiệu | Kiểm tra tiếp |
|---|---|
| `matches=false` hoặc snapshot CLI lỗi | Kiểm tra source, mapping, workspace và quyết định mới nhất. Công bố lại rồi lấy token mới. Báo lỗi đồng bộ trong T17 |
| `matches=true`, thiếu bằng chứng khoa học cho UNII | Tra tên/UNII và chạy truy vấn khoa học riêng. Xem báo cáo lookup và CSV khoa học |
| Có study nhưng thiếu chuỗi đầy đủ | Kiểm tra claim đã duyệt, `use` sau chuẩn hóa, scope và assertion hiện hành |
| CSV là `PENDING` | Quan hệ chưa duyệt nên vắng khỏi graph phục vụ |
| CSV là `REJECTED` hoặc nguồn thay đổi/thu hồi | Xem lịch sử trong `state.json` và trạng thái nguồn. Graph phục vụ không lưu lý do thiếu. Bản luật cũ có thể thấy với `active=false` hoặc snapshot lịch sử |
| Snapshot khớp, nguồn đã được kiểm tra và chưa có dữ kiện liên quan | Trả kết quả thiếu bằng chứng. Truy vấn rỗng chưa đủ căn cứ để kết luận được phép hoặc vi phạm |

[acceptance.cypher](kg/acceptance.cypher) trả từng hàng bằng chứng, gồm cả kết luận trái chiều. FastAPI có thể giữ `unii`, `substance_name`, `studied_use` và đưa `pmid`, `study_chunk_id`, `study_version`, `scientific_quote`, `stance`, `context` vào bằng chứng khoa học. Đưa `legal_doc_id`, `legal_chunk_id`, `citation`, `legal_quote`, `condition`, `exception` và trạng thái duyệt vào bằng chứng luật. Dùng các ID để nối với retriever của T15 trên cùng snapshot nguồn. So khớp cụm từ trong Cypher mẫu chỉ để lấy ứng viên cho RAG.

## Checklist bàn giao chạy trên server

- [ ] Kiểm tra hoặc khởi chạy vLLM được cấp, xác minh model và JSON Schema theo [Bước 2](#bước-2-kết-nối-neo4j-và-vllm) và [Bước 6](#bước-6-trích-xuất-luật).
- [ ] Chuẩn bị Neo4j riêng cho tích hợp và xác minh Bolt theo [Bước 2](#bước-2-kết-nối-neo4j-và-vllm).
- [ ] Lấy Parquet NER thật và tra hoạt chất theo [Bước 4](#bước-4-đọc-output-ner) và [Bước 5](#bước-5-xác-minh-định-danh-openfda).
- [ ] Lấy PubMed JSONL trước embedding từ T15 và mẫu đối chiếu theo [Dữ liệu đầu vào](#dữ-liệu-đầu-vào).
- [ ] Điều chỉnh và xác minh mapping theo [Bước 8](#bước-8-kiểm-tra-export-pubmed).
- [ ] Audit và trích xuất luật thật theo [Bước 3](#bước-3-audit-luật) và [Bước 6](#bước-6-trích-xuất-luật).
- [ ] Trích xuất bằng chứng khoa học thật theo [Bước 9](#bước-9-trích-xuất-bằng-chứng-khoa-học).
- [ ] Duyệt đề xuất theo [Bước 7](#bước-7-duyệt-luật) và [Bước 10](#bước-10-duyệt-bằng-chứng-khoa-học).
- [ ] Liên kết công dụng với hành vi và điều luật rồi duyệt theo [Bước 11](#bước-11-đề-xuất-và-duyệt-áp-dụng-luật).
- [ ] Dry-run và nạp dữ liệu thật theo [Bước 12](#bước-12-dry-run-và-công-bố-graph).
- [ ] Chạy `acceptance.cypher` theo [Bước 13](#bước-13-nghiệm-thu).
- [ ] Xác minh PMID, UNII, nguyên văn và quyết định duyệt của chuỗi theo [Bước 13](#bước-13-nghiệm-thu).
- [ ] Bàn giao truy vấn, snapshot, ID nguồn và cách xử lý kết quả rỗng theo [Tích hợp T17](#tích-hợp-t17).

## Kiểm thử và xử lý lỗi

Từ môi trường Python đã cài dependencies ở bước 1:

```bash
python -B -m unittest discover -s ai/rag -t . -v
```

Mặc định test Neo4j bị skip. Để chạy integration test, trỏ các biến ở bước 2 tới **Neo4j local riêng cho fixture**, rồi bật flag:

```bash
T16_LOCAL_NEO4J_TEST=1 python -B -m unittest discover -s ai/rag -t . -v
```

Chạy thử CLI luật bằng fixture trong workspace riêng:

```bash
T16_MOCK_DIR=$(mktemp -d)
python -m ai.rag.kg --workdir "$T16_MOCK_DIR" --mock extract
python -m ai.rag.kg --workdir "$T16_MOCK_DIR" --mock review-export "$T16_MOCK_DIR/review.csv"
# Thực hành review một dòng fixture theo hướng dẫn CSV.
python -m ai.rag.kg --workdir "$T16_MOCK_DIR" --mock review-apply "$T16_MOCK_DIR/review.csv"
python -m ai.rag.kg --workdir "$T16_MOCK_DIR" --mock load --dry-run
```

| Tình huống | Cách xử lý |
|---|---|
| FDA `RATE_LIMITED` | Dùng kết quả đã cache, chờ theo phản hồi API hoặc thử lại danh sách còn thiếu. Tránh refresh cả lô |
| FDA `NOT_FOUND`, `AMBIGUOUS`, `UNRESOLVED`, `INCOMPLETE` | Kiểm tra cách viết, tên đồng nghĩa hoặc UNII đã xác minh. Giữ nhiều ứng viên khi còn mơ hồ. `API_ERROR` báo lỗi API hoặc phản hồi riêng |
| Neo4j lỗi Bolt hoặc auth | Kiểm tra container đích, port đã publish, mật khẩu của volume và URI loopback. Chạy `verify_connectivity()` |
| vLLM lỗi kết nối hoặc JSON lỗi | Kiểm tra `/models`, model ID, key, timeout và hỗ trợ `response_format` kiểu JSON Schema. Dùng pilot để khoanh chunk lỗi |
| Mapping PubMed không hợp lệ | Kiểm tra key bắt buộc, đường dẫn lồng nhau, kiểu PMID, khóa đoạn trùng và cờ thu hồi boolean |
| CSV cũ, thiếu cột hoặc quote sai | Xuất lại CSV hiện hành, giữ header và metadata, đối chiếu quote với `source_text` rồi duyệt lại |
| Snapshot mismatch hoặc chuỗi rỗng | Thực hiện quy trình chẩn đoán ở [Tích hợp T17](#tích-hợp-t17) |

Giữ source, README và fixture nhỏ trong Git. Giữ `.env`, credential, cache, export thật, review CSV, state, log, virtualenv và volume ngoài commit.
