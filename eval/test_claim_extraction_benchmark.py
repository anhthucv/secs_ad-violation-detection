"""Offline unit tests for `eval.claim_extraction_benchmark`."""

from __future__ import annotations

import csv
import io
import itertools
import json
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import claim_extraction_benchmark as ceb  # noqa: E402


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _write_jsonl(path: Path, items: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items),
        encoding="utf-8",
    )


def _make_sample_files(tmp_path: Path) -> tuple[Path, Path]:
    header = [
        "    sample_no",
        "post_id",
        "platform",
        "product_category",
        "domain",
        "post_scope",
        "claim_id",
        "claim_source",
        "claim_type",
        "claim_text",
        "label",
        "review_status",
    ]
    rows = [
        # P1: 2 valid (1 dup), 1 invalid, 1 asr, 1 ocr
        ["1", "P1", "facebookads", "tpcn", "health", "IN_SCOPE", "C1", "post_text", "medical_treatment", "Chữa khỏi hoàn toàn tiểu đường sau 7 ngày", "PROHIBITED_MEDICAL_CLAIM", "reviewed"],
        ["1", "P1", "facebookads", "tpcn", "health", "IN_SCOPE", "C2", "post_text", "medical_treatment", "Chữa khỏi hoàn toàn tiểu đường sau 7 ngày!", "PROHIBITED_MEDICAL_CLAIM", "reviewed"],
        ["1", "P1", "facebookads", "tpcn", "health", "IN_SCOPE", "C3", "ocr_text", "authority_certification", "Bác sĩ bệnh viện khuyên dùng sản phẩm", "MISLEADING_AUTHORITY_ENDORSEMENT", "reviewed"],
        ["1", "P1", "facebookads", "tpcn", "health", "IN_SCOPE", "C4", "asr_text", "compliance_disclaimer", "Thực phẩm này không phải là thuốc", "COMPLIANT", "reviewed"],
        ["1", "P1", "facebookads", "tpcn", "health", "IN_SCOPE", "C5", "post_text", "general_health_claim", "Mảnh vỡ vô nghĩa", "INVALID_CLAIM", "reviewed"],
        # P2: 1 valid NEI
        ["2", "P2", "tiki", "tpcn", "health", "IN_SCOPE", "C1", "post_text", "efficacy_exaggeration", "Cam kết hiệu quả 100% không tác dụng phụ", "NEI", "reviewed"],
        # P3: only INVALID_CLAIM -> excluded when include_empty_posts=False
        ["3", "P3", "facebook", "tpcn", "health", "IN_SCOPE", "C1", "post_text", "general_health_claim", "Sai hoàn toàn", "INVALID_CLAIM", "reviewed"],
        # P4: OUT_OF_SCOPE -> excluded
        ["4", "P4", "facebook", "other", "other", "OUT_OF_SCOPE", "C1", "post_text", "general_health_claim", "Tuyển nhân viên kinh doanh", "COMPLIANT", "reviewed"],
        # P5: unreviewed -> excluded
        ["5", "P5", "facebook", "tpcn", "health", "IN_SCOPE", "C1", "post_text", "general_health_claim", "Chưa duyệt xong", "COMPLIANT", "unreviewed"],
    ]
    gold_csv = tmp_path / "gold.csv"
    _write_csv(gold_csv, header, rows)

    posts = [
        {
            "sample_no": 1,
            "post_id": "P1",
            "platform": "facebookads",
            "product_category": "tpcn",
            "domain": "health",
            "post_text": "Sản phẩm giúp chữa khỏi hoàn toàn tiểu đường sau 7 ngày sử dụng. Giá chỉ 199k freeship.",
            "ocr_text": "Bác sĩ bệnh viện khuyên dùng sản phẩm mỗi ngày",
            "asr_text": "Lưu ý thực phẩm này không phải là thuốc và không thay thế thuốc chữa bệnh.",
            "claims": [
                {
                    "claim_id": "C1",
                    "claim_source": "post_text",
                    "claim_type": "medical_treatment",
                    "claim_text": "Chữa khỏi hoàn toàn tiểu đường sau 7 ngày",
                }
            ],
        },
        {
            "sample_no": 2,
            "post_id": "P2",
            "platform": "tiki",
            "product_category": "tpcn",
            "domain": "health",
            "post_text": "Cam kết hiệu quả 100% không tác dụng phụ cho người lớn.",
            "ocr_text": "",
            "asr_text": "",
            "claims": [],
        },
        {"sample_no": 3, "post_id": "P3", "post_text": "abc", "ocr_text": "", "asr_text": "", "claims": []},
        {"sample_no": 4, "post_id": "P4", "post_text": "abc", "ocr_text": "", "asr_text": "", "claims": []},
        {"sample_no": 5, "post_id": "P5", "post_text": "abc", "ocr_text": "", "asr_text": "", "claims": []},
    ]
    posts_jsonl = tmp_path / "posts.jsonl"
    _write_jsonl(posts_jsonl, posts)
    return gold_csv, posts_jsonl


def test_load_gold_dataset_strips_header_and_filters(tmp_path: Path) -> None:
    gold_csv, posts_jsonl = _make_sample_files(tmp_path)

    ds = ceb.load_gold_dataset(gold_csv, posts_jsonl)
    assert [p["post_id"] for p in ds] == ["P1", "P2"]
    assert ds[0]["sample_no"] == "1"
    # P1: 1 exact duplicate removed + INVALID_CLAIM removed => 3 unique valid claims
    assert len(ds[0]["gold_claims"]) == 3
    assert len(ds[1]["gold_claims"]) == 1

    # Without dedup keeps both C1 and C2
    ds_raw = ceb.load_gold_dataset(gold_csv, posts_jsonl, dedup_gold=False, include_empty_posts=True)
    assert [p["post_id"] for p in ds_raw] == ["P1", "P2", "P3"]
    assert len(ds_raw[0]["gold_claims"]) == 4

    # Filter split and limit
    split = tmp_path / "test.jsonl"
    _write_jsonl(split, [{"post_id": "P2"}])
    ds_split = ceb.load_gold_dataset(gold_csv, posts_jsonl, filter_split=split)
    assert [p["post_id"] for p in ds_split] == ["P2"]

    ds_lim = ceb.load_gold_dataset(gold_csv, posts_jsonl, limit=1)
    assert [p["post_id"] for p in ds_lim] == ["P1"]


def _bruteforce_max_weight(matrix: list[list[float]], threshold: float) -> float:
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows and matrix[0] else 0
    if not n_rows or not n_cols:
        return 0.0
    best = 0.0
    if n_rows <= n_cols:
        for perm in itertools.permutations(range(n_cols), n_rows):
            total = sum(matrix[i][perm[i]] for i in range(n_rows) if matrix[i][perm[i]] >= threshold)
            if total > best:
                best = total
    else:
        for perm in itertools.permutations(range(n_rows), n_cols):
            total = sum(matrix[perm[j]][j] for j in range(n_cols) if matrix[perm[j]][j] >= threshold)
            if total > best:
                best = total
    return best


def test_hungarian_bipartite_match_equals_bruteforce() -> None:
    assert ceb.max_weight_bipartite_match([], 0.5) == []
    assert ceb.max_weight_bipartite_match([[]], 0.5) == []

    matrices = [
        ([[0.9, 0.8], [0.8, 0.1]], 0.5),  # must pick (0,1)+(1,0) = 1.6, NOT greedy (0,0) = 0.9
        ([[0.6, 0.7, 0.8], [0.55, 0.9, 0.2]], 0.5),
        ([[0.2, 0.9], [0.85, 0.1], [0.4, 0.88]], 0.5),
        ([[0.3, 0.4], [0.1, 0.2]], 0.5),
        ([[0.7, 0.7, 0.7], [0.7, 0.7, 0.7], [0.7, 0.7, 0.7]], 0.7),
    ]
    for mat, thr in matrices:
        pairs = ceb.max_weight_bipartite_match(mat, thr)
        assert len({p for p, _, _ in pairs}) == len(pairs)
        assert len({g for _, g, _ in pairs}) == len(pairs)
        assert all(score >= thr for _, _, score in pairs)
        got = sum(score for _, _, score in pairs)
        expected = _bruteforce_max_weight(mat, thr)
        assert got == pytest.approx(expected, abs=1e-9)


def test_metrics_per_source_violation_recall_and_grounding(tmp_path: Path) -> None:
    gold_csv, posts_jsonl = _make_sample_files(tmp_path)
    dataset = ceb.load_gold_dataset(gold_csv, posts_jsonl)

    preds = [
        {
            "post_id": "P1",
            "claims": [
                # Matches P1 C1 (exact + post_text + PROHIBITED_MEDICAL_CLAIM)
                {"claim_id": "X1", "claim_source": "post_text", "claim_text": "Chữa khỏi hoàn toàn tiểu đường sau 7 ngày"},
                # Matches P1 C4 (asr_text) but declared WRONG source ocr_text -> global match yes, strict per-source NO
                {"claim_id": "X2", "claim_source": "ocr_text", "claim_text": "Thực phẩm này không phải là thuốc"},
                # Spurious, grounded in post_text
                {"claim_id": "X3", "claim_source": "post_text", "claim_text": "Giá chỉ 199k freeship"},
                # Spurious, completely hallucinated (not grounded anywhere)
                {"claim_id": "X4", "claim_source": "asr_text", "claim_text": "Được WHO trao giải Nobel năm 2025"},
            ],
            "latency_ms": 100.0,
            "json_valid": True,
            "error": None,
        },
        {
            "post_id": "P2",
            "claims": [],
            "latency_ms": 200.0,
            "json_valid": False,
            "error": "bad_json",
        },
    ]

    summary, details = ceb.evaluate_model_predictions("demo", dataset, preds)
    f50 = summary["regimes"]["f1_50"]
    assert f50["gold"] == 4
    assert f50["extracted"] == 4
    assert f50["matched"] == 2
    assert f50["missed"] == 2
    assert f50["spurious"] == 2
    assert f50["precision"] == pytest.approx(0.5)
    assert f50["recall"] == pytest.approx(0.5)
    assert f50["f1"] == pytest.approx(0.5)
    assert f50["source_match_rate"] == pytest.approx(0.5)  # X1 ok, X2 wrong source

    # Hard violations: P1 C1 (matched), P1 C3 (missed) => 1/2
    assert f50["hard_violation_gold"] == 2
    assert f50["hard_violation_matched"] == 1
    assert f50["hard_violation_recall"] == pytest.approx(0.5)

    # Flagged+NEI: P1 C1 (matched), P1 C3 (missed), P2 C1 (missed NEI) => 1/3
    assert f50["flagged_or_nei_gold"] == 3
    assert f50["flagged_or_nei_matched"] == 1
    assert f50["flagged_or_nei_recall"] == pytest.approx(round(1 / 3, 4))

    # Per-source strict matching
    assert f50["by_source"]["post_text"]["gold"] == 2
    assert f50["by_source"]["post_text"]["matched"] == 1
    assert f50["by_source"]["ocr_text"]["gold"] == 1
    assert f50["by_source"]["ocr_text"]["matched"] == 0
    assert f50["by_source"]["asr_text"]["gold"] == 1
    assert f50["by_source"]["asr_text"]["matched"] == 0

    # Grounding: X1 (decl=True, any=True), X2 (decl=False, any=True), X3 (decl=True, any=True), X4 (False, False)
    assert summary["grounding"]["declared_source_grounded"] == 2
    assert summary["grounding"]["declared_source_grounding_rate"] == pytest.approx(0.5)
    assert summary["grounding"]["any_source_grounded"] == 3
    assert summary["grounding"]["any_source_grounding_rate"] == pytest.approx(0.75)

    assert summary["json_valid_rate"] == pytest.approx(0.5)
    assert summary["error_count"] == 1
    assert summary["latency_ms"]["mean"] == pytest.approx(150.0)
    assert len(details) == 2
    assert len(summary["samples"]["missed_violations"]) == 1
    assert len(summary["samples"]["ungrounded_spurious"]) == 1


def test_builtin_rule_and_existing_machine_and_from_predictions(tmp_path: Path) -> None:
    gold_csv, posts_jsonl = _make_sample_files(tmp_path)
    saved = tmp_path / "saved_preds.jsonl"
    _write_jsonl(
        saved,
        [
            {
                "post_id": "P1",
                "claims": [
                    {"claim_id": "S1", "claim_source": "post_text", "claim_text": "Chữa khỏi hoàn toàn tiểu đường sau 7 ngày"}
                ],
            }
        ],
    )
    out_dir = tmp_path / "out"
    res = ceb.run_claim_benchmark(
        gold_csv=gold_csv,
        posts_jsonl=posts_jsonl,
        out_dir=out_dir,
        dictionary_path=REPO_ROOT / "streaming/dictionaries/dictionary-v1.json",
        builtins=["rule", "existing_machine"],
        from_predictions=[f"saved_model={saved}"],
        max_claims=15,
    )
    assert res["meta"]["posts_evaluated"] == 2
    assert res["meta"]["gold_claims"] == 4
    assert [m["model"] for m in res["models"]] == ["rule", "existing_machine", "saved_model"]
    assert (out_dir / "summary.json").is_file()
    md = (out_dir / "benchmark_claims.md").read_text(encoding="utf-8")
    assert "Overall Comparison" in md
    assert "Per-Source Breakdown" in md
    assert "Per-Label Gold Recall" in md
    for name in ("rule", "existing_machine", "saved_model"):
        assert (out_dir / f"predictions_{name}.jsonl").is_file()
        assert (out_dir / f"details_{name}.jsonl").is_file()


def test_openai_and_gemini_extractors_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gold_csv, posts_jsonl = _make_sample_files(tmp_path)
    post = ceb.load_gold_dataset(gold_csv, posts_jsonl)[0]

    class _FakeResp:
        def __init__(self, body: dict) -> None:
            self._data = json.dumps(body, ensure_ascii=False).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # OpenAI: first call returns 400 (json_schema unsupported), second succeeds with json_object
    calls: list[dict] = []

    def _fake_openai_urlopen(req, timeout=90.0):
        payload = json.loads(req.data.decode("utf-8"))
        calls.append(payload)
        if payload.get("response_format", {}).get("type") == "json_schema":
            raise HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b"schema unsupported"))
        return _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "claims": [
                                        {
                                            "claim_text": "Chữa khỏi hoàn toàn tiểu đường sau 7 ngày",
                                            "claim_source": "post_text",
                                            "claim_type": "medical_treatment",
                                            "source_quote": "chữa khỏi hoàn toàn tiểu đường sau 7 ngày",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            }
        )

    monkeypatch.setattr(ceb, "urlopen", _fake_openai_urlopen)
    oai_res = ceb.extract_openai_for_post(
        post,
        model_id="test-model",
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        max_claims=15,
        timeout=30.0,
    )
    assert len(calls) == 2
    assert oai_res["json_valid"] is True
    assert len(oai_res["claims"]) == 1
    assert oai_res["total_tokens"] == 160

    # OpenAI malformed JSON -> json_valid=False without crash
    def _fake_openai_bad_json(req, timeout=90.0):
        return _FakeResp({"choices": [{"message": {"content": "not valid json"}}]})

    monkeypatch.setattr(ceb, "urlopen", _fake_openai_bad_json)
    bad_res = ceb.extract_openai_for_post(
        post,
        model_id="test-model",
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        max_claims=15,
        timeout=30.0,
    )
    assert bad_res["json_valid"] is False
    assert bad_res["error"] is not None

    # Gemini API happy path
    def _fake_gemini_urlopen(req, timeout=90.0):
        assert "generateContent" in req.full_url
        return _FakeResp(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "claims": [
                                                {
                                                    "claim_text": "Thực phẩm này không phải là thuốc",
                                                    "claim_source": "asr_text",
                                                    "claim_type": "compliance_disclaimer",
                                                    "source_quote": "thực phẩm này không phải là thuốc",
                                                }
                                            ]
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 90,
                    "candidatesTokenCount": 30,
                    "totalTokenCount": 120,
                },
            }
        )

    monkeypatch.setattr(ceb, "urlopen", _fake_gemini_urlopen)
    gem_res = ceb.extract_gemini_for_post(
        post,
        model_id="gemini-2.5-flash",
        api_key="fake-key",
        max_claims=15,
        timeout=30.0,
    )
    assert gem_res["json_valid"] is True
    assert gem_res["claims"][0]["claim_source"] == "asr_text"
    assert gem_res["total_tokens"] == 120
