"""Unit tests for T26 evaluation metrics, NFKC citation faithfulness, plug-in runners, and reports."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage6.guardrail import build_prediction_event_v010  # noqa: E402
from eval.bench_system import run_level  # noqa: E402
from eval.metrics import (  # noqa: E402
    check_citation_faithfulness,
    compute_ece,
    compute_macro_f1,
    compute_pr_auc,
    mcnemar_exact,
    summarize_system_predictions,
)
from eval.run_benchmark import SYSTEMS, evaluate_prediction_sets, main, run_system, split_system_name  # noqa: E402
from eval.runners import (  # noqa: E402
    BaseSystemRunner,
    CascadeRunner,
    PhraseFilterRunner,
    RagLLMRunner,
    SingleLLMRunner,
)
from eval.schema import load_gold_claims  # noqa: E402


class _FakeHTTPResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class EvalHarnessTests(unittest.TestCase):
    def test_macro_f1_and_nfkc_citation_faithfulness(self):
        mc = compute_macro_f1(
            ["COMPLIANT", "PROHIBITED_MEDICAL_CLAIM", "EXAGGERATED_ABSOLUTE_CLAIM"],
            ["COMPLIANT", "PROHIBITED_MEDICAL_CLAIM", "COMPLIANT"],
        )
        self.assertEqual(mc["active_classes"], 3)
        self.assertAlmostEqual(mc["accuracy"], 2 / 3, places=4)

        good = check_citation_faithfulness({
            "retrieved_contexts": [{"doc_id": "NĐ15-Đ27", "text": "Cấm quảng cáo TPBVSK gây hiểu nhầm như thuốc chữa bệnh."}],
            "citations": [{"doc_id": "NĐ15-Đ27", "quote": "gây hiểu nhầm như thuốc chữa bệnh"}],
        })
        self.assertTrue(good["all_faithful"])
        self.assertEqual(good["supported_citations"], 1)

        bad = check_citation_faithfulness({
            "retrieved_contexts": [{"doc_id": "NĐ15-Đ27", "text": "Cấm quảng cáo TPBVSK."}],
            "citations": [
                {"doc_id": "FAKE-ID", "quote": "Cấm quảng cáo"},
                {"doc_id": "NĐ15-Đ27", "quote": "bịa thêm câu không có trong luật"},
            ],
        })
        self.assertFalse(bad["all_faithful"])
        self.assertEqual(len(bad["ungrounded"]), 2)

    def test_runners_and_benchmark_reports_end_to_end(self):
        gold = [
            {
                "post_id": "fb:1",
                "claim_id": "C1",
                "platform": "facebookads",
                "product_category": "xuong_khop",
                "claim_text": "Chữa khỏi hẳn thoái hóa khớp sau 7 ngày.",
                "gold_label": "PROHIBITED_MEDICAL_CLAIM",
                "gold_binary": 1,
            },
            {
                "post_id": "tiki:2",
                "claim_id": "C1",
                "platform": "tiki",
                "domain": "dietary_supplements",
                "claim_text": "Thực phẩm này không phải là thuốc.",
                "gold_label": "COMPLIANT",
                "gold_binary": 0,
            },
        ]

        llm_ok = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "PROHIBITED_MEDICAL_CLAIM", "reason": "chữa khỏi", "citations": []})}}],
            "usage": {"total_tokens": 200},
        }
        llm_comp = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "COMPLIANT", "reason": "disclaimer", "citations": []})}}],
            "usage": {"total_tokens": 180},
        }

        single = SingleLLMRunner(vllm_base_url="http://127.0.0.1:8000/v1", vllm_model="Qwen")
        with patch(
            "eval.runners.urlopen",
            side_effect=[
                _FakeHTTPResp(json.dumps(llm_ok).encode("utf-8")),
                _FakeHTTPResp(json.dumps(llm_comp).encode("utf-8")),
            ],
        ):
            single_preds = [asdict(single.predict_one(g)) for g in gold]

        rag_resp_1 = {"evidences": [{"doc_id": "ND15-27", "text": "Không quảng cáo như thuốc chữa bệnh."}]}
        llm_rag_1 = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "PROHIBITED_MEDICAL_CLAIM", "reason": "điều trị", "citations": [{"doc_id": "ND15-27", "quote": "như thuốc chữa bệnh"}]})}}],
            "usage": {"total_tokens": 300},
        }
        rag_resp_2 = {"evidences": [{"doc_id": "ND15-27", "text": "Khuyến cáo không phải là thuốc là hợp lệ."}]}
        llm_rag_2 = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "COMPLIANT", "reason": "hợp lệ", "citations": [{"doc_id": "ND15-27", "quote": "không phải là thuốc"}]})}}],
            "usage": {"total_tokens": 260},
        }
        dual_rag = RagLLMRunner(mode="dual_rag", rag_url="http://127.0.0.1:8010/query", vllm_base_url="http://127.0.0.1:8000/v1", vllm_model="Qwen")
        with patch(
            "eval.runners.urlopen",
            side_effect=[
                _FakeHTTPResp(json.dumps(rag_resp_1).encode("utf-8")),
                _FakeHTTPResp(json.dumps(llm_rag_1).encode("utf-8")),
                _FakeHTTPResp(json.dumps(rag_resp_2).encode("utf-8")),
                _FakeHTTPResp(json.dumps(llm_rag_2).encode("utf-8")),
            ],
        ):
            rag_preds = [asdict(dual_rag.predict_one(g)) for g in gold]

        class _StubTierA:
            def predict_batch(self, rows):
                t = rows[0]["claim_text"]
                if "Chữa khỏi" in t:
                    return [{"decision": "ESCALATE_TIER_B", "p_flag": 0.91, "threshold_tau": 0.1121, "latency_ms": 18.0}]
                return [{"decision": "COMPLIANT", "p_flag": 0.02, "threshold_tau": 0.1121, "latency_ms": 15.0}]

        guardrail_resp = {
            "pred_label": "PROHIBITED_MEDICAL_CLAIM",
            "reason": "Vi phạm NĐ 15",
            "retrieved_contexts": [{"doc_id": "ND15-27", "text": "Không quảng cáo như thuốc chữa bệnh."}],
            "citations": [{"doc_id": "ND15-27", "quote": "Không quảng cáo như thuốc chữa bệnh."}],
            "total_tokens": 220,
        }
        cascade = CascadeRunner(tier_a_classifier=_StubTierA(), guardrail_url="http://127.0.0.1:8020/predict")
        with patch("eval.runners.urlopen", return_value=_FakeHTTPResp(json.dumps(guardrail_resp).encode("utf-8"))):
            cascade_preds = [asdict(cascade.predict_one(g)) for g in gold]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            res = evaluate_prediction_sets(
                gold_rows=gold,
                predictions_by_system={"single_llm": single_preds, "dual_rag": rag_preds, "cascade": cascade_preds},
                out_dir=out_dir,
            )
            by_name = {s["system"]: s for s in res["systems"]}
            self.assertEqual(by_name["cascade"]["binary_recall"], 1.0)
            self.assertEqual(by_name["cascade"]["tier_a_resolved_rate"], 0.5)
            self.assertEqual(by_name["cascade"]["total_tokens"], 220)
            self.assertGreater(by_name["cascade"]["gpu_token_savings_vs_single_llm_pct"], 40.0)
            self.assertEqual(by_name["dual_rag"]["citation_faithfulness"], 1.0)
            self.assertTrue((out_dir / "benchmark_table.md").is_file())
            self.assertTrue((out_dir / "error_analysis.md").is_file())

    def test_statistics_match_hand_computed_values(self):
        self.assertAlmostEqual(compute_pr_auc([1, 0, 1], [0.9, 0.8, 0.7]), 0.8333)  # (1/1 + 2/3) / 2
        self.assertAlmostEqual(compute_ece([1, 0], [0.8, 0.1]), 0.15)
        self.assertEqual(mcnemar_exact(0, 5), 0.0625)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)

    @staticmethod
    def _gold(post, claim, label, source="post_text", text="x"):
        return {"post_id": post, "claim_id": claim, "claim_text": text, "claim_source": source, "platform": "tiki",
                "gold_label": label, "gold_binary": int(label != "COMPLIANT")}

    @staticmethod
    def _pred(gold, label, **kw):
        return {"post_id": gold["post_id"], "claim_id": gold["claim_id"], "pred_label": label, "citations": [], **kw}

    def test_failed_calls_never_count_as_violations(self):
        bad = "PROHIBITED_MEDICAL_CLAIM"
        gold = [self._gold("p1", "C1", bad), self._gold("p2", "C1", bad), self._gold("p3", "C1", "COMPLIANT")]
        with patch("eval.runners.urlopen", side_effect=OSError("down")):
            failed = asdict(SingleLLMRunner(vllm_base_url="http://x", vllm_model="q").predict_one(gold[0]))
        self.assertEqual((failed["pred_label"], failed["pred_binary"]), ("ERROR", None))
        preds = [failed, self._pred(gold[1], "COMPLIANT"), self._pred(gold[2], "COMPLIANT")]
        s = summarize_system_predictions("s", gold, preds, n_boot=20)
        self.assertEqual((s["errors"], s["binary_recall"], s["violation"]["recall"]), (1, 0.0, 0.0))
        self.assertEqual(s["post_level"]["total"], 2)
        all_failed = summarize_system_predictions("s", gold[:1], [failed])
        self.assertEqual(all_failed["error_rate"], 1.0)
        self.assertNotIn("binary_recall", all_failed)

    def test_post_level_nei_and_ocr_ablation(self):
        bad = "PROHIBITED_MEDICAL_CLAIM"
        gold = [self._gold("p1", "C1", "COMPLIANT"), self._gold("p1", "C2", bad, "ocr_text"), self._gold("p2", "C1", "NEI")]
        preds = [self._pred(gold[0], "COMPLIANT"), self._pred(gold[1], bad), self._pred(gold[2], "NEI")]
        s = summarize_system_predictions("s", gold, preds, n_boot=20)
        self.assertEqual((s["post_level"]["tp"], s["post_level"]["tn"]), (1, 1))  # NEI alone is not a violation
        self.assertEqual(s["without_ocr_asr"]["post_level"]["recall"], 0.0)
        self.assertEqual(s["without_ocr_asr"]["nei_predicted"], 1)
        self.assertEqual(s["nei"]["f1"], 1.0)

    def test_guardrail_keeps_the_citations_the_model_wrote(self):
        class _Agent:
            def evaluate_claim(self, row):
                cascade.retriever.last.ms = 1.0
                return {"pred_label": "PROHIBITED_MEDICAL_CLAIM", "reason": "", "total_tokens": 9,
                        "retrieved_contexts": [{"doc_id": "D1", "text": "câu luật thật"}],
                        "citations": [{"doc_id": "D1", "quote": "câu luật thật"}, {"doc_id": "D1", "quote": "bịa"}]}

        class _TierA:
            def predict_batch(self, rows):
                return [{"decision": "ESCALATE_TIER_B", "p_flag": 0.9, "threshold_tau": 0.1}]

        cascade = CascadeRunner(tier_a_classifier=_TierA(), local_retriever=object())
        cascade.tier_b_agent = _Agent()
        gold = [self._gold("p1", "C1", "PROHIBITED_MEDICAL_CLAIM")]
        pred = asdict(cascade.predict_one(gold[0]))
        self.assertIsNone(pred["error"])
        self.assertEqual((pred["pred_label"], pred["original_pred_label"]), ("NEI", "PROHIBITED_MEDICAL_CLAIM"))
        self.assertEqual(set(pred["stage_ms"]), {"tier_a", "rag", "llm", "guardrail"})
        s = summarize_system_predictions("cascade", gold, [pred], n_boot=5)
        self.assertEqual(s["citation_faithfulness"], 0.5)
        self.assertEqual(s["guardrail"]["citations_after"]["faithfulness"], 1.0)
        self.assertEqual(s["guardrail"]["changed_to_nei_rate"], 1.0)

    def test_prediction_event_lists_every_claim_with_its_own_label(self):
        rows = [("C1", "COMPLIANT", "hợp lệ"), ("C2", "NEI", ""), ("C3", "PROHIBITED_MEDICAL_CLAIM", "chữa bệnh")]
        event = build_prediction_event_v010(
            post_id="p", source_event_id="s", replay_run_id="r",
            guarded_results=[{"claim_id": c, "pred_label": l, "reason": r, "claim_text": c} for c, l, r in rows])
        check = next(c for c in event["checks"] if c["type"] == "prohibited_claim")
        self.assertEqual((check["status"], check["reason"]), ("FLAGGED", "chữa bệnh"))
        self.assertEqual([(e["claim_id"], e["label"], e.get("reason")) for e in check["evidence"]],
                         [("C3", "PROHIBITED_MEDICAL_CLAIM", "chữa bệnh"), ("C2", "NEI", None), ("C1", "COMPLIANT", "hợp lệ")])

    def test_gold_loader_rejects_unknown_labels_and_skips_non_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.jsonl"
            rows = [{"post_id": "p", "claim_id": "C1", "claim_text": "a", "label": "NEI"},
                    {"post_id": "p", "claim_id": "C2", "claim_text": "b", "label": "INVALID_CLAIM"},
                    {"post_id": "q", "claim_id": "C1", "claim_text": "c", "label": "", "post_scope": "OUT_OF_SCOPE"}]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual([r["claim_id"] for r in load_gold_claims(path)], ["C1"])
            path.write_text(json.dumps({**rows[0], "label": ""}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_gold_claims(path)

    def test_stopped_run_resumes_and_retries_failures(self):
        calls = []

        class _Runner(BaseSystemRunner):
            broken = True

            def _predict(self, row):
                calls.append(row["claim_id"])
                if self.broken and row["claim_id"] == "C2":
                    raise OSError("down")
                return self._result(row, pred_label="COMPLIANT", pred_binary=0)

        rows = [self._gold("p", f"C{i}", "COMPLIANT") for i in range(1, 4)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions_x.jsonl"
            runner = _Runner()
            run_system(runner, "x", rows, path)
            with path.open("a", encoding="utf-8") as f:
                f.write('{"post_id": "p", "cla')  # stopped while writing
            runner.broken = False
            calls.clear()
            preds = run_system(runner, "x", rows, path)
            self.assertEqual(calls, ["C2"])
            self.assertEqual([p["claim_id"] for p in preds], ["C1", "C2", "C3"])
            self.assertFalse(any(p["error"] for p in preds))
            runner.broken = True
            many = [self._gold(f"q{i}", "C2", "COMPLIANT") for i in range(30)]
            with self.assertRaises(SystemExit):
                run_system(runner, "x", many, Path(tmp) / "predictions_y.jsonl")

    def test_cli_runs_offline_baselines_and_ablations(self):
        self.assertEqual(split_system_name("cascade_post_raw"), ("cascade", True, True))
        self.assertEqual(split_system_name("post_phobert"), ("post_phobert", True, False))
        self.assertEqual(len(SYSTEMS), len(set(SYSTEMS)))
        bad = "PROHIBITED_MEDICAL_CLAIM"
        claims = [("p1", "C1", "Chữa khỏi hẳn đau khớp", bad), ("p1", "C2", "Vị dễ uống", "COMPLIANT"),
                  ("p2", "C1", "Hàng chính hãng", "COMPLIANT")]
        posts = [("p1", "POST", "Chữa khỏi hẳn đau khớp. Vị dễ uống", bad), ("p2", "POST", "Hàng chính hãng", "COMPLIANT")]
        with tempfile.TemporaryDirectory() as tmp:
            for name, rows in (("test.jsonl", claims), ("post_test.jsonl", posts)):
                (Path(tmp) / name).write_text(
                    "\n".join(json.dumps(dict(zip(("post_id", "claim_id", "claim_text", "label"), r))) for r in rows),
                    encoding="utf-8",
                )
            out = Path(tmp) / "out"
            argv = ["--gold", str(Path(tmp) / "test.jsonl"), "--out-dir", str(out), "--systems", "phrase_filter",
                    "phrase_filter_raw", "phrase_filter_post"]
            with patch("sys.stdout", io.StringIO()):
                main(argv)
                main(argv)  # same setup: resumes
                with self.assertRaises(SystemExit):
                    main([*argv, "--limit", "1"])
            summary = {s["system"]: s for s in json.loads((out / "summary.json").read_text(encoding="utf-8"))}
            self.assertEqual(summary["phrase_filter"]["violation"]["f1"], 1.0)
            self.assertNotIn("macro_f1_6class", summary["phrase_filter"])
            self.assertEqual(summary["phrase_filter_post"]["unit"], "post")
            self.assertEqual(summary["phrase_filter_post"]["post_level"]["f1"], 1.0)
            table = (out / "benchmark_table.md").read_text(encoding="utf-8")
            self.assertNotIn("phrase_filter_post", table.split("## Post level")[0])
            self.assertNotIn("api_key", (out / "run_meta.json").read_text(encoding="utf-8"))

    def test_citation_sample_never_overwrites_manual_verdicts(self):
        gold = [self._gold("p1", "C1", "NEI")]
        pred = self._pred(gold[0], "NEI", retrieved_contexts=[{"doc_id": "D", "text": "abc"}])
        pred["citations"] = [{"doc_id": "D", "quote": "b"}]
        with tempfile.TemporaryDirectory() as tmp:
            kw = dict(gold_rows=gold, predictions_by_system={"dual_rag": [pred]}, out_dir=Path(tmp), citation_sample=5, n_boot=5)
            evaluate_prediction_sets(**kw)
            self.assertIn("abc", (Path(tmp) / "citation_sample.csv").read_text(encoding="utf-8-sig"))
            with self.assertRaises(SystemExit):
                evaluate_prediction_sets(**kw)

    def test_load_test_reports_errors_and_throughput(self):
        rows = [self._gold("p", f"C{i}", "COMPLIANT", text="Chữa khỏi") for i in range(8)]
        with patch("eval.bench_system.read_gpu", return_value=(5000, 50)):
            res = run_level(PhraseFilterRunner([{"id": "a", "text": "chữa khỏi", "group": "risk"}]), rows, 4)
            failed = run_level(BaseSystemRunner(), rows, 4)
        self.assertEqual((res["items"], res["error_rate"], res["gpu_peak_mb"]), (8, 0.0, 5000))
        self.assertGreater(res["items_per_s"], 0)
        self.assertEqual((failed["error_rate"], failed["items_per_s"]), (1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
