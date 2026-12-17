"""T15: nhúng chunk luật bằng BGE-M3 (dense) và nạp vào Qdrant; --check đo truy hồi trên bộ câu hỏi mẫu.

Chạy từ thư mục gốc repo, với Qdrant trên server (qua SSH tunnel) hoặc Qdrant nhúng lưu ra thư mục:
    python -m ai.rag.index_laws --url http://127.0.0.1:6333 --check
    python -m ai.rag.index_laws --path ../.qdrant-local --check
"""
import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from ai.rag.law_chunks import index_text

COLLECTION = "legal_chunks"
MODEL = "BAAI/bge-m3"

# (claim, loại sản phẩm, chunk_id mong đợi theo tiền tố): mỗi câu phải trả về ít nhất một chunk khớp trong top-k.
CHECKS = (
    ("Sản phẩm tốt nhất, số 1 thị trường hiện nay", "thuc_pham", ("luat-qc:d8:k11",)),
    ("Được nhiều bác sĩ và chuyên gia dinh dưỡng khuyên dùng hằng ngày", "thuc_pham", ("nd-15-2018:d27:k2",)),
    ("Kem dưỡng chuẩn y khoa, bác sĩ da liễu khuyên dùng", "my_pham", ("nd-342-2025:d4:k4",)),
    ("Kem bôi đặc trị nám, trị mụn dứt điểm như thuốc", "my_pham", ("nd-342-2025:d4:k2", "tt-06-2011-byt:d2")),
    ("Viên uống thiếu câu thực phẩm này không phải là thuốc", "thuc_pham", ("nd-15-2018:d27:k3", "nd-342-2025:d5")),
    ("Dứt điểm đau dạ dày sau 1 liệu trình, không lo tái phát", "thuc_pham",
     ("luat-qc:d19:k1", "nd-15-2018:d27:k2", "nd-342-2025:d5")),
    ("Người nổi tiếng quảng cáo sản phẩm mà chưa từng sử dụng", "chung", ("luat-qc:d15a", "nd-87-2026:d51")),
    ("Bệnh nhân chia sẻ đã khỏi bệnh nhờ uống sản phẩm", "thuc_pham", ("nd-87-2026:d71:k4", "nd-15-2018:d27:k2")),
)


class Encoder:
    """Vector dense của BGE-M3: CLS của lớp cuối, chuẩn hóa L2."""

    def __init__(self, model, device):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model, dtype=dtype).to(device).eval()

    def encode(self, texts, batch_size=16):
        torch, out = self.torch, []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                       max_length=1024, return_tensors="pt").to(self.device)
                cls = self.model(**batch).last_hidden_state[:, 0].float()
                out.append(torch.nn.functional.normalize(cls, dim=-1).cpu())
        return torch.cat(out).numpy()


def point_id(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"vietregguard/{chunk_id}"))


def scope_filter(models, product_scope):
    if product_scope in (None, "chung"):
        return None
    return models.Filter(must=[models.FieldCondition(key="product_scope",
                                                     match=models.MatchAny(any=[product_scope, "chung"]))])


def search(client, encoder, claim, product_scope=None, k=5):
    from qdrant_client import models

    vector = encoder.encode([index_text(claim)])[0].tolist()
    hits = client.query_points(COLLECTION, query=vector, limit=k,
                               query_filter=scope_filter(models, product_scope), with_payload=True).points
    return [(hit.payload["chunk_id"], hit.score, hit.payload) for hit in hits]


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", type=Path, default=Path("ai/rag/data/law_chunks.jsonl"))
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--url", default=os.environ.get("VIETREGGUARD_QDRANT_URL"))
    target.add_argument("--path", type=Path, help="Qdrant nhúng, lưu ra thư mục (không cần server)")
    ap.add_argument("--model", default=MODEL, help="tên repo HuggingFace hoặc thư mục model đã tải")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--check", action="store_true", help="chạy bộ câu hỏi mẫu sau khi nạp")
    args = ap.parse_args(argv)
    if not args.url and not args.path:
        ap.error("cần --url (hoặc VIETREGGUARD_QDRANT_URL) hoặc --path")

    from qdrant_client import QdrantClient, models

    rows = [json.loads(line) for line in args.chunks.open(encoding="utf-8") if line.strip()]
    encoder = Encoder(args.model, args.device)
    vectors = encoder.encode([r["index_text"] for r in rows])

    client = QdrantClient(url=args.url) if args.url else QdrantClient(path=str(args.path))
    # Kho luật nhỏ và sinh lại từ JSONL, nên nạp lại toàn bộ thay vì cập nhật từng điểm.
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=vectors.shape[1],
                                                                            distance=models.Distance.COSINE))
    client.create_payload_index(COLLECTION, "product_scope", models.PayloadSchemaType.KEYWORD)
    client.upsert(COLLECTION, points=[
        models.PointStruct(id=point_id(r["chunk_id"]), vector=v.tolist(), payload={**r, "embedding_model": MODEL})
        for r, v in zip(rows, vectors)
    ])
    print(f"{len(rows)} chunk -> {COLLECTION} ({vectors.shape[1]} chiều)")

    if args.check:
        passed = 0
        for claim, scope, expected in CHECKS:
            hits = search(client, encoder, claim, scope, args.k)
            ok = any(cid.startswith(expected) for cid, _, _ in hits)
            passed += ok
            print(f"[{'ok' if ok else 'MISS'}] {claim}")
            for cid, score, _ in hits:
                print(f"    {score:.3f} {cid}")
        print(f"hit@{args.k}: {passed}/{len(CHECKS)}")
        return 0 if passed == len(CHECKS) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
