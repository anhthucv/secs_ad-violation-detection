"""Tool duyệt bài và gán nhãn claim, xem README.md cùng thư mục.

    streamlit run dataset/annotation_tool/app.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.media_io import fetch_media_file, infer_media_type  # noqa: E402
from dataset.annotation_tool import store  # noqa: E402
from dataset.scripts.augment_claims import read_jsonl  # noqa: E402

LABEL_VI = {
    "PROHIBITED_MEDICAL_CLAIM": "Như thuốc chữa bệnh",
    "MISLEADING_AUTHORITY_ENDORSEMENT": "Mượn danh y tế",
    "METADATA_MISMATCH_OR_UNVERIFIED_REG": "Sai hồ sơ/số công bố",
    "EXAGGERATED_ABSOLUTE_CLAIM": "Phóng đại/tuyệt đối",
    "COMPLIANT": "Hợp lệ",
    "NEI": "Thiếu thông tin (NEI)",
    "INVALID_CLAIM": "Không phải claim",
}
SCOPE_VI = {"IN_SCOPE": "Trong phạm vi", "NOT_AD": "Không phải quảng cáo", "OUT_OF_SCOPE": "Quảng cáo ngoài đề tài"}
WARNING_VI = {"yes": "Thiếu khuyến cáo", "no": "Có đủ khuyến cáo", "na": "Không áp dụng (mỹ phẩm)"}
SOURCE_VI = {"post_text": "Bài viết", "ocr_text": "Chữ trong ảnh/video (OCR)", "asr_text": "Lời nói trong video (ASR)"}

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, default=store.DATA_DIR / "gold_1000.jsonl", help="File do pack.py tạo")
ap.add_argument("--annotations", type=Path, default=store.DATA_DIR / "annotations", help="Thư mục lưu nhãn, mỗi người một file")
ap.add_argument("--assignments", type=Path, default=store.DATA_DIR / "assignments.json")
ap.add_argument("--media-dir", type=Path, default=store.DATA_DIR / "media", help="Thư mục chứa ảnh/video; không thấy file thì thử MinIO")
args = ap.parse_args()

st.set_page_config(page_title="Gán nhãn claim", layout="wide")


@st.cache_data
def load_tasks(path, modified):
    return read_jsonl(path)


@st.cache_data(max_entries=20, show_spinner="Đang tải ảnh/video…")
def media_bytes(uri):
    with fetch_media_file(uri) as path:
        return path.read_bytes()


def show_media(uri, url):
    if not uri:
        st.info("Bài không có ảnh/video.")
        return
    local = args.media_dir / uri.rsplit("/", 1)[-1]
    try:
        source = str(local) if local.is_file() else media_bytes(uri)
        (st.video if infer_media_type(uri) == "video" else st.image)(source)
    except Exception as exc:  # thiếu media không được chặn việc gán nhãn
        st.warning(f"Không mở được ảnh/video ({type(exc).__name__}). Xem trên [bài gốc]({url}).")


def pick(options, value):
    return options.index(value) if value in options else None


if not args.data.is_file():
    st.error(f"Chưa có dữ liệu: chép gold_1000.jsonl vào {args.data}")
    st.stop()
tasks = load_tasks(args.data, args.data.stat().st_mtime)

side = st.sidebar
annotator = side.selectbox("Người gán", store.ANNOTATORS, index=None, placeholder="Chọn tên của bạn")
if not annotator:
    st.info("Chọn tên của bạn ở thanh bên trái để bắt đầu.")
    st.stop()

ranges = store.load_assignments(args.assignments)
part = side.radio("Phần việc", ("shared", annotator), format_func=lambda p: "{} (bài {}–{})".format(
    "Chấm chung, ẩn nhãn máy" if p == "shared" else "Phần riêng", *ranges[p]))
low, high = ranges[part]
blind = part == "shared"  # nhìn cùng một gợi ý thì Kappa cao giả tạo
mine = store.load_annotations(args.annotations, annotator)
show_excluded = side.checkbox("Hiện cả bài đã loại (ngoài phạm vi)")
assigned = [p for p, t in tasks.items() if low <= int(t["sample_no"]) <= high
            and (show_excluded or t["post_scope"] in ("", "IN_SCOPE"))]
if not assigned:
    st.warning("Không có bài nào trong khoảng này.")
    st.stop()
todo = [p for p in assigned if store.problems(tasks[p], mine.get(p))]
side.progress(1 - len(todo) / len(assigned), f"Đã xong {len(assigned) - len(todo)}/{len(assigned)} bài")


def go(pid):
    st.session_state["pid"] = pid


if st.session_state.get("pid") not in assigned:
    go((todo or assigned)[0])
at = assigned.index(st.session_state["pid"])
back, forward = side.columns(2)
back.button("← Trước", on_click=go, args=(assigned[max(at - 1, 0)],), disabled=at == 0, width="stretch")
forward.button("Sau →", on_click=go, args=(assigned[min(at + 1, len(assigned) - 1)],),
               disabled=at == len(assigned) - 1, width="stretch")
if todo:
    side.button("Tới bài chưa xong", on_click=go, args=(todo[0],), width="stretch")
else:
    side.success("Đã gán xong phần này. Nhớ commit file nhãn của bạn.")
side.caption("Chuyển bài mà chưa bấm lưu thì mất phần vừa chọn.")
guideline = REPO_ROOT / "docs/annotation_guideline.md"
if guideline.is_file():
    with side.expander("Hướng dẫn gán nhãn"):
        st.markdown(guideline.read_text(encoding="utf-8"))

pid = st.session_state["pid"]
task, saved = tasks[pid], mine.get(pid) or {"labels": {}, "added": []}
if message := st.session_state.pop("message", None):
    st.toast(message)

st.subheader(f"Bài {task['sample_no']} · {task['platform']} · {task['product_category'] or task['domain']}")
st.caption(f"{pid} · [Mở bài gốc]({task['post_url']})")
left, right = st.columns([2, 3])

with left, st.container(height=850):
    show_media(task["media_uri"], task["post_url"])
    for source, name in SOURCE_VI.items():
        st.markdown(f"**{name}**")
        st.text(task[source] or "(không có)")

with right, st.container(height=850), st.form(f"form-{annotator}-{pid}-{blind}", border=False):
    scope = st.radio("Phạm vi bài", store.SCOPES, index=pick(store.SCOPES, saved.get("post_scope") or task["post_scope"]),
                     format_func=SCOPE_VI.get, horizontal=True)
    st.caption("Đã điền theo sheet, sửa nếu thấy sai. Bài ngoài phạm vi: lưu luôn, bỏ qua phần dưới.")
    warning = st.radio("Câu “Thực phẩm này không phải là thuốc…”", store.WARNINGS,
                       index=pick(store.WARNINGS, saved.get("missing_warning")), format_func=WARNING_VI.get, horizontal=True)
    labels = {}
    for claim in task["claims"]:
        cid, machine = claim["claim_id"], {} if blind else claim["machine"]
        old = saved["labels"].get(cid) or machine
        key = f"{annotator}-{pid}-{blind}-{cid}"
        with st.container(border=True):
            st.caption(f"{cid} · {SOURCE_VI.get(claim['claim_source'], claim['claim_source'])}")
            st.text(claim["claim_text"])
            if machine:
                st.caption(f"🤖 Máy gợi ý: **{LABEL_VI[machine['label']]}**")
            label = st.radio(f"Nhãn {cid}", store.LABELS, index=pick(store.LABELS, old.get("label")),
                             format_func=LABEL_VI.get, horizontal=True, label_visibility="collapsed", key=key)
            c1, c2 = st.columns(2)
            labels[cid] = {
                "label": label,
                "annotation_reason": c1.text_input("Lý do", old.get("annotation_reason", ""), key=f"{key}-why"),
                "regulation_reference": c2.text_input("Điều luật (nếu có)", old.get("regulation_reference", ""),
                                                      key=f"{key}-law"),
            }
    st.markdown("**Claim còn thiếu** — chép nguyên văn từ bài, mỗi dòng một claim")
    columns = ["claim_text", "claim_source", "label", "annotation_reason"]
    added = st.data_editor(
        pd.DataFrame(saved["added"], columns=columns, dtype="object"), num_rows="dynamic", hide_index=True, width="stretch",
        key=f"{annotator}-{pid}-added",
        column_config={
            "claim_text": st.column_config.TextColumn("Claim", width="large"),
            "claim_source": st.column_config.SelectboxColumn("Nguồn", options=store.SOURCES),
            "label": st.column_config.SelectboxColumn("Nhãn", options=store.LABELS),
            "annotation_reason": st.column_config.TextColumn("Lý do"),
        },
    )
    b1, b2 = st.columns(2)
    draft = b1.form_submit_button("Lưu nháp", width="stretch")
    finish = b2.form_submit_button("Lưu và sang bài kế", type="primary", width="stretch")

if draft or finish:
    rows = added.astype(object).where(added.notna(), "").to_dict("records")
    record = {
        "post_id": pid, "post_scope": scope, "missing_warning": warning, "labels": labels,
        "blind": blind,
        "added": [{k: str(v).strip() for k, v in row.items()} for row in rows if str(row["claim_text"]).strip()],
    }
    store.save_annotation(args.annotations, annotator, record)
    missing = store.problems(task, record)
    if finish and missing:
        st.error("Đã lưu nháp, nhưng bài chưa xong. " + ". ".join(missing) + ".")
    else:
        if finish:
            later = [p for p in todo if p != pid]
            go(next((p for p in later if assigned.index(p) > at), later[0] if later else pid))
        st.session_state["message"] = f"Đã lưu bài {task['sample_no']}"
        st.rerun()
