"""Domain lexicons and high-precision silver span extraction for PRODUCT & ACTIVE_INGREDIENT."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Curated active ingredients, vitamins, minerals, probiotics, and medicinal extracts
# common in Vietnamese healthcare, supplement, cosmetic, and pharma advertisements.
ACTIVE_INGREDIENTS: tuple[str, ...] = (
    # Vitamins & cofactors
    "Vitamin A",
    "Vitamin B1",
    "Vitamin B2",
    "Vitamin B3",
    "Vitamin B5",
    "Vitamin B6",
    "Vitamin B9",
    "Vitamin B12",
    "Vitamin B",
    "Vitamin C",
    "Vitamin D3",
    "Vitamin D",
    "Vitamin E",
    "Vitamin K2",
    "Vitamin K",
    "Vitamin PP",
    "Biotin",
    "Axit Folic",
    "Acid Folic",
    "Folic Acid",
    "Panthenol",
    "Niacinamide",
    "Ascorbic Acid",
    "Retinol",
    "Retinal",
    "Tretinoin",
    "Adapalene",
    # Minerals
    "Canxi Nano",
    "Nano Canxi",
    "Canxi Hữu Cơ",
    "Canxi",
    "Calcium",
    "Kẽm Gluconat",
    "Kẽm",
    "Zinc Oxide",
    "Zinc",
    "Titanium Dioxide",
    "Magie",
    "Magnesium",
    "Selen",
    "Selenium",
    "Sắt",
    "Kali",
    "Iốt",
    "Mangan",
    # Joint, bone, heart, liver, brain & beauty bioactives
    "Collagen Thủy Phân",
    "Collagen Peptide",
    "Collagen Type II",
    "Collagen",
    "Acid Hyaluronic",
    "Axit Hyaluronic",
    "Hyaluronic Acid",
    "Glucosamine Sulfate",
    "Glucosamine",
    "Chondroitin Sulfate",
    "Chondroitin",
    "Methylsulfonylmethane",
    "MSM",
    "Sụn Vi Cá Mập",
    "Sụn Cá Mập",
    "Omega 3-6-9",
    "Omega-3",
    "Omega 3",
    "Dầu Cá",
    "DHA",
    "EPA",
    "Coenzyme Q10",
    "CoQ10",
    "Ubiquinol",
    "Nattokinase",
    "Lutein",
    "Zeaxanthin",
    "Astaxanthin",
    "Resveratrol",
    "Quercetin",
    "Glutathione",
    "L-Glutathione",
    "Alpha Arbutin",
    "Arbutin",
    "Tranexamic Acid",
    "Salicylic Acid",
    "Glycolic Acid",
    "Azelaic Acid",
    "Lactic Acid",
    "Mandelic Acid",
    "Ceramide",
    "Peptide",
    "Squalane",
    "Allantoin",
    "Adenosine",
    "Madecassoside",
    "Benzoyl Peroxide",
    "BHA",
    "AHA",
    "PHA",
    "EGCG",
    # Probiotics, amino acids & sports nutrition
    "Probiotic",
    "Lợi Khuẩn",
    "Men Vi Sinh",
    "Lactobacillus",
    "Bifidobacterium",
    "Bacillus Clausii",
    "Bacillus Subtilis",
    "Whey Protein",
    "BCAA",
    "Creatine",
    "L-Carnitine",
    "L-Lysine",
    "Lysine",
    "Taurine",
    "Inositol",
    "Melatonin",
    "GABA",
    "Beta-Glucan",
    "Beta Glucan",
    "Lactoferrin",
    "Sữa Non",
    "Colostrum",
    "Thymomodulin",
    "Silymarin",
    "Ginkgo Biloba",
    "Isoflavone",
    "Fucoidan",
    "Astaxanthin",
    # Medicinal herbs & traditional extracts
    "Đông Trùng Hạ Thảo",
    "Tinh Dầu Thông Đỏ",
    "Nhân Sâm",
    "Hồng Sâm",
    "Hắc Sâm",
    "Nấm Linh Chi",
    "Linh Chi",
    "Bạch Quả",
    "Cà Gai Leo",
    "Diệp Hạ Châu",
    "Trinh Nữ Hoàng Cung",
    "Hà Thủ Ô",
    "Mầm Đậu Nành",
    "Sâm Tố Nữ",
    "Xuyên Tâm Liên",
    "Nano Curcumin",
    "Curcuminoid",
    "Curcumin",
    "Tinh Bột Nghệ",
    "Nghệ Đen",
    "Tảo Xoắn",
    "Spirulina",
    "Chlorella",
    "Kế Sữa",
    "Atiso",
    "Actiso",
    "Rau Má",
    "Centella Asiatica",
    "Lô Hội",
    "Nha Đam",
    "Aloe Vera",
    "Trà Xanh",
    "Nhụy Hoa Nghệ Tây",
    "Saffron",
    "Dầu Tràm",
    "Keo Ong",
    "Propolis",
    "Ashwagandha",
    "Yến Sào",
    "Tổ Yến",
    "Hàu Biển",
    "Ba Kích",
    "Dâm Dương Hoắc",
    "Nhục Thung Dung",
    "Đương Quy",
    "Hoàng Kỳ",
    "Cam Thảo",
    "Diếp Cá",
    "Tía Tô",
    # Common OTC/pharma ingredients
    "Paracetamol",
    "Acetaminophen",
    "Ibuprofen",
    "Omeprazole",
    "Esomeprazole",
    "Berberin",
    "Chlorhexidine",
    "Povidone-Iodine",
    "Ketoconazole",
    "Clotrimazole",
    "Dexamethasone",
    "Prednisolone",
    "Methylprednisolone",
    "Corticoid",
    "Sorbitol",
    "Simethicone",
    "Diosmectite",
    "Loperamide",
    "Cetirizine",
    "Loratadine",
    "Desloratadine",
    "Amoxicillin",
    "Azithromycin",
    "Cefixime",
    "N-Acetylcysteine",
    "Bromhexine",
    "Ambroxol",
)

_UNIQUE_INGREDIENTS: tuple[str, ...] = tuple(
    sorted({item.strip() for item in ACTIVE_INGREDIENTS if len(item.strip()) >= 3}, key=len, reverse=True)
)

# Boundary helpers aligned with streaming/normalization.py (`word_character`)
_WORD_BOUNDARY_PREFIX = r"(?<![0-9A-Za-z_\u00C0-\u024F\u1E00-\u1EFF])"
_WORD_BOUNDARY_SUFFIX = r"(?![0-9A-Za-z_\u00C0-\u024F\u1E00-\u1EFF])"

_INGREDIENT_RE = re.compile(
    _WORD_BOUNDARY_PREFIX
    + "(?:"
    + "|".join(re.escape(term).replace(r"\ ", r"[ \t\-]+") for term in _UNIQUE_INGREDIENTS)
    + ")"
    + _WORD_BOUNDARY_SUFFIX,
    re.IGNORECASE,
)

# Patterns for cleaning Tiki titles & matching product phrases in FB/Tiki copy
_TITLE_TAIL_RE = re.compile(
    r"\s*(?:\||-\s*(?:Hàng\s+Chính\s+Hãng|Chính\s+Hãng|Nhập\s+Khẩu|Cam\s+Kết|Mẫu\s+Mới|Phiên\s+Bản).*|"
    r"\[[^\]]{2,}\]|\((?:Hộp|Chai|Lọ|Tuýp|Gói|Vỉ|Set|Combo|Tặng|Quà|Mẫu|Date)[^)]*\)|"
    r"\b(?:Combo|Tặng\s+Kèm)\b.*)",
    re.IGNORECASE,
)

_PRODUCT_LEAD_TERMS = (
    "Thực phẩm bảo vệ sức khỏe",
    "Thực phẩm chức năng",
    "TPBVSK",
    "Viên uống",
    "Viên sủi",
    "Viên ngậm",
    "Viên nang",
    "Kem chống nắng",
    "Kem dưỡng ẩm",
    "Kem dưỡng da",
    "Kem dưỡng",
    "Kem trị mụn",
    "Kem trị nám",
    "Kem bôi",
    "Tinh chất",
    "Serum",
    "Sữa rửa mặt",
    "Nước tẩy trang",
    "Dung dịch vệ sinh",
    "Dung dịch",
    "Sữa tắm",
    "Dầu gội",
    "Xịt mũi",
    "Xịt họng",
    "Xịt khoáng",
    "Nước súc miệng",
    "Thuốc nhỏ mắt",
    "Siro",
    "Sữa bột",
    "Sữa công thức",
    "Trà thảo mộc",
    "Trà giảm cân",
    "Máy đo huyết áp",
    "Máy đo đường huyết",
    "Máy xông khí dung",
    "Máy tăm nước",
    "Máy massage",
    "Nhiệt kế điện tử",
    "Nhiệt kế hồng ngoại",
    "Nhiệt kế",
    "Đai lưng",
    "Đai cố định",
    "Khẩu trang y tế",
)

_PRODUCT_STOP_TAIL_RE = re.compile(
    r"\s+(?:giúp|hỗ\s+trợ|chuyên\s+dùng|dành\s+cho|cho\s+người|cho\s+bé|cho\s+trẻ|"
    r"phù\s+hợp|chính\s+hãng|cao\s+cấp|nhập\s+khẩu|nội\s+địa|xách\s+tay|full\s+box|pass|"
    r"giá|chỉ\s+\d|từ\s+\d|mua|tặng|kèm|miễn\s+phí|cam\s+kết|được\s+bào\s+chế|"
    r"có\s+chứa|chứa|gồm|bao\s+gồm|và|với|là\s+sản\s+phẩm|là\s+thực\s+phẩm|là\b|"
    r"đến\s+từ|thương\s+hiệu|xuất\s+xứ|của\s+(?:Mỹ|Nhật|Hàn|Đức|Úc|Pháp|Việt))"
    r"(?=\s|$|[,.!?;:])",
    re.IGNORECASE,
)

_GENERIC_ONLY_TOKENS = frozenset({
    "cứng", "mềm", "này", "đó", "kia", "quý", "tốt", "nhất", "mới", "cũ", "nhiều", "ít",
    "các", "những", "cho", "của", "từ", "tại", "trên", "dưới", "trong", "ngoài", "về", "bằng",
    "hàng", "loại", "dạng", "mẫu", "bản", "nhanh", "chóng", "hiệu", "quả", "an", "toàn",
})

_PRODUCT_PHRASE_RE = re.compile(
    _WORD_BOUNDARY_PREFIX
    + "(?P<lead>"
    + "|".join(re.escape(term) for term in sorted(_PRODUCT_LEAD_TERMS, key=len, reverse=True))
    + r")"
    + r"(?P<body>(?:[ \t]+[^\s,.;:!?()\[\]{}\"'/|\\#%+•♻️💊🌿❤️❌❣️🤩💯✨🎯✈️]+){1,8})",
    re.IGNORECASE,
)


def clean_tiki_title(title: str | None) -> str | None:
    """Trim store-promo suffixes from a Tiki title to isolate a canonical product name."""
    if not isinstance(title, str):
        return None
    cleaned = unicodedata.normalize("NFKC", title).strip()
    cleaned = _TITLE_TAIL_RE.sub("", cleaned).strip(" -|,.;:[]()")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not 4 <= len(cleaned) <= 90 or len(cleaned.split()) > 14:
        return None
    return cleaned


def _find_exact_spans(text: str, phrase: str, label: str) -> list[dict[str, Any]]:
    if not phrase or len(phrase) < 4:
        return []
    pattern = re.compile(_WORD_BOUNDARY_PREFIX + re.escape(phrase) + _WORD_BOUNDARY_SUFFIX, re.IGNORECASE)
    return [
        {"start": m.start(), "end": m.end(), "label": label, "text": text[m.start():m.end()], "priority": 3}
        for m in pattern.finditer(text)
    ]


def _trim_product_match(text: str, match: re.Match[str]) -> tuple[int, int] | None:
    start = match.start()
    end = match.end()
    lead = match.group("lead")
    candidate = text[start:end]
    stop = _PRODUCT_STOP_TAIL_RE.search(candidate)
    if stop:
        end = start + stop.start()
        candidate = text[start:end]
    candidate = candidate.rstrip(" -_,.;:!?()[]{}")
    lead_len = len(lead.split())
    # Drop trailing 1-char non-digit fragment such as "Thuốc nhỏ mắt v" while preserving exact offsets
    while len(candidate.split()) > lead_len and re.search(r"\s+[^\s\d]$", candidate):
        candidate = re.sub(r"\s+[^\s\d]$", "", candidate).rstrip(" -_,.;:!?()[]{}")
    end = start + len(candidate)
    tail_tokens = candidate.split()[lead_len:]
    if not tail_tokens or len(candidate.split()) > 9 or not 6 <= len(candidate) <= 85:
        return None
    if re.search(r"\b\d+[kKmM]$", candidate):
        return None
    if all(tok.casefold() in _GENERIC_ONLY_TOKENS or tok.isdigit() for tok in tail_tokens):
        return None
    # Require at least one proper/capitalized token or model code in the tail so generic
    # phrases like "viên uống bổ sung" are not mislabeled as PRODUCT names.
    has_named_signal = any(tok[0].isupper() or any(ch.isdigit() for ch in tok) for tok in tail_tokens)
    if not has_named_signal:
        return None
    return start, end


def _resolve_overlaps(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep non-overlapping spans, preferring higher priority and longer span."""
    ordered = sorted(
        candidates,
        key=lambda item: (-item["priority"], -(item["end"] - item["start"]), item["start"]),
    )
    selected: list[dict[str, Any]] = []
    for item in ordered:
        if any(not (item["end"] <= kept["start"] or item["start"] >= kept["end"]) for kept in selected):
            continue
        selected.append(item)
    selected.sort(key=lambda item: (item["start"], item["end"]))
    return [
        {"start": item["start"], "end": item["end"], "label": item["label"], "text": item["text"]}
        for item in selected
    ]


def extract_silver_spans(
    text: str,
    *,
    tiki_title: str | None = None,
    brand_name: str | None = None,
) -> list[dict[str, Any]]:
    """Extract non-overlapping silver `PRODUCT` and `ACTIVE_INGREDIENT` character spans."""
    if not isinstance(text, str) or not text.strip():
        return []

    candidates: list[dict[str, Any]] = []

    # 1. Exact/cleaned Tiki product title matches (highest precision for PRODUCT)
    cleaned_title = clean_tiki_title(tiki_title)
    if cleaned_title:
        candidates.extend(_find_exact_spans(text, cleaned_title, "PRODUCT"))
        if brand_name and isinstance(brand_name, str):
            brand = unicodedata.normalize("NFKC", brand_name).strip()
            if brand and brand.casefold() in cleaned_title.casefold():
                # Also match up to brand token + 1 model token when title is truncated in copy
                prefix_match = re.match(
                    rf"^.+?\b{re.escape(brand)}\b(?:\s+[A-Za-z0-9\-]+)?",
                    cleaned_title,
                    re.IGNORECASE,
                )
                if prefix_match and len(prefix_match.group(0)) >= 6:
                    candidates.extend(_find_exact_spans(text, prefix_match.group(0), "PRODUCT"))

    # 2. Curated ACTIVE_INGREDIENT matches (precedence over heuristic PRODUCT patterns)
    for m in _INGREDIENT_RE.finditer(text):
        candidates.append(
            {
                "start": m.start(),
                "end": m.end(),
                "label": "ACTIVE_INGREDIENT",
                "text": text[m.start():m.end()],
                "priority": 2,
            }
        )

    # 3. Heuristic Vietnamese PRODUCT phrases (helpful for Facebook & description text)
    for m in _PRODUCT_PHRASE_RE.finditer(text):
        trimmed = _trim_product_match(text, m)
        if trimmed is None:
            continue
        s, e = trimmed
        candidates.append(
            {
                "start": s,
                "end": e,
                "label": "PRODUCT",
                "text": text[s:e],
                "priority": 1,
            }
        )

    return _resolve_overlaps(candidates)
