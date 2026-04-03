import json
import os
import socket
import time
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Dict, List
from urllib import request
from urllib.error import HTTPError, URLError

from src.label_config import load_tnews_labels
from src.prompts import build_system_prompt, build_user_prompt

COMMON_ENCODINGS = ["utf-8", "utf-8-sig", "gb18030", "gbk"]

LABEL_ALIASES = {
    "news_fashion": "news_entertainment",
    "news_movie": "news_entertainment",
    "news_tv": "news_entertainment",
    "news_society": "news_story",
    "news_international": "news_world",
    "news_global": "news_world",
    "news_economy": "news_finance",
    "news_business": "news_finance",
    "news_ai": "news_tech",
    "news_digital": "news_tech",
}

HEURISTIC_KEYWORDS = {
    "news_tech": ["科技", "智能", "ai", "人工智能", "芯片", "软件", "平台", "saas", "互联网", "手机", "macbook", "数码", "技术"],
    "news_finance": ["财经", "经济", "融资", "亏损", "营收", "利润", "企业", "公司", "行业", "商业", "投资", "消费", "快讯"],
    "news_military": ["军事", "军", "空袭", "开战", "导弹", "武器", "战机", "防务", "军演", "军民融合"],
    "news_world": ["国际", "世界", "全球", "海外", "外交", "多国", "外国", "美国", "日本", "法国", "越南"],
    "news_agriculture": ["农业", "农村", "扶贫", "村", "水果", "养殖", "猪", "农产品", "三农", "乡村", "滞销"],
    "news_travel": ["旅游", "旅行", "景区", "酒店", "签证", "拒签", "出游", "民宿", "游客"],
    "news_car": ["汽车", "车企", "新车", "新能源车", "suv", "摩托车", "驾驶", "车展", "车"],
    "news_stock": ["股", "a股", "证券", "指数", "券商", "涨停", "收涨", "股市"],
    "news_house": ["房", "房产", "楼市", "买房", "住房", "拆迁", "豪宅", "租房", "限购"],
    "news_game": ["游戏", "电竞", "主播", "绝地求生", "吃鸡", "玩家", "斗鱼", "王者荣耀"],
    "news_entertainment": ["娱乐", "综艺", "明星", "演员", "导演", "电影", "电视剧", "节目"],
    "news_culture": ["文化", "文物", "古诗文", "书画", "艺术", "历史", "人文", "博物馆", "文明"],
    "news_edu": ["教育", "学校", "中考", "高考", "联考", "教师", "学生", "艺考", "课程", "考试"],
    "news_story": ["故事", "人生", "老人", "儿媳", "儿子", "看完", "辛酸", "经历"],
    "news_sports": ["体育", "比赛", "联赛", "球队", "主力", "冠军", "汤尤杯", "国家队", "主教练"],
}


def _read_text_with_fallback(path: str) -> str:
    last_error = None
    for encoding in COMMON_ENCODINGS:
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Failed to decode file with supported encodings: {COMMON_ENCODINGS}. Last error: {last_error}",
    )


@dataclass
class LabelResult:
    label: str
    reason: str
    raw_label: str = ""
    label_was_normalized: bool = False

    def to_output(self, item: Dict) -> Dict:
        output = {
            **item,
            "predicted_label": self.label,
            "reason": self.reason,
        }
        if self.raw_label and self.raw_label != self.label:
            output["raw_predicted_label"] = self.raw_label
            output["label_was_normalized"] = self.label_was_normalized
        return output


def load_items(input_path: str) -> List[Dict]:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    _, ext = os.path.splitext(input_path.lower())
    text = _read_text_with_fallback(input_path)

    if ext == ".jsonl":
        items = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                items.append(json.loads(line))
        return items

    loaded = json.loads(text)
    if isinstance(loaded, list):
        return loaded
    if isinstance(loaded, dict) and "data" in loaded and isinstance(loaded["data"], list):
        return loaded["data"]
    raise ValueError("Unsupported JSON structure.")


def save_items(output_path: str, items: List[Dict]) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def normalize_title(item: Dict) -> str:
    if "title" in item:
        return item["title"]
    if "sentence" in item:
        return item["sentence"]
    raise KeyError("Each input item must contain either 'title' or 'sentence'.")


def normalize_keywords(item: Dict) -> str:
    value = item.get("keywords", "")
    return value if isinstance(value, str) else ""


def infer_keyword_prior(title: str, keywords: str) -> Dict[str, str]:
    text = f"{title} {keywords}".lower()
    scores = {}

    for label, words in HEURISTIC_KEYWORDS.items():
        hits = [word for word in words if word.lower() in text]
        if hits:
            scores[label] = {"score": len(hits), "hits": hits}

    if not scores:
        return {"label": "", "reason": ""}

    ranked = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)
    top_label, top_info = ranked[0]
    second_score = ranked[1][1]["score"] if len(ranked) > 1 else 0

    if top_info["score"] < 2 or top_info["score"] <= second_score:
        return {"label": "", "reason": ""}

    hits_preview = "、".join(top_info["hits"][:4])
    return {
        "label": top_label,
        "reason": f"关键词倾向于 {top_label}，命中词包括：{hits_preview}",
    }


def _http_chat_completion(
    api_key: str,
    base_url: str,
    model: str,
    title: str,
    keywords: str,
    heuristic_hint: Dict[str, str],
    system_prompt: str,
    timeout: int = 180,
    max_retries: int = 2,
) -> Dict:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(title, keywords, heuristic_hint)},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            last_error = RuntimeError(f"HTTP error calling model API: {exc.code} {detail}")
            if attempt < max_retries and exc.code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            raise last_error from exc
        except (URLError, TimeoutError, socket.timeout) as exc:
            last_error = RuntimeError(f"Network error calling model API: {exc}")
            if attempt < max_retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise last_error from exc

    raise last_error if last_error else RuntimeError("Unknown API call failure.")


def normalize_model_label(label: str, valid_labels: List[str]) -> (str, bool):
    if label in valid_labels:
        return label, False
    if label in LABEL_ALIASES and LABEL_ALIASES[label] in valid_labels:
        return LABEL_ALIASES[label], True

    close = get_close_matches(label, valid_labels, n=1, cutoff=0.75)
    if close:
        return close[0], True
    return "news_story", True


def llm_label(
    title: str,
    keywords: str,
    heuristic_hint: Dict[str, str],
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    valid_labels: List[str],
) -> LabelResult:
    response = _http_chat_completion(
        api_key=api_key,
        base_url=base_url,
        model=model,
        title=title,
        keywords=keywords,
        heuristic_hint=heuristic_hint,
        system_prompt=system_prompt,
    )
    content = response["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    raw_label = parsed["label"]
    reason = parsed["reason"]
    normalized_label, was_normalized = normalize_model_label(raw_label, valid_labels)
    return LabelResult(
        label=normalized_label,
        reason=reason,
        raw_label=raw_label,
        label_was_normalized=was_normalized,
    )


def run_labeling(
    input_path: str,
    output_path: str,
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    start: int = 0,
    end: int = 200,
    batch_size: int = 100,
    clear_output: bool = True,
) -> List[Dict]:
    if not api_key or not base_url or not model:
        raise ValueError(
            "LLM labeling requires api_key, base_url, and model. "
            "You can provide them via command-line arguments or environment variables "
            "such as DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL, and DASHSCOPE_MODEL."
        )

    all_items = load_items(input_path)
    total_count = len(all_items)
    start = max(0, start)
    end = total_count if end <= 0 else min(end, total_count)
    if end <= start:
        raise ValueError(f"Invalid range: start={start}, end={end}")

    items = all_items[start:end]
    label_rows = load_tnews_labels()
    valid_labels = [row["label_desc"] for row in label_rows]
    system_prompt = build_system_prompt(label_rows)

    outputs: List[Dict] = []
    if clear_output:
        save_items(output_path, [])

    selected_count = len(items)
    should_stream = selected_count > 200 and batch_size > 0

    for idx, item in enumerate(items, start=1):
        title = normalize_title(item)
        keywords = normalize_keywords(item)
        heuristic_hint = infer_keyword_prior(title, keywords)
        result = llm_label(
            title=title,
            keywords=keywords,
            heuristic_hint=heuristic_hint,
            api_key=api_key,
            base_url=base_url,
            model=model,
            system_prompt=system_prompt,
            valid_labels=valid_labels,
        )
        outputs.append(result.to_output(item))

        if should_stream and idx % batch_size == 0:
            save_items(output_path, outputs)
            processed_end = start + idx
            print(f"Saved batch: items {start + 1}-{processed_end} to {output_path}")

    save_items(output_path, outputs)
    return outputs
