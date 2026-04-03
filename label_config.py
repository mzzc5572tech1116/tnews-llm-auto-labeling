import json
import os
from typing import Dict, List


DEFAULT_LABEL_FILE = os.path.join("data", "tnews", "labels.jsonl")
COMMON_ENCODINGS = ["utf-8", "utf-8-sig", "gb18030", "gbk"]

LABEL_CN_MAP = {
    "news_story": "故事",
    "news_culture": "文化",
    "news_entertainment": "娱乐",
    "news_sports": "体育",
    "news_finance": "财经",
    "news_house": "房产",
    "news_car": "汽车",
    "news_edu": "教育",
    "news_tech": "科技",
    "news_military": "军事",
    "news_travel": "旅游",
    "news_world": "国际",
    "news_stock": "股票",
    "news_agriculture": "农业",
    "news_game": "游戏",
}

LABEL_HINTS = {
    "news_story": "故事、人物经历、情节叙事、社会见闻",
    "news_culture": "文化、艺术、传统、展览、历史人文",
    "news_entertainment": "电影、电视剧、综艺、明星、导演、演员、音乐",
    "news_sports": "比赛、联赛、球队、球员、教练、世界杯、奥运会",
    "news_finance": "金融、经济、商业、产业、消费、公司经营",
    "news_house": "房地产、楼市、住房、房价、买房、土地",
    "news_car": "汽车、车企、新能源车、驾车、车型、销量",
    "news_edu": "学校、考试、招生、教师、学生、课程、教学",
    "news_tech": "人工智能、芯片、互联网、软件、数码、科研",
    "news_military": "军队、武器、演习、战争、防务、国防",
    "news_travel": "旅游、景区、酒店、出行、旅行体验",
    "news_world": "国际新闻、海外局势、外交、全球事件",
    "news_stock": "股市、大盘、A股、港股、证券、投资交易",
    "news_agriculture": "农业、种植、养殖、农产品、乡村振兴",
    "news_game": "游戏、电竞、玩家、手游、主机游戏",
}


def _read_text_with_fallback(path: str) -> str:
    last_error = None
    for encoding in COMMON_ENCODINGS:
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Failed to decode file with supported encodings: {COMMON_ENCODINGS}. Last error: {last_error}",
    )


def load_tnews_labels(label_file: str = DEFAULT_LABEL_FILE) -> List[Dict[str, str]]:
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"Label file not found: {label_file}")

    labels: List[Dict[str, str]] = []
    text = _read_text_with_fallback(label_file)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        label_desc = row["label_desc"]
        labels.append(
            {
                "label_id": row["label"],
                "label_desc": label_desc,
                "label_name_cn": LABEL_CN_MAP.get(label_desc, label_desc),
                "hint": LABEL_HINTS.get(label_desc, ""),
            }
        )
    return labels


def build_label_desc_to_cn(labels: List[Dict[str, str]]) -> Dict[str, str]:
    return {row["label_desc"]: row["label_name_cn"] for row in labels}
