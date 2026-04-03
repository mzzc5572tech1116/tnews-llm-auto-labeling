from typing import Dict, List


FEW_SHOT_EXAMPLES = [
    {
        "title": "以色列空袭多个军事目标，中东局势持续升级",
        "keywords": "以色列,空袭,军事目标,中东局势",
        "label": "news_military",
        "reason": "核心是军事打击与防务冲突",
    },
    {
        "title": "多国就地区安全局势举行紧急外交会谈",
        "keywords": "多国,外交会谈,地区安全",
        "label": "news_world",
        "reason": "核心是国际外交与全球局势",
    },
    {
        "title": "A股三大指数集体收涨，券商板块午后拉升",
        "keywords": "A股,指数,券商,板块",
        "label": "news_stock",
        "reason": "核心是股市行情与证券交易",
    },
    {
        "title": "猪价低迷叠加饲料成本上涨，养殖户持续承压",
        "keywords": "猪价,饲料,养殖户,养殖业",
        "label": "news_agriculture",
        "reason": "核心是养殖业与农业产业",
    },
    {
        "title": "程水泉调研浏阳市张坊镇富溪村精准扶贫工作",
        "keywords": "扶贫,浏阳市,富溪村,农村",
        "label": "news_agriculture",
        "reason": "扶贫与农村治理归农业类",
    },
    {
        "title": "网售滞销水果悲情牌套路：“滞销大爷”被滥用",
        "keywords": "水果,滞销,农产品,网售",
        "label": "news_agriculture",
        "reason": "农产品销售仍归农业类",
    },
    {
        "title": "车企发布新款纯电SUV，续航和智能座舱同步升级",
        "keywords": "车企,纯电SUV,续航,智能座舱",
        "label": "news_car",
        "reason": "核心是汽车产品与车企动态",
    },
    {
        "title": "芯片设计软件国产替代加速，AI算力需求持续增长",
        "keywords": "芯片,软件,国产替代,AI算力",
        "label": "news_tech",
        "reason": "核心是芯片软件与科技创新",
    },
    {
        "title": "智美东方完成千万级人民币融资，打造医美SaaS平台",
        "keywords": "融资,SaaS,平台,医美",
        "label": "news_tech",
        "reason": "平台与SaaS仍按科技类",
    },
    {
        "title": "查理芒格谈人工智能：炒作过多，还不能大规模取代人类",
        "keywords": "人工智能,技术,查理芒格",
        "label": "news_tech",
        "reason": "讨论AI技术本身归科技类",
    },
    {
        "title": "老人为替亡妻完成心愿，十年坚持义务植树",
        "keywords": "老人,亡妻,心愿,植树",
        "label": "news_story",
        "reason": "核心是人物经历与故事叙事",
    },
    {
        "title": "三星堆文物特展开幕，再现古蜀文明魅力",
        "keywords": "三星堆,文物,特展,古蜀文明",
        "label": "news_culture",
        "reason": "核心是文物展览与历史文化",
    },
    {
        "title": "世界上有哪些特别有趣的地图？",
        "keywords": "世界,地图,地理,全球",
        "label": "news_world",
        "reason": "带世界视角的全球话题",
    },
    {
        "title": "法国拒签再签是否可以提升过签率？",
        "keywords": "法国,拒签,签证,出国",
        "label": "news_travel",
        "reason": "签证与出行服务归旅游类",
    },
    {
        "title": "最惨绝地求生美女主播竟是斗鱼六姐之一",
        "keywords": "绝地求生,主播,斗鱼,吃鸡",
        "label": "news_game",
        "reason": "游戏主播与吃鸡归游戏类",
    },
    {
        "title": "为什么美国国内反俄很严重？",
        "keywords": "美国,反俄,国际关系,开战",
        "label": "news_military",
        "reason": "国家冲突与战争立场偏军事",
    },
    {
        "title": "孩子书画考级有何作用？",
        "keywords": "书画,考级,艺术,孩子",
        "label": "news_culture",
        "reason": "书画考级按文化艺术归类",
    },
    {
        "title": "世界五百强当中，有几个公司是中国的？",
        "keywords": "世界五百强,公司,中国,企业",
        "label": "news_finance",
        "reason": "企业排名与商业经济归财经",
    },
    {
        "title": "苹果召回MacBook Pro，配置曝光引发关注",
        "keywords": "苹果,MacBook Pro,配置,召回",
        "label": "news_finance",
        "reason": "商业快讯类在该数据集常归财经",
    },
]


def build_system_prompt(labels: List[Dict[str, str]]) -> str:
    label_lines = []
    for row in labels:
        label_lines.append(f"- {row['label_desc']}: {row['label_name_cn']}，包含{row['hint']}")
    joined_labels = "\n".join(label_lines)

    example_blocks = []
    for example in FEW_SHOT_EXAMPLES:
        example_blocks.append(
            f"""示例标题：{example['title']}
示例关键词：{example['keywords']}
示例输出：
{{
  "label": "{example['label']}",
  "reason": "{example['reason']}"
}}"""
        )
    examples_text = "\n\n".join(example_blocks)

    return f"""你是一个严谨的中文新闻标题分类助手，任务是对单条新闻标题进行单标签分类。

你需要根据标题语义，从给定标签集合中选择最合适的唯一标签，并返回严格 JSON。

标签集合：
{joined_labels}

分类原则：
1. 优先依据标题的核心主题，而不是个别词语表面匹配。
2. 如果标题同时涉及多个主题，选择最主要、最直接的新闻归属。
3. 对产业报道进行细分：
   - 公司经营、行业变化、消费、经济现象、企业排名、商业快讯更偏 `news_finance`
   - 汽车产品、车企、新能源车、车型、驾驶体验更偏 `news_car`
   - 芯片、AI、互联网、软件、平台、SaaS、手机、数码产品更偏 `news_tech`
   - 股票涨跌、证券市场、投资交易更偏 `news_stock`
   - 房价、楼市、买房、住房政策更偏 `news_house`
   - 种植、养殖、农产品、农业生产、农村、扶贫、乡镇治理、三农话题更偏 `news_agriculture`
4. 对泛资讯进行细分：
   - 国际局势、外交、海外事件，以及“世界上/全球/海洋/地球”等世界视角知识话题优先 `news_world`
   - 武器、演习、战争、空袭、开战、军队、军事部署优先 `news_military`
   - 景区、出游、旅行体验、酒店住宿、旅游发展、文旅服务、签证、拒签优先 `news_travel`
   - 电竞、手游、端游、玩家生态、游戏主播、吃鸡、王者荣耀等优先 `news_game`
   - 影视、综艺、明星、导演、演员优先 `news_entertainment`
5. `news_story` 仅用于明显偏人物经历、情节讲述、故事叙事、社会见闻的标题。
   如果标题涉及农村、扶贫、产业、平台、硬件、国际或具体行业，不要轻易归到 `news_story`。
6. `news_culture` 用于文化艺术、传统文化、历史人文、展览演出、文学作品、书画考级、古诗文赏析等内容。
7. `news_edu` 只用于学校、招生、课程、教师、学生、校园等教育主题；如果是书画、古诗文、艺术考级，更偏 `news_culture`。
8. 如果标题很短或存在歧义，优先参考关键词字段；关键词通常比标题更能体现数据集标注倾向。
9. 某些标题在常识上可能属于多个类别，但你必须尽量贴近当前标签体系，而不是贴近现实新闻编辑习惯。
10. 如果标题提到具体国家但重点是战争、空袭、开战、军备，不要归 `news_world`，应优先考虑 `news_military`。
11. 如果标题提到企业、融资、平台、产品，要看核心落点：
   - 落在技术/平台/产品能力，多归 `news_tech`
   - 落在商业表现/经济现象，多归 `news_finance`
12. 如果标题和关键词都非常抽象，优先结合关键词字段进行保守判断。
13. 如果标题中出现“农村、扶贫、村、农产品、水果、猪、养殖”等，即便叙事性很强，也优先检查是否应归 `news_agriculture`，不要轻易归 `news_story`。
14. 如果标题出现“人工智能、平台、SaaS、手机、MacBook、配置、召回”等，在该数据集里有时会标到 `news_finance` 或 `news_tech`；此时优先看关键词和数据集风格，而不是常识。
15. 如果标题涉及签证、拒签、出行便利、酒店、景区，不要因为出现国家名就归 `news_world`，优先考虑 `news_travel`。

下面是一些分类示例，请学习它们的判断方式：
{examples_text}

请严格返回 JSON 对象，格式如下：
{{
  "label": "news_tech",
  "reason": "一句简短中文理由"
}}

要求：
1. 只能返回一个标签；
2. 不要输出 markdown；
3. 不要输出多余解释；
4. label 字段必须来自给定标签集合；
5. reason 控制在 10 到 30 个中文字符，简洁说明判断依据。
"""


def build_user_prompt(title: str, keywords: str = "", heuristic_hint: Dict[str, str] = None) -> str:
    keywords_text = keywords.strip() if keywords else ""
    hint_text = ""
    if heuristic_hint and heuristic_hint.get("label"):
        hint_text = (
            f"\n辅助判断线索：{heuristic_hint['reason']}。"
            f"\n如果标题语义边界不清楚，可以优先参考这一线索；"
            f"如果标题语义非常明确，则以标题核心主题为准。"
        )
    if keywords_text:
        return f"""请判断下面这条新闻标题的唯一类别。

新闻标题：{title}
辅助关键词：{keywords_text}
{hint_text}
"""

    return f"""请判断下面这条新闻标题的唯一类别。

新闻标题：{title}
{hint_text}
"""
