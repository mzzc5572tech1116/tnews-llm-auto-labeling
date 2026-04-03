# TNEWS LLM Auto Labeling

基于公开中文新闻分类数据集 `TNEWS`，使用大模型为新闻标题自动生成类别标签，并完成结果评估与错误分析。

## 项目目标

本项目对应“Python 开发工程师（大模型评测方向）”笔试题，目标是：

- 选择一个公开数据集
- 使用基础模型自动生成标签
- 提供可运行代码
- 对结果进行分析

本项目选择 `TNEWS` 作为公开数据集，使用通义千问 `qwen-plus` 通过 API 进行新闻标题分类。

## 1. 数据集与任务描述

### 数据集

本项目使用公开数据集 `TNEWS`。

数据来源：

- CLUE Benchmark: https://github.com/CLUEbenchmark/CLUE

选择理由：

- `TNEWS` 是公开中文新闻标题分类任务
- 输入为短文本标题，适合大模型直接分类
- 数据集提供标准标签，便于评估模型效果
- 类别数较多，能够体现模型在细粒度分类上的能力

### 输入特征

本项目使用以下字段：

- `sentence`：新闻标题
- `keywords`：辅助关键词

其中：

- `sentence` 是主输入
- `keywords` 作为辅助线索，帮助模型处理边界样本

### 打标目标

目标是预测 `TNEWS` 的 15 个新闻主题标签：

- `news_story`
- `news_culture`
- `news_entertainment`
- `news_sports`
- `news_finance`
- `news_house`
- `news_car`
- `news_edu`
- `news_tech`
- `news_military`
- `news_travel`
- `news_world`
- `news_stock`
- `news_agriculture`
- `news_game`

项目输出字段：

- `predicted_label`

真实标签字段：

- `label_desc`

二者均使用英文标签，便于直接评估。

## 2. 模型与方法

### 使用模型

本项目主要使用：

- `qwen-plus`

调用方式为 API 调用，不做本地推理。

### API 方式

使用 OpenAI 兼容接口：

- `POST /chat/completions`

推荐环境变量配置：

```text
DASHSCOPE_API_KEY=你的密钥
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_MODEL=qwen-plus
```

### Prompt 设计

Prompt 经过多轮迭代，主要包括：

1. 明确给出 15 个候选标签及说明
2. 强制模型只返回一个合法标签
3. 要求输出严格 JSON
4. 加入 few-shot 示例
5. 针对高频混淆类别进行约束
6. 将 `keywords` 作为辅助输入
7. 在边界样本中引入轻量关键词先验

### 方法特点

本项目不是简单把标题直接发送给模型，而是采用了三层设计：

1. 基于标题语义分类
2. 基于关键词辅助判断
3. 基于错误案例持续优化 Prompt

### Prompt / 输入格式设计思路

本项目的输入采用“新闻标题 + 辅助关键词”的形式。其中，`sentence` 作为主输入，承载新闻标题的核心语义；`keywords` 作为辅助输入，用于补充标题中的关键信息，尤其帮助模型处理短标题、歧义标题和边界样本。对于部分标题党、设问句或上下文不足的样本，单独看标题很难准确判断类别，而 `keywords` 往往能更直接地体现数据集的标注倾向，因此将两者联合输入比只输入标题更稳定。

Prompt 设计的第一步，是明确给出全部 15 个候选标签及其含义，并要求模型必须从给定标签集合中选择唯一类别，避免模型自由发挥输出额外标签。第二步，是强制模型返回统一 JSON 格式，只保留 `label` 和 `reason` 两个字段，这样可以保证后处理、结果保存和评估脚本稳定运行。第三步，是加入少量 few-shot 示例，并结合真实错误案例持续优化高频混淆类别的判别规则，例如 `news_world` 与 `news_military`、`news_tech` 与 `news_finance`、`news_agriculture` 与 `news_story` 等。

此外，在边界不清晰的样本上，本项目还引入了轻量关键词先验作为辅助线索：先根据标题和关键词统计更偏向哪个领域，再将这一倾向作为“辅助判断线索”传递给模型，但不直接替代模型判断。这样既保留了大模型的语义理解能力，也在模糊场景下提高了分类稳定性。

## 3. 可运行代码

### 项目结构

```text
D:\python.LLM
├─ data
│  ├─ tnews
│  │  ├─ dev.jsonl
│  │  └─ labels.jsonl
│  ├─ example_input_200.json
│  ├─ example_output_200.json
│  └─ predictions.json
├─ src
│  ├─ __init__.py
│  ├─ evaluate.py
│  ├─ label_config.py
│  ├─ labeler.py
│  └─ prompts.py
├─ evaluate.py
├─ main.py
├─ .gitignore
└─ README.md
```

### 已实现流程

项目已实现完整流程：

1. 读取真实 `TNEWS` 数据
2. 自动兼容常见中文编码
3. 构造 Prompt
4. 调用大模型 API
5. 保存预测结果
6. 统计准确率

### 运行方式

运行预测：

```bash
python main.py
```

运行评估：

```bash
python evaluate.py
```

如果你想评估指定结果文件，可以传：

```bash
python evaluate.py --input data/predictions.json
```

默认情况下，`main.py` 会处理区间 `[0, 200)`，即前 200 条样本。

你也可以自由指定区间：

```bash
python main.py --start 100 --end 300
```

这表示处理第 101 到 300 条样本。

说明：

- `start` 为起始下标，包含该位置
- `end` 为结束下标，不包含该位置
- 每次运行都会先清空输出文件，再写入新区间的结果，方便单独评估该区间准确率
- 如果区间样本数大于 200，程序会按每 100 条先保存一次中间结果并输出进度

### 输出格式

输出为 JSON，每条记录包含：

- `label`
- `label_desc`
- `sentence`
- `keywords`
- `predicted_label`
- `reason`

若模型返回了不属于 `TNEWS` 15 类的标签，还会额外记录：

- `raw_predicted_label`
- `label_was_normalized`

## 4. 结果分析

### 当前实验结果

在前 200 条真实样本上，当前最终版本准确率达到：

- `68%`

这说明：

- 使用真实错误案例反向优化 Prompt 是有效的
- `keywords` 辅助信息对边界样本有帮助
- 关键词先验可以在语义不清晰时提升稳定性

### 主要混淆类别

高频混淆主要出现在：

- `news_tech` vs `news_finance`
- `news_world` vs `news_military`
- `news_agriculture` vs `news_story`
- `news_travel` vs `news_world`
- `news_game` vs `news_entertainment`

### 模型打标结果的规律 / 特征

从实验结果看，模型在语义明确、领域边界清晰的类别上表现较好，例如 `news_entertainment`、`news_sports`、`news_edu` 等；而在语义边界接近、标题具有跨领域特征的类别上更容易出错，尤其是 `news_tech` 与 `news_finance`、`news_world` 与 `news_military`、`news_agriculture` 与 `news_story`、`news_travel` 与 `news_world` 等。

整体来看，模型对“关键词显式、主题明确”的标题判断更稳定，而对短标题、设问句、叙事性标题和标题党风格样本更容易误判。此外，模型的输出不仅依赖标题本身，还会明显受到数据集标注风格影响：有些标题按日常理解可能属于某一类别，但在 `TNEWS` 的标签体系下会被归到另一个更偏数据集口径的类别。

实验中引入 `keywords` 作为辅助输入，并结合真实错误案例持续优化 Prompt 后，模型在边界样本上的稳定性有所提升，说明打标结果的规律并非完全随机，而是可以通过输入格式设计和提示词优化逐步改善的。

### 原因分析

这些错误通常来自：

1. 标题本身跨多个语义领域
2. 数据集标注风格与日常直觉不完全一致
3. 某些标题非常短或偏标题党
4. 同一标题从常识上看可能属于多个类别，但数据集只接受一个标准标签

### 典型错误案例

1. `news_military` 被预测为 `news_world`

示例：

> 以色列空袭之后，又一国大军进入叙利亚，俄战机起飞应敌

原因：

- 同时包含国际关系和军事冲突
- 模型容易被国家和国际背景带偏

2. `news_tech` 被预测为 `news_finance`

示例：

> 查理芒格谈人工智能：炒作过多，还不能大规模取代人类

原因：

- 标题中含人物评论与宏观判断
- 模型容易误判为商业/财经观点

3. `news_agriculture` 被预测为 `news_story`

示例：

> 60岁农村大叔为挣百十元钱工地干的这活，看完眼睛湿润

原因：

- 标题表面呈现人物叙事
- 但数据集更偏向农村/三农标签体系

### Prompt 优化过程

本项目依次尝试了：

1. 基础 zero-shot Prompt
2. 增加类别解释
3. 增加 few-shot 示例
4. 用真实错例反向优化 Prompt
5. 引入 `keywords`
6. 引入关键词先验作为边界辅助

结论：

- 基于真实错误案例优化 Prompt 有明显帮助
- 并不是所有 few-shot 都会提分
- 更强模型不一定更适合当前场景，响应速度和成本也需要考虑

## 5. 当前完成度

按照题目要求，本项目已完成：

- 数据集与任务描述
- 模型与方法
- 可运行代码
- 结果分析

当前版本已经具备提交条件。

## 6. 提交内容

本项目建议提交：

- Python 工程代码
- README 设计文档
- 基于真实数据集前 200 条导出的示例输入输出 JSON
- 公开数据集来源说明

## 8. 示例输入输出

为了避免使用手工构造的演示样例，当前项目使用真实 `TNEWS` 数据集前 200 条样本作为示例案例：

- 示例输入：[example_input_200.json](D:\python.LLM\data\example_input_200.json)
- 示例输出：[example_output_200.json](D:\python.LLM\data\example_output_200.json)

其中：

- `example_input_200.json` 来自真实 `TNEWS` 数据
- `example_output_200.json` 是模型在这 200 条样本上的预测结果

## 7. 面试/答辩简述

可以这样概括本项目：

> 我选择了公开中文新闻分类数据集 TNEWS，使用通义千问 API 对新闻标题进行 15 类自动打标。项目实现了真实数据读取、编码兼容、Prompt 设计、批量预测、结果保存和准确率评估的完整流程。实验中我结合错误案例不断优化 Prompt，并引入关键词辅助判断，最终在前 200 条真实样本上取得了 68% 的准确率。
