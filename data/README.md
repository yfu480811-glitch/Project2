# Synthetic Data for `agent_nlu`

## 1) 意图与槽位定义
- `get_weather`: `city`(required), `date`(optional)
- `set_alarm`: `time`(required), `date`(optional), `label`(optional)
- `play_music`: `song`(optional), `artist`(optional)
- `control_device`: `device`(required), `room`(optional), `action`(required), `value`(optional)
- `unknown`: 无固定槽位

## 2) 输出文件
运行生成脚本后，会在目标目录产出：
- `single_train.jsonl`
- `single_dev.jsonl`
- `single_test.jsonl`
- `dialogue_test.jsonl`

## 3) `single_*.jsonl` 字段说明
每行一个样本，字段如下：
- `text`: 原始用户文本
- `tokens`: 可复现分词结果（当前为逐字切分，忽略空白）
- `intent`: 意图标签
- `slots`: 槽位字典
- `bio_tags`: BIO 序列，长度与 `tokens` 一致

示例：
```json
{
  "text": "明天帮我设个07:30的闹钟",
  "tokens": ["明", "天", "帮", "我", "设", "个", "0", "7", ":", "3", "0", "的", "闹", "钟"],
  "intent": "set_alarm",
  "slots": {"date": "明天", "time": "07:30"},
  "bio_tags": ["B-date", "I-date", "O", "O", "O", "O", "B-time", "I-time", "I-time", "I-time", "I-time", "O", "O", "O"]
}
```

## 4) `dialogue_test.jsonl` 字段说明
每行一个多轮对话样本：
- `conversation_id`: 对话 ID
- `turns`: 对话轮次（user/assistant）
  - user turn 包含：`gold_intent`, `gold_slots`
- `final_tool_call`: 最终应执行的工具调用目标
  - `intent`
  - `slots`

## 5) BIO 标注规则
- 标签集合：`B-<slot>`、`I-<slot>`、`O`
- 按 `tokens` 上的字符跨度打标
- 对于槽值在文本中首次出现的位置进行标注
- 若槽位未出现在文本中，则不打该槽位标签（对应位置保持 `O`）

## 6) 生成命令
```bash
python scripts/generate_data.py --seed 42 --n_single 300 --n_dialogue 80 --out_dir data
```

参数：
- `--seed`: 随机种子（保证可复现）
- `--n_single`: single 样本总数
- `--n_dialogue`: dialogue 样本总数
- `--out_dir`: 输出目录
