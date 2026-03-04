# agent_nlu

多轮对话 NLU 项目（Intent + Slots + DST + Function Calling），支持：
- 规则 baseline（regex）
- Student 模型推理（HF 或本地 lightweight artifacts）
- Teacher 伪标注（可选）
- 单轮/多轮评测、延迟基准、可选动态量化

## 架构图（文本版）

```text
User Text
  -> NLU Backend (regex | student)
  -> Dialogue State Tracking (slot inheritance)
  -> Policy (missing-slot ask / call tool)
  -> Tool Registry (validate + execute)
  -> Response Renderer
  -> Assistant Reply

Data Pipeline:
  generate_data -> teacher_label(optional) -> train_intent/train_slots
  -> eval_single + eval_dialogue + bench_latency
```

## 5 分钟复现（CPU，Teacher 可缺省）

```bash
# 1) 生成数据
python scripts/generate_data.py --seed 42 --n_single 600 --n_dialogue 80 --out_dir data

# 2) Teacher 伪标注（无 TEACHER_MODEL_PATH 时自动回退到 gold）
python scripts/teacher_label.py --in data/single_train.jsonl --out data/single_train_teacher.jsonl

# 3) 训练 student（默认小规模可跑）
python scripts/train_intent.py --train data/single_train.jsonl --dev data/single_dev.jsonl --out artifacts/student_intent --epochs 1 --label_source gold
python scripts/train_slots.py --train data/single_train.jsonl --dev data/single_dev.jsonl --out artifacts/student_slots --epochs 1 --label_source gold

# 4) 评测
python scripts/eval_single.py --data data/single_test.jsonl --backend student
python scripts/eval_dialogue.py --data data/dialogue_test.jsonl --backend student

# 5) 延迟对比
python scripts/bench_latency.py --backend regex,student --n 50
```

## 关键脚本
- `scripts/teacher_label.py`: Teacher 伪标注（可选）
- `scripts/train_intent.py`: Intent 训练（Trainer + fallback）
- `scripts/train_slots.py`: Slot BIO 训练（Trainer + fallback）
- `scripts/eval_single.py`: intent acc + slot span micro-F1
- `scripts/eval_dialogue.py`: tool_call_success_rate + avg_turns_to_success
- `scripts/bench_latency.py`: backend 时延表格
- `scripts/quantize.py`: intent 模型动态量化（可选）

## 实验表格模板

### 1) NLU 单轮指标
| backend | intent acc | slot span F1 |
|---|---:|---:|
| regex | TBD | TBD |
| student (gold train) | TBD | TBD |
| student (teacher distill) | TBD | TBD |

### 2) 多轮对话成功率
| backend | tool_call_success_rate | avg_turns_to_success |
|---|---:|---:|
| regex | TBD | TBD |
| student | TBD | TBD |

### 3) 延迟对比
| backend | avg_ms | p50_ms | p95_ms |
|---|---:|---:|---:|
| regex | TBD | TBD | TBD |
| student | TBD | TBD | TBD |
| teacher (optional) | TBD | TBD | TBD |

## 结论模板
- Student 在 intent/slot 指标上通常优于 regex。
- 蒸馏（teacher->student）在可用 teacher 时可进一步提升复杂表达上的鲁棒性。
- Regex 延迟最低，Student 在可接受时延下提供更高准确率。

## API 示例

```bash
make run-api

curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"conversation_id":"demo-1","text":"帮我设个闹钟"}'

curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"conversation_id":"demo-1","text":"明天早上7点半"}'

curl -X POST http://127.0.0.1:8000/reset \
  -H 'Content-Type: application/json' \
  -d '{"conversation_id":"demo-1"}'
```
