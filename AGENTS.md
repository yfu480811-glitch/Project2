# AGENTS.md

## 项目目标
`agent_nlu` 是一个可运行、可测试、可扩展的 Python 脚手架，用于多轮对话 NLU（意图识别 + 槽位抽取），并支持：
- 槽位继承（Dialogue State Tracking）
- 基于意图的工具调用（function calling）
- 为后续蒸馏、量化、时延对比、端到端评测预留扩展位

当前阶段强调：**本地离线可运行（CPU-only）**、**最小可用接口**、**工程规范齐全**。

## 目录结构
```text
.
├── AGENTS.md
├── Makefile
├── README.md
├── requirements.txt
├── src/
│   └── agent_nlu/
│       ├── __init__.py
│       ├── config.py
│       ├── demo_cli.py
│       ├── schema.py
│       └── service.py
└── tests/
    └── test_smoke.py
```

## 代码规范
- Python 版本：`>=3.10`
- 使用 `src/` 布局
- 必须提供类型标注（type hints）
- 使用 `pytest` 编写并维护测试
- 代码风格与静态检查：`ruff` + `black` + `mypy`
- 禁止依赖外部在线 API（使用本地 stub）

## 常用命令
- 安装依赖：`make install`
- 代码检查：`make lint`
- 运行测试：`make test`
- 运行 CLI Demo：`make run-cli`
- 运行 FastAPI：`make run-api`

## 开发约定
- 新增模块时优先放在 `src/agent_nlu/` 下，并保持单一职责
- 新增功能必须补充测试（至少 smoke test）
- 对外数据结构优先使用 `pydantic` 模型定义于 `schema.py`
- 配置项统一收敛在 `config.py`（后续可扩展 NLU backend、模型路径等）
