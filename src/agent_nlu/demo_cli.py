"""Interactive CLI for multi-turn dialogue with function calling."""

from __future__ import annotations

import uuid

from .dialogue.manager import DialogueManager


def run_cli() -> None:
    """Run interactive multi-turn chat."""
    manager = DialogueManager.from_settings()
    default_cid = f"conv-{uuid.uuid4().hex[:8]}"

    print("agent_nlu CLI 已启动。输入 /exit 退出，/reset 重置当前会话。")
    picked = input(f"conversation_id (默认 {default_cid})> ").strip()
    conversation_id = picked or default_cid

    while True:
        user_text = input(f"[{conversation_id}] user> ").strip()
        if user_text in {"/exit", "/quit", "q"}:
            print("assistant> bye")
            break
        if user_text.startswith("/reset"):
            parts = user_text.split(maxsplit=1)
            target = parts[1].strip() if len(parts) > 1 else conversation_id
            manager.reset(target)
            if target == conversation_id:
                print(f"assistant> 已重置会话 {target}")
            else:
                print(f"assistant> 已重置会话 {target}（当前仍是 {conversation_id}）")
            continue
        if user_text.startswith("/cid"):
            parts = user_text.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip():
                conversation_id = parts[1].strip()
                print(f"assistant> 已切换到会话 {conversation_id}")
            else:
                print("assistant> 用法: /cid <conversation_id>")
            continue

        reply, _tool = manager.handle(conversation_id, user_text)
        print(f"assistant> {reply}")


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
