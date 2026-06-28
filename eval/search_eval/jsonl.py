"""JSONL 读写工具。

本文件只负责稳定地读写 UTF-8 JSONL，避免评估数据里中文、标题符号或
作者名被错误编码。写出时关闭 ASCII 转义，保证文档中不会出现乱码替代符。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 文件。

    参数:
        path: JSONL 文件路径。
    返回值:
        每行 JSON 对象组成的列表。
    """

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 不是 JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    """写出 JSONL 文件。

    参数:
        path: 输出路径。
        rows: 可序列化对象；dataclass 会自动转为字典。
    返回值:
        None。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            serializable = asdict(row) if is_dataclass(row) else row
            file.write(json.dumps(serializable, ensure_ascii=False, sort_keys=True))
            file.write("\n")


def read_json(path: Path) -> Any:
    """读取 UTF-8 JSON 文件。

    参数:
        path: JSON 文件路径。
    返回值:
        解析后的 JSON 值。
    """

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, value: Any) -> None:
    """写出 UTF-8 JSON 文件。

    参数:
        path: 输出路径。
        value: 可 JSON 序列化的值。
    返回值:
        None。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")
