"""LLM API 接口，支持 GLM-5.1 和其他 OpenAI 兼容 API。

基于 ScholarGym 官方 api.py，简化并适配本地测评环境。
"""

import os
import logging
from typing import Dict, Union, Tuple, Any

from openai import OpenAI

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Provider 配置
# ---------------------------------------------------------------------------
PROVIDER_CONFIG = {
    "glm": {
        "api_key": os.getenv("ZHIPU_API_KEY", ""),
        "base_url": os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    },
    "gpt": {
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    },
    "deepseek": {
        "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    },
    "qwen": {
        "api_key": os.getenv("DASHSCOPE_API_KEY", ""),
        "base_url": os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    },
}


def _resolve_provider(model_name: str) -> Dict[str, str]:
    """根据模型名解析 API provider 配置。

    参数:
        model_name: 模型名，如 glm-5.1, gpt-5.2, deepseek-v3
    返回:
        包含 api_key 和 base_url 的字典
    """
    model_lower = model_name.lower()
    for prefix, cfg in PROVIDER_CONFIG.items():
        if model_lower.startswith(prefix):
            if not cfg["api_key"]:
                raise ValueError(f"未配置 {prefix.upper()} API key，请设置环境变量")
            return cfg
    
    # Fallback to GLM
    logger.warning(f"未匹配到模型 '{model_name}' 的 provider，使用 GLM 配置")
    return PROVIDER_CONFIG["glm"]


def call_llm(
    prompt: str,
    model: str,
    gen_params: Dict[str, Any],
    enable_thinking: bool = False,
) -> Union[str, Tuple[str, str]]:
    """调用 LLM API。

    参数:
        prompt: 用户 prompt
        model: 模型名
        gen_params: 生成参数（max_tokens, temperature, top_p）
        enable_thinking: 是否返回 reasoning content（如果模型支持）
    返回:
        str 或 (reasoning, content) 元组
    """
    provider = _resolve_provider(model)
    client = OpenAI(api_key=provider["api_key"], base_url=provider["base_url"])

    messages = [{"role": "user", "content": prompt}]

    kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": gen_params.get("max_tokens", 8192),
        "temperature": gen_params.get("temperature", 0),
        "top_p": gen_params.get("top_p", 1),
        "stream": False,
    }

    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        raise

    choice = response.choices[0]
    content = choice.message.content or ""

    if enable_thinking:
        reasoning = getattr(choice.message, "reasoning_content", None)
        if reasoning:
            return reasoning, content

    return content


def test_api_connection(model: str = "glm-5.1") -> bool:
    """测试 API 连接。

    参数:
        model: 要测试的模型名
    返回:
        连接是否成功
    """
    try:
        result = call_llm(
            prompt="Hello, respond with 'OK' only.",
            model=model,
            gen_params={"max_tokens": 10, "temperature": 0}
        )
        logger.info(f"API 连接测试成功: {result[:50]}")
        return True
    except Exception as e:
        logger.error(f"API 连接测试失败: {e}")
        return False
