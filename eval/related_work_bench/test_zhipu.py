from openai import OpenAI
import config

client = OpenAI(
    base_url="https://open.bigmodel.cn/api/paas/v4",
    api_key="162eaa4e6f7244d8b936d2e98a440e49.EG5vpeNYDuvqV6Vj"
)

try:
    response = client.chat.completions.create(
        model="glm-4-plus", # 智谱目前最强模型通常是 glm-4-plus, glm-5.1 可能还未正式对外暴露或者名字不同
        messages=[
            {"role": "user", "content": "你好，请确认你的模型名称。"}
        ]
    )
    print(response.choices[0].message.content)
except Exception as e:
    print(e)
