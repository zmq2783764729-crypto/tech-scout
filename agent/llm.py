import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel


# 读取项目根目录的 .env 配置
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class LLMClient:
    """多个 Agent 共用的模型调用入口。"""

    async def generate(
        self,
        *,
        system: str,
        user: str,
        response_type: type[BaseModel],
    ) -> BaseModel:
        """
        system：Agent 的角色说明。
        user：用户问题或当前任务。
        response_type：希望返回的数据结构，例如 ResearchPlan。
        """

        # 1. 获取结果的数据结构，转换成模型能阅读的 JSON 格式说明
        result_schema = response_type.model_json_schema()

        schema_text = json.dumps(
            result_schema,
            ensure_ascii=False,
            indent=2,
        )

        # 2. 在角色说明后，补充输出格式要求
        full_system_prompt = (
            f"{system}\n\n"
            "请只返回一个 JSON 对象，不要添加解释或 Markdown 代码块。\n"
            "返回的 JSON 对象需要符合以下 JSON Schema：\n"
            f"{schema_text}"
        )

        messages = [
            {"role": "system", "content": full_system_prompt},
            {"role": "user", "content": user},
        ]

        # 3. 使用现成 SDK 调用你配置的 DeepSeek 模型
        async with AsyncOpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ["LLM_BASE_URL"],
            timeout=60.0,
        ) as client:
            model_response = await client.chat.completions.create(
                model=os.environ["LLM_MODEL"],
                messages=messages,
                response_format={"type": "json_object"},
                reasoning_effort="none",  # 使用非思考模式
                temperature=0.2,
                max_tokens=4096,
            )

        # 4. 检查模型是否正常完成输出
        choice = model_response.choices[0]

        if choice.finish_reason != "stop":
            raise RuntimeError(
                f"模型输出没有正常完成，结束原因：{choice.finish_reason}"
            )

        json_text = choice.message.content

        if json_text is None or not json_text.strip():
            raise RuntimeError("模型返回的内容为空")

        # 5. 校验 JSON 的字段和类型，转换成项目中的数据对象
        result = response_type.model_validate_json(json_text)

        return result


# 直接运行这个模块时，调用一次模型验证结果
if __name__ == "__main__":
    from agent.planner.prompts import SYSTEM_PROMPT
    from agent.schemas import ResearchPlan

    async def main():
        llm = LLMClient()

        research_plan = await llm.generate(
            system=SYSTEM_PROMPT,
            user="研究 FastAPI 和 Django 在个人后端项目中的选型。",
            response_type=ResearchPlan,
        )

        # 将结果对象转换成排版清晰的 JSON，方便查看
        print(research_plan.model_dump_json(indent=2))

    asyncio.run(main())