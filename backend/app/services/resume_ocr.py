import os
import base64
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from app.services.siliconflow_client import SiliconFlowClient, extract_json_object


def extract_text_and_images_from_pdf_bytes(pdf_bytes: bytes) -> Tuple[str, List[str]]:
    """
    从 PDF 中抽取文本，并同时将 PDF 页面渲染为高清图片 (Base64)。
    专门适配 Qwen3-VL 这种多模态视觉大模型。
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text_parts: List[str] = []
    base64_images: List[str] = []

    # 限制最多处理前 3 页，防止简历过长导致大模型 OOM 或 Token 溢出
    max_pages = min(3, len(doc))

    for i in range(max_pages):
        page = doc[i]
        # 1. 抽取纯文本 (兜底备用，展示给前端)
        text_parts.append(page.get_text("text") or "")

        # 2. 渲染为图片 (给 Qwen-VL 视觉模型看)
        # 使用 fitz.Matrix 放大2倍提高渲染清晰度，这对大模型 OCR 识别率极其关键
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_bytes = pix.tobytes("jpeg")
        b64_str = base64.b64encode(img_bytes).decode("utf-8")
        base64_images.append(b64_str)

    text = "\n".join(text_parts).strip()
    return text, base64_images


def truncate_for_llm(text: str, max_chars: int = 12000) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.7)]
    tail = text[-int(max_chars * 0.3) :]
    return head + "\n...\n" + tail


def llm_extract_sections(client: SiliconFlowClient, resume_text: str, base64_images: List[str]) -> Any:
    """
    使用硅基流动的 Qwen-VL 进行真正的多模态抽取。
    """
    truncated = truncate_for_llm(resume_text)

    system = (
        "你是资深招聘官与简历解析专家。"
        "你的任务是从简历中识别出主要模块，并返回结构化的 JSON 数据。"
        "请严格只输出 JSON，不要附加任何额外的文字解释或 markdown 标记。"
    )

    user_prompt = f"""
请仔细阅读上面提供的简历图片，并结合以下文本参考，识别并抽取各个模块内容：
1) 基本信息（姓名/联系方式/求职意向/教育背景概览）
2) 教育背景
3) 实习经历（含项目型实习）
4) 项目经历（含个人/团队项目）
5) 技能栈/技术能力
6) 证书/获奖（如有）
7) 自我评价/其他（如有）

输出 JSON，格式必须如下：
{{
  "sections": [
    {{
      "name": "模块名称（中文，尽量用上面给的类别）",
      "content": "该模块对应的原文内容摘录/摘要"
    }}
  ],
  "notes": "简短说明：如有识别不清晰的文字请注明"
}}

附录文本参考信息如下：
```text
{truncated}
```
"""

    # 核心修改：构建符合 API 规范的 Multimodal（多模态）消息体
    user_content = []

    # 将图片组装进请求列表（Qwen3-VL 极其依赖此格式才能正常工作）
    for b64 in base64_images:
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64}"
            }
        })

    # 拼接文字 prompt
    user_content.append({
        "type": "text",
        "text": user_prompt
    })

    # 发起请求
    content = client.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content}, # 这里的 content 变成了组合数组
        ],
        temperature=0.2,
        max_tokens=2048,
    )

    parsed = extract_json_object(content)
    if isinstance(parsed, dict) and isinstance(parsed.get("sections"), list):
        return parsed["sections"]
    return parsed