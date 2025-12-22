"""Long document writer (refactored linear pipeline).

Simplified sequential stages:
	1. Planner -> generate outline.json via save_outline_tool (OUTLINE_DONE)
	2. Style   -> generate style_guide.md (STYLE_DONE)
	3. Writer loop -> allocate_next_section_tool until all written; each section saved (SECTION_DONE)
	4. Compile -> compile_docx_tool -> output.docx (TERMINATE token kept for compatibility)

Shared state: ./manuscript/ (outline.json, progress.json, sections/*.md, style_guide.md, synopsis.json)
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import threading
from typing import Any, Dict, List

# 结构化输出模型
from pydantic import BaseModel, Field

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from docx import Document
from insert_head_paragraph_list_with_style import insert_head, insert_paragraph
from write_single_document import approximate_token_count, compute_writer_max_tokens, write_single_section,_extract_json_from_text

SINGLE_WRITE_MAX_WORDS = 1000

class BasicOutlineModel(BaseModel):
	"""基础大纲模型，只包含标题、语言和总字数"""
	title: str = Field(..., description="文档标题")
	lang: str = Field(..., description="语言，如 zh / en")
	words: int = Field(..., description="总字数要求")

class OutlineSection(BaseModel):  
	title: str = Field(..., description="章节标题")
	brief: str = Field(..., description="章节简要说明")
	target_words: int = Field(..., description="建议字数")

class OutlineModel(BaseModel):  
	title: str = Field(..., description="文档标题")
	lang: str = Field(..., description="语言，如 zh / en")
	sections: List[OutlineSection] = Field(..., description="章节列表")

class StyleGuideModel(BaseModel):
	"""风格指南结构化输出模型"""
	tone: str = Field(..., description="整体语气描述")
	audience: str = Field(..., description="目标读者")
	formatting: str = Field(..., description="格式与版式要求")
	terminology: List[str] = Field(..., description="核心术语列表")
	style_rules: List[str] = Field(..., description="具体写作规则条目，建议5-12条")

class FullDocumentModel(BaseModel):
	"""整文档写作结构化输出模型"""
	title: str = Field(..., description="文档标题")
	content: str = Field(..., description="文档正文内容")
	approx_words: int = Field(..., description="实际字数统计")




# Import the convert_markdown_to_docx function from document_format_transfer_mcp
# from document_format_transfer_mcp import convert_markdown_to_docx_without_upload


BASE_DIR = "manuscript"
SECTIONS_DIR = os.path.join(BASE_DIR, "sections")
PROGRESS_PATH = os.path.join(BASE_DIR, "progress.json")
OUTLINE_PATH = os.path.join(BASE_DIR, "outline.json")
STYLE_PATH = os.path.join(BASE_DIR, "style_guide.md")
SYNOPSIS_PATH = os.path.join(BASE_DIR, "synopsis.json")

os.makedirs(SECTIONS_DIR, exist_ok=True)
_lock = threading.Lock()

STYLE = {"header":{"font_name": "宋体", "english_font_name": "Times New Roman", "font_size": "三号", "bold": True, "alignment":"left"},
"paragraph":{"font_name": "仿宋",
            "english_font_name": "Calibri",
            "font_size": "小四",
            "line_spacing": 1.5, #行间距
            "first_line_indent": 2,  # 首行缩进字符数
	}
}
def clear_manuscript_folder() -> None:
	"""清空manuscript文件夹中的所有内容，每次生成前调用"""
	if os.path.exists(BASE_DIR):
		print(f"[CLEANUP] Clearing manuscript folder: {BASE_DIR}")
		# 删除整个文件夹及其内容
		shutil.rmtree(BASE_DIR)
		print(f"[CLEANUP] Manuscript folder cleared")

	# 重新创建文件夹结构
	os.makedirs(SECTIONS_DIR, exist_ok=True)
	print(f"[CLEANUP] Manuscript folder structure recreated")




def save_outline_tool(title: str, lang: str, sections: List[Dict[str, Any]]) -> str:  # strict function tool
	"""Persist outline components provided via structured tool call.
	Parameters come directly from structured output / tool calling mechanism.
	sections: list of {title, brief, target_words}
	"""
	data = {"title": title, "lang": lang, "sections": sections}
	os.makedirs(BASE_DIR, exist_ok=True)
	with open(OUTLINE_PATH, "w", encoding="utf-8") as f:
		json.dump(data, f, ensure_ascii=False, indent=2)
	progress = {"written": 0, "written_list": [], "assigned": []}
	with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
		json.dump(progress, f)
	return f"OUTLINE_SAVED:sections={len(sections)} OUTLINE_DONE"


def save_style_tool(guide: str) -> str:
	with open(STYLE_PATH, "w", encoding="utf-8") as f:
		f.write(guide.strip() + "\n")
	return "STYLE_SAVED STYLE_DONE"


def get_outline_tool() -> str:
	if not os.path.exists(OUTLINE_PATH):
		return "{}"
	with open(OUTLINE_PATH, "r", encoding="utf-8") as f:
		return f.read()


def allocate_next_section_tool() -> str:
	"""Return JSON for next unwritten section or NO_MORE."""
	if not os.path.exists(OUTLINE_PATH):
		return "NO_OUTLINE"
	with _lock:
		with open(OUTLINE_PATH, "r", encoding="utf-8") as f:
			outline = json.load(f)
		total = len(outline.get("sections", []))
		if not os.path.exists(PROGRESS_PATH):
			progress = {"written": 0, "assigned": []}
		else:
			with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
				progress = json.load(f)
		assigned = set(progress.get("assigned", []))
		written = set(progress.get("written_list", []))
		for idx in range(1, total + 1):
			if idx not in assigned and idx not in written:
				assigned.add(idx)
				progress["assigned"] = list(assigned)
				with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
					json.dump(progress, f)
				sec = outline["sections"][idx - 1]
				payload = {"index": idx, **sec}
				return json.dumps(payload, ensure_ascii=False) + " NEXT_SECTION"
		if len(written) >= total:
			return "NO_MORE ALL_SECTIONS_DONE"
		return "NO_MORE"






def check_all_done_tool() -> str:
	if not os.path.exists(OUTLINE_PATH):
		return "NO_OUTLINE"
	with open(OUTLINE_PATH, "r", encoding="utf-8") as f:
		outline = json.load(f)
	total = len(outline.get("sections", []))
	if not os.path.exists(PROGRESS_PATH):
		return "0/0"
	with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
		progress = json.load(f)
	written = len(progress.get("written_list", []))
	if written >= total and total > 0:
		return f"{written}/{total} ALL_SECTIONS_DONE"
	return f"{written}/{total}"


def compile_docx_tool(output_path: str = "output.docx") -> str:
	if not os.path.exists(OUTLINE_PATH):
		return "NO_OUTLINE"

	with open(OUTLINE_PATH, "r", encoding="utf-8") as f:
		outline = json.load(f)

	# 合成所有子md为总md
	combined_markdown = []

	# 添加文档标题
	if outline.get("title"):
		combined_markdown.append(f"# {outline['title']}\n")

	# 添加各个章节内容
	for i, sec in enumerate(outline.get("sections", []), start=1):
		filename = f"{i}.md"
		path = os.path.join(SECTIONS_DIR, filename)

		# 读取章节内容
		try:
			with open(path, "r", encoding="utf-8") as f:
				content = f.read().strip()

			# 对子md中的标题进行降级处理（所有标题级别+1）
			def demote_headers(text: str) -> str:
				lines = text.split('\n')
				demoted_lines = []

				for line in lines:
					stripped = line.strip()
					# 检查是否是标题行（以#开头）
					if stripped.startswith('#'):
						# 计算当前标题级别（#的数量）
						hash_count = 0
						for char in stripped:
							if char == '#':
								hash_count += 1
							else:
								break

						# 如果已经是6级标题，则保持不变（Markdown最多支持6级标题）
						if hash_count >= 6:
							demoted_lines.append(line)
						else:
							# 降级标题：在前面添加一个#
							remaining = stripped[hash_count:].strip()
							demoted_lines.append('#' * (hash_count + 1) + ' ' + remaining)
					else:
						# 非标题行保持不变
						demoted_lines.append(line)

				return '\n'.join(demoted_lines)

			# 对内容进行标题降级处理
			demoted_content = demote_headers(content)
			combined_markdown.append(demoted_content)
			combined_markdown.append("\n\n")  # 添加空行分隔章节
		except FileNotFoundError:
			combined_markdown.append(f"*章节 {i} 内容未找到*\n")
	with open("test.md","w",encoding="utf-8") as f:
		f.write("\n".join(combined_markdown))
	# 将所有内容合并为单个markdown字符串
	full_markdown = "\n".join(combined_markdown)

	# 使用本地 my_convert_markdown_to_docx 函数
	result = my_convert_markdown_to_docx(full_markdown, output_path)

	# 如果成功，返回本地文件路径
	return f"DOCX_COMPILED: {result} TERMINATE"


def my_convert_markdown_to_docx(markdown_text: str, output_path: str = "output.docx") -> str:
    """
    Convert markdown text to docx using local python-docx, applying predefined STYLE.
    Supports headers (#) and paragraphs.
    Returns the path to the saved docx file.
    """
    doc = Document()
    lines = markdown_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()  # rstrip to handle trailing spaces
        if not line:
            i += 1
            continue
        if line.startswith('#'):
            # Header
            hash_count = 0
            while hash_count < len(line) and line[hash_count] == '#':
                hash_count += 1
            content = line[hash_count:].lstrip()
            level = min(hash_count, 9)  # Cap at 9
            if content:
                insert_head(content, level, STYLE['header'], doc)
        else:
            # Paragraph: accumulate until next header or empty lines
            para_lines = [line]
            i += 1
            while i < len(lines):
                next_line = lines[i].rstrip()
                if next_line.startswith('#') or not next_line:
                    break
                para_lines.append(next_line)
                i += 1
            para_content = '\n'.join(para_lines)
            if para_content.strip():
                insert_paragraph(para_content, STYLE['paragraph'], doc)
            continue  # Don't increment i again
        i += 1
    doc.save(output_path)
    return output_path


# -----------------------------------------------------
# Progress helpers
# -----------------------------------------------------
def _load_progress() -> Dict[str, Any]:
	if os.path.exists(PROGRESS_PATH):
		with open(PROGRESS_PATH, 'r', encoding='utf-8') as f:
			return json.load(f)
	return {"written": 0, "written_list": [], "assigned": []}

# -----------------------------------------------------
# Writing helper functions
# -----------------------------------------------------

# -----------------------------------------------------
# Full Document Writing helper functions
# -----------------------------------------------------
async def write_full_document(model: str, basic_outline: Dict[str, Any], style_text: str) -> bool:
	"""Write a complete document in one go when words < SINGLE_WRITE_MAX_WORDS."""
	title = basic_outline.get("title", "未命名文档")
	target_words = basic_outline.get("words", 800)

	full_doc_prompt = (
		"【写作上下文】\n文档标题: " + title + "\n目标字数: " + str(target_words) + "\n\n风格指南: \n" + style_text + "\n\n"
		f"请撰写完整文档，标题为《{title}》，总字数约{target_words}字。"
		"输出 FullDocumentModel JSON。"
	)

	# 动态创建整文档 writer agent
	full_writer_agent = create_full_document_writer_agent(model=model, target_words=target_words, user_prompt=full_doc_prompt)

	try:
		result = await full_writer_agent.run(task=full_doc_prompt)
		full_doc_json = _extract_json_from_text(result.messages[-1].content)
		full_doc_obj = json.loads(full_doc_json)
		content = full_doc_obj.get('content','')
		approx_words = full_doc_obj.get('approx_words',0)

		# 保存为单个markdown文件
		with open(os.path.join(SECTIONS_DIR,"1.md"),"w",encoding="utf-8") as f:
			f.write(f"# {title}\n\n{content}")

		# 创建简化的outline用于后续编译
		simplified_outline = {
			"title": title,
			"lang": basic_outline.get("lang", "zh"),
			"sections": [{"title": title, "brief": f"完整文档，约{approx_words}字", "target_words": target_words}]
		}
		os.makedirs(BASE_DIR, exist_ok=True)
		with open(OUTLINE_PATH, "w", encoding="utf-8") as f:
			json.dump(simplified_outline, f, ensure_ascii=False, indent=2)

		# 创建简化的progress
		progress = {"written": 1, "written_list": [1], "assigned": []}
		with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
			json.dump(progress, f)

		print(f"[FULL_DOC] Document saved ({approx_words} words, target={target_words})")
		return True
	except Exception as e:
		print(f"[ERROR] Full document writer parse failed: {e}")
		return False

# -----------------------------------------------------
# Build Agents
# -----------------------------------------------------
def build_agents(model: str = "gpt-5-nano-2025-08-07") -> Dict[str, AssistantAgent]:
	"""构建结构化输出 agent: BasicPlanner / Planner / Style / Writer"""
	common_model_info = {
		"vision": False,
		"function_calling": False,
		"json_output": True,
		"family": "gpt4O",
		"structured_output": True,
	}

	# BasicPlanner - 生成基础大纲信息
	basic_planner_client = OpenAIChatCompletionClient(
		model=model,
		json_output=BasicOutlineModel,
		model_info=common_model_info
	)
	basic_planner = AssistantAgent(
		"BasicPlanner",
		model_client=basic_planner_client,
		system_message=(
			"你是资深策划。严格输出 BasicOutlineModel JSON: {title, lang, words}。"
			"基于用户需求确定文档标题、语言和总字数要求。不要输出多余说明文本。"
		),
	)

	# Planner - 生成详细章节大纲
	planner_client = OpenAIChatCompletionClient(
		model=model,
		json_output=OutlineModel,
		model_info=common_model_info
	)
	planner = AssistantAgent(
		"Planner",
		model_client=planner_client,
		system_message=(
			"你是资深策划。严格输出 OutlineModel JSON: {title, lang, sections[]}。sections 元素含: title, brief(80-120字), target_words(数字)."
			"不要输出多余说明文本。"
		),
	)

	# Style agent -> StyleGuideModel
	style_client = OpenAIChatCompletionClient(
		model=model,
		json_output=StyleGuideModel,
		strict=True,
		model_info=common_model_info,
	)
	style_agent = AssistantAgent(
		"Style",
		model_client=style_client,
		system_message=(
			"你是写作风格设计师。严格输出 StyleGuideModel JSON。其中: tone 描述整体语气; audience 说明读者画像; formatting 给出结构/排版约定;"
			"terminology 为关键术语数组(去重, 不少于8项); style_rules 为具体可执行写作规则列表(5-12条)。不要输出 JSON 以外内容。"
		),
	)

	# 不再在这里创建 Writer，改为按章节动态创建
	return {"BasicPlanner": basic_planner, "Planner": planner, "Style": style_agent}


# -----------------------------------------------------
# Dynamic Writer Agent (per section) and token estimation
# -----------------------------------------------------





FULL_DOCUMENT_WRITER_SYSTEM_PROMPT = (
	"你是高级中文编辑，擅长不同场景、不同风格的写作。"
	"接收包含: title, target_words, style_guide 的提示，"
	"严格输出 FullDocumentModel JSON。content 包含完整的文档正文，使用自然段落和适当的标题结构。"
	"风格与风格指南一致。approx_words 为文档总字数。"
)


def create_full_document_writer_agent(model: str, target_words: int, user_prompt: str) -> AssistantAgent:
	"""基于文档总字数动态创建整文档 Writer agent，指定 max_tokens。"""
	system_tokens = approximate_token_count(FULL_DOCUMENT_WRITER_SYSTEM_PROMPT)
	user_tokens = approximate_token_count(user_prompt)
	max_tokens = compute_writer_max_tokens(target_words, system_tokens, user_tokens)

	client = OpenAIChatCompletionClient(
		model=model,
		json_output=FullDocumentModel,
		strict=True,
		model_info={
			"vision": False,
			"function_calling": False,
			"json_output": True,
			"family": "gpt4O",
			"structured_output": True,
		},
		generation_config={"max_tokens": max_tokens}
	)
	return AssistantAgent(
		"FullDocumentWriter",
		model_client=client,
		system_message=FULL_DOCUMENT_WRITER_SYSTEM_PROMPT,
	)


# -----------------------------------------------------
# Public run helper
# -----------------------------------------------------
async def run_long_document(task_requirement: str, model: str = "gpt-5-nano-2025-08-07") -> None:
	"""Refactored recursive pipeline per requirements.

	1. BasicPlanner -> BasicOutlineModel
	2. If words < threshold: direct writer completes full doc.
	   Else: produce OutlineModel + StyleGuideModel, then for each section apply step (2) recursively:
	   - if target_words < threshold: direct write
	   - else: recursively plan/style/sub-write and aggregate
	3. Compile final docx
	"""
	clear_manuscript_folder()
	print(f"[PIPELINE] Using model: {model}")
	agents = build_agents(model)

	# ---------- 1. Basic Outline ----------
	print("[STEP] Basic outline ...")
	basic_requirement_prompt = (
		"用户需求:\n" + task_requirement + "\n请基于需求确定文档标题、语言和总字数要求，输出 BasicOutlineModel JSON。"
	)
	basic_result = await agents["BasicPlanner"].run(task=basic_requirement_prompt)
	basic_outline = json.loads(_extract_json_from_text(basic_result.messages[-1].content))
	title = basic_outline.get("title", "未命名文档")
	lang = basic_outline.get("lang", "zh")
	words = basic_outline.get("words", 1200)
	print(f"[BASIC_OUTLINE] {title} ({lang}) target_words={words}")

	# 保存一个初始 progress/outline 占位（如果走大纲模式会被覆盖）
	with open(PROGRESS_PATH, "w", encoding="utf-8") as pf:
		json.dump({"written": 0, "written_list": [], "assigned": []}, pf)

	# ---------- Helper: recursive section/content generation ----------
	async def recursive_generate_section(section_title: str, section_lang: str, target_words: int, brief: str, parent_style_text: str | None, depth: int = 0) -> str:
		indent = "  " * depth
		if target_words < SINGLE_WRITE_MAX_WORDS:
			# Direct write using write_single_section function
			return await write_single_section(model, section_title, target_words, brief, parent_style_text, depth)
		# Need to plan sub-outline & style recursively
		print(f"{indent}[RECURSE] Planning subsections for '{section_title}' ({target_words} words >= {SINGLE_WRITE_MAX_WORDS})")
		planner_prompt = (
			f"我们需要撰写一个较大的部分《{section_title}》, 目标字数 {target_words} 字。"\
			f" 内容要求: {brief}。请拆分为若干更小的子节，"\
			"输出 OutlineModel JSON (title=该部分标题, lang 保持, sections[]: title, brief 80-120字, target_words)。"\
			"各子节 target_words 之和≈该部分目标字数。"
		)
		planner_client = agents["Planner"]
		plan_res = await planner_client.run(task=planner_prompt)
		plan_json = json.loads(_extract_json_from_text(plan_res.messages[-1].content))
		# style for this section
		style_prompt = "大纲JSON如下:\n" + json.dumps(plan_json, ensure_ascii=False) + "\n生成 StyleGuideModel JSON。"
		style_res = await agents["Style"].run(task=style_prompt)
		try:
			style_json = json.loads(_extract_json_from_text(style_res.messages[-1].content))
			style_text = (
				f"# 语气\n{style_json.get('tone','')}\n\n"
				f"# 读者\n{style_json.get('audience','')}\n\n"
				f"# 格式要求\n{style_json.get('formatting','')}\n\n"
				"# 术语\n" + "\n".join(f"- {t}" for t in style_json.get('terminology', [])) + "\n\n"
				"# 写作规则\n" + "\n".join(f"- {r}" for r in style_json.get('style_rules', [])) + "\n"
			)
		except Exception as e:
			print(f"[WARN] style generation failed for subsection '{section_title}': {e}")
			style_text = parent_style_text or ""
		child_markdowns: List[str] = []
		for sub in plan_json.get("sections", []):
			child_md = await recursive_generate_section(
				section_title=sub.get("title", "子节"),
				section_lang=section_lang,
				target_words=sub.get("target_words", 600),
				brief=sub.get("brief", ""),
				parent_style_text=style_text,
				depth=depth + 1,
			)
			# 调整子节标题级别 (# -> ##)
			child_md_adjusted = re.sub(r"^(#+)", lambda m: m.group(1) + "#", child_md, flags=re.MULTILINE)
			child_markdowns.append(child_md_adjusted)
		return f"# {section_title}\n\n" + "\n\n".join(child_markdowns)

	# ---------- 2. Document generation (direct or recursive) ----------
	if words < SINGLE_WRITE_MAX_WORDS:
		print(f"[MODE] Direct full document writing (words={words} < {SINGLE_WRITE_MAX_WORDS})")
		# build style first (even though requirement says can directly writer, we keep style for quality)
		style_prompt = (
			f"文档标题: {title}\n总字数: {words}\n生成 StyleGuideModel JSON。"
		)
		style_res = await agents["Style"].run(task=style_prompt)
		try:
			style_json = json.loads(_extract_json_from_text(style_res.messages[-1].content))
			guide_text = [
				f"# 语气\n{style_json.get('tone','')}\n",
				f"# 读者\n{style_json.get('audience','')}\n",
				f"# 格式要求\n{style_json.get('formatting','')}\n",
				"# 术语\n" + "\n".join(f"- {t}" for t in style_json.get('terminology', [])) + "\n",
				"# 写作规则\n" + "\n".join(f"- {r}" for r in style_json.get('style_rules', [])) + "\n",
			]
			save_style_tool("\n".join(guide_text))
		except Exception as e:
			print(f"[WARN] Style parse failed (direct mode): {e}")
		# use full document writer
		with open(STYLE_PATH, 'r', encoding='utf-8') as sf:
			style_text = sf.read() if os.path.exists(STYLE_PATH) else ""
		await write_full_document(model, basic_outline, style_text)
	else:
		print(f"[MODE] Outline + recursive sections (words={words} >= {SINGLE_WRITE_MAX_WORDS})")
		# top-level outline
		planner_prompt = (
			f"用户需求: {task_requirement}\n标题: {title}\n语言: {lang}\n总字数: {words}\n"
			"请输出 OutlineModel JSON。sections: title, brief(80-120字), target_words 之和≈总字数。"
		)
		plan_res = await agents["Planner"].run(task=planner_prompt)
		outline = json.loads(_extract_json_from_text(plan_res.messages[-1].content))
		# save top-level outline (only first-level sections) for compatibility
		save_outline_tool(outline.get("title", title), outline.get("lang", lang), outline.get("sections", []))
		# top-level style
		style_prompt = "大纲JSON如下:\n" + json.dumps(outline, ensure_ascii=False) + "\n生成 StyleGuideModel JSON。"
		style_res = await agents["Style"].run(task=style_prompt)
		try:
			style_json = json.loads(_extract_json_from_text(style_res.messages[-1].content))
			guide_text = [
				f"# 语气\n{style_json.get('tone','')}\n",
				f"# 读者\n{style_json.get('audience','')}\n",
				f"# 格式要求\n{style_json.get('formatting','')}\n",
				"# 术语\n" + "\n".join(f"- {t}" for t in style_json.get('terminology', [])) + "\n",
				"# 写作规则\n" + "\n".join(f"- {r}" for r in style_json.get('style_rules', [])) + "\n",
			]
			save_style_tool("\n".join(guide_text))
			with open(STYLE_PATH, 'r', encoding='utf-8') as sf:
				global_style_text = sf.read()
		except Exception as e:
			print(f"[WARN] global style parse failed: {e}")
			global_style_text = ""
		# write sections sequentially (recursive logic inside)
		sections = outline.get("sections", [])
		for idx, sec in enumerate(sections, start=1):
			print(f"[TOP-SECTION] {idx}/{len(sections)} -> {sec.get('title')}")
			md_content = await recursive_generate_section(
				section_title=sec.get("title", f"Section {idx}"),
				section_lang=lang,
				target_words=sec.get("target_words", 600),
				brief=sec.get("brief", ""),
				parent_style_text=global_style_text,
				depth=0,
			)
			with open(os.path.join(SECTIONS_DIR, f"{idx}.md"), "w", encoding="utf-8") as f:
				f.write(md_content)
			# update progress
			progress = _load_progress()
			if idx not in progress.get("written_list", []):
				progress.setdefault("written_list", []).append(idx)
				progress["written"] = len(progress["written_list"])
				with open(PROGRESS_PATH, "w", encoding='utf-8') as pf:
					json.dump(progress, pf, ensure_ascii=False, indent=2)
			print(f"[PROGRESS] {progress['written']}/{len(sections)} top-level sections written")

	# ---------- 3. Compile ----------
	print("[STEP] Compiling DOCX...")
	print(compile_docx_tool("output.docx"))


def main() -> None:
	print("=== STARTING MAIN FUNCTION ===")
	# Whitepaper requirement
	requirement = (
		"撰写一篇路径规划技术发展的综述"
	)
	print(f"Starting document generation with requirement: {requirement}")
	asyncio.run(run_long_document(requirement))
	print("Document generation completed.")


if __name__ == "__main__":  # pragma: no cover
	main()
