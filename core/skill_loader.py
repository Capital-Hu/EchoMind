"""Skills：按角色可见的业务处理规范，由 Agent 通过 load_skill 工具按需读取全文。

格式遵循 Agent Skills 规范（https://agentskills.io/specification）：skills/<name>/SKILL.md，
YAML front matter：
    name: 小写字母、数字和连字符，与目录名一致
    description: 何时需要读取
    metadata:
      agents: 可读取该规范的角色，逗号分隔（concierge / investigator / researcher / reviewer）
system prompt 只放目录（name + description），全文在模型调用 load_skill 时才进入上下文。
"""
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)
NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    agents: tuple[str, ...]
    content: str
    path: str


class SkillManager:
    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir).expanduser().resolve()
        self._skills: Dict[str, Skill] = {}
        self._errors: List[str] = []

    def load(self) -> None:
        """重新扫描目录；单个文件失败不影响其他 Skill。"""
        skills, errors = {}, []
        for path in sorted(self.root_dir.glob("*/SKILL.md")):
            try:
                skill = self._parse(path)
                skills[skill.name] = skill
            except ValueError as ex:
                errors.append(f"{path}: {ex}")
                logger.warning("Skill 加载失败: %s: %s", path, ex)
        self._skills, self._errors = skills, errors
        logger.info("Skills 已加载: %s", ", ".join(f"{s.name}{list(s.agents)}" for s in skills.values()) or "无")

    def visible(self, role: str) -> List[Skill]:
        return [skill for skill in self._skills.values() if role in skill.agents]

    def get(self, name: str, role: str) -> Optional[Skill]:
        skill = self._skills.get(name)
        return skill if skill and role in skill.agents else None

    def summary(self) -> Dict[str, Any]:
        return {
            "root_dir": str(self.root_dir),
            "skills": [{"name": s.name, "description": s.description,
                        "agents": list(s.agents), "content_chars": len(s.content)} for s in self._skills.values()],
            "errors": list(self._errors),
        }

    @staticmethod
    def _parse(path: Path) -> Skill:
        text = path.read_text(encoding="utf-8")
        match = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
        if not match:
            raise ValueError("缺少 YAML front matter")
        try:
            meta = yaml.safe_load(match.group(1))
        except yaml.YAMLError as ex:
            raise ValueError(f"front matter 不是合法 YAML: {ex}") from ex
        if not isinstance(meta, dict):
            raise ValueError("front matter 必须是映射")
        name, description = meta.get("name"), meta.get("description")
        if not isinstance(name, str) or not NAME_PATTERN.match(name) or len(name) > 64:
            raise ValueError("name 只能包含小写字母、数字和连字符，最长 64 字符")
        if name != path.parent.name:
            raise ValueError(f"name {name!r} 必须与目录名 {path.parent.name!r} 一致")
        if not isinstance(description, str) or not description.strip() or len(description) > 1024:
            raise ValueError("description 不能为空，最长 1024 字符")
        agents_text = (meta.get("metadata") or {}).get("agents", "")
        agents = tuple(item.strip() for item in str(agents_text).split(",") if item.strip())
        content = match.group(2).strip()
        if not agents or not content:
            raise ValueError("metadata.agents 和正文都不能为空")
        return Skill(name, description.strip(), agents, content, str(path))
