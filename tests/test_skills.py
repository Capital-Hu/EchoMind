"""Skills 格式校验：遵循 Agent Skills 规范，不调用模型。"""
import tempfile
import unittest
from pathlib import Path

from core.skill_loader import SkillManager

ROOT = Path(__file__).resolve().parent.parent


class SkillFormatTests(unittest.TestCase):
    def load(self, directory: str, front_matter: str, body: str = "# 规范\n\n正文"):
        root = Path(self.temp.name)
        (root / directory).mkdir()
        (root / directory / "SKILL.md").write_text(f"---\n{front_matter}\n---\n\n{body}\n", encoding="utf-8")
        manager = SkillManager(str(root))
        manager.load()
        return manager

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp.cleanup()

    def test_project_skills_follow_the_spec(self):
        manager = SkillManager(str(ROOT / "skills"))
        manager.load()
        summary = manager.summary()
        self.assertEqual(summary["errors"], [])
        self.assertEqual({s["name"] for s in summary["skills"]},
                         {"general-customer-service", "billing-support", "technical-support"})

    def test_valid_skill_exposes_agents_from_metadata(self):
        manager = self.load("refund-rules", "name: refund-rules\ndescription: 退款时读取\nmetadata:\n  agents: concierge, reviewer")
        self.assertEqual([s.name for s in manager.visible("reviewer")], ["refund-rules"])
        self.assertIsNone(manager.get("refund-rules", "researcher"))

    def test_invalid_skills_are_reported_not_loaded(self):
        cases = {
            "chinese-name": "name: 退款规范\ndescription: x\nmetadata:\n  agents: concierge",
            "under_score": "name: under_score\ndescription: x\nmetadata:\n  agents: concierge",
            "dir-mismatch": "name: other-name\ndescription: x\nmetadata:\n  agents: concierge",
            "no-agents": "name: no-agents\ndescription: x",
            "top-level-agents": "name: top-level-agents\ndescription: x\nagents: concierge",
        }
        for directory, front_matter in cases.items():
            with self.subTest(directory=directory):
                self.tearDown(); self.setUp()
                summary = self.load(directory, front_matter).summary()
                self.assertEqual(summary["skills"], [])
                self.assertEqual(len(summary["errors"]), 1)


if __name__ == "__main__":
    unittest.main()
