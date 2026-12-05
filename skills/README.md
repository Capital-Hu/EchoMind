# EchoMind Skills 文档

Skills 是按角色可见、按需加载的业务规范，格式遵循 [Agent Skills 规范](https://agentskills.io/specification)。启动时从 `ECHOMIND_SKILLS_DIR`（默认 `./skills`）读取 `*/SKILL.md`：

- 每个角色的 system prompt 只包含它可见的 Skills **目录**（name、description）。
- 角色需要细则时调用 `load_skill` 工具读取全文；工具的参数枚举只包含该角色可见的 Skill，其他角色无法读取。

当前内置：

```text
skills/general-customer-service/SKILL.md  # 通用接待、澄清、投诉与转人工     agents: concierge
skills/billing-support/SKILL.md           # 退货退款与账单规范、审核检查点     agents: concierge, reviewer
skills/technical-support/SKILL.md         # 技术排障规范                    agents: concierge, researcher
```

## 文件格式

每个 Skill 一个目录，主文件为 `SKILL.md`，front matter 是 YAML：

```markdown
---
name: technical-support
description: 处理登录失败、报错码、接口异常、超时、配置部署问题，或为这类问题检索排障资料时读取
metadata:
  agents: concierge, researcher
---

# 技术支持排障规范

正文……
```

字段（均必填）：

- `name`：只能包含小写字母、数字和连字符，最长 64 字符，且必须与目录名一致；也是 `load_skill` 的参数值。
- `description`：最长 1024 字符，写清楚**什么时候应该读取**。模型只凭目录里的 description 决定是否调用 `load_skill`。
- `metadata.agents`：可见角色，逗号分隔，取值为 `concierge`、`investigator`、`researcher`、`reviewer`。这是 EchoMind 的扩展字段，按规范放在 `metadata` 下。

中文标题写在正文的一级标题里。格式不合法的 Skill 不会加载，错误出现在 `GET /skills` 的 `errors` 中。

## 编写要求

- 一个 Skill 只覆盖一类职责；写给审核角色的检查点放在对应 Skill 中，并把 `reviewer` 加入 `agents`。
- 写明升级到人工的条件和禁止事项，尤其是密码、验证码、API Key、Token 等敏感信息。
- 对无法保证的事项使用保守措辞，例如“通常”“需要核验后确认”。
- 业务流程硬约束（金额单位、确认流程）放在运行时业务规则里，Skill 只写处理规范。

## 热加载

修改后无需重启：

```bash
curl -X POST http://localhost:8000/skills/reload
curl http://localhost:8000/skills
```
