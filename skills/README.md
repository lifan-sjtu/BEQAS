# UI design skills

本目录保存用于 BEQAS 工作台界面设计的开源 agent skills，方便后续迭代时直接查阅和复用；它们不参与 Python 包运行，也不会在求解任务时被加载。

## 已收录

| 目录 | 来源 | 固定版本 |
| --- | --- | --- |
| [`frontend-design`](ui/frontend-design/SKILL.md) | [anthropics/skills](https://github.com/anthropics/skills/tree/main/skills/frontend-design) | `c82f95bc9d46711013adb11f692bcd915f559ce0` |
| [`ui-ux-pro-max`](ui/ui-ux-pro-max/SKILL.md) | [nextlevelbuilder/ui-ux-pro-max-skill](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill) | `3e3f09bd454a282ca9e23d13b6d9a427f97ad169` |

下载时间：2026-12-21。升级时替换对应目录，并同步更新上表的固定版本。

## 怎么用

- 设计新页面、重构工作台时，先读 `frontend-design/SKILL.md` 的视觉方向与自查流程。
- 需要配色、字体、布局、可访问性或数据可视化决策时，查 `ui-ux-pro-max/SKILL.md`，必要时运行它的 `scripts/search.py`。
- 当前工作台实现遵循的要点：纸白/墨黑/锈红的实验记录视觉、方角细线面板、单一强调色、信息密集但有层级的正文、悬浮/点击详情交互、清晰的状态与错误反馈、移动端横向不溢出、键盘焦点可见、减少动效偏好下关闭过渡。

## 授权

两个 skill 的授权文本随目录保留：`frontend-design/LICENSE.txt` 与 `ui-ux-pro-max/LICENSE.txt`。使用或再分发前请先阅读。
