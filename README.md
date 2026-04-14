# 🎯 简历与求职材料优化顾问 — CV Doctor

> 基于 AI 多角色辩论架构的智能简历诊断与优化平台

## 📋 项目概述

**CV Doctor** 是一个借鉴 NoteRx「专家会诊」模式构建的简历优化顾问系统。

用户上传简历（文本/PDF）+ 可选的目标职位JD，5 位 AI 专家从不同维度诊断问题，通过**强制辩论机制**打破 LLM 一团和气的倾向，最终输出一份包含具体修改建议的优化报告。

## 🏗️ 架构设计

### 五位专家角色

| 角色 | 身份 | 核心关注 | 类比 |
|------|------|---------|------|
| **HR 筛选官** | 10年+ 招聘HR经验 | 关键词命中、ATS友好度、格式规范、基本信息完整度 | NoteRx 的「主编」 |
| **招聘经理** | 目标岗位的直属上级 | 项目经验匹配度、成果量化、技术深度、解决问题能力 | NoteRx 的「运营」 |
| **职业教练** | 职业规划咨询师 | 职业叙事连贯性、成长曲线、亮点提炼、个人品牌 | NoteRx 的「产品经理」 |
| **行业导师** | 领域资深从业者 | 技能栈时效性、行业术语准确性、竞品候选人对比 | NoteRx 的「技术专家」 |
| **ATS 模拟器** | 招聘系统解析引擎 | 解析正确率、关键字段识别、排版容错性、通过率预估 | NoteRx 的「数据分析师」 |

### 六层处理流水线（继承自 NoteRx）

```
┌─────────────────────────────────────────────────────┐
│  Layer 1: 输入解析                                   │
│  简历文本提取 / JD解析 / 结构化字段识别              │
├─────────────────────────────────────────────────────┤
│  Layer 2: 基线对比                                   │
│  与优秀简历模板库对比 → 发现结构性差距              │
├─────────────────────────────────────────────────────┤
│  Layer 3: 预评分                                     │
│  6维度快速打分(0-100) → 生成初步画像                │
├─────────────────────────────────────────────────────┤
│  Layer 4: 并行诊断 ⭐核心                           │
│  5位专家独立分析 → 各输出3-5个关键发现             │
├──────────────────┬──────────────────────────────────┤
│  Layer 5: 辩论环节 ⭐差异化壁垒                    │
│  强制反驳 → 观点碰撞 → 共识收敛                   │
├──────────────────┴──────────────────────────────────┤
│  Layer 6: 裁判裁决                                   │
│  综合裁决 → 最终评分 → 优先级排序的优化建议        │
└─────────────────────────────────────────────────────┘
```

### 输出结构

```json
{
  "summary": {
    "overall_score": 72,
    "grade": "B+",
    "verdict": "有竞争力的简历，但存在3个关键短板需要修复",
    "ats_pass_rate": "78%"
  },
  "dimension_scores": {
    "completeness": 85,
    "relevance": 68,
    "impact": 62,
    "clarity": 75,
    "formatting": 82,
    "growth_narrative": 58
  },
  "expert_diagnoses": [
    { "role": "hr_screener", "findings": [...], "score": 76 },
    { "role": "hiring_manager", "findings": [...], "score": 65 },
    { "role": "career_coach", "findings": [...], "score": 70 },
    { "role": "industry_mentor", "findings": [...], "score": 68 },
    { "role": "ats_simulator", "findings": [...], "score": 80 }
  ],
  "debate_highlights": [
    { "topic": "...", "positions": {...}, "resolution": "..." }
  ],
  "optimization_suggestions": [
    {
      "id": "s001",
      "priority": "P0",
      "category": "impact",
      "title": "工作成果缺乏量化数据",
      "original_text": "负责公司核心业务开发",
      "improved_text": "主导公司核心业务重构，QPS从500提升至5000（10x），服务99.9%可用性",
      "rationale": "【招聘经理】vs【职业教练】辩论共识：量化是区分候选人的最有效信号",
      "affected_experts": ["hiring_manager", "career_coach"]
    }
  ],
  "optimized_resume_preview": "..."
}
```

## 🛠️ 技术栈

- **后端**: Python 3.12 + FastAPI + Pydantic v2
- **前端**: React + TypeScript + Tailwind CSS（单文件HTML演示版）
- **LLM**: OpenAI兼容接口（支持 GPT-4o / DeepSeek / Kimi 等）
- **架构模式**: 多Agent编排 + 强制辩论 + 裁判裁决

## 📂 项目结构

```
cv-doctor/
├── README.md                      # 本文件
├── app/
│   ├── main.py                    # FastAPI入口
│   ├── config.py                  # 配置管理
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── pipeline.py            # 六层流水线编排器
│   │   ├── agents.py              # 5个专家Agent定义
│   │   ├── debate.py              # 辩论引擎
│   │   └── judge.py               # 裁判裁决模块
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── schemas.py             # 所有Pydantic数据模型
│   │   └── prompts.py             # 全部Prompt模板
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── llm.py                 # LLM调用封装
│   │   ├── parser.py              # 简历/JD解析
│   │   └── baseline.py            # 基线对比服务
│   │
│   └── api/
│       ├── __init__.py
│       └── routes.py              # API路由
│
├── frontend/
│   └── index.html                 # 完整前端界面（单文件）
│
├── data/
│   └── baseline/                  # 优秀简历基线数据
│       └── excellent_resumes.json
│
└── requirements.txt
```

## 🚀 快速启动

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # 或其他兼容接口

# 启动后端
uvicorn app.main:app --reload --port 8000

# 打开前端
# 浏览器访问 frontend/index.html（或用任意HTTP服务器托管）
```

## 💡 核心创新点 vs 市面竞品

| 维度 | 传统简历优化工具 | CV Doctor |
|------|-----------------|-----------|
| 分析角度 | 单一AI综合评估 | 5位专家独立分析 |
| 问题发现 | 可能遗漏 | 多视角交叉覆盖 |
| 建议质量 | 泛泛而谈 | 经辩论验证的高置信建议 |
| 透明度 | 黑盒输出 | 可追溯每个建议来源 |
| JD关联 | 关键词匹配 | 深度语义理解+角色化评审 |

## 📜 License

MIT License

## 🙏 致谢

本项目核心架构灵感来源于 **NoteRx**（小红书笔记诊断工具）的「专家会诊」模式。NoteRx 创新性地采用多 AI 角色辩论架构来诊断内容质量，其设计理念——多位专家独立分析、强制反对打破共识偏见、最终由裁判综合裁决——为 CV Doctor 提供了极具价值的架构蓝本。

**特别感谢 NoteRx 项目团队的开源精神**，让我们得以站在巨人的肩膀上，将这一优秀的多 Agent 辩论模式从内容诊断领域迁移到简历优化场景。

- NoteRx 项目借鉴了其六层流水线设计（输入解析 → 基线对比 → 预评分 → 并行专家诊断 → 强制辩论 → 裁决裁决）
- 辩论引擎的强制反驳机制直接参考了 NoteRx 的实现思路
- 专家角色设计和 Prompt 工程方法论深受 NoteRx 启发

> 开源的本质是思想的自由流动。感谢每一位为开源社区贡献智慧的开发者。

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给一个 Star！⭐**

</div>
