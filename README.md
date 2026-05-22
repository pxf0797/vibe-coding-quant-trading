# Vibe Coding 量化交易 — 止盈止损深度研究

基于 YouTube 视频 [Vibe coding量化交易的巨坑：止盈止损](https://youtu.be/LVj0lYFDHfM)（可乐AI实验室）的深度研究与工程复刻。

## 内容结构

```
├── research/                    # 研究成果（4份文档）
│   ├── video-content.md         #   视频完整逐字稿 + 核心论点提炼
│   ├── author-resources.md      #   作者全平台资源调查 + 社区讨论
│   ├── theory-framework.md      #   理论框架：解耦理论、五铁律、拼K方法论
│   └── toolchain-analysis.md    #   工具链分析：7大对比矩阵 + 技术选型
│
└── quant-trading/               # 工程复刻（Python 3.12+）
    ├── src/math/                #   数学模块：SIGMOID、泰勒展开、三次方程、残差
    ├── src/strategy/            #   策略模块：开仓管线 + 平仓管线（五条铁律）
    ├── src/backtest/            #   回测引擎：事件驱动 + 拼K(K-patch)
    ├── src/exchange/            #   CCXT 交易所网关
    ├── tests/                   #   56个测试（覆盖6个避坑 + 5条铁律）
    └── config/default.toml      #   平仓参数配置
```

## 快速开始

```bash
cd quant-trading
pip install -e ".[dev]"
python -m src          # 运行演示（4个场景）
pytest tests/ -v       # 运行全部56个测试
```

## 核心发现

作者用 50U 实盘做空策略一天赚了 50%，但平仓靠手动 → 一夜利润归零。

**六条铁律：**
| 铁律 | 内容 |
|------|------|
| 零 | 超时保护 — N小时未触发则强制市价平仓 |
| 一 | 利润门槛 — 必须覆盖双边手续费 |
| 二 | 动态引力挂单 — SIGMOID自信度映射挂单激进程度 |
| 三 | 绝不重算 — 三次方程系数arm()后永不修改 |
| 四 | All or Nothing — 微观战斗一次性清仓 |
| 五 | 拔网线止损 — EMA+半衰期(15min)平滑防误判 |

## 致谢

- 视频原作者：[可乐AI实验室](https://www.youtube.com/@可乐AI)
- 研究工具：Claude Code Multi-Agent Orchestrator
