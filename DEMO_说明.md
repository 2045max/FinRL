# FinRL Demo 说明：从一个数据脚本理解强化学习交易

> 配套刚才跑通的 `examples/FinRL_StockTrading_2026_1_data.py`。
> 假定读者会 Python、知道 pandas，但**没接触过强化学习（RL）**或量化交易。

---

## 0. 一句话总结

我们刚跑的脚本是 FinRL 三阶段工作流的**第一阶段**：把**原始股价**变成**适合给强化学习 agent 用的训练数据**。它本身**不训练任何模型**，只是数据准备。但要看懂它在准备什么、为什么这么准备，必须先理解 FinRL 整体在做什么 —— 让一个 AI 智能体学会交易。

---

## 1. Demo 实际做了什么（按代码顺序）

脚本 `FinRL_StockTrading_2026_1_data.py` 一共 4 步：

### Step 1：单只股票下载（演示用）

```python
aapl_df_yf = yf.download(tickers="aapl", start="2020-01-01", end="2020-01-31")
```

只为了让你看清"yfinance 直接下载"和"FinRL 的 `YahooDownloader`"格式上的差别 ——
- `yfinance` 返回 **MultiIndex 列**（Price/Ticker 两层），每个 ticker 一组列
- `YahooDownloader` 返回**长表（long format）**：每行 = 一个 (date, tic) 组合，更适合 pandas/RL

> 后面所有处理都用 long format，因为 30 只股票要叠在同一张表里训练。

### Step 2：批量下载 DOW 30

```python
df_raw = YahooDownloader(
    start_date=TRAIN_START_DATE,   # 2014-01-06
    end_date=TRADE_END_DATE,       # 2026-03-20
    ticker_list=config_tickers.DOW_30_TICKER,
).fetch_data()
```

下载道琼斯 30 成份股（`AAPL, MSFT, NVDA, ...`）从 2014 到 2026 年的日线 OHLCV（开/高/低/收/量）。
**为什么是 DOW 30**：成份股稳定（基本不退市）、流动性好、数据干净 —— RL agent 不用学"股票消失"这种边界情况。

### Step 3：特征工程（关键）

```python
fe = FeatureEngineer(
    use_technical_indicator=True,
    tech_indicator_list=INDICATORS,   # macd, boll_ub, boll_lb, rsi_30, cci_30, dx_30, close_30_sma, close_60_sma
    use_vix=True,
    use_turbulence=True,
)
processed = fe.preprocess_data(df_raw)
```

往原始 OHLCV 上**加 8 个技术指标 + VIX + turbulence**。这些就是 agent 的"感官输入"。

| 类别 | 指标 | 含义（粗略） |
|---|---|---|
| 趋势 | `macd` | 快慢均线差，判断动量 |
| 趋势 | `close_30_sma`, `close_60_sma` | 30/60 日收盘均线 |
| 振荡（超买超卖）| `rsi_30` | 30 日相对强弱，>70 超买，<30 超卖 |
| 振荡 | `cci_30` | 顺势指标 |
| 通道 | `boll_ub`, `boll_lb` | 布林带上下轨 |
| 趋势强度 | `dx_30` | DMI 强度 |
| **市场风险** | `vix` | 标普 500 隐含波动率，"恐慌指数" |
| **市场风险** | `turbulence` | 多资产协方差异常程度 |

**关键直觉**：单看一只股票的价格序列，模型很难学到东西（噪声极大）。但把价格变成"动量大不大"、"超不超买"、"市场是不是恐慌"这些**人类交易员会看的派生量**，模型就有了可学习的模式。
最后一行 `vix` 和 `turbulence` 是**全市场状态**，让 agent 知道现在是平稳期还是危机期 —— 同样的"超卖信号"在 2008 / 2020 年和平时含义完全不同。

### Step 4：切分训练集 / 交易集，写 CSV

```python
TRAIN_START_DATE = "2014-01-06"
TRAIN_END_DATE   = "2025-12-31"
TRADE_START_DATE = "2026-01-01"
TRADE_END_DATE   = "2026-03-20"

train = data_split(processed_full, TRAIN_START_DATE, TRAIN_END_DATE)
trade = data_split(processed_full, TRADE_START_DATE, TRADE_END_DATE)
train.to_csv("train_data.csv")   # 90 450 行
trade.to_csv("trade_data.csv")   # 1 560 行
```

**严格按时间切分**，训练集在前、交易集在后，**绝不重叠**。
这是金融机器学习里最容易踩的坑：如果 agent 在训练时偷看了未来，回测一定漂亮但实盘必崩 —— 叫 **lookahead bias**（前视偏差）。

---

## 2. 实际产物（你硬盘上的东西）

```
/root/demos/FinRL/
├── train_data.csv   26 MB   90 450 行   2014-01-06 → 2025-12-31
└── trade_data.csv   440 KB   1 560 行   2026-01-01 → 2026-03-20
```

每行一个 `(date, tic)`，列：

```
date, tic, close, high, low, open, volume, day,
macd, boll_ub, boll_lb, rsi_30, cci_30, dx_30, close_30_sma, close_60_sma,
vix, turbulence
```

**这就是后续 agent 看到的"世界"**。

---

## 3. 背后的原理：为什么是强化学习？

### 3.1 监督学习 vs 强化学习的本质差别

| | 监督学习 (典型量化) | 强化学习 (FinRL 路线) |
|---|---|---|
| 学什么 | "明天涨还是跌" 的**预测** | 直接学**操作**（买/卖/持有多少） |
| 反馈 | 每个样本独立的标签 | 一个长序列后才知道总收益是好是坏 |
| 输出 | 概率/分数 | 动作 |
| 难点 | 标签嘈杂、样本不独立 | 探索 vs 利用、长期 credit assignment |

**RL 的核心优势**：交易决策天然是**序列决策** —— 现在买不买，要看接下来几天甚至几个月的发展。监督学习预测涨跌后还得手动写交易规则（比如"概率 > 0.6 就买"），RL 把"看信号 → 决策"端到端学进去。

### 3.2 把交易问题映射成 MDP（马尔可夫决策过程）

强化学习的标准抽象是 **MDP = (S, A, P, R, γ)**：

| MDP 元素 | 在 FinRL 里的具体形式 |
|---|---|
| **State `s_t`** | 当前现金 + 30 只股票各自持仓 + 30 只股票各自的 [价格 + 8 个技术指标] + VIX + turbulence |
| **Action `a_t`** | 30 维向量，每维 ∈ [-1, 1]，表示对每只股票的买卖方向和幅度（× hmax 得到具体股数）|
| **Transition `P`** | 根据真实历史数据推进一天 —— 不是假数据，是 2014~2025 真实涨跌 |
| **Reward `r_t`** | 当天**组合资产变化**（× reward_scaling，常用 1e-4 防梯度爆炸）|
| **Discount γ** | 0.99 左右，让 agent 在意远期收益但不至于无限远 |

> 看出来 step 1 数据脚本造的 18 列就是为了拼这个 state 向量。**state 设计差，再强的算法也学不出策略**。

### 3.3 Agent 学到的是什么

Agent 学的不是"NVDA 明天涨多少"，而是一个**策略 π(s)**：
> 给定"现在持仓 + 技术指标 + 市场风险"这一坨数字，输出 30 维买卖向量。

训练就是反复在 train_data 上模拟交易、根据每天的 reward 调整策略参数（神经网络权重），让长期累积 reward 最大化。

### 3.4 五个常用算法（FinRL 默认提供）

| 算法 | 类型 | 一句话 |
|---|---|---|
| **A2C** | on-policy, actor-critic | 简单稳定的入门 baseline |
| **PPO** | on-policy, actor-critic | 工业最常用，对超参不敏感 |
| **DDPG** | off-policy, 连续动作 | 适合连续动作但容易不稳定 |
| **TD3** | off-policy, DDPG 改进 | 解决 DDPG 高估 Q 值的问题 |
| **SAC** | off-policy, 最大熵 | 探索强、样本效率高 |

CPU 跑得动的是 **A2C 和 PPO**（on-policy，不用大 replay buffer）。DDPG/TD3/SAC 在 CPU 上很慢。

---

## 4. FinRL 三阶段工作流（你现在在哪）

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Stage 1: Data  │ →  │  Stage 2: Train │ →  │ Stage 3: Backtest│
│  ✅ 你跑完了     │    │   train_data    │    │   trade_data     │
│                 │    │   ↓             │    │   ↓              │
│  yfinance 下载   │    │  StockTrading   │    │  load 模型        │
│  + 技术指标      │    │  Env (gym)      │    │  在交易集上模拟    │
│  + 切分          │    │  + SB3 PPO/A2C  │    │  对比基准 (DJI)   │
│  ↓              │    │  ↓             │    │  pyfolio 出报告    │
│  train_data.csv │    │  trained_*.zip  │    │  收益/夏普/回撤    │
│  trade_data.csv │    │                 │    │                  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
        ↑
        你在这里
```

### Stage 2 在做什么（`FinRL_StockTrading_2026_2_train.py`）

1. 读 `train_data.csv`
2. 用它构造一个 `StockTradingEnv`（继承 `gym.Env`）—— 把 CSV 包装成"每天 step 一次"的环境
3. 调 `stable-baselines3` 的 PPO/A2C 训练几万到几十万 timesteps
4. 把训练好的策略权重保存成 `.zip`

### Stage 3 在做什么（`FinRL_StockTrading_2026_3_Backtest.py`）

1. 加载 Stage 2 存的模型 + `trade_data.csv`
2. 让 agent 在**没见过**的 2026 Q1 数据上模拟交易
3. 算各种指标：年化收益、夏普比率、最大回撤
4. 跟买入持有道琼斯、Mean-Variance Optimization 对比

---

## 5. 这个 demo 你能学到的 5 件事

### ① 长表 vs 宽表的取舍

`YahooDownloader` 故意把 `yfinance` 的 MultiIndex 宽表压平成长表 —— 因为 RL env 的 step 函数需要"按日期切片，一天 30 行"，长表 `groupby('date')` 就能拿到，宽表得手动 unstack。**多资产时序问题，几乎都用长表。**

### ② 特征工程比模型选择更重要

注意 `INDICATORS` 列表里**没有未来信息** —— `rsi_30` 只用过去 30 天，`close_60_sma` 只用过去 60 天。FinRL 用的都是**因果（causal）特征**，这是金融时序的硬约束。如果你瞎加一个"未来 5 天最高价"特征，模型在 train 上完美，trade 上一塌糊涂。

### ③ 全市场状态比单股票特征更值钱

`vix` 和 `turbulence` 是 agent 的"宏观感知"。研究显示，加了 turbulence 后 RL agent 在 2008、2020 这种危机期的回撤明显变小 —— 因为它学会了"市场动荡时减仓"。

### ④ 时间切分是金融 ML 的红线

`train: 2014-2025 / trade: 2026Q1` —— 不是随机 80/20。**任何**金融数据的训练都必须按时间切，否则 agent 在 2020 年看到了 2024 年的"答案"，等于作弊。

### ⑤ Reward 设计决定 agent 性格

FinRL 默认 reward = 当天资产变化 × 1e-4。
- 改成"夏普比率"：agent 会更厌恶波动
- 改成"超过基准的 alpha"：agent 学相对收益
- 改成"含交易成本的净收益"：agent 学少做交易

**Reward 是你跟 agent 沟通"什么算赚"的唯一渠道**，比换算法影响大得多。

---

## 6. 关键文件路径速查

| 文件 | 作用 |
|---|---|
| `finrl/config.py` | 日期、技术指标列表、各算法默认超参 |
| `finrl/config_tickers.py` | DOW 30 / NAS 100 等成份股列表 |
| `finrl/meta/preprocessor/yahoodownloader.py` | yfinance 封装（下载） |
| `finrl/meta/preprocessor/preprocessors.py` | `FeatureEngineer`、`data_split` |
| `finrl/meta/env_stock_trading/env_stocktrading.py` | **核心**：把 CSV 包成 gym Env |
| `finrl/agents/stablebaselines3/models.py` | `DRLAgent` 封装 SB3 |
| `examples/FinRL_StockTrading_2026_*.py` | 三阶段示例 |

---

## 7. 下一步建议（CPU 友好顺序）

1. **读 env**：打开 `finrl/meta/env_stock_trading/env_stocktrading.py`，重点看 `step()` 和 `_calculate_reward()`。理解 state/action/reward 怎么从 CSV 算出来 —— 这是整个项目的发动机。
2. **跑超短 PPO**（CPU 几十秒）：把 `FinRL_StockTrading_2026_2_train.py` 里的 `total_timesteps` 改成 `2000`，只训 PPO 一个 agent，验证训练链路。
3. **看一次完整训练**（CPU 几小时）：`total_timesteps=50_000`，PPO 单算法。出来再跑 backtest。
4. **改 reward / 改特征 / 加股票**：这是 RL 量化研究的真正起点 —— 改超参收益不大，改 state 和 reward 收益巨大。

---

## 8. 名词速查表

| 术语 | 解释 |
|---|---|
| OHLCV | Open, High, Low, Close, Volume，日线五要素 |
| Technical indicator | 由 OHLCV 派生的人工特征（MACD/RSI 等）|
| Long format | 每行一个 (date, ticker) 的"瘦长"DataFrame |
| MDP | 马尔可夫决策过程，RL 的数学抽象 |
| State / Observation | Agent 每步看到的输入 |
| Action | Agent 每步输出的动作 |
| Reward | 每步的即时反馈分数 |
| Policy `π` | 状态 → 动作的映射（一个神经网络）|
| On-policy / Off-policy | 是否能复用旧数据训练；off-policy 样本效率高，需要 replay buffer |
| Lookahead bias | 训练数据里偷看了未来 → 实盘必崩 |
| Backtest | 在历史数据上模拟交易、评估策略 |
| Sharpe ratio | 年化超额收益 / 年化波动，量化业最常用单一指标 |
| Max drawdown | 净值从峰值跌到谷底的最大幅度 |
| VIX | 标普 500 期权隐含波动率指数，"恐慌指数" |
| Turbulence index | 多资产协方差异常分数，衡量"市场是否反常"|
