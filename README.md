# 周期驱动股债配置 + 多周期滚动回测

基于宏观投资时钟、市场状态与谱分析（低权重）识别周期，在 **左侧价值** 与 **右侧突破** 模式间切换，配合 **511010 国债 ETF** 动态仓位与行业分散选股。

## 特性

- **双交易模式**：left（价值+超跌）/ right（突破+趋势）/ blend（50/50 得分）
- **差异化风控**：左侧宽止损（-12%）、右侧紧止损（-6%）+ 移动止损；右侧确认突破可加仓、追高过滤
- **调仓节奏**：left 约 20 日、right 约 5 日、blend 约 10 日检查；条件未满足可不交易
- **防未来函数**：指标 `shift(1)`、信号 T 日收盘、**T+1 开盘**成交
- **参数固定**：见 `config.yaml`，禁止全样本寻优

## 安装

```bash
cd cycle-multi-asset
pip install -r requirements.txt
```

## 运行回测

```bash
# 全样本（首次会拉取 AKShare 数据并缓存到 data/cache/）
python run_backtest.py --start 2015-01-01

# 样本外
python run_backtest.py --oos-only

# 快速冒烟（2020–2024，40 只股票，合成数据，无需网络）
python run_backtest.py --quick

# 使用 AKShare 实盘数据（需网络；企业代理若 SSL 失败请在本机配置证书）
python run_backtest.py --start 2015-01-01 --end 2024-12-31

# 离线合成数据验证逻辑
python run_backtest.py --offline --start 2020-01-01 --end 2024-06-30

# Walk-Forward 分段指标
python run_backtest.py --start 2015-01-01 --walk-forward
```

## 输出

`reports/` 目录：

| 文件 | 说明 |
|------|------|
| `equity_curve.csv` | 净值序列 |
| `regime_timeline.csv` | 周期、trade_mode、股债目标权重 |
| `rebalance_log.csv` | 检查日是否调仓及原因 |
| `stop_loss_log.csv` | 止损与右侧加仓 |
| `industry_exposure.csv` | 行业权重 |
| `summary.json` | 全样本 / 样本内 / 样本外指标 |
| `backtest.html` | 净值与回撤图 |

## 测试

```bash
python tests/test_no_lookahead.py
python tests/test_pit_universe.py
```

## 局限

- 沪深300 成分股 PIT 采用按月快照近似；历史成分变更以当前列表按月回填，实盘前建议接入更完整的历史成分数据。
- 首次下载依赖 AKShare 网络与接口稳定性。
- 回测结果不构成投资建议。
