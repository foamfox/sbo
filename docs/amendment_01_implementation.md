# Amendment 01 实施与验收

实现依据根目录的 `amendment_01_naca4_mpt_extension.md`。v1 配置、缓存键和设计 ID 保持原算法；v2 使用独立的严格配置与 `mpt-ledger-v3` 账本。此页区分代码测试与真实数值试验。

## P1：设计、配置、几何和采样

- `src/sbo/design.py` 提供 `DesignSpec`、`DesignRecord`、规范化物理身份和公共向量访问函数。
- v2 接受有序 `[m,p,t]`，拒绝旧 `design.t` 或同时提供 `gp`；模型设置明确写在 `surrogate.settings`。
- 先校验请求边界，再将严格 `m=0`（含负零）的 p 规范为 .5；近零正弯度保留。请求值通过事件保存，规范值用于缓存、距离、训练和导出。
- 归一化与 LHS/Sobol 支持 NxD，空数组保留维度。原 v1 几何字节和哈希保持一致。

```powershell
python -m pytest tests/test_config.py tests/test_geometry.py tests/test_design_mpt.py -p no:cacheprovider
```

## P2：评估、账本、参考数据和固定测试请求

- v2 设计表增加 x/u JSON、u_t 和设计空间哈希；结果包含 problem_id 与 physical_context_hash。配置身份仍参与缓存，不跨试验隐式复用。
- 对称请求保留独立审计事件，成功样本只保留一个物理身份。几何无效记录为 `geometry_invalid`，不启动求解、不填惩罚 CD。
- 每次启动前检查总预算、序贯预算和最终预留。恢复使用已提交请求与尝试，不能重新抽样或重置额度。
- 初始计划预留固定测试坐标；测试失败留在原槽位，训练失败受提议数上限控制后才替补。
- `data/reference/naca4-reference-manifest.json` 将参考几何与具体三元组绑定。2412 有既存独立坐标及哈希；其余三个参考仍明确为外部数据待补充，只允许解析检查。创建 v2 实验时冻结参考 manifest 哈希。
- 输出 `design-requests.csv`、`coverage.json` 和 `datasets/manifest.json`；失败标签为空，SQLite 保持事实源地位。

```powershell
python -m pytest tests/test_mpt_pipeline.py -p no:cacheprovider
```

## P3：独立宽域筛查

```powershell
python scripts/08_screen_domain.py --config configs/naca4_mpt.yaml --run-id mpt_screen_new
python scripts/08_screen_domain.py --run-id mpt_screen_new --resume
```

入口先执行真实预检和基准关卡，然后按固定顺序评估 64 个 LHS、4 个参考和 12 个边界诊断请求，规范化后去重。失败不替补，不应用连续失败保护来截断地图；总启动硬限为 200，包含预检和基准。每点仍最多两次尝试，60/120 秒超时不变。

`domain-screening.json/csv/md` 包含全部请求、尚未完成请求、分层计数、几何面积/尾缘间隙/坐标范围、启动数、复查与超时。全域成功率的分母单独保留 64 个 LHS，不把参考或边界诊断混入估计。校准状态不会因为筛查程序结束而自动变为通过。

`needs_review` 按架构 b.4/b.6 保存并暂停。复查时必须提供实际决定和理由，例如：

```powershell
python scripts/08_screen_domain.py --run-id mpt_screen_new --resume `
  --review-eval-id eval_ID --review-decision reject --review-reason "具体检查依据"
```

不能仅为跑完地图而自动接受异常点。用户后来明确授权：对仅因 `|迎角|>8°` 或 `CD>.05` 触发的点，逐点记录同一拒绝理由后继续；授权原文和逐点应用事件保存在 SQLite。未覆盖的异常仍须暂停。

## P4：GP/EI、冻结、独立复核与报告

- GP 保留逐折重新拟合和原 CD 尺度；ARD 长度尺度为三维。先导学习曲线允许在 `protocol.mode=screening` 下使用保留原 `purpose=screening` 的已验收标准点，模型明确标记 `pilot_calibration_only`；正式/功能试跑配置拒绝此用途，留出和复核标签始终不能训练。
- 默认池包含 4096 个三维 Sobol、六面各 256 个二维 Sobol、角点，以及 65 个对称厚度点；规范化后去重并记录实际大小与哈希。DE 在单位立方体运行，其数值参数显式配置。
- 序贯失败和重试计入 80 次启动上限；历史包含 t、阶段启动数、请求/有效/失败累计和停止原因。失败保护单列为 `failure_guard`。
- 冻结模型、训练身份和候选后才开放测试标签。固定请求分母、成功标签数和成功比例与条件误差一并报告；有效测试不足时给出 `insufficient_test_evidence`。零成功测试标签也能输出 null 指标和诊断。
- 只从训练点选候选，不足两名时复核已有候选。独立 160/200/240/200-repeat 槽位保留固定新 eval_id；不将复核数据用于训练。报告及推荐几何保留可变 t。
- `src/sbo/protocol.py` 提供 `freeze_protocol()`：完成先导后，调用者为训练数量、复查阈值、LOO、面元/重复门槛和失败保护提交明确依据。函数保存不可覆盖的 `protocol-calibration.json`，返回正式配置。创建正式 run 前核验先导、校准、物理设置和协议哈希；未完成先导不能冻结。`functional_trial` 仅供功能试跑，报告不将其标为正式已校准比较。

正式配置生成示例（`decisions.json` 必须包含实际校准理由与证据）：

```python
import json
from pathlib import Path
import yaml
from sbo.config import load_config
from sbo.protocol import freeze_protocol

decisions = json.loads(Path("decisions.json").read_text(encoding="utf-8"))
config = freeze_protocol("runs/mpt_screen_new", load_config("configs/naca4_mpt.yaml"), decisions)
Path("configs/naca4_mpt_trial.yaml").write_text(
    yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
```

`decisions` 的键为 `training_sample_count`、`review_thresholds`、`loo_thresholds`、`panel_repeat_thresholds`、`failure_guard`；每项含非空 `reason` 和 `evidence`。需要校准参数时，先修改传给 `freeze_protocol` 的配置副本，正式运行后不得回改。

```powershell
python scripts/01_preflight.py --config configs/naca4_mpt_trial.yaml --run-id mpt_trial_new
python scripts/02_baseline.py --run-id mpt_trial_new
python scripts/03_doe.py --run-id mpt_trial_new
python scripts/04_fit.py --run-id mpt_trial_new
python scripts/05_optimize.py --run-id mpt_trial_new
python scripts/06_verify.py --run-id mpt_trial_new
python scripts/07_report.py --run-id mpt_trial_new
```

测试完整软件闭环：

```powershell
python -m pytest tests/test_mpt_optimization.py tests/test_mpt_protocol.py -p no:cacheprovider
python -m pytest -m "not integration" -p no:cacheprovider
$env:SBO_MPT_INTEGRATION='1'
python -m pytest -m integration -p no:cacheprovider
```

专项闭环测试中的气动输出来自隔离 fixture，仅检验软件行为；真实 m/p/t 集成测试检验对称缓存、可变厚度和硬退出恢复。它们不能替代宽域先导或正式试验的数值验收。

## 本次真实证据

`runs/amendment01_readonly_backup/` 保存修改前主实验核心文件；`runs/amendment01-legacy-readonly-check.json` 记录只读核验。原主实验账本、配置、manifest、报告和基准几何哈希保持一致。

`mpt_screen_20261020_01` 的所有数值预检通过，但 Conda 的显式导出器拒绝可编辑安装包，因此该 run 按失败保留。预检新增了分别保存 Conda 显式包锁和 pip 清单的兼容路径；随后以新 run-id 重跑。

`runs/mpt_screen_20261020_02/` 已完成全部 80 个固定请求：27 成功、39 求解失败、14 经显式授权拒绝；累计 135 次启动，低于 200 次硬限。64 个均匀 LHS 中有 23 个通过，成功比例为 35.94%。较厚层的失败与复查明显增多，诊断点不计入均匀域成功率。

第 12、14 点分别由用户明确拒绝；用户随后授权对仅因 `|迎角|>8°` 或 `CD>.05` 触发的后续点逐点拒绝并继续。每次决定、测量值、触发标志和理由均已入库。没有自动接受异常值。

`calibration/learning-curves.json/png/md` 记录 6/10/16/27 点的独立重拟合 LOO。27 点 MAE 约 .001784，宽域代理准确性尚未建立。协议冻结在 `protocol-calibration.json`，并生成 `configs/naca4_mpt_trial.yaml`：

- 初始目标 16 个有效点（12 个 LHS 槽位加 4 个参考），最多 72 个训练提议；依据均匀 LHS 成功率的 Wilson 95% 下限 .252884 进行成本规划，另以 16 点作为单次功能试跑的规模上限。Wilson 下限在此仅作为名义成本规划启发量，不宣称对固定 LHS 设计具有严格的二项覆盖保证。
- 固定测试仍为 32 个请求、失败不替补；独立测试 MAE 验收门槛及最终面元/重复关卡不变。
- LOO 探索触发门槛取旧门槛与先导 16 点 LOO 绝对残差 95% 分位数的较大值（约 .014708）；它只控制探索，不作为独立准确性认证。
- 连续失败保护设为先导最长失败串 8 加 1；完整窗口失败率限制按同一 Wilson 下限规划。序贯阶段最多 12 次实际启动，最多 8 个成功新增；总启动上限仍为 300、复核预留仍为 24。

这是冻结的单次功能试跑协议，不是多模型比较或全域可靠性认证。先导筛查报告是校准前快照，其中的 pending 状态由后续 `protocol-calibration.json` 的冻结记录承接，不改写源报告以避免破坏其哈希。

`runs/mpt_trial_20261020_01/` 已通过真实预检、基准、DOE 和初始 GP/LOO：16 个有效训练点用了 44 个不同训练请求；32 个固定测试请求中有 13 个有效、19 个失败，均未替补。

真实序贯阶段为 6 个新设计启动了 12 次尝试，全部失败，按 `sequential_launch_budget` 停止；总启动为 139，不同标准设计为 82，24 次最终复核预留未动用。提议集中在 p≈.9、t≈.01、m≈.023 的邻近区域，失败原因是目标点不收敛或进程超时，不能解释为已证明气动不可行。

没有成功序贯新增点，没有产生 `iter_001`；模型保留 `iter_000`。06 的 M4 质量前置检查拒绝解封测试与开展最终复核，07 已输出诊断报告。没有输出已复核的新推荐，也没有放宽本次门槛、增加本次预算或重新抽样以制造通过。

该轮结论：P1–P4 的实现和软件闭环测试完成；P3 真实先导与协议冻结完成；P4 的真实数值闭环验收**未通过**。该负结果及全部原始失败会话均保留，不能将软件测试通过写成真实数值试验通过。2026-10-23 的重新检查、失败恢复修复和独立复验见 [P1–P4 复查记录](amendment_01_recheck.md)。

本次共覆盖并通过 336 个唯一测试项：322 项非集成测试、14 项集成测试。其中 320 项非集成测试完成一次整套回归，随后新增的 2 项预算/配置边界测试单独通过；相关改动另有针对性重跑。开发中失败的旧 JUnit 记录保留，由后续成功结果明确覆盖。

测试清单、逐项最终状态、源文件哈希、旧实验只读核验及真实数值结果以 `runs/amendment01-validation.json` 为准，JUnit 明细保存于同目录的 `amendment01-*.xml`。
