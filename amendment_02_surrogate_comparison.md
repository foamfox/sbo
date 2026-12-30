# Amendment 02：三变量 NACA4 问题上的代理模型与优化配置比较

日期：2026-10-20。状态：设计文件，未新增模型实现，未运行比较。

前置：[01：m/p/t 扩展](amendment_01_naca4_mpt_extension.md)至少完成 P1–P3；完整流程比较依赖 P4。后续工程外推见 [03](amendment_03_engineering_generalization.md)。

## a. 需求与范围

### a.1 当前能力和新增目标

现有 `surrogate.py` 只实现二维 Constant×ARD Matérn 5/2 GPR，`acquisition.py` 只支持基于均值/标准差的 EI 及 maximin 后备，`optimizer.py` 直接调用 GP 拟合和逐折 LOO。现有留出用于单次最终验证，没有跨模型选型、配对重复或统一汇总能力。01 完成后输入变为三维，仍不能把它当作模型比较框架。

用户确认比较 GPR/Kriging、RBF（径向基函数）和二次多项式响应面，并比较 GPR 核配置；采用“试点，然后正式五次配对重复”，不设总运行时间上限。首版仅用现有 NumPy/SciPy/scikit-learn/joblib，不增加外部训练库。

这些模型在气动优化研究中有使用依据，但这不意味着本项目已确定某个模型最好。[气动形状优化研究，AIAA 2015-0265](https://fun3d.larc.nasa.gov/papers/aiaa-2015-0265.pdf)列举了多项式响应面、Kriging、RBF 等方法。本文把当前零均值/常数趋势的 GP 类实现归入 GPR/Kriging 类，不另计一个同义“Kriging 模型”。

新增两类产物：

1. **预测能力报告**：完全相同训练集、开发折和独立测试请求上的误差、稳定性、成本；概率模型另评估不确定度质量。
2. **完整流程报告**：相同初始数据、物理条件、启动预算及复核规则下的最终可行解、收敛、成功率和成本；模型适配策略另列实验臂。

不要求唯一赢家。预测推荐与优化推荐分别形成；宽域证据不足时推荐范围必须带条件。

暂不实施：神经网络、SVR、随机森林、梯度增强、深度核、多保真、并行批量加点、非 NACA 参数化。不能以“方便以后扩展”为由引入通用工作流引擎。

### a.2 比较层次与归因

| 比较层 | 固定项 | 允许变化项 | 能支持的结论 |
|---|---|---|---|
| P：固定数据预测 | 训练/开发折/测试、预处理协议、输入/目标 | 模型与登记超参数 | 该数据分布、样本规模下的预测比较 |
| O-C：受控完整流程 | 初始数据、均值利用+定期空间探索、候选池与搜索预算、启动预算 | 模型预测及其固定配置 | 共用策略条件下模型的流程表现 |
| O-A：能力适配流程 | 初始数据、物理预算、测试/复核、结果指标 | GPR 使用 EI；RBF/响应面沿用 O-C | “模型+加点策略”组合表现，不能只归因于模型 |

O-C 中每第四个新增成功点使用 maximin，其余最小化预测均值。为隔离模型影响，不启用模型特有的 LOO 超限探索，也不用 EI 停止条件。O-A 的 GP 使用 EI，但周期探索规则相同；旧 LOO 触发策略仅作另行登记的可选消融试验，首批不启用。

原 GP 的 O-C 与 O-A 成对比较，有助于估计加点策略作用。不能把 GP+EI 与 RBF+均值搜索的差异称为“纯代理模型优势”。RBF/响应面不伪造 std=0 后套 EI。

## b. 数学与数值方法

### b.1 统一设计问题与输入输出

复用 01 的 `problem_id=naca4_mpt_cd_cl05_v1`：连续域 `[0,.09]×[.1,.9]×[.01,.99]`，m=0 时 p=.5；固定 Re/M/CL/转捩；最小 CD，无新增力矩/厚度工程约束。

每个模型输入固定边界归一化后的 `U∈R^(n×3)` 与标准精度成功标签 `y∈R^n`。输出原始 CD 尺度的 `mean∈R^q`，以及可选标准差 `std∈R^q`。输入输出大小、单位和能力标记必须检查。

各训练折内使用 `z=(y-mean_train)/s_train`，s 为训练标签总体标准差；s=0 时取 1 并记录常量标签事件。均值还原 `mu_y=mean_train+s_train*mu_z`，标准差还原 `sigma_y=s_train*sigma_z`。GPR 可用 normalize_y=True 的内置等价处理，不再手工还原第二次；适配器测试确保三个模型尺度一致。

### b.2 候选模型及有限配置表

**GPR。** 为什么需要：小样本平滑响应建模并提供概率预测，能够支持 EI。输入为 U/z，输出均值和非负 std。核为 `a*k(r)`，a 为幅值，ARD 距离 `r²=Σ((u_j-v_j)/ell_j)²`：

- Matérn 3/2：`k=(1+sqrt(3)r) exp(-sqrt(3)r)`；
- Matérn 5/2：`k=(1+sqrt(5)r+5r²/3) exp(-sqrt(5)r)`；
- 平方指数（RBF kernel）：`k=exp(-r²/2)`。

注意：“GPR 的 RBF 核”与“RBF 插值模型”是不同方法。各向同性只有一个 ell，ARD 有三个。六个组合形成六个候选配置；每个使用幅值初值 1、边界 [.01,100]，ell 初值 .3、边界 [.05,5]，5 次优化重启，alpha 从 1e-6 开始，仅 Cholesky 失败才按 1e-5/1e-4 回退。回退不是额外隐式调参；其他拟合错误不得吞掉。核能力和尺度处理依据 [scikit-learn 1.5 GPR 文档](https://scikit-learn.org/1.5/modules/gaussian_process.html)。

**RBF 插值/平滑。** 为什么需要：与 GP 的概率建模不同，直接用距离基函数近似响应；可作为小样本确定性对照。

`z_hat(u)=Σ a_i phi(||u-u_i||)+b_0+b^T u`。

通过线性系统求系数，要求多项式矩阵满足秩条件；输出仅均值。首批用 `scipy.interpolate.RBFInterpolator`：cubic 与 thin_plate_spline，均 degree=1；smoothing∈{0,1e-6,1e-3}，共六个配置。距离在单位立方体中计算，smoothing 的值不得解释成原始 CD 方差。奇异系统记录失败，不随机抖动样本或换核掩盖失败。[SciPy 1.14.1 官方接口](https://docs.scipy.org/doc/scipy-1.14.1/reference/generated/scipy.interpolate.RBFInterpolator.html)。

**二次多项式响应面（PRS）。** 为什么需要：提供低成本、易解释的曲面基准，也检验复杂模型是否有必要。

`z_hat=beta0+Σ beta_j u_j+Σ beta_jj u_j²+Σ_(j<k) beta_jk u_j u_k`。

三维共有 10 个系数。以最小二乘拟合；岭正则形式 `||Phi beta-z||²+lambda||beta_nonintercept||²`，不惩罚截距。lambda∈{0,1e-6,1e-3}，三个配置；采用 SVD/稳定线性代数实现，不直接求 `(Phi^T Phi)^-1`。lambda=0 要求满列秩，记录条件数；有正则也必须记录数据退化。输出仅均值；不将回归系数置信区间误作代理预测不确定度。

合计 15 个固定预测候选配置。上述超参数范围是项目建议，先导中可以修改一次并冻结；修改需要新的 `protocol_hash`，不能观察盲测或正式五次结果后再优化配置。

三个模型族的候选配置数和内部计算方式并不相同。这里统一的是预登记的有限搜索和数据使用权限，不声称各族调参计算量相等；逐族报告候选数、拟合总次数、CV成本和核重启成本。正式流程使用已冻结配置，每轮只重新拟合参数，不再搜索核类型、平滑量或岭系数。若另做等CPU调参预算实验，应新建协议，不能混入本次比较。

### b.3 数据隔离、训练规模与选择

定义四类数据，所有方法共享划分：

| 数据 | 用途 | 可否训练/调参 |
|---|---|---|
| `screening_dev` | 01 宽域筛查、样本规模与数值设置校准 | 可用于开发分析；不得包装成正式测试 |
| `train` | 各配对重复的统一初始数据，随后各臂独立新增 | 可训练 |
| `selection_cv` | train 内部固定五折；不是额外气动数据 | 可选择配置；每折独立预处理/拟合 |
| `test` | 新的固定独立请求集合；包含失败请求 | 只用于冻结后审计；不用于重选模型/候选/停止 |
| `verification` | 基准与最后候选的新独立多面元复算 | 不得训练或调参 |

首次选择采用统一五折 CV（交叉验证），训练样本少于可支持稳定分折时标记数据不足；PRS 每折必须有≥10 个且设计矩阵满秩。不能因某模型失败而替它改折。

建议正式初始规模为 64 个 LHS 槽位+01 的4个参考点，去重后目标 68 个成功点。先导基于开发数据的 n=32/64/128 学习曲线及失败率校准；可以选定另一个规模，但所有正式臂相同，变更必须在正式种子运行前冻结。采集成功点需要最多 136 个不同训练请求，受数据采集预算限制；不足时整个配对区组标为初始化失败，不能只给某个模型另补更好的数据。

学习曲线必须使用嵌套开发训练子集和相同开发验证规则；缺少128个有效开发点时，先登记额外采集预算或明确该档缺失，不能假定01的最多80个请求已经提供128个标签。正式每轮重新拟合中的超参数优化仍允许使用该轮训练数据，但核家族、岭系数和RBF平滑量保持冻结。四个固定参考点若有某点因收敛失败而未获得标签，可保留其诊断身份并按统一替补策略补足训练数；若主基准2412关卡失败则区组不能启动。

测试集建议固定 128 个三维 LHS 请求，另加独立 `boundary_diagnostic` 子集（对称翼型、厚度边界）。边界诊断不能混入均匀测试 MAE。请求在全部训练求解前预留；只在所有正式模型、候选及预测文件冻结后解封标签。失败不替补，按参数分层报告覆盖率。宽域有效测试标签少于 40 时，概率校准和全域精度结论均标“证据不足”（建议值，先导校准）；单点指标仍保存。

不同模型预测使用相同的成功测试标签子集。模型在该子集上输出非法值时记录 `prediction_failure`，不为该模型悄悄减少分母。条件误差不能代表未成功求解区域。失败请求的坐标与失败状态不提供给模型打分/调参；只给排除坐标，保持与旧封存协议一致。

先导选型流程：15 配置在开发训练/CV上比较 → 每个模型族最多选一个进入完整流程 → 三次配对试点 → 冻结最终配置及协议 → 五次新种子正式重复。盲测只在冻结后用于审计；若盲测否定精度，记录质量失败，下一研究需新测试集，不能就地重新选赢家。

现有二维25点及已公开六点留出只用于回归和接口演示，不能替代三维正式数据。

### b.4 预测能力指标

令测试残差 `e_i=mu_i-y_i`，统一报告：

- `MAE=mean(|e|)`、`RMSE=sqrt(mean(e²))`、`MaxAE=max(|e|)`，均在 CD 尺度。
- R²，仅测试目标方差大于 `1e-10` 且数量足够时报告；否则 null+原因。
- 各 t 层、m=0 边界诊断的误差与样本数，避免大量某一类成功点掩盖其他区域。
- 拟合失败率、警告、正则回退、CV折失败、相同数据不同模型种子的变化；不能只比较最顺利的一次。
- 拟合、CV、模型保存和预测时间分开；固定候选池批预测计时，记录 CPU、库版本、单线程设置、内存。初次导入/热启动区别写明，至少三次预测计时取中位数；无气动标签复制进入计时。

仅 GPR 增加：

- 50%、80%、95% 名义区间覆盖率及平均区间宽度，区间为 `mu±q*sigma`，q 分别约 .67449、1.28155、1.95996。
- 标准化残差和高斯负对数预测密度 `NLPD=mean(.5*log(2*pi*v)+e²/(2*v))`。
- 记录每个样本的原生 sigma；NLPD 计算下限建议 `v=max(sigma²,(1e-5)²)`，只作数值分辨率下限，并报告截断比例；不得把这个下限伪装成拟合得到的噪声。

覆盖率与宽度一起解释，不能通过无限宽区间声称更好。有限测试的经验覆盖只作校准诊断，可给二项比例区间；空间相关、条件成功筛选限制推断。无概率输出模型的覆盖/NLPD为 null，原因 `uncertainty_not_supported`，不赋零分也不强行比较。

模型选择主要依据训练内 CV 的 MAE、稳定性和成本；若 MAE 差异小于预登记工程尺度（初值1e-5，依据先导面元/重复差校准），可推荐更稳定、成本较低者，并列报告。独立测试用于确认或否定这一推荐的证据，不是再次调参接口。

### b.5 完整流程与公平计算预算

每个配对重复先生成一份共享初始训练数据；各臂从相同数据、相同基准和相同排除坐标开始。序贯样本不能跨臂互相借用。共享仅为降低实际采集成本，不让后运行的臂获得前一个臂找到的点。

统一候选池用01的三维规则。每一轮 k 的池种子相同；因各臂历史不同，过滤后的合法池可以不同，这是算法结果而非不公平。差分进化 maxiter=128、popsize=15、tol=1e-6、atol=1e-12、polish=True、workers=1，并记录真实函数调用数。参数与01一致，不能给某模型更大的搜索预算而不记账。

O-C：

1. 用当前成功标准训练集拟合固定配置；
2. 第4、8…个成功新增点采用到训练集的最大最小距离，其余最小化预测 CD；
3. 比较池中最好合法点与差分进化结果；
4. 执行 XFOIL，成功加入训练，失败留档并排除；
5. 直到达到统一序贯启动预算或明确故障停机。

O-A 的 GPR 在步骤2使用 `EI=I*Phi(I/sigma)+sigma*phi(I/sigma)`，`I=f_best-mu-xi`，xi=1e-5 为先导可校准值；sigma近零取正部。不能用 EI 门槛让它比其他臂更早被记为“已收敛成功”。RBF/PRS 的 O-A与O-C相同，因此不重复执行冒充独立样本。

正式试验以 **80 次序贯 XFOIL 启动**为共同上限，在20/40/60/80次记录 best-so-far。一次重试占一次启动，失败消耗预算；不得按“成功点达到80”分配预算。初始数据成本计入总横轴，序贯横轴另给。达到预算后允许冻结、复核，不要求“正常EI收敛”才能进入验证。

v2的 `comparison_fixed_budget` 模式必须显式关闭旧的“最多12个成功序贯点”“35个计划有效标准设计”和EI提前停止；只保留共同启动上限、与之相容的不同设计上限及故障保护。预算可能恰在第一次失败后耗尽，此时不得越限启动重试；记录 `budget_incomplete_evaluation`，已有候选仍可用独立预留预算复核。20/40等检查点若落在一个评估的重试中，使用该时刻此前已提交结果，不能把随后成功的结果向前填入曲线。

为观察宽域算法行为，正式比较不使用旧“连续3个最终失败/10点失败率>20%”作为优化效果停止条件；仍完整记录这些诊断。环境错误、数据损坏、拟合不可恢复、候选池耗尽或人工复查待决立即停止。此政策在所有臂相同；不将故障停机视作普通预算完成。不得以模型拟合失败为由静默换成另一个模型。

均值或 EI 单次打分非法可按登记规则 maximin 后备并记录；整轮模型无法拟合则 `model_failed`，不能靠持续 maximin 掩饰模型失效。后备占比是比较指标。

**预算双账：**

- `physical_launches`：机器实际启动数，共享初始数据只实际采集一次。
- `charged_launches`：每个算法臂被计入的初始数据原始启动成本+本臂序贯成本+本臂独立复核成本；用于算法公平比较。
- 共享数据导入不伪造本地 attempts 或修改旧账本，用源 manifest 的启动凭据计算 charged 值。
- 所有缓存命中、重试、筛查、模型调参、测试采集、复核分别记账；测试不计入优化预算，但计入整个研究成本。

建议单臂预算：序贯80、复核预留24、含共享成本的 charged 总上限400。初始数据采集独立上限300；测试128请求最多256次启动，另列测试任务上限300。若某配对初始数据成本超过预设可用空间，使400不能容纳80+24，应在任何臂启动前将该区组标初始化预算不足，不对某臂单独加额。

这些是有限硬限，不是保证会用满。五次正式重复、最多四个独特流程臂（GPR O-C/O-A、RBF O-C、PRS O-C），序贯与复核成本上限为 `5*4*(80+24)=2080` 次实际启动，另加五份初始数据、共享测试和先导成本。无时间上限也必须在开跑前输出这一成本清单。先导三次不计入正式五次。

### b.6 重复试验、随机性与最终结论

建议种子根：先导三个区组 42001–42003；正式五个区组 43001–43005；共享盲测 44001。用 `SeedSequence` 按固定角色编号派生 DOE、模型、CV、池和搜索子种子；同区组所有臂共享 DOE/CV/池角色，模型角色按登记表固定。保存完整派生表，不依赖执行顺序或 Python hash。

“配对”指同一个区组内共享初始数据及外部条件，不意味着各臂后续训练集相同。模型预测比较 P 始终使用该区组的同一初始快照；最终各臂自适应数据的误差另列为“流程末端代理诊断”，不得混作受控预测比较。

每次终止先冻结模型、数据、标准最好候选和两个复核候选，再解封测试；正式研究可延迟到全部五个区组均冻结后统一解封。最终独立复核遵循01：标准最佳与复核最佳分开，收益在同一240面元精度比较。

完整流程核心指标：

| 指标 | 定义 |
|---|---|
| 流程完成率 | 完成预算终止或登记正常终止且有完整独立复核记录的次数 / 计划次数 |
| 最终候选可行率 | 至少一个非基准候选通过独立复核的次数 / 计划次数 |
| 认证改善成功率 | 候选改善大于双方 epsilon 之和的次数 / 计划次数 |
| 解质量 | 复核最好候选 CD240、推荐设计 CD240、相对基准改善分别列出 |
| 收敛表现 | 按启动计数的标准 best-so-far；阈值达到成本；不得拿未复核曲线称认证收益 |
| 失败成本 | 几何拒绝、求解失败、重试、模型失败、后备与暂停次数 |
| 计算成本 | physical/charged 启动、XFOIL秒、拟合/CV/搜索秒、总墙钟时间 |

无候选合格时 `best_verified_candidate=null`，若基准通过可推荐基准；不能用“推荐了基准”冒充候选可行成功。失败区组保留在成功率分母中；解质量统计在有值子集报告并注明 n，同时逐区组列失败，避免幸存者偏差。两臂都有值才计算配对 CD 差，另列配对缺失。

五次数据报告全部个体、均值/标准差、中位数/四分位范围、配对差和成功率分子/分母。五次不足以强证统计显著性，置信区间仅探索性；不得只报最好种子。既往三次试点与正式五次不合并成“八次独立正式验证”。

优先顺序：证据完整/可行性与成功率 → 同预算解质量 → 计算成本。可按条件推荐，例如“在可成功求解区域内，GPR+EI具更好解质量，PRS推理成本更低”；不跨未验证工况宣称通用赢家。

## c. 程序代码文件规划与接口架构

### c.1 文件计划

| 文件 | 变化及职责 |
|---|---|
| `surrogate.py` | 保留旧 fit_gp/load_model 导出；新增最小统一预测契约和工厂 |
| 新增 `surrogate_models.py` | GPR/RBF/PRS 适配器与固定配置目录；只有三类，不建动态插件系统 |
| `fitting.py` | 参数化模型拟合与CV；旧 LOO 分支保留，比较模式使用统一五折 |
| `acquisition.py` | `mean_explore` 与 `expected_improvement` 策略；能力检查早于求解 |
| `optimizer.py` | 模型工厂替代直接 fit_gp；预算停止、冻结与验证入口不依赖EI存在 |
| `config.py` | v2 surrogate/acquisition/comparison 字段及组合校验 |
| `scripts/01_preflight.py` | v2预检按所选模型执行合成拟合/预测探针；依赖探针不访问正式标签 |
| `store.py`、`records.py` | 导入数据来源、charged成本和分区权限；不伪造实际 attempts |
| `verification.py` | 可选 sigma、覆盖不足、固定测试失败分母；保留旧六点协议 |
| `reporting.py` | null指标原因和不同实验层分开呈现 |
| 新增 `comparison.py` | 数据快照校验、配对区组计划、结果汇总；不重复实现优化器 |
| 新增 `scripts/09_compare.py` | plan / prediction / optimize / summarize 子命令，串行调度 |
| 新增 `configs/comparison_naca4.yaml` | 数据、配置表、种子、预算、冻结规则 |
| 新增 `tests/test_model_adapters.py`、`test_comparison_protocol.py` | 适配器、泄漏、预算、公平性和失败汇总 |

调用关系：09 → comparison → 已有 fitting/optimizer/verification；optimizer → 模型工厂、acquisition、Evaluator。模型与采集不得调用 XFOIL；报告不得重训模型。

### c.2 接口契约

```text
ModelSpec:
  family: gpr | rbf | prs
  config_id: immutable string
  hyperparameters: validated mapping

Prediction:
  mean: float64[q], original CD
  std: float64[q] | null
  uncertainty_kind: gaussian_predictive | none

fit_surrogate(data: TrainingData, spec: ModelSpec, context) -> FittedSurrogate
FittedSurrogate.predict_normalized(U[q,d]) -> Prediction
FittedSurrogate.x_train -> defensive copy of U[n,d]
FittedSurrogate.capabilities -> {predictive_std: bool}

propose(model, config, excluded, *, f_best, iteration, ...) -> Proposal
  Proposal.score_name: predicted_cd | expected_improvement | maximin_distance
  Proposal.score_value, predicted_cd, sigma_cd(optional), reason, seeds, pool_hash

evaluate_predictions(dataset_manifest, frozen_predictions) -> Metrics
summarize_study(study_dir) -> Summary
```

训练输入继续携带 eval_id、来源、physical_context_hash、dataset_hash 和分区。不同模型 config_hash 可以不同，但物理上下文必须相同；不能简单放宽旧 `prepare_training_data` 的“同配置”检查。v2 使用显式导入校验后的 TrainingData，v1仍原样严格检查。

异常约定：输入/能力不匹配在计划阶段报 `ConfigurationError`；拟合失败统一 `SurrogateFitError` 附失败尝试，禁止隐式模型切换；预测非法报明确 `PredictionError`；证据/哈希损坏作为不可继续错误；预算用尽沿用 `BudgetExhausted`。RBF/PRS 没有 std 时，EI配置应在任何求解前被拒绝。

序列化 v2 使用 `model.joblib` 和 `metadata.json`，metadata含模型类、配置、变量/目标、能力、训练/物理哈希、预处理参数、版本、种子、warnings与文件哈希。旧 `gp.joblib` 及 SURROGATE_VERSION 的加载逻辑保留；只有核验过的本地文件才能反序列化。

### c.3 配置与结果协议

比较配置引用01的 problem 配置，不复制另一套几何/求解逻辑。示意：

```yaml
comparison:
  study_id: naca4_models_v1
  problem_id: naca4_mpt_cd_cl05_v1
  pilot_replicates: 3
  final_replicates: 5
  cv: {method: kfold, folds: 5, shuffle: true}
  initial_lhs_points: 64
  test_requests: 128
  sequential_launch_budget: 80
  checkpoints: [20, 40, 60, 80]
  tracks: [prediction, controlled_optimization, adapted_optimization]
  initial_failure_policy: fail_paired_block
  test_failure_policy: retain_without_replacement
```

完整 schema另须写入模型配置目录、数据源与种子、共享成本、预留预算、固定参考点、搜索参数和质量门槛。`protocol_hash` 覆盖这些选择；硬件元数据独立记录，避免换机器导致物理数据身份变化，但计时跨机器不可直接排名。

目录约定：

```text
runs/studies/<study_id>/
  protocol.frozen.yaml, protocol.json
  datasets/<dataset_id>/manifest.json, requests.csv, train.csv, test-sealed.*
  blocks/<replicate_id>/block.json
  arms/<arm_id>/<replicate_id>/run-link.json
  predictions/<config_id>/<replicate_id>.csv
  comparison.csv, comparison.json, comparison.md, figures/
runs/<run_id>/  # 各臂仍使用原有运行目录及SQLite/attempts结构
```

`test-sealed.*` 是程序访问隔离，不宣称磁盘加密。阻止拟合/调参/候选选择路径读取；解封有事件和冻结摘要。

每行结果至少包含 `study_id/problem_id/protocol_hash/arm_id/model_config_id/replicate_id/run_id/dataset_hash/physical_context_hash/seeds/status/failure_reason`、实际与计入成本、最佳标准/复核/推荐ID、指标及缺失原因。`arm_id` 同时编码模型配置和加点策略，避免把组合结果混为模型结果。

共享数据 manifest 记录原始会话只读位置和哈希、请求与重试数、成功/失败、全部预留坐标；导入按证据验签后创建来源引用。不得复制已完成 M5 的旧账本再改配置或解除冻结来伪造独立重复。

共享初始化包括独立验证过的主基准和训练数据接收凭据；各臂将这些凭据登记为初始化来源，使旧的阶段前置检查有明确v2替代，而非伪造“已执行01–03”的记录。本臂独立最终复核仍启动新进程，不共享其他臂的复核结果。某臂最终模型损坏或拟合失败时，可单列复核已有候选，但其预测审计记失败、流程完成率不得计成功。

## d. 分阶段实施计划

| 阶段 | 目标/前置 | 文件与任务 | 可运行检查及完成标准 |
|---|---|---|---|
| 02-P1 | 统一模型与预处理；依赖01-P1/P2 | surrogate_models/surrogate/fitting/config | `python -m pytest tests/test_model_adapters.py`；15配置可登记、能力检查、原尺度、每折隔离、序列化通过 |
| 02-P2 | 固定数据预测比较；依赖01-P3、02-P1 | comparison/09/store/verification | `python scripts/09_compare.py plan --config configs/comparison_naca4.yaml`；无求解输出冻结计划与成本；prediction生成CV/预测文件且测试未解封 |
| 02-P3 | 三次配对试点并冻结正式协议；依赖01-P4、02-P2 | acquisition/optimizer/comparison/reporting | `python scripts/09_compare.py optimize --study-id <id> --phase pilot`；三次区组、受控/适配臂记录齐全，选型只用开发证据 |
| 02-P4 | 正式五次与统一报告；依赖P3冻结 | 同上及汇总/验证 | `python scripts/09_compare.py optimize --study-id <id> --phase final`，随后 `summarize --study-id <id>`；五次全部列出、失败计入分母、最终复算和盲测冻结顺序可审计 |

09 中 `prediction` 接受 `--study-id` 和 `--phase`；在模型/协议未冻结时只能产生CV与封存预测，不能解封最终测试。正式最后阶段由验证入口执行解封。命令为拟定接口，不是当前已可运行功能。

耗时较长可以显式中断/恢复，不能靠新 run-id 丢弃失败重跑并挑最好结果。正式试验重跑若由环境故障引起，保留原记录与排除依据，对全部比较臂应用同一规则。

## e. 验证与验收标准

### e.1 软件验收

- 完整保留01及现有v1回归；新增模型不改变旧默认GP计算路径。
- 用已知二次合成函数验证PRS恢复，在满秩无噪声、lambda=0时测试点绝对误差≤1e-10；该阈值只针对合成软件测试，不是气动精度目标。
- RBF零平滑在数值条件良好样例上训练点残差≤1e-10；对秩亏/重复点明确失败。GP原尺度均值/标准差与库直接计算在数值容差内一致。
- 不确定度缺失序列化为null，EI拒绝不支持模型；不得将没有std解释成sigma=0。
- CV预处理只用当前训练折；故意注入测试ID、错误物理哈希、错误维度必须失败；记录级来源可追溯。
- 计划阶段对所有臂校验相同初始dataset_hash、物理条件、启动预算、候选池生成策略和验证规则。
- 共享导入不增加 physical_launches；每臂 charged_launches准确包括源数据采集成本。重试/缓存/复核计数用可控假求解器验证。
- 固定种子和输入下配置、划分与候选可复现；数值库版本、线程数固定。不跨不同BLAS/机器要求二进制逐字节一致。
- 任何最终预测结果不得触发调参、重新挑候选或改停止规则；损坏证据阻止有效报告。

### e.2 数值与比较验收

- 所有配置均有结果或明确失败原因；不能只保存优胜者。测试各模型分母一致，成功率包含所有计划区组。
- 每个实验臂记录同预算检查点；提前故障后的曲线终止，不能用未发生求解插值冒充完成。在统计图中可显示最后观察值延续，但必须虚线标记“停机后无新评估”。
- 解质量仅对同精度、同物理条件的独立复核结果排名；只有标准预测改善时不能认证。
- MAE/RMSE不要求优于旧GP；核或模型表现较差也是有效研究结果。
- GPR覆盖率目标不是机械要求“95%恰好覆盖95%”：报告覆盖/宽度/样本量/下限截断与失配；校准阈值须先导冻结，未校准时不作合格认证。
- 不把三个试点或五个正式种子的最好一次当推荐依据。每次原始记录和失败说明可重建汇总表。
- 基准复核失败、广域测试覆盖不足、模型故障与没有认证改善分别报告。可以得出“目前无充分证据推荐唯一配置”。
- 推荐必须写明适用的参数域、成功标签分布、训练规模、流动工况、加点策略和预算；迁移到03的新目标/工况需要重新检查，不能直接复制“赢家”结论。
