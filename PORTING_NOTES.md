# MATLAB → Python 移植说明（decision_sim → python_sim）

本目录是 `F:\顾鑫论文\decision_sim` 全部 MATLAB 程序的 Python 等价实现，
以及 Python 侧独立运行的仿真结果、证据链与论文图。

## 文件对应表

| MATLAB 源 | Python 对应 | 说明 |
|---|---|---|
| dec_params.m | dec_params.py | 参数 1:1；struct→dict，列向量→(n,)，历史→(N,k) |
| Model_Dynamic_Dec.m | model_dynamic_dec.py |  plant 动力学 |
| ptfdo_step.m | ptfdo_step.py | 两阶段预设时间模糊观测器 |
| cbf_residual_eval.m | cbf_residual_eval.py | 解析端点选择，NaN/Inf 守卫一致 |
| cbf_qp_filter.m | cbf_qp_filter.py | quadprog → 自实现 Mehrotra 内点法（见下） |
| qp_last_iterate_accept.m | qp_last_iterate_accept.py | 退出状态不参与接受 |
| scheduler_step.m / scheduler_rg.m | scheduler_step.py / scheduler_rg.py | 三段 σ / bang-bang |
| critic_step.m | critic_step.py | 可选 critic 诊断 |
| run_decision_sim.m | run_decision_sim.py | 851 行主循环完整移植 |
| certcheck_r2.m | certcheck_r2.py | 轨迹专属检查；lyap→scipy.solve_lyapunov |
| scheduler_table_export.m | scheduler_table_export.py | 32×22 校验 |
| run_revision_experiments.m | run_revision_experiments.py | baselines/gating/sensitivity/burstgap/morphmodel/timing |
| run_montecarlo.m | run_montecarlo.py | 200 次固定种子，分块+merge |
| run_r2_campaign.m | run_r2_campaign.py | 阶段编排 |
| test_r2_numerics.m | test_r2_numerics.py | 确定性回归套件 |
| export_campaign_evidence.m | export_campaign_evidence.py | 独立同源审计 |
| plot_paper_figs.m | plot_paper_figs.py | 7 张单栏论文图（matplotlib 矢量 PDF） |
| plot_architecture.m | plot_architecture.py | fig1 架构图 |
| run_campaign_stable.m | run_campaign_stable.py | WB_* 阶段入口（Python 无需 GBK 批处理包装） |
| formal_campaign_runner.py（宿主） | formal_campaign_runner.py | 串行 fail-closed 编排，改为调用 Python 阶段入口 |
| certcheck.m | legacy/certcheck.py | 旧版；保留原有 eps_d 缺陷语义（见下） |
| plot_figures.m | legacy/plot_figures.py | 旧版双栏图 |
| run_all_cases.m | legacy/run_all_cases.py | 旧版 8 工况（ADP 开启的旧配置） |
| run_b6_fix.m | legacy/run_b6_fix.py | 旧版 B6 修正 |
| run_final_campaign.m | legacy/run_final_campaign.py | 旧版总流程 |
| read_rev_results.m | legacy/read_rev_results.py | 旧版文本报告 |

`matlab_stable.cmd`、`run_decision_sim_stable.cmd`、`matlab_stable_support.ps1`
是 MATLAB 启动器（规避中文路径与 R2021a 堆故障），Python 无对应需求，
由 `run_campaign_stable.py` 直接承担阶段入口职责。

## 与 MATLAB 的已记录差异

1. **QP 求解器**：MATLAB `quadprog('interior-point-convex')` 替换为自实现
   Mehrotra 预测-校正原始对偶内点法（4 变量、32 不等式行 + 有限箱）。
   状态语义：+1 收敛、0 迭代预算耗尽、-1 非有限、-2 数值不可行。
   采用相对互补容差与尺度感知内点初始化；返回前投影回硬箱去除舍入越界
   （对应 MATLAB 内缩箱保证）。调用方仍独立复核硬残差与物理力矩箱。
   **保真度已实测**：nominal/stress 的 rmse、rmse_ss 与 MATLAB 归档
   `r2_nominal.mat`/`r2_stress.mat` 逐位一致；delta_max 差 <3e-14。
2. **求解器状态计数**：MATLAB nominal/stress 各有 1 个
   `qp_nonpositive_exit_cycles`（quadprog 状态语义），Python 为 0。
   该计数是诊断量，不改变接受/拒绝判定（两者均由独立残差复核决定）。
3. **随机流**：NumPy PCG64（MC seed 2026、回归 seed 20261202）替代
   MATLAB Mersenne Twister。抽样协议、区间、抽取顺序与重放校验完全一致，
   但逐条抽样值不同；MC 统计量以 Python 自身审计批次为准，不得与
   MATLAB 值混用。
4. **宿主计时**：`qp_time` 为 Python 进程实测（桌面宿主），与 MATLAB
   批次不可比；论文 timing 一律引用 Python 审计值。
5. **prctile**：按 MATLAB 语义自实现（分位位置 (i-0.5)/n 线性插值）。
6. **结果格式**：.mat → .npz（每顶层变量 pickle object array），
   由 evidence_io.save_result/load_result 封装；CSV 导出/读回容差
   `abs(A-B)<=1e-12*max(1,abs(B))`，NaN 位置与符号无穷必须一致。
7. **旧版 certcheck 缺陷保留**：certcheck.m 引用 `P.eps_d`，而
   dec_params 只定义 `eps_h`；legacy/certcheck.py 保留同样的
   AttributeError 语义，不悄悄修复。现行证书是 certcheck_r2.py。
8. **回归顺序适配**：test_r2_numerics 的故障注入 MC 需要清单；
   MATLAB 依赖历史批次遗留清单，Python 在全新目录时先建立
   regression 清单（不改变任何科学语义）。
9. **绘图**：matplotlib(Agg) 矢量 PDF 替代 exportgraphics/print；
   默认输出 python_sim/figures（MATLAB 写 ../TAES_latex/figures，
   论文替换在更新论文时进行）。fig8 参考线用当前轴范围，与 MATLAB 一致。
   matplotlib 3.11 API 差异：`Axes.boxplot(labels=...)` 已移除，
   改用 `tick_labels=...`。单栏 8.8 cm 下的排版适配（不改变数据）：
   fig1 标签字号按实测宽度下调（10→8.5/8/7.5/6.5），u* 箭头起点
   移到 Torque 框底边；fig4/5/7 标题缩短避免相邻面板标题重叠；
   fig6 增高至 18 cm、x 轴只标端点刻度、双 y 轴科学计数；
   fig7 Bellman 误差 y 轴科学计数（原始量级 ~5e5）。
   全部 8 张图已在批次外用批次 2 数据预渲染并逐张目检通过。

## 证据纪律（与 MATLAB 版相同）

- 19 个受追踪 Python 源文件的 SHA-256 清单绑定每个结果文件；
  源码任何变化都使旧结果失效，不得并入新批次。
- 进程退出码 0 不等于实验通过；必须核验日志标志
  （TEST_R2_NUMERICS_PASS / CAMPAIGN_EVIDENCE_AUDIT_PASS /
  STABLE_STAGE_SOURCE_RECHECK_PASS 等）、数据文件与清单。
- 单周期数值验收、整条轨迹完成、经验任务成功、严格安全证书是四个
  不同概念；`envelope_certified` 恒为 False（仅采样检查）。
- 全域可行性、采样间 reachability、完整 ISS 小增益谱半径、嵌入式
  实时性、critic 收敛均未证明，相关常量保持 NaN。

## 公式修正：certcheck_r2.py 的双幂次到达界（批次 4 已同步）

论文 Lemma 1 经数学复核后修正为：令 $y=V^{r/2}$，则 $r$ 在变量替换后
**完全消去**，得 $\dot y\le-\frac{\pi}{2T}(a+by^2)$，积分上界为
$t_v<T/\sqrt{ab}$（原稿写作 $2rT/\sqrt{ab}$，多了一个 $r$ 因子）。

`certcheck_r2.py` 已同步修正（原第 49/51 行）：

```python
# 修正前（旧式，含多余 2*r1 因子）
r['pt_reach_bound']   = 2 * P['r1'] * P['Td'] / math.sqrt(pt_a * pt_b)
r['pt_formula_bound'] = 2 * P['r1']          / math.sqrt(pt_a * pt_b)
# 修正后（现行）
r['pt_reach_bound']   = P['Td'] / math.sqrt(pt_a * pt_b)
r['pt_formula_bound'] = 1.0     / math.sqrt(pt_a * pt_b)
```

- 默认 $r_1=0.5$ 时 $2r_1=1$，修正前后**数值完全相同**
  （`pt_reach_bound = 0.4204482076`，`pt_formula_bound = 0.8408964153`，
  即 $2^{-1/4}T_d$），论文数值不变。
- $ab=2^{(1-2r_1)/4}\cdot2^{(1+2r_1)/4}=\sqrt2$ 对任意 $r_1\in(0,1)$
  恒定，修正式与 $r_1$ 无关；旧式在 $r_1=0.3/0.7$ 时偏差 $\mp1.68\times10^{-1}$
  （$T_d=0.5$），修正后任意 $r_1$ 均正确，可安全纳入敏感性扫描。
- `certcheck_r2.py` 属 19 文件受追踪清单，本次改动使批次 3 哈希失效，
  已按证据纪律**完整重跑批次 4**（38 阶段），全部结果与图以批次 4 为准。

## 运行方式

```bat
cd /d F:\顾鑫论文\python_sim
python test_r2_numerics.py                 :: 确定性回归（建立新清单）
python formal_campaign_runner.py           :: 全流程串行编排（fail-closed）
python run_campaign_stable.py              :: 单阶段入口，WB_CAMPAIGN_STAGE 选择
```

结果目录：results/（.npz）、traceability/（CSV+审计+日志）、
mc_raw/（200 条原始轨迹）、figures/（矢量 PDF）。