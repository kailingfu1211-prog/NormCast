# NormCast

公开仓库：https://github.com/kailingfu1211-prog/NormCast

# 非官方复现

这是论文 **Fraud Drifts, Detectors Don't: Forecasting the Normal Distribution for Temporally Robust Fraud Detection**（稿件文件名 `ASTAD43_camera_ready.pdf`）的非官方复现。作者没有公开代码。这里的实现按正文的公式和实验设定写成，用来对照 Table 1 以及文中对时间漂移的分析。它不代表作者本人的实现，也不修改论文里的结论。

## 方法

NormCast 把检测器前面加一层与检测器无关的归一化：

1. 每个时间窗、每个群体，用全部样本（不看欺诈标签）算中位数和缩放后的 MAD（系数 1.4826）。小群体按 \(\lambda=n/(n+\kappa)\) 向父群体收缩，\(\kappa=50\)。
2. 用过去 \(L\) 个窗的这些统计量预测下一窗的位置和对数尺度。频率支路是两层 Haar 小波上的两个线性头，时间支路是隐藏层 64 的 MLP，再加日历的正弦余弦。权重在群体和特征之间共享。
3. 交易按预测的分布做 \(z=(x-\hat m)/(\hat s+\epsilon)\)，再交给固定的检测器。上一窗的预测残差（surprise）拼到 NormCast 的输入上。
4. 窗关闭后，用刚观测到的统计量对预报器做一次 SGD（学习率 \(10^{-4}\)，Huber 阈值 3）。这一步不用欺诈标签。检测器不更新。

训练预报器时用 Adam、学习率 \(10^{-3}\)、最多 200 个 epoch、Huber 损失。Elliptic 和 DGraph-Fin 的回看是 8 个窗，IEEE-CIS 是 28。

对照的归一化只有统计量来源不同：训练集上的全局均值方差、当前窗（离线）、上一窗、以及对最新窗权重为 0.2 的指数滑动平均。

## 和论文对齐、以及论文没写死的选择

对齐的部分：时间切分、Elliptic 用原始的 1–34 / 35–49、检测器超参只在全局归一化的验证集上选一次、五个种子、AUPRC 和 1% 假阳率处的召回、稳健统计、TTU 的学习率和阈值、EMA 的 0.2、surprise 只给 NormCast。

论文没有给出检测器的网络宽度、学习率和 XGBoost 的树参数，也没有给出预报器在不同量纲特征之间如何共享权重。本复现做了下面这些选择，并写在代码里：

- Elliptic 的验证窗是第 30–34 步，只用来选超参；报告测试结果的模型在第 1–34 步上重训。
- 共享权重之前，每条统计量序列用训练窗上的均值和标准差标准化，损失算在这个标准化空间里，预测再映射回去。否则不同特征的中位数会把梯度完全拉开。
- 日历协变量是窗口下标的正弦和余弦（Elliptic 周期 26，DGraph 周期 12，IEEE-CIS 周期 7）。
- 测试时更新用一次普通 SGD，而不是继续用训练时的 Adam 状态。
- GraphSAGE 是两层均值聚合，自身和邻居各有一个线性层，用带正样本权重的 logistic 损失训练。Elliptic 的边在窗内对称化。DGraph 的消息只从更早或同一窗流向当前节点。
- 全局归一化用训练样本的均值和标准差。其余方法用中位数和 MAD。
- 每个训练窗里 MAD 都接近 0 的特征会被丢掉。论文用这个理由去掉了时间步特征。
- 1% 假阳率处的召回在分数打平时按期望拆开，使假阳率刚好是 1%。
- IEEE-CIS 账户代理是 `card1|addr1`，中间层是 `ProductCD|card6`。账户太多、稠密统计张量放不下时，预报停在产品×卡类型这一层，并在日志里说明。
- XGBoost 和 GraphSAGE 的具体超参写在 `results/hparams_*.json`，是验证集上选出来的，不是论文表格里的数字。

## 数据

| 数据 | 放到 | 来源 |
| --- | --- | --- |
| Elliptic 类别、边 | `data/elliptic/elliptic_txs_classes.csv`、`elliptic_txs_edgelist.csv` | `shaoyuhsuvictor/elliptic-data-set` 里的普通 git 文件。203769 笔交易、234355 条边，与原版 Elliptic 一致 |
| Elliptic 特征 | `data/elliptic/elliptic_txs_features.csv` | Elliptic++ 发布的同一批交易。读取时只保留时间步、93 个 local 特征和 72 个 aggregate 特征，也就是原版那 166 列；Elliptic++ 另加的原始比特币金额列不用。原版特征文件在 GitHub 上只剩一个没有上传的 LFS 指针 |
| DGraph-Fin | `data/dgraph/dgraphfin.npz` | 作者站点 https://dgraph.xinye.com 。这台登录节点的代理拒绝连接该站 |
| IEEE-CIS | `data/ieee/train_transaction.csv` | Kaggle 竞赛，需要自己的账号 |

`python download_data.py` 会补齐类别和边，并用分段请求接着下特征文件。特征大约 663 MiB。这台机器出去的速度大约是每秒几十 KB，下完要数小时；脚本会在签名过期后续传。正在进行的下载日志是 `data/elliptic/download.log`。

L=8 时预报器大约 1.4K 个参数，L=28、隐藏层 64 时是 4022 个。论文写的是大约 6K。频率头按正文实现成线性层，所以参数量比 6K 少。

## 运行

这台机器上的 Anaconda（`/share/anaconda3/bin/python`）已经有 numpy、scipy、scikit-learn、pandas 和 matplotlib。xgboost 的 wheel 大约 300MB，需要单独安装：

```bash
export http_proxy=http://<代理主机>:<端口> https_proxy=$http_proxy
python -m pip install -r requirements.txt
python download_data.py
python run.py --dataset elliptic --detectors xgb,sage --tasks main,forecast,plot,ablation,bursts
```

登录节点直连超时的话，先设置 `http_proxy` 和 `https_proxy`。

冒烟测试不需要下载数据：

```bash
python tests/test_core.py
python run.py --dataset synthetic --quick --detectors sage --tasks main
```

`--quick` 只用一个种子，并缩短训练。正式对照不要加它。

结果写到 `results/`：汇总表、超参、曲线图。表里的 paper 列是稿件 Table 1 的数字，用来对照。检测器的树深、学习率和轮数论文没有给，所以数值不会和表里逐位相同；协议是按正文做的：只改归一化，超参在全局归一化的验证窗上选定后冻结。

## 许可

本仓库里新写的代码以 MIT 许可发布。Elliptic、DGraph-Fin、IEEE-CIS 仍遵循各自的原始许可。论文正文的版权属于作者和出版方，这里不附带稿件 PDF。
