# KV Fact Relay

> [实验 1 总结与样例](docs/findings.md) · [研究目标与推进规则](docs/next.md)。1A 支持 B 携带与 A 有关的信号，1B 和 1C 已完成。256 token 现象已归档，原跨距离行为判据未通过。下文旧规则保留用于追溯。

研究工具返回在助手记录中的信息保留、不同位置的功能分化与未来问题的删除风险。

## 修订后的决策保留实验

[1A → 1B → 1C 协议与停止标准](docs/decision-protocol.md) · [1A 结果](results/decision_1a/report.md) · [各场景与区间](results/decision_1a/summary.csv)

使用下方同一环境，指定一张空闲 GPU，从项目根目录执行。只运行 1A，无自动推进或模板搜索。每模型先比较 token 和对齐位置，再按完整区组批处理。加 --check 只验证输入。主结果使用两张 A100 各跑一个模型，串行按下列命令也可以复跑。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=1
PY=../Tool-Cognition-Action/data/repro-env/bin/python
"$PY" src/check_distance.py
"$PY" src/distance.py --model Qwen3-4B
"$PY" src/distance.py --model Qwen3-8B
"$PY" src/decision_report.py
```

## 原版精确数值恢复实验

- [实验设计总览](docs/plan.md) · [Experiment 1 具体设置](docs/experiment1.md)
- [中文实验结果](报告.md) · [全部条件与对照表](results/tables.md) · [逐场景 CSV](results/summary.csv)
- [基础样本](data/pilot.jsonl) · [运行日志](logs/)

## 复跑原版 Experiment 1

本项目只读复用相邻 Tool-Cognition-Action 的虚拟环境和本地模型，不使用 SAELens、不发起网络请求。运行时使用 Python 3.11、torch 2.5.1+cu121、Transformers 4.57.6、NumPy 1.26.4 和 Matplotlib。绘图需要可用的中文字体。一次在一张空闲的 80 GB A100 上运行即可。下面以 GPU 1 为例。重跑覆盖同名产物，续跑中断的推理可给 run.py 加 --resume，须保持输入和运行配置一致。

```bash
cd /data_sdd/lekang/training/kv-fact-relay
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=1
PY=../Tool-Cognition-Action/data/repro-env/bin/python
"$PY" src/data.py
"$PY" src/validate.py
for model in Qwen3-4B Qwen3-8B; do
  "$PY" -u src/run.py --model "$model" --batch 16 > "logs/$model-512.log" 2>&1
  "$PY" -u src/run.py --model "$model" --batch 16 --spell-limit > "logs/$model-512-spelled.log" 2>&1
done
"$PY" src/analyze.py
"$PY" src/plot.py
```

只有数据生成和汇总时无须 GPU。四份正式结果位于 results 根目录，spelled 为阈值改写对照。每个 JSON 行以 pair、target、group 连接基础输入，spans 记录各干预位置，arms 下有五个分支。lp 是正确答案三个 token 的对数概率之和，foil_lp 为配对答案分数，margin 为二者之差。logs/check-* 和 results/sanity 是旧版掩码诊断，分析脚本从不使用这些文件。

原版文件及其结论均保持不变。

## Llama-3.1-8B-Instruct 跨家族复测

[追加协议](docs/llama-1a.md) · [跨模型结果](results/decision_1a/transfer.md) · [对比图](results/decision_1a/transfer.png) · [按场景拆分](results/decision_1a/transfer.csv)

本次使用的模型来自 [ModelScope](https://www.modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B-Instruct)。校验通过的权重保存在项目内的 `data/models/Meta-Llama-3.1-8B-Instruct`，Git 忽略模型目录。下载脚本只在 HTTPS 请求的子进程关闭代理，并用元数据中的大小及 SHA-256 校验文件。模型已存在时跳过下载。再次获取时注意 master 可能发生变化，首次文件清单见 [manifest](docs/llama-files.json)。

```bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=../Tool-Cognition-Action/data/repro-env/bin/python
# 首次且本地缺少权重时执行下行
# "$PY" src/fetch_llama.py
"$PY" src/check_distance.py --llama
"$PY" src/distance.py --model Meta-Llama-3.1-8B-Instruct --check
"$PY" -u src/distance.py --model Meta-Llama-3.1-8B-Instruct > logs/decision-1a-llama.log 2>&1
"$PY" src/transfer_report.py
"$PY" src/plot_transfer.py
```

比较脚本读取两份原 Qwen 逐样本结果及新增的 Llama 结果和日志，输出独立表格。主实验及 1B、1C 的进入条件保持不变。

## 1B 和 1C 复跑

[本轮设计与 256 token 归档](docs/next.md) · [1B 结果](results/granularity_1b/report.md) · [1C 结果](results/selectivity_1c/report.md)

模型目录、环境和只读权重与上文一致。本轮以同一模型为单位串行复跑时可用下面的命令。实际运行时三个模型各用一张 A100，1B 汇总后才开始 1C。若只复算统计和图表，直接运行两个 analyze 脚本和 plot_followup.py，无须 GPU。

```bash
cd /data_sdd/lekang/training/kv-fact-relay
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=1
PY=../Tool-Cognition-Action/data/repro-env/bin/python
"$PY" src/check_followup.py
for model in Qwen3-4B Qwen3-8B Meta-Llama-3.1-8B-Instruct; do
  "$PY" -u src/granularity.py --model "$model" > "logs/granularity-$model.log" 2>&1
done
"$PY" src/analyze_1b.py
for model in Qwen3-4B Qwen3-8B Meta-Llama-3.1-8B-Instruct; do
  "$PY" -u src/selectivity.py --model "$model" > "logs/selectivity-$model.log" 2>&1
done
"$PY" src/analyze_1c.py
"$PY" src/plot_followup.py
```

每个 JSONL 都保留输入、正确标签及 scores。分数顺序为带回合终止符的 YES 减 NO 序列对数概率、单 token 分数。1B 同一行内两项按 values 顺序对应。1C 每行一个输入，task 与 target 是从零开始的字段编号，依次为价格、位置、服务、舒适度。按 block 聚合，不能将各干预分支当成独立样本。两种小型随机架构在 CPU 上独立测试注意力图与物理缓存的等价性。CPU FP32 的候选首位一致校验允许 0.000002 的数值误差，正式 GPU 评测要求完全一致。
