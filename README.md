# KV Fact Relay

研究工具返回在助手记录中的信息保留、不同位置的功能分化与未来问题的删除风险。

- [实验设计总览](docs/plan.md) · [Experiment 1 具体设置](docs/experiment1.md)
- [中文实验结果](报告.md) · [全部条件与对照表](results/tables.md) · [逐场景 CSV](results/summary.csv)
- [基础样本](data/pilot.jsonl) · [运行日志](logs/)

## 复跑 Experiment 1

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

本项目只运行 Experiment 1。后续实验保留设计，尚无执行入口。
