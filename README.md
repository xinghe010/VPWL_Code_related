# VPWL 前提选择实验代码
| 论文实验 | 入口 | 代码来源 |
| --- | --- | --- |
| MPTP2078 公式图二分类、消融、结构分组 | [MPTP2078](MPTP2078/) | 本机冻结版本 lpwl_v72、tools、join_tensor_ablation |
| E Prover 排序、级联、反馈、证明溯源 | [eprover_experiment](MPTP2078/eprover_experiment/)、[journal_proof_audit.py](MPTP2078/journal_proof_audit.py) | 本机原有工程和期刊脚本 |
| R45 证书生成、回放、索引覆盖和模型 | [R45 说明](MPTP2078/r45/README.md) | 基于论文、历史接口、原解析器和真实测试记录重建 |
| DeepMath/Mizar40 | [DeepMath](DeepMath/) | 本机 direct-FOL 模型、预处理、排序和证明搜索 |
| LeanDojo Benchmark 4 | [LeanDojo](LeanDojo/) | 本机 Hybrid 检索、图重排、低秩结构交互和分数融合 |

## 环境

历史模型依赖 PyTorch、PyTorch Geometric 和 torch-scatter。使用与 PyTorch 和 CUDA 环境匹配的 wheel。以下是本次 CPU 检查所用的组合，安装后按各目录 requirements.txt 补充依赖。Bash 入口适用于 Linux 或 WSL。

~~~bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-geometric==2.6.1 torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
python -m pip install -r MPTP2078/requirements.txt -r DeepMath/requirements.txt -r LeanDojo/requirements.txt
~~~

## MPTP2078

以下命令在 MPTP2078 目录分别运行。数据来自本机 v7.2 重跑工程，训练、验证、测试分别有 55,219、6,902、6,903 对。FROZEN_METHOD_SHA256.json 由原开发工程提供，四个核心文件按原始字节校验。公式图训练和 E Prover 的默认流程独立于 r45 目录。

~~~bash
python -m tools.preflight --device cpu
python -m tools.audit_protocol --data_root data --protocol legacy_v72
python -m pytest -q tests eprover_experiment/tests r45
export DATA_ROOT="$PWD/data"
bash run_all_5seeds.sh
bash run_join_tensor_ablation.sh
~~~

消融相关入口在 scripts/run_ablation_mptp.sh 和 tools/ablation_significance.py。E Prover 需要外部 E 可执行文件、MPTP2078 的 chainy 问题库和训练好的 seed 42 检查点。默认检查点位于 results_binary_5seeds/seed_42/best_validation_acc.pt。已附 280 题清单及本地协议的首轮反馈文件。

~~~bash
export DATA_ROOT="$PWD/data"
export BENCH_ROOT=/path/to/benchmark
export CHAINY_DIR="$BENCH_ROOT/dataset/MPTP2078-master/chainy"
export EPROVER_BIN=/path/to/eprover
export TEST_PROBLEMS="$PWD/eprover_experiment/protocol_assets/test_problems_provable.json"
bash eprover_experiment/run_original_protocol_10rounds.sh
python journal_proof_audit.py --help
~~~

十轮中单轮最高解题数与累计并集应从同一运行目录统计。原有各版结果目录保留在历史工程中。

## DeepMath/Mizar40

在 DeepMath 目录运行。先取得 [JUrban/deepmath](https://github.com/JUrban/deepmath) 的 nndata。以下给出按验证集 MRR 选择检查点的排序入口。重做实验时还需核对原数据划分及预处理配置。

~~~bash
python -m pytest -q tests
python -m deepmath_fol_witness.prepare_deepmath --dataset_dir /path/to/deepmath --output_root work/prepared
python -m deepmath_fol_witness.main --data_root work/prepared --results_dir results --task ranking --selection_metric mrr --ranking_weight 0.2 --epochs 20 --seed 42 --tag deepmath_witness_v1
python -m deepmath_fol_witness.export_rankings --data_root work/prepared --checkpoint results/deepmath_witness_v1.pt --split test_all --output_json results/rankings.json
python -m deepmath_fol_witness.metrics_rankings --rankings_json results/rankings.json --output_json results/metrics.json
python -m deepmath_fol_witness.evaluate_eprover_deepmath --data_root work/prepared --rankings_json results/rankings.json --results_dir results/eval --eprover_bin /path/to/eprover --strategy satauto --evaluation_mode cascade --timeout_sec 10
~~~

## LeanDojo

在 LeanDojo 目录运行。BENCHMARK_DIR 指向解压后的 [LeanDojo Benchmark 4](https://doi.org/10.5281/zenodo.8040109)。完整工程从原始基准开始，run_reproduce_leandojo.sh 提供已有图缓存时的入口。以下显式设置论文的四个主实验种子和一个消融种子。复核历史分数还需要原先的候选池和训练检查点。

~~~bash
python -m pytest -q tests
export BENCHMARK_DIR=/path/to/leandojo_benchmark_4
PROFILE=paper MAIN_SEEDS="0 1 42 123" ABLATION_SEEDS=42 bash run_all_experiments.sh
~~~

