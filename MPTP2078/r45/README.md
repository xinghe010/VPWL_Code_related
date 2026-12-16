# R45 证书与消息传递参考实现

本目录根据期刊论文、原有审计脚本、v7.2 公式解析器和保存的实例重建。原有 [journal_r45_replay.py](journal_r45_replay.py) 仍按历史源码、缓存及检查点哈希验证原始运行。本地核验入口为 [audit.py](audit.py)，直接读取相同的有序样本和原始公式。两个入口的用途不同。

## 证书核验

在本目录运行，使用 Python 3.10+ 和 Lark 1.2.2。每次指定新的输出目录。

~~~bash
python test_certificates.py
python audit.py --out audit_run --export
python replay_export.py audit_run/certificates.jsonl
~~~

仅生成汇总时可省去 `--export`。导出和回放都可用 `--limit 20` 指定同一前缀。使用自己的数据时，可用 `--data DIR --no-reference` 运行审计，并在回放时传入同一个 `--data DIR`。导出文件逐行包含样本标识、两张源图和接受的记录。独立回放从 statements 重新解析公式，检查导出图、逐条验证路径和证书，并通过穷举检查漏项或重复项。

- [r45_data.py](r45_data.py) 读取 statements 和 train、valid、test 下的行式 JSON，调用本机 lpwl_v72 的解析器和图构造器。
- [r45_compiler.py](r45_compiler.py) 按类型、头符号和元数筛选候选。变量是通配候选。严格关系为根合一、互补文字、正等式左侧与右侧。目标子项按路径区分重复出现。结构关系沿用历史代码的名称、谓词、函数和作用域深度分组。
- [r45_unify.py](r45_unify.py) 以 Q 和 C 区分两个父项的变量。生成器按 FIFO 工作表执行删除、定向、分解、绑定和出现检查。回放器从原始端点重新建立工作表，逐项消费事件，检查最后的规范化替换和空工作表。
- [resolution.py](resolution.py) 仅对已给出的全称闭包子句做二元归结。它检查互补记录，删除两个指定文字，并把同一替换作用到其余文字。测试中 `~p(f(X),X) | r(X)` 和 `p(f(a),a) | s(a)` 得到 `r(a) | s(a)`。
- 历史 MPTP 输入是 v7.2 解析的 FOF 公式图。全量计数沿用这些图的节点、极性和根路径。根合一与互补匹配属于局部证据，只有给定合格的子句父项时才能调用上述归结接口。等式侧记录只标识可合一位置。

[reference_counts.csv](reference_counts.csv) 提取自本机 rebuttal/seed_42/all_rank_changes.csv，保留样本、标签和八类计数。[reference_examples.json](reference_examples.json) 提取自同目录 qualitative_examples.json 的 104 条证书。模型和编译器均独立于这两个对照文件。审计先比较两条枚举路径的完整记录，再对照每对样本的计数，差异会让命令以非零状态退出。

| 实测严格关系 | 接受条数 |
| --- | ---: |
| 根合一 | 208,647 |
| 互补文字 | 3,873 |
| 等式左侧 | 10,866 |
| 等式右侧 | 9,033 |
| 合计 | 232,419 |

## 模型训练与关系屏蔽

训练额外依赖 PyTorch。重建的 [r45_model.py](r45_model.py) 使用共享图编码器、显式严格消息、低秩结构门控、两路独立注意力和带接触掩码的残差更新。读出层拼接两图向量、逐元素积和绝对差、两路汇总、严格关系存在位及对数计数。编码器、特征压缩和网络参数布局是本参考实现的选择。模型文件使用独立的 vpwl-r45-reference-1 格式，历史权重和分类指标仍以原运行的源码与检查点为准。

~~~bash
python train.py --smoke --device cpu --out smoke
python train.py --smoke --device cpu --checkpoint smoke/best_validation_acc.pt --mask equality --out smoke_mask
~~~

快速检查仅取训练集前 64 对，按 32、16、16 划分，验证前向、反向、选模、保存和重载。正式训练示例如下，默认三层、宽度 256、结构门控秩 32、批量 32、Adam、学习率 0.001、权重衰减 0.0001。测试只在按验证准确率选好检查点后执行。

~~~bash
python train.py --seed 42 --epochs 100 --out run42
python train.py --checkpoint run42/best_validation_acc.pt --mask unification --out mask42
~~~

每次运行写入新的目录。run.json 记录有序数据和源码哈希，summary.json 记录指标，predictions.json 记录每对的两个类别 logit 之差。可选掩码为 none、unification、complement、equality、strict 和 structural。屏蔽实验同时移除对应消息和计数，MRR 仅统计至少两个候选且包含正例的猜想。
