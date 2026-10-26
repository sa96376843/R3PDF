# R3PDF

论文 **R3PDF: Reliability-Routed Detection and Conformal Triage for Evasive PDF Malware** 的代码、静态特征数据、已记录实验结果与绘图资源。

R3PDF 将 31 个特征及对应的有效性标记输入干净锚点与三个语义专家，通过可靠性路由、门控融合、温度校准及预测集完成分类和转介。仓库保留当前论文采用的实现和完整比较结果。

## 文件组织

| 路径 | 内容 |
|---|---|
| `code/run_experiments.py` | 数据解析、R3PDF、主要基线、主实验、消融、聚类留域与标签噪声实验 |
| `code/run_sensitivity.py` | 冻结字段与门控敏感性、推理时延 |
| `code/run_extended_comparisons.py` | 扩展模型家族及供体增强控制 |
| `code/validate_results.py` | 从保存的预测与表格复核记录数、索引、指标和协议对应 |
| `code/verify_artifacts.py` | 文件哈希、原始特征解析及结果一致性检查 |
| `data/PDFMalware2022.parquet` | 实际实验使用的 10,023 行静态特征表 |
| `results/` | CSV 指标、逐记录 NPZ 预测和实验设置 |
| `figures/` | 当前稿件的 9 张 PDF 图 |
| `plotting/` | 当前配色与布局的绘图代码、固定输入和结构图装配素材 |
| `MANIFEST.sha256` | 公开文件的 SHA-256 清单 |

## 安装与快速核验

建议使用独立的 Python 3.12 环境：

```bash
git clone https://github.com/sa96376843/R3PDF.git
cd R3PDF
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python code/verify_artifacts.py
```

上述核验读取已有记录，不重新训练模型。仅检查文件完整性时可运行 `python code/verify_artifacts.py --hashes-only`。

## 重画当前论文图件

```bash
python -m pip install -r requirements-figures.txt
python plotting/regenerate.py
```

生成结果位于 `plotting/figures/`，逐值核验位于 `plotting/qa/`。七张实验图使用保存的真实 CSV/NPZ 数据；两张结构图使用保留的整体画面和代码生成的实证小面板装配，不需要在线图像服务。单栏风险曲线和域结果图的尺寸适配由 `print_layout.py` 完成。绘图脚本保留固定组别颜色、逐种子点和样本标准差（`ddof=1`）。

`code/make_figures_tables.py` 是原始图表生成脚本，保留用于复算统计表；其图形布局为较早版本。当前论文的九图布局以 `plotting/` 为准。该旧脚本会写入根目录 `figures/` 和 `tables/`，如需运行，请在独立工作副本中执行。

## 从头重新运行实验

以下命令会训练模型并覆盖 `results/` 中的同名结果，宜在新的克隆副本运行。耗时取决于 CPU、线程及软件环境。

```bash
python code/run_experiments.py
python code/run_sensitivity.py
python code/run_extended_comparisons.py
python code/validate_results.py
```

固定主实验种子为 `223, 239, 269, 293, 317`，每个种子按约 60/20/20 划分训练、校准和测试。噪声实验使用其中前三个种子。当前记录包括 14 个干净检测配置、12 个攻击测试配置、5 个修改预算、5 个域和 4 个噪声条件。具体分组、保留字段、锚点参数与门控阈值见 `results/manifest.json` 及实现。

攻击实验只修改静态特征，六个动作字段保持固定；聚类留域实验衡量特征域分布变化。仓库数据是数值/字符串特征表，不包含可执行的恶意 PDF。原始实现及其证据边界均保持当前论文版本，计时结果可能随运行环境变化。

## 数据来源与引用

数据来自加拿大新不伦瑞克大学 Canadian Institute for Cybersecurity 发布的 [CIC-Evasive-PDFMal2022](https://www.unb.ca/cic/datasets/pdfmal-2022.html)。官方许可允许在引用数据集和配套论文的前提下转载、再发布及镜像。数据归原作者所有；本仓库提供当前实验的归档副本。

请同时引用该数据集和：Maryam Issakhani, Princy Victor, Ali Tekeoglu, and Arash Habibi Lashkari. **PDF Malware Detection Based on Stacking Learning.** ICISSP, 2022, pp. 562–570. [DOI](https://doi.org/10.5220/0010908400003120)。BibTeX 见 `data/CITATION.bib`，版本差异和精确文件哈希见 `data/PROVENANCE.md`。

论文当前使用的数据文件共 10,023 条，含 5,555 条恶意、4,468 条良性记录；与官网描述的 10,025 条存在两条差异，保留实际归档文件，未补造记录。
