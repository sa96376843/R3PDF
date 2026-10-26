# 数据来源与归档版本

- 数据集：CIC-Evasive-PDFMal2022。
- 发布机构：Canadian Institute for Cybersecurity, University of New Brunswick。
- 官方说明与许可：https://www.unb.ca/cic/datasets/pdfmal-2022.html
- 许可核对日期：2026-10-26。官网 License 节允许转载、再发布和镜像，要求引用数据集及配套论文。本文件与 `CITATION.bib` 随数据一起保留。
- 文件：`PDFMalware2022.parquet`，885,132 字节。
- SHA-256：`25db2059d59207d2040c5a999838514579ed4667b2b7fa39f2398dee484caf65`。
- 内容：10,023 行、33 列（`FileName`、`Class` 和 31 个候选特征）；5,555 条 Malicious、4,468 条 Benign。
- 来源链：本文件是当前论文实验归档中的 Parquet 副本，字节保持不变。归档未记录其最初镜像下载地址，因此不将其称为本轮直接从官网新下载的数据。
- 官网描述含 10,025 条记录；本实验文件少两条。正文已报告此差异，不插补或修改记录来匹配官网总数。
- `FileName` 用于记录标识，不作为模型输入；解析细节见 `code/run_experiments.py` 的 `parse_value` 与 `load_data`。

配套论文：Maryam Issakhani, Princy Victor, Ali Tekeoglu, and Arash Habibi Lashkari, “PDF Malware Detection Based on Stacking Learning,” ICISSP, 2022, pp. 562–570, https://doi.org/10.5220/0010908400003120。

数据权利与引用要求属于原作者。本仓库未为第三方数据另外指定软件许可证。
