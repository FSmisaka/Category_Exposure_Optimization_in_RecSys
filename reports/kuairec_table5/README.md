# 视频冷启动 · 论文 §5.4、附录 B.2

保留原实验目录名以便核对 V3 附录 A.6。此处的记录对应新版表 4 和表 9，当前表 5 是[响应机制模拟](../simulation/README.md)。

数据取自[原共享检查点的逐轮记录](https://github.com/FSmisaka/Category_Exposure_Optimization_in_RecSys/tree/19d7a437f3975da7d99ce3563160c008efcd024d/reports/kuairec_table5)。`per_run.csv` 仅保留 baseline、mtef、ehg、mean_guided、NL_guided 和 FC_guided，共 720 行，顺序与精度不变。这份 CSV 的原始绝对得分在 0–1 之间，汇总时才放大 1,000 倍。`intervals_x1000.csv` 已经放大，包含四个响应方法相对 Base 的原始用户区间。

从根目录运行 `python main.py reference` 可复算表格。`python main.py train --protocol cold` 重新构建时间窗、训练和评估，使用新产生的逐用户记录重算区间。输出目录中的 `results_x1000.csv` 已统一到主实验的放大尺度。
