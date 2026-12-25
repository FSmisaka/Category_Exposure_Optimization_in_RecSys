# 课程文稿

清华 Overleaf 的一个项目对应一个子目录。[proposal_1102](proposal_1102/) 中的三个文件夹共用同一个项目绑定。各文稿以所在目录为编译目录，使用 XeLaTeX。

| 文稿 | 入口 |
| --- | --- |
| 研究提案 | [Research_Proposal/proposal.tex](proposal_1102/Research_Proposal/proposal.tex) |
| 课程报告 | [第三版（Overleaf 主文档）](proposal_1102/Final_Report/final_report_v3.tex) · [第二版](proposal_1102/Final_Report/final_report_v2.tex) · [初稿](proposal_1102/Final_Report/final_report.tex) |
| 海报 | [poster/main.tex](proposal_1102/poster/main.tex) · [PDF](proposal_1102/poster/KuaiRec_Poster.pdf) · [模板许可](proposal_1102/poster/LICENSE.md) |

首次导入保留线上原稿及海报导出文件。提案原稿使用了 `\boldsymbol` 和 `\operatorname`，独立编译时需加载 `amsmath`。区分大小写的系统还需让图片引用与文件名 `Preliminary_approach.png` 一致。

## 同步

使用有项目访问权的清华 Overleaf 账号在本机配置 `olcli`。首次绑定时，从仓库根目录执行 `olcli pull proposal_1102 overleaf/proposal_1102`。已有本地改动时先保存并核对差异。绑定信息和登录凭证留在本机。

在 `overleaf/proposal_1102/` 下运行 `olcli diff --name-only` 检查差异。拉取线上更新用 `olcli pull`，核对改动后再提交 Git。向 Overleaf 发布本地改动时，先运行 `olcli push --dry-run` 检查范围，再运行 `olcli push`。推送 Git 分支不会自动更新 Overleaf。
