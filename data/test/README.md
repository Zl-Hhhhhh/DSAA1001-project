# 隐藏测试输入

本目录保存教学团队提供的隐藏测试输入及校验工具，日期窗口为 `2026-10-31` 至 `2026-11-27`。
该时段的 `Results` 与 `Violations` 属于禁用信息；模型训练、特征构造与调参均只使用规定范围内的历史数据（`data/raw/`）。

## 来源与归档信息

- **数据来源**：DSAA 1001 教学团队发布的隐藏测试包（基于 City of Chicago Food Inspections 门户 **2026-11-29** 快照，已移除 `Results` 和 `Violations`）。
- **归档日期**：2026-11-30（原 `hidden_test/` 文件按字节原样归档至本目录，原说明保留为 `HIDDEN_TEST_README.md`）。
- **记录规模**：**654** 条检查记录（654 个唯一 `Inspection ID`，仅包含具备 Pass/Fail 判断的检查）。
- **实际日期范围**：**2026-11-02 至 2026-11-27**（共 18 个检查日；10-31/11-01 为周末，11-11、11-26 无检查记录）。
- **字段结构**：15 个检查前字段（与历史数据前 15 列顺序和格式一致）；仅 `Facility Type`、`Latitude`、`Longitude`、`Location` 各缺失 1 条（0.15%），其余字段无缺失。

## 文件清单与校验值（SHA-256）

| 文件 | 说明 | SHA-256 |
|---|---|---|
| `test_input.csv` | 654 条隐藏测试检查前输入 | `c50b557ffebee6bbe6231305c3a24ea3c0ba5885cc94280f7496651d6d412652` |
| `predictions_template.csv` | 654 条 `Inspection ID` 模板（与 `test_input.csv` 完全一致） | `1c6b2cfdde957aacb6f07e6173573316e6d0eba0a5b7bf7aadc5fa2ac3083b7c` |
| `check_predictions.py` | 教学团队提供的 `predictions.csv` 格式校验脚本 | `1d916c49b38d9c10e6988c955f6531b1e26a2b21a92eb451eb114d7165809eaa` |
| `HIDDEN_TEST_README.md` | 教学团队随测试包发布的原始说明文件 | `75808c8bab6cd1ba6df535faf8a7a4b53549ce7c2a9c597527d8226deee48a2c` |

## 校验命令

生成正式预测文件 `predictions.csv` 后，运行：

~~~powershell
.\.venv\Scripts\python.exe data/test/check_predictions.py predictions.csv data/test/test_input.csv
~~~
