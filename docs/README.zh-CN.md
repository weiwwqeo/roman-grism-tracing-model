# Roman Grism Trace v9 中文指南

这个研究版模型预测 Roman WFI GRISM 的一阶和二阶光谱中心线。18 片探测器分别采用固定几何系数，每次曝光共用一组蓝端配准参数。输入多波段直接像上的源位置，就能得到给定波长的探测器坐标。参考星需要可测蓝端，科学目标可以没有连续谱。

[英文主页](../README.md) · [运行演示](../notebooks/roman_grism_trace.ipynb) · [逐曝光清单](exposure_audit.csv) · [验证统计](metrics.csv)

![G01 全焦面源位置及一级谱迹](images/G01-traces.png)

[下载 19 页图册](G01-v9-atlas.pdf) · [绘图脚本](../notebooks/trace_atlas.py)

G01 只用于展示和检查，不参与 v9 几何和场角转换校准。全场 1,264 条谱迹，15,721 个 L2 测点。方块表示多波段直接像位置，颜色对应探测器 x₀。黑线仅将每条谱迹偏离最佳拟合直线的部分放大 50 倍。

![G01 WFI03 三联图](images/G01-WFI03.png)

WFI03 的 76 个源提供 923 个 L2 测点。中图的线是 v9 预测，点是 L2 实测质心，均用真实像素尺度。右图底色为 Δy = 0 时的模型 Δx，方块颜色由模型截距加上每条谱的实测残差中位数得到。Notebook 第 5 节可切换 18 片探测器，将 `magnification` 改为 1 即可查看真实曲率。

## 按源跨探测器投影

[接口说明](multi_detector.md) · [G28 示例](../examples/multi_detector.py)

安装 `python -m pip install ".[l2]"` 后，将同一次曝光的 18 个 L2 文件路径传入 `paths`，输入未配准的多波段星表 ID、赤经和赤纬（度）。保留直像落在片外或片间空隙的源。

```python
from roman_trace import ExposureProjector

with ExposureProjector(paths, "G28") as projector:
    traces = projector.project(149867, 265.44319576631193, 73.17316977279923)

first = traces[149867, 1]
for part in first.segments:
    print(part.sca, part.wavs[[0, -1]], part.mode)
```

![G28 的 149867 号源在 WFI09 和 WFI08 上的一阶光谱，两段之间是探测器间隙。](images/G28-cross-detector.png)

*149867 号源的直像落在片间空隙里，青色预测线在 WFI09 和 WFI08 上都与一阶亮谱重合。灰色区间在这次曝光中没有数据。两片 L2 切图各自选取列坐标原点和亮度标度。*

`part.x`、`part.y` 是接收片上从零起算的像素坐标。`first.covered` 标记几何覆盖范围，`first.gaps` 返回内部缺口在波长网格上的左闭右开索引。请在各段内独立插值，不要跨片补齐缺口。

### 二阶蓝端校正

![G30 的 WFI04 上，92793 号源的二阶蓝端校正曲线穿过五个实测峰。](images/G30-order2-blue.png)

*G30 未参与二阶拟合。WFI04 上的 92793 号源相对已配准 GDPS 预测（橙色虚线）的横向偏差从约 −9 像素变到 −3 像素。青色校正曲线跟随五段 L2 剖面的实测峰（圆圈）。*

二阶用于污染定位。`blue` 段在 0.990–1.150 µm 的有效区域内已应用实验性横向校正，`gdps` 段只用已配准的光学模型。不要重复叠加平移。图中横轴沿用 GDPS 的波长标签，二阶尚无独立的绝对波长定标。[复现这两张图](multi_detector.md#reproduce-the-l2-figures)。

## 科学抽谱的波长定标

[接口和验证](wavelength.md) · [离线演示](../notebooks/wavelength.ipynb)

```python
from roman_trace import Grism

model = Grism.exposure("G28")  # 仅限 Dataset O PFAC 对应曝光
dxs, dys, wavs = model.get_trace(3984.1632759633258, 2862.951656439302, "WFI07")
```

新曝光先调用 `register_exposure(paths, stars, calibrated=True)`，再把返回的配准参数传给 `Grism(registration)`。命令行的 register 和 predict 都要加 `--calibrated`。同次曝光 18 片共用刚体配准。蓝端只约束天体测量。每片的波长平面由恒星吸收谱确定，未色散位置在片外时仅用全局零点。

返回的真空波长单位为 µm，已包含全部校正，**不要再加 1.05 nm**。在 1.065–1.835 µm 内，68 颗留出 DESI 恒星的整谱绝对残差中位数为 0.156 nm。下文的 `TraceModel`、独立函数 `get_trace` 和旧示例配准文件保留原生波长约定。

## G28 实际谱迹叠图

![G28 的 18 片探测器，金圈为源位置，青线为 v9 预测](images/focal-plane.png)

## 从 detector 像素位置直接调用

安装 `python -m pip install .` 后即可调用 `get_trace`。下例使用 G28 的 WFI07 上的 #33580。

```python
import numpy as np
from roman_trace import get_trace, Registration, TraceModel

x0, y0 = 3984.1632759633258, 2862.951656439302
reg = Registration.read("examples/G28.json")  # 只适用于 G28
dxs, dys, wavs = get_trace(x0, y0, detector="WFI07", registration=reg)
xt, yt = x0 + dxs, y0 + dys
keep = (xt >= 0) & (xt < 4088) & (yt >= 0) & (yt < 4088)
cols, rows = xt[keep], np.rint(yt[keep]).astype(int)
print(len(rows), rows[0], rows[-1])  # 705 2295 2999
```

- 输入是多波段源投影到目标 L2 探测器上的未色散位置，像素从零计数。片号可用 `7` 或 `"WFI07"`。简写 `get_trace(x0, y0, 7)` 给出未做蓝端配准的名义几何。实际曝光传入该帧的配准，输入坐标无需提前加偏移。
- `dxs, dys` 是相对输入位置的像素偏移，`wavs` 是对应波长，单位 µm。默认在 1.065–1.835 µm 范围内逐个整数 y 行采样，保留亚像素 x。先算谱迹再筛片内坐标，直接像在片外的源也可能有可用光谱。
- 批量处理时每帧建立一次 `model = TraceModel(reg)`，按片调用 `model.get_trace(x0, y0, 7)`。标量输入返回三个一维数组，同片一维数组输入返回三个形状为 `(N, M)` 的数组，短谱末尾补 NaN。
- 可指定公共波长网格 `wavelength=[1.1, 1.5, 1.8]`，或传绝对行号 `rows=[2300, 2600, 2900]` 反查波长。此时使用 0.985–1.94 µm 的模型范围，超出范围的行返回 NaN。验证范围仍为 1.065–1.835 µm。

仅传像素和片号时，软件用内置映射近似 Dataset O 的 WFI_CEN GWCS。对 45 帧的 222,434 个位置，在同一配准和同一行上与原场角入口比较，横向绝对差的 P90 为 0.000013 px，最大值为 0.00173 px。这是两种入口的一致性。

## 每次曝光的蓝端配准文件

`pointing.json` 是 [`roman-trace register` 的输出](#处理自己的-l2-曝光)，保存用亮星光谱蓝端拟合出的平移和旋转。一次曝光的 18 块探测器共用一份，换曝光需重新求解。文件名可自定，文件内没有曝光编号，建议按曝光命名或分目录存放。

下面是 [G28 的完整示例](../examples/G28.json)，[G01](../examples/G01.json) 有自己的配准结果。文件只包含这三个有限数值。

```json
{
  "dx_fpa": -4.009388261025593,
  "dy_fpa": -5.190250485942663,
  "theta_rad": -9.752671036948056e-06
}
```

1. 先绕焦平面中心 WFI_CEN 旋转 `theta_rad` 弧度。正角表示从焦平面 +x 轴转向 +y 轴。
2. 再沿焦平面 x、y 轴分别平移 `dx_fpa`、`dy_fpa`，单位为等效像素（每像素 0.11″）。各片像素轴方向可能与焦平面坐标轴不同。模型内部已应用一次配准，输入源位置保持原值。

```python
from roman_trace import Registration, TraceModel

reg = Registration.read("examples/G28.json")  # 仅用于 G28
model = TraceModel(reg)
```

在 Python 中用 `register_exposure` 或 `fit_edges` 拟合后，可调用 `reg.write("pointing.json")` 保存。[演示 notebook](../notebooks/roman_grism_trace.ipynb) 用仓库自带的蓝端测量表复现 G28 的配准。

已有 L2 时优先用该帧自己的 GWCS，片号从文件读取。

```python
from roman_trace import Registration, TraceModel, open_l2

model = TraceModel(Registration.read("pointing.json"))
with open_l2("wfi07_grism_cal.asdf") as detector:
    dxs, dys, wavs = detector.get_trace(model, x0, y0)
```

## 从 RA、Dec 预测片内谱迹

调用 `get_trace_radec` 需安装 `python -m pip install ".[l2]"`。传入多波段定心后的 RA、Dec，单位为度。每帧沿用一组蓝端配准，坐标无需预先平移或旋转。打开的是接收光谱的那块探测器的 L2 文件。

```python
from roman_trace import Registration, TraceModel, open_l2

model = TraceModel(Registration.read("pointing.json"))
with open_l2("wfi17_grism_cal.asdf") as detector:
    dxs, dys, wavs = detector.get_trace_radec(model, ra, dec)
    # 需要直接在 L2 上定位时，改用下面的调用
    x, y, wavs = detector.get_trace_radec(model, ra, dec, absolute=True)
```

- 默认返回相对未色散位置的像素偏移和波长（µm）。零点由 `detector.wcs.invert(ra, dec, with_bounding_box=False)` 得到，允许在片外。采样规则与 `get_trace` 相同。
- 默认 `on_detector=True` 只保留中心线的 x 和 y 都在 `[0, 4088)` 内的点。提取孔径边缘和坏像素需另行检查。用 `on_detector=False` 可保留片外采样点，或保持指定的 `wavelength=`、`rows=` 网格对齐。
- 单源无交集时返回三个空数组。批量输入保留源顺序，短谱末尾填 NaN，可用 `np.isfinite(wavs[i])` 筛选第 i 个源。全批无交集时形状为 `(N, 0)`。

**跨片示例**　G01 的 #155025 位于 WFI17 与 WFI18 之间。用 `examples/G01.json` 配准，在两片的 G01 L2 上分别输入同一目录位置 (263.0276555635°, 73.1772312532°)。WFI18 上有 216 行，覆盖 1.066–1.291 µm。WFI17 上有 200 行，覆盖 1.627–1.835 µm。合并时保留中间未观测的波长缺口。

## 先跑离线演示

在仓库根目录用 Python 3.10 或更高版本创建独立环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[demo]"
jupyter lab notebooks/roman_grism_trace.ipynb
```

演示用 G28 的 682 个蓝端测量点拟合平移和旋转，再预测未参与配准的 #33580 在 WFI07 上的谱迹。图中白圈为实测质心，橙色为 GDPS 加蓝端配准，青色为同一配准下的 v9。切图仅供显示，残差由另存的原始测量值计算。

![WFI07 原生 L2 谱段与横向残差](images/trace-overlay.png)

这个案例特意选自改善明显的源。对 36 帧中 781 颗独立留出星的 181,598 个窗口，按指向做九折验证，v9 的绝对横向残差中位数为 0.0431 px。在相同窗口和相同蓝端配准下，v9 相比官方 GDPS 的 P90 从 0.3791 px 降至 0.1373 px，降低了 **63.8%**。18 块探测器和 9 个指向分组的 P90 均有下降。这里检验给定行的横向误差，绝对波长精度和其他天区的适用性仍待验证。

![官方 GDPS 和 v9 在相同蓝端配准下的逐帧和逐片验证结果](images/validation.png)

## 处理自己的 L2 曝光

安装 `python -m pip install ".[l2]"`。每次曝光单独准备三份 CSV。

|文件|输入|
|---|---|
|files.csv|sca、file，两列分别为 1–18 片号与 L2 ASDF 路径|
|stars.csv|sca、ID、x、y、mag。用孤立、多波段定心可靠的点源。mag 为 F106、F129、F158、F184 中最亮的 0.4″ 孔径 AB 星等|
|sources.csv|ID、x、y，可附 sca。这里是要预测的科学目标|

这里的 x、y 均为未色散的直接像位置，已投影到目标 L2 的 GWCS，像素从零计数。输入为 WFI_CEN 的 GRISM 曝光。

```bash
roman-trace register files.csv stars.csv -o pointing.json --diagnostics edges.csv
roman-trace predict wfi07_grism_cal.asdf sources.csv pointing.json -o traces.csv --samples 101
```

检查 edges.csv 中被选入的参考星及其空间覆盖。同一次曝光的不同探测器可以共用 pointing.json。每换一次曝光都要重新配准。Python 接口的 FPA 输入单位是度，参考星拟合表中的 fx、fy 则以 0.11″ 等效像素为单位，波长以微米为单位。

## 适用范围

v9 保持 GDPS 色散关系，对每片探测器的 x 坐标做四阶空间、二阶沿谱校正。单片接口支持 +1 级、宽度 1 的中心线，验证区间为 1.065–1.835 µm。展源形态、邻谱解混和通量提取由下游处理。

Dataset O 中的 G01、G06、G11、G16、G21、G26、G31、G36、G41 没有进入 v9 的几何或 FPA 转换拟合。G06、G21、G36、G41 的部分亮星有偏峰或双峰，建议单独检查谱形。完整的[方法和局限](calibration.md)及[上游配置来源](../THIRD_PARTY_NOTICES.md)见文档。

## 致谢

我们使用 OpenAI Codex 辅助实现各探测器的谱迹校正和数据处理接口、分析谱迹残差，以及编写和运行测试。Codex 也协助制作了图表、文档和演示 notebook。
