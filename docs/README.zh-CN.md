# Roman Grism Trace v9 中文指南

这个研究版模型预测 Roman WFI 的 GRISM +1 级光谱中心线。18 片探测器分别采用固定几何系数，每次曝光共用一组蓝端配准参数。输入多波段直接像上的源位置，就能得到给定波长的探测器坐标。参考星需要可测蓝端，科学目标可以没有连续谱。

[英文主页](../README.md) · [运行演示](../notebooks/roman_grism_trace.ipynb) · [逐曝光清单](exposure_audit.csv) · [验证统计](metrics.csv)

![G01 全焦面源位置及一级谱迹](images/G01-traces.png)

[下载 19 页图册](G01-v9-atlas.pdf) · [绘图脚本](../notebooks/trace_atlas.py)

G01 只用于展示和检查，不参与 v9 几何和场角转换校准。全场 1,264 条谱迹，15,721 个 L2 测点。方块表示多波段直接像位置，颜色对应探测器 x₀。黑线仅将每条谱迹偏离最佳拟合直线的部分放大 50 倍。

![G01 WFI03 三联图](images/G01-WFI03.png)

WFI03 的 76 个源提供 923 个 L2 测点。中图的线是 v9 预测，点是 L2 实测质心，均用真实像素尺度。右图底色为 Δy = 0 时的模型 Δx，方块颜色由模型截距加上每条谱的实测残差中位数得到。Notebook 第 5 节可切换 18 片探测器，将 `magnification` 改为 1 即可查看真实曲率。

## G28 实际谱迹叠图

![G28 的 18 片探测器，金圈为源位置，青线为 v9 预测](images/focal-plane.png)

## 先跑离线演示

在仓库根目录用 Python 3.10 或更高版本创建独立环境。v8 和 v9 使用相同的导入名。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[demo]"
jupyter lab notebooks/roman_grism_trace.ipynb
```

演示用 G28 的 682 个蓝端测量点拟合平移和旋转，再预测未参与配准的 #33580 在 WFI07 上的谱迹。图中白圈为实测质心，橙色为 GDPS 加蓝端配准，青色为同一配准下的 v9。切图仅供显示，残差由另存的原始测量值计算。

![WFI07 原生 L2 谱段与横向残差](images/trace-overlay.png)

这个案例特意选自改善明显的源。对 36 帧中 781 颗独立留出星的 181,598 个窗口，按指向做九折验证，绝对横向残差中位数为 0.0431 px，P90 为 0.1373 px。相同窗口上 GDPS 加蓝端配准的 P90 为 0.3791 px，v8 为 0.1397 px。这里检验给定行的横向误差，绝对波长精度和其他天区的适用性仍待验证。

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

v9 保持 GDPS 色散关系，对每片探测器的 x 坐标做四阶空间、二阶沿谱校正。仅支持 +1 级、宽度 1 的中心线，验证区间为 1.065–1.835 µm。展源形态、邻谱解混和通量提取由下游处理。

Dataset O 中的 G01、G06、G11、G16、G21、G26、G31、G36、G41 没有进入 v9 的几何或 FPA 转换拟合。G06、G21、G36、G41 的部分亮星有偏峰或双峰，建议单独检查谱形。完整的[方法和局限](calibration.md)及[上游配置来源](../THIRD_PARTY_NOTICES.md)见文档。
