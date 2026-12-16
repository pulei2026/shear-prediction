# -*- coding: utf-8 -*-
"""
无腹筋梁抗剪承载力预测系统 · 交互界面

启动：streamlit run app.py
"""
import os
import sys

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.join(BASE, "outputs", "models")

for cand in ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"]:
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="无腹筋梁抗剪承载力预测", page_icon="🏗️", layout="wide")

sys.path.insert(0, os.path.join(BASE, "src"))
from models import add_phys, tau_gb  # noqa: E402


def v_gb(d):
    d = add_phys(d)
    return float((tau_gb(d) * d["b"] * d["h0"] / 1000.0).iloc[0])


@st.cache_resource
def load_models():
    best = joblib.load(os.path.join(MOD, "best_model.pkl"))
    iv = joblib.load(os.path.join(MOD, "interval_model.pkl"))
    return best, iv


def predict(model, iv, b, h0, lam, rho, fcu):
    raw = pd.DataFrame([{"b": b, "h0": h0, "lam": lam, "rho": rho, "fcu": fcu}])
    d = add_phys(raw)
    tau = float(model["model"].predict_tau(d)[0])
    v = tau * b * h0 / 1000.0
    scale = b * h0 / 1000.0
    lo = float(np.exp(iv["lo"].predict(d[iv["features"]])[0]) * scale)
    hi = float(np.exp(iv["hi"].predict(d[iv["features"]])[0]) * scale)
    return v, tau, lo, hi, v_gb(d)


def main():
    best, iv = load_models()

    st.title("🏗️ 无腹筋混凝土梁抗剪承载力预测系统")
    st.caption(
        "基于 338 组无腹筋梁剪切试验数据（22 篇文献）训练的机器学习模型。"
        "输入 5 个基本参数即可给出承载力预测、90% 预测区间与规范公式对比。"
    )

    with st.sidebar:
        st.header("输入参数")
        b = st.number_input("梁宽 b (mm)", 80, 2500, 200, 10)
        h0 = st.number_input("有效高度 h0 (mm)", 80, 2000, 365, 5)
        lam = st.number_input("剪跨比 λ (a/h0)", 0.5, 8.0, 3.0, 0.1)
        rho = st.number_input("纵筋配筋率 ρ (%)", 0.1, 8.0, 1.5, 0.1)
        fcu = st.number_input("立方体抗压强度 f_cu (MPa)", 10.0, 120.0, 40.0, 1.0)
        st.divider()
        st.caption(f"最优模型：{best['name']}")
        st.caption("数据范围：λ 1.5~6.2、ρ 0.33~6.6%、f_cu 6~110 MPa、h0 110~1411 mm")

    v, tau, lo, hi, vg = predict(best, iv, b, h0, lam, rho, fcu)
    ratio = v / vg if vg > 0 else np.nan

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("模型预测承载力", f"{v:.1f} kN", f"τ = {tau:.2f} MPa")
    c2.metric("90% 预测区间", f"{lo:.0f} ~ {hi:.0f} kN", f"宽度 {hi - lo:.0f} kN")
    c3.metric("GB 50010 规范值", f"{vg:.1f} kN")
    c4.metric("模型 / 规范", f"{ratio:.2f}×", "规范偏保守" if ratio > 1 else "规范偏不保守")

    st.divider()
    left, right = st.columns([1.15, 1])

    with left:
        st.subheader("参数敏感性")
        param = st.radio("扫描参数", ["剪跨比 λ", "配筋率 ρ", "混凝土强度 f_cu", "有效高度 h0"],
                         horizontal=True, label_visibility="collapsed")
        key = {"剪跨比 λ": "lam", "配筋率 ρ": "rho", "混凝土强度 f_cu": "fcu", "有效高度 h0": "h0"}[param]
        ranges = {"lam": (1.5, 6.5, 0.25), "rho": (0.3, 6.6, 0.25),
                  "fcu": (10, 110, 5), "h0": (110, 1411, 50)}
        lo_r, hi_r, step = ranges[key]
        xs = np.arange(lo_r, hi_r + 1e-9, step)
        rows = []
        for x in xs:
            d = {"b": b, "h0": h0, "lam": lam, "rho": rho, "fcu": fcu}
            d[key] = float(x)
            vv, _, _, _, vgg = predict(best, iv, **d)
            rows.append({"x": x, "模型": vv, "规范": vgg})
        curve = pd.DataFrame(rows)

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.plot(curve["x"], curve["模型"], color="#1E8449", lw=2.2, label="本项目模型")
        ax.plot(curve["x"], curve["规范"], color="#7F8C8D", lw=1.6, ls="--", label="GB 50010 规范")
        ax.axvline({"lam": lam, "rho": rho, "fcu": fcu, "h0": h0}[key], color="#C0392B", ls=":", lw=1.4)
        ax.set_xlabel(param)
        ax.set_ylabel("抗剪承载力 V (kN)")
        ax.grid(alpha=0.25, ls="--")
        ax.legend(frameon=False, fontsize=9)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with right:
        st.subheader("该输入条件下的评估")
        col_a, col_b = st.columns(2)
        col_a.write(f"**名义剪应力** τ = V/(b·h0)")
        col_a.code(f"{tau:.3f} MPa", language=None)
        col_b.write(f"**混凝土抗拉强度** ft")
        col_b.code(f"{0.395 * fcu ** 0.55:.2f} MPa", language=None)
        st.write(
            f"**τ / √f'c = {tau / np.sqrt(0.76 * fcu):.3f}**　"
            f"（无腹筋梁实测通常落在 0.1~0.5，超过 0.6 需警惕参数组合异常）"
        )
        if lam < 1.5 or lam > 3.0:
            st.warning(f"剪跨比 λ = {lam:.2f} 超出 GB 50010 公式适用区间 1.5~3.0，"
                       "规范值按边界取值，仅供参考。")
        if h0 > 800:
            st.info(f"有效高度 h0 = {h0:.0f} mm 属于大尺寸构件。规范公式在该区间的平均误差达 90% 以上，"
                    "建议以模型值为主并关注区间上界。")

        st.subheader("工程使用建议")
        st.markdown(
            f"- **承载力设计值**：取区间**下界** {lo:.0f} kN 作为偏安全估计\n"
            f"- **最可能值**：{v:.0f} kN\n"
            f"- **区间宽度** 约为预测值的 {(hi - lo) / v * 100:.0f}%，宽度越大说明该参数组合越少见\n"
            f"- 本系统预测的是**试验极限承载力**，用于设计时仍需按规范取材料分项系数"
        )

    st.divider()
    with st.expander("模型说明与局限性"):
        st.markdown(
            """
**输入**：梁宽 b、有效高度 h0、剪跨比 λ、纵筋配筋率 ρ、立方体抗压强度 f_cu

**方法**：先把承载力折算为名义剪应力 τ = V/(b·h0)，用随机森林学习 τ 与 λ、ρ、f_cu 的非线性关系，
再按 V = τ·b·h0 还原。这样 b 和 h0 的确定性影响被解析剥离，模型只学强度规律。

**性能**（10 次随机 80/20 划分的均值）：R² = 0.745、MAPE = 18.9%；
规范公式同口径为 R² = 0.131、MAPE = 39.5%。

**局限**：

1. 训练数据来自 22 篇文献，各文献实测值相对规范公式的偏差跨 0.54~1.65 倍，
   说明仍有未记录的影响因素（骨料粒径、加载方式、支座条件等）。
2. 按文献分组的交叉验证 R² 仅 0.43 且波动较大，说明换一批试验来源后精度会下降，
   这是当前试验数据库的共性局限，也是本系统给出预测区间而非单点值的原因。
3. 不适用于配置箍筋的梁、深梁（λ<1.5 应改用拉压杆模型）和纤维增强混凝土构件。
"""
        )


if __name__ == "__main__":
    main()
