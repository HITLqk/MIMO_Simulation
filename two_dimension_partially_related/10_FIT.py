import numpy as np
import os
import json
import matplotlib.pyplot as plt


def process_step8_theta_fit():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_file = './radar_sim_data/step5_rd_peaks/rd_peaks_summary.json'
    output_dir = './radar_sim_data/step8_theta_fit'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_file):
        print("错误：找不到 RD 峰值数据，请先运行步骤 5。")
        return

    # 加载数据
    with open(input_file, 'r') as f:
        rd_data = json.load(f)
    with open(config_path, 'r') as f:
        config = json.load(f)

    # 加载 GT
    gt_theta = 0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt_theta = json.load(f)['Theta']

    print(f"--- 开始步骤8: 最小二乘法拟合测角 (Theta) ---")

    # ==========================================
    # 2. 数据准备
    # ==========================================
    best_burst = rd_data['best_burst']
    peaks_dict = rd_data['rd_peaks_power']  # key是str类型的burst_idx

    # 选取 best_burst 周围的 5 个点: b-2, b-1, b, b+1, b+2
    # 注意：必须确保这些 key 存在于 peaks_dict 中
    burst_indices = []
    powers = []

    for offset in range(-2, 3):
        idx = best_burst + offset
        idx_str = str(idx)
        if idx_str in peaks_dict:
            burst_indices.append(idx)
            powers.append(peaks_dict[idx_str])

    if len(burst_indices) < 3:
        print("错误：有效数据点不足 3 个，无法进行二次拟合。")
        return

    burst_indices = np.array(burst_indices)
    powers = np.array(powers)

    # 计算每个 Burst 对应的扫描角度 theta
    # 必须与发射端的计算逻辑完全一致
    fov_deg = config['fov_deg']
    num_bursts = config['num_bursts']
    scan_angles = np.linspace(-fov_deg / 2, fov_deg / 2, num_bursts)

    theta_x = scan_angles[burst_indices]  # x轴数据 (角度)
    ln_p_y = np.log(powers)  # y轴数据 (对数功率)

    print(f"拟合数据点 (Burst -> Angle):")
    for b, th, p in zip(burst_indices, theta_x, powers):
        print(f"  Burst {b:02d} ({th:5.1f}°): Power={p:.2e}, ln(P)={np.log(p):.2f}")

    # ==========================================
    # 3. 最小二乘拟合 (Least Squares)
    # ==========================================
    # 模型: y = a*x^2 + b*x + c
    # 构造矩阵 X = [x^2, x, 1]
    X_mat = np.column_stack([theta_x ** 2, theta_x, np.ones_like(theta_x)])
    Y_vec = ln_p_y

    # 求解析解 beta = (X.T * X)^-1 * X.T * Y
    # 或者用 np.linalg.lstsq
    beta, residuals, rank, s = np.linalg.lstsq(X_mat, Y_vec, rcond=None)

    a, b, c_coef = beta

    print(f"\n[拟合结果]")
    print(f"  系数: a={a:.4f}, b={b:.4f}, c={c_coef:.4f}")

    # 二次函数对称轴: x = -b / (2a)
    # 注意：a 必须小于 0 (开口向下)，否则不是峰值
    if a >= 0:
        print("  警告：拟合出的曲线开口向上或平坦，无法找到最大值。可能处于波束边缘或有多径干扰。")
        measured_theta = theta_x[np.argmax(powers)]  # 退化为最大值法
    else:
        measured_theta = -b / (2 * a)

    print(f"  拟合角度: {measured_theta:.3f}°")
    print(f"  真实角度: {gt_theta:.3f}°")
    print(f"  误差: {abs(measured_theta - gt_theta):.3f}°")

    # ==========================================
    # 4. 绘图与保存
    # ==========================================
    plt.figure(figsize=(10, 6))

    # 绘制原始数据点
    plt.scatter(theta_x, ln_p_y, color='red', s=80, label='Measured Points (ln P)', zorder=5)

    # 绘制拟合曲线 (生成平滑的 x 轴)
    x_smooth = np.linspace(theta_x[0] - 2, theta_x[-1] + 2, 100)
    y_smooth = a * x_smooth ** 2 + b * x_smooth + c_coef
    plt.plot(x_smooth, y_smooth, 'b-', label=f'LS Fit: $y={a:.2f}x^2+{b:.2f}x+{c_coef:.2f}$')

    # 标记结果
    plt.axvline(measured_theta, color='blue', linestyle='--', label=f'Est: {measured_theta:.2f}°')
    plt.axvline(gt_theta, color='green', linestyle=':', linewidth=2, label=f'GT: {gt_theta:.2f}°')

    # 标记峰值点
    peak_y = a * measured_theta ** 2 + b * measured_theta + c_coef
    plt.scatter([measured_theta], [peak_y], color='blue', marker='*', s=150, zorder=6)

    plt.title(f"Azimuth Theta Estimation (Least Squares Fit)\nError: {abs(measured_theta - gt_theta):.3f}°")
    plt.xlabel("Scan Angle $\\theta$ (deg)")
    plt.ylabel("Log Power $\\ln(P)$")
    plt.legend()
    plt.grid(True)

    save_img = os.path.join(output_dir, 'theta_fit_curve.png')
    plt.savefig(save_img)
    print(f"拟合曲线已保存: {save_img}")

    # 保存最终结果
    result = {
        'measured_theta': float(measured_theta),
        'gt_theta': float(gt_theta),
        'error': float(abs(measured_theta - gt_theta)),
        'fit_coefficients': [float(a), float(b), float(c_coef)]
    }
    with open(os.path.join(output_dir, 'theta_result.json'), 'w') as f:
        json.dump(result, f, indent=4)

    print(f"[Success] 最终测角完成。")


if __name__ == "__main__":
    process_step8_theta_fit()