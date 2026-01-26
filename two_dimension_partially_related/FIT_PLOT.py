import numpy as np
import os
import json
import matplotlib.pyplot as plt


def process_and_plot_theta_fit_separate():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_file = './radar_sim_data/step5_rd_peaks/rd_peaks_summary.json'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    # 加载系统配置
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        fov_deg = config['fov_deg']
        num_bursts = config['num_bursts']
    else:
        # 默认参数
        fov_deg = 90
        num_bursts = 16
        print("[Warning] 使用默认系统参数")

    # 加载 Ground Truth
    gt_theta = 30.0  # 默认
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt_data = json.load(f)
            gt_theta = gt_data.get('Theta', 30.0)

    # ==========================================
    # 2. 数据获取 (本地读取 或 模拟生成)
    # ==========================================
    burst_indices = []
    powers = []

    # 尝试读取上一步的 RD 峰值
    if os.path.exists(input_file):
        print(f"[Info] 读取本地数据: {input_file}")
        with open(input_file, 'r') as f:
            rd_data = json.load(f)
        best_burst = rd_data['best_burst']
        peaks_dict = rd_data['rd_peaks_power']

        # 提取 best_burst 及其邻居 (b-2 到 b+2)
        for offset in range(-2, 3):
            idx = best_burst + offset
            if str(idx) in peaks_dict:
                burst_indices.append(idx)
                powers.append(peaks_dict[str(idx)])
    else:
        print("[Warning] 本地数据不存在，生成模拟波束扫描数据...")
        # 模拟高斯波束形状
        scan_angles_all = np.linspace(-fov_deg / 2, fov_deg / 2, num_bursts)
        best_burst = np.argmin(np.abs(scan_angles_all - gt_theta))
        sigma_beam = 3.0
        for offset in range(-2, 3):
            idx = best_burst + offset
            if 0 <= idx < num_bursts:
                theta_scan = scan_angles_all[idx]
                p = 100 * np.exp(-(theta_scan - gt_theta) ** 2 / (2 * sigma_beam ** 2))
                noise_factor = 1 + 0.05 * np.random.randn()
                burst_indices.append(idx)
                powers.append(p * noise_factor)

    if len(burst_indices) < 3:
        print("错误：有效数据点不足 3 个，无法拟合。")
        return

    # 转换为 Numpy 数组
    burst_indices = np.array(burst_indices)
    powers = np.array(powers)

    # 计算对应的扫描角度
    scan_angles_all = np.linspace(-fov_deg / 2, fov_deg / 2, num_bursts)
    theta_x = scan_angles_all[burst_indices]

    # 对数变换
    ln_p_y = np.log(powers)

    print(f"--- 步骤8: 最小二乘法测角可视化 ---")
    print(f"拟合数据点数量: {len(theta_x)}")

    # ==========================================
    # 3. 最小二乘拟合 (LS Fitting)
    # ==========================================
    # 构造设计矩阵 X = [theta^2, theta, 1]
    X_mat = np.column_stack([theta_x ** 2, theta_x, np.ones_like(theta_x)])
    Y_vec = ln_p_y

    # 求解 Beta = [a, b, c]
    beta, residuals, rank, s = np.linalg.lstsq(X_mat, Y_vec, rcond=None)
    a, b, c_coef = beta  # <--- 注意这里变量名是 c_coef

    # 计算峰值位置: theta = -b / (2a)
    if a < 0:
        measured_theta = -b / (2 * a)
    else:
        measured_theta = theta_x[np.argmax(powers)]
        print("[Warning] 拟合曲线开口向上，拟合失效，退化为最大值选取。")

    print(f"拟合系数: a={a:.3f}, b={b:.3f}, c={c_coef:.3f}")
    print(f"测角结果: {measured_theta:.3f}° (GT: {gt_theta:.3f}°)")

    # ==========================================
    # 4. 可视化绘图 (分开画)
    # ==========================================

    # --- Figure 1: 原始扫描能量 (Linear Scale) ---
    plt.figure(num=1, figsize=(10, 6))

    plt.plot(theta_x, powers, 'ro', markersize=10, label='Measured Samples')
    plt.vlines(theta_x, 0, powers, colors='r', linestyles='dotted', alpha=0.5)

    x_smooth = np.linspace(theta_x[0] - 3, theta_x[-1] + 3, 200)
    y_smooth_log = a * x_smooth ** 2 + b * x_smooth + c_coef
    y_smooth_linear = np.exp(y_smooth_log)

    plt.plot(x_smooth, y_smooth_linear, 'b-', alpha=0.6, label='Reconstructed Beam Shape')
    plt.axvline(measured_theta, color='green', linestyle='--', label=f'Estimated Peak: {measured_theta:.2f}°')

    plt.title('Figure 1: Raw Beam Scanning Data (Linear Scale)\nDiscrete sampling misses the true peak')
    plt.xlabel('Scan Angle (deg)')
    plt.ylabel('Signal Power (Linear)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # --- Figure 2: 对数域拟合 (Log Scale) ---
    plt.figure(num=2, figsize=(10, 6))

    plt.scatter(theta_x, ln_p_y, color='purple', s=80, label='Log Data ($\ln P$)')

    # [修正处] 使用 c_coef 而不是 c
    plt.plot(x_smooth, y_smooth_log, 'k--', linewidth=2,
             label=f'Quadratic Fit: $y={a:.2f}x^2+{b:.2f}x+{c_coef:.2f}$')

    peak_y_log = a * measured_theta ** 2 + b * measured_theta + c_coef
    plt.plot(measured_theta, peak_y_log, 'b*', markersize=15, label='Vertex (Calculated)')

    plt.title('Figure 2: Log-Domain Fitting (Quadratic Model)\nGaussian Beam becomes a Parabola in Log scale')
    plt.xlabel('Scan Angle (deg)')
    plt.ylabel('Log Power ($\ln P$)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # --- Figure 3: 残差分析 ---
    plt.figure(num=3, figsize=(8, 6))

    y_fit = a * theta_x ** 2 + b * theta_x + c_coef
    residuals_val = ln_p_y - y_fit

    plt.stem(theta_x, residuals_val, linefmt='b-', markerfmt='bo', basefmt='k-')
    plt.axhline(0, color='k', linestyle='-')

    rmse = np.sqrt(np.mean(residuals_val ** 2))

    plt.title(f'Figure 3: Fitting Residuals (RMSE = {rmse:.4f})')
    plt.xlabel('Scan Angle (deg)')
    plt.ylabel('Residual')
    plt.grid(True)
    plt.tight_layout()

    # --- Figure 4: 精度验证 ---
    plt.figure(num=4, figsize=(8, 4))

    plt.yticks([])
    plt.xlim(gt_theta - 2, gt_theta + 2)
    plt.ylim(0, 1)

    plt.axvline(gt_theta, color='green', linewidth=3, label='Ground Truth')
    plt.text(gt_theta, 0.6, f' GT\n {gt_theta:.2f}°', color='green', ha='center')

    plt.axvline(measured_theta, color='red', linewidth=3, linestyle='--', label='Estimated')
    plt.text(measured_theta, 0.4, f' Est\n {measured_theta:.2f}°', color='red', ha='center')

    error = abs(measured_theta - gt_theta)
    plt.title(f'Figure 4: Estimation Accuracy\nAbsolute Error: {error:.4f}°')
    plt.xlabel('Azimuth Angle (deg)')
    plt.legend()
    plt.grid(True, axis='x')
    plt.tight_layout()

    print("绘图完成，已生成 4 个独立窗口。")
    plt.show()


if __name__ == "__main__":
    process_and_plot_theta_fit_separate()