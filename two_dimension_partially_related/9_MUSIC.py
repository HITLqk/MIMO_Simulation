import numpy as np
import os
import json
import matplotlib.pyplot as plt


def process_step7_music():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step6_virtual_array'
    output_dir = './radar_sim_data/step7_music'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    os.makedirs(output_dir, exist_ok=True)

    with open(config_path, 'r') as f:
        config = json.load(f)

    # 提取参数
    d_lambda = 0.5  # d/lambda

    # 加载 Ground Truth (用于验证)
    gt_phi = 0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt_phi = json.load(f)['Phi']

    # 加载虚拟阵列信号 [7]
    input_file = os.path.join(input_dir, 'virtual_array_signal.npy')
    if not os.path.exists(input_file):
        print("错误：找不到虚拟阵列信号。")
        return

    x = np.load(input_file)  # Signal vector

    print(f"--- 开始步骤7: MUSIC 测角 (Phi) ---")
    print(f"信号维度: {x.shape}")

    # ==========================================
    # 2. MUSIC 算法实现
    # ==========================================

    # 2.1 构建协方差矩阵 Rxx
    # 对于单快拍数据，R = x * x^H
    x = x.reshape(-1, 1)  # (7, 1)
    R = x @ x.conj().T  # (7, 7)

    # 2.2 特征分解
    # eigh 返回特征值按升序排列
    eig_vals, eig_vecs = np.linalg.eigh(R)

    # 2.3 分离信号与噪声子空间
    # 只有一个目标 -> 最大的特征值对应信号子空间
    # 剩下的对应噪声子空间
    # 注意：eigh 是升序，所以最后一个是最大的
    Un = eig_vecs[:, :-1]  # 取前 6 个特征向量作为噪声子空间

    print(f"特征值 (升序): {np.real(eig_vals)}")

    # 2.4 空间谱扫描 (Spectrum Scan)
    # 扫描范围: -60 到 60 度 (假设视场角)
    scan_grid = np.linspace(-60, 60, 1201)  # 0.1度分辨率
    spectrum = []

    # 虚拟阵列索引 u: 0 到 6
    u_indices = np.arange(7).reshape(-1, 1)

    for phi_deg in scan_grid:
        phi_rad = np.deg2rad(phi_deg)

        # 构造导向矢量 a(phi)
        # Phase = 2 * pi * d/lambda * u * sin(phi)
        a = np.exp(1j * 2 * np.pi * d_lambda * u_indices * np.sin(phi_rad))

        # 计算 MUSIC 谱: 1 / (a^H * Un * Un^H * a)
        # 分母 = norm(Un^H * a)^2
        denom = np.linalg.norm(Un.conj().T @ a) ** 2
        P = 1 / (denom + 1e-12)  # 加小量防止除零
        spectrum.append(P)

    spectrum = np.array(spectrum)

    # 归一化谱 (dB)
    spectrum_db = 10 * np.log10(spectrum / np.max(spectrum))

    # ==========================================
    # 3. 峰值搜索与精细化
    # ==========================================
    peak_idx = np.argmax(spectrum_db)
    measured_phi = scan_grid[peak_idx]

    print(f"\n[测角结果]")
    print(f"  MUSIC估计角度: {measured_phi:.2f}°")
    print(f"  真实角度 (GT): {gt_phi:.2f}°")
    print(f"  误差: {abs(measured_phi - gt_phi):.2f}°")

    # 保存结果
    result = {
        'measured_phi': float(measured_phi),
        'gt_phi': float(gt_phi),
        'spectrum_peak_db': float(np.max(spectrum_db))
    }
    with open(os.path.join(output_dir, 'music_result.json'), 'w') as f:
        json.dump(result, f, indent=4)

    # ==========================================
    # 4. 绘图
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.plot(scan_grid, spectrum_db, linewidth=2, label='MUSIC Spectrum')
    plt.axvline(measured_phi, color='r', linestyle='--', label=f'Est: {measured_phi:.2f}°')
    plt.axvline(gt_phi, color='g', linestyle=':', linewidth=2, label=f'GT: {gt_phi:.2f}°')

    plt.title(f"MUSIC Spatial Spectrum (Elevation Phi)\nError: {abs(measured_phi - gt_phi):.2f}°")
    plt.xlabel("Elevation Angle $\phi$ (deg)")
    plt.ylabel("Normalized Power (dB)")
    plt.legend()
    plt.grid(True)
    plt.xlim(gt_phi - 20, gt_phi + 20)  # 聚焦显示

    save_path = os.path.join(output_dir, 'music_spectrum.png')
    plt.savefig(save_path)
    print(f"谱图已保存: {save_path}")


if __name__ == "__main__":
    process_step7_music()