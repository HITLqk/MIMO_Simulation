import numpy as np
import os
import json
import matplotlib.pyplot as plt


def process_and_plot_music_separate():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step6_virtual_array'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    # 加载 Ground Truth
    gt_phi = 5.0  # 默认值
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt_data = json.load(f)
            gt_phi = gt_data.get('Phi', 5.0)
            print(f"[Info] 读取 Ground Truth Phi: {gt_phi}°")

    # 提取参数
    d_lambda = 0.5
    num_elements = 7

    # ==========================================
    # 2. 数据加载 (支持模拟)
    # ==========================================
    input_file = os.path.join(input_dir, 'virtual_array_signal.npy')

    if os.path.exists(input_file):
        print(f"[Info] 读取本地文件: {input_file}")
        x = np.load(input_file)  # Signal vector [7]
    else:
        print("[Warning] 本地文件不存在，生成模拟数据演示...")
        # 模拟 7 阵元信号 (单快拍)
        # 信号模型: x = s * a(theta) + n
        indices = np.arange(num_elements)
        phi_rad = np.deg2rad(gt_phi)

        # 导向矢量
        a = np.exp(1j * 2 * np.pi * d_lambda * indices * np.sin(phi_rad))

        # 信号幅度 (假设经过相干积累，信噪比较高)
        signal_amp = 100
        noise = 5 * (np.random.randn(num_elements) + 1j * np.random.randn(num_elements))

        x = signal_amp * a + noise

    print(f"--- 步骤7: MUSIC 超分辨测角可视化 ---")
    print(f"输入信号维度: {x.shape} (Virtual Elements)")

    # ==========================================
    # 3. MUSIC 核心算法
    # ==========================================

    # 3.1 构建协方差矩阵 Rxx
    # Reshape x to column vector (N, 1)
    x_vec = x.reshape(-1, 1)
    # 对于单快拍 (Single Snapshot)，R 的秩为 1
    # 实际中通常需要多快拍求平均，这里演示单快拍 MUSIC
    R = x_vec @ x_vec.conj().T  # (7, 7)

    # 3.2 特征分解 (Eigen Decomposition)
    # eigh 返回特征值按升序排列
    eig_vals, eig_vecs = np.linalg.eigh(R)

    # 排序特征值 (从大到小，方便观察)
    sorted_indices = np.argsort(eig_vals)[::-1]
    eig_vals_sorted = eig_vals[sorted_indices]
    eig_vecs_sorted = eig_vecs[:, sorted_indices]

    # 3.3 子空间分离
    # 最大的 1 个特征值对应信号子空间 (因为只有一个目标)
    # 剩下的 N-1 个对应噪声子空间
    num_sources = 1
    Us = eig_vecs_sorted[:, :num_sources]  # 信号子空间
    Un = eig_vecs_sorted[:, num_sources:]  # 噪声子空间 (7, 6)

    print(f"最大特征值: {eig_vals_sorted[0]:.2e}")
    print(f"噪声特征值均值: {np.mean(eig_vals_sorted[1:]):.2e}")

    # 3.4 空间谱扫描 (Spectrum Scan)
    scan_grid = np.linspace(-60, 60, 1201)  # 0.1度分辨率
    spectrum = []
    null_spectrum = []  # 记录分母，用于展示正交性

    u_indices = np.arange(num_elements).reshape(-1, 1)

    for phi_deg in scan_grid:
        phi_rad = np.deg2rad(phi_deg)

        # 构造扫描导向矢量 a(phi)
        a_scan = np.exp(1j * 2 * np.pi * d_lambda * u_indices * np.sin(phi_rad))

        # 计算投影到噪声子空间的模长平方: |a^H * Un|^2
        # 这是 MUSIC 公式的分母，理论上在目标方向应为 0 (正交)
        proj_noise = Un.conj().T @ a_scan
        denom = np.linalg.norm(proj_noise) ** 2

        null_spectrum.append(denom)

        # MUSIC 谱: 1 / 分母
        P = 1 / (denom + 1e-12)
        spectrum.append(P)

    spectrum = np.array(spectrum)
    null_spectrum = np.array(null_spectrum)

    # 归一化谱 (dB)
    spectrum_db = 10 * np.log10(spectrum / np.max(spectrum))

    # 寻找峰值
    peak_idx = np.argmax(spectrum_db)
    measured_phi = scan_grid[peak_idx]

    print(f"测角结果: {measured_phi:.2f}° (GT: {gt_phi:.2f}°)")

    # ==========================================
    # 4. 可视化绘图 (分开画)
    # ==========================================

    # --- Figure 1: 特征值分布 (Eigenvalue Spectrum) ---
    plt.figure(num=1, figsize=(10, 6))

    plt.semilogy(range(1, num_elements + 1), eig_vals_sorted, 'o-', linewidth=2, markersize=8)

    # 标记信号和噪声区域
    plt.axvline(x=1.5, color='r', linestyle='--', label='Subspace Boundary')
    plt.text(1.1, eig_vals_sorted[0], 'Signal Subspace\n(Large Eigenvalue)', color='red', ha='left', va='bottom')
    plt.text(3.5, eig_vals_sorted[3], 'Noise Subspace\n(Small Eigenvalues)', color='blue', ha='center', va='bottom')

    plt.title('Figure 1: Eigenvalue Distribution (Subspace Separation)')
    plt.xlabel('Eigenvalue Index')
    plt.ylabel('Magnitude (Log Scale)')
    plt.grid(True, which="both", ls="-")
    plt.legend()
    plt.tight_layout()

    # --- Figure 2: 正交性验证 (The "Null" Spectrum) ---
    plt.figure(num=2, figsize=(10, 6))

    # 绘制分母（投影模长），它应该在目标方向“下凹”到零
    plt.plot(scan_grid, 10 * np.log10(null_spectrum + 1e-15), color='green', linewidth=2)
    plt.axvline(measured_phi, color='r', linestyle='--', label=f'Estimated: {measured_phi:.2f}°')

    plt.title('Figure 2: Orthogonality Check (Projection on Noise Subspace)\nIdeally Zero (-Inf dB) at Target Angle')
    plt.xlabel('Angle (deg)')
    plt.ylabel('Projection Power (dB)')
    plt.legend()
    plt.grid(True)
    plt.xlim(measured_phi - 20, measured_phi + 20)
    plt.tight_layout()

    # --- Figure 3: MUSIC 空间谱 (Spatial Spectrum) ---
    plt.figure(num=3, figsize=(10, 6))

    plt.plot(scan_grid, spectrum_db, linewidth=2, color='blue', label='MUSIC Spectrum')
    plt.axvline(measured_phi, color='r', linestyle='--', label=f'Peak: {measured_phi:.2f}°')
    plt.axvline(gt_phi, color='g', linestyle=':', linewidth=2, label=f'Ground Truth: {gt_phi:.2f}°')

    plt.title(f'Figure 3: MUSIC Spatial Spectrum\nSuper-Resolution Peak')
    plt.xlabel('Elevation Angle (deg)')
    plt.ylabel('Normalized Power (dB)')
    plt.legend()
    plt.grid(True)
    plt.xlim(-60, 60)
    plt.ylim(-60, 5)  # 限制显示范围，突出尖峰
    plt.tight_layout()

    # --- Figure 4: 极坐标方向图 (Polar Plot) ---
    plt.figure(num=4, figsize=(8, 8))
    ax = plt.subplot(111, projection='polar')

    # 转换角度到弧度 (注意：极坐标通常 0 度在右边，雷达习惯 0 度在前/上)
    # 我们调整一下显示，使 90 度朝上对应 0 度方位
    theta_rad = np.deg2rad(scan_grid)

    # 为了视觉效果，将 dB 映射到正半径
    # map -60dB to 0, 0dB to 1
    r_val = spectrum_db + 60
    r_val[r_val < 0] = 0
    r_val = r_val / 60.0

    # 旋转 90 度使得 0 度朝北
    ax.plot(theta_rad + np.pi / 2, r_val, color='purple', linewidth=2)

    # 标记目标
    ax.plot([np.deg2rad(measured_phi) + np.pi / 2, np.deg2rad(measured_phi) + np.pi / 2], [0, 1.1],
            'r--', label='DoA')

    ax.set_theta_zero_location("N")  # 0度朝北
    ax.set_theta_direction(-1)  # 顺时针
    ax.set_thetamin(-60)  # 限制显示扇区
    ax.set_thetamax(60)
    ax.set_title('Figure 4: Direction of Arrival (Polar View)', va='bottom')
    ax.legend()
    plt.tight_layout()

    print("绘图完成，已生成 4 个独立窗口。")
    plt.show()


if __name__ == "__main__":
    process_and_plot_music_separate()