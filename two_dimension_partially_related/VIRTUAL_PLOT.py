import numpy as np
import os
import json
import matplotlib.pyplot as plt


def process_and_plot_virtual_array_separate():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step4_velocity'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    # 加载 Ground Truth 用于验证
    gt_phi = 5.0  # 默认值
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt_data = json.load(f)
            gt_phi = gt_data.get('Phi', 5.0)
            print(f"[Info] 读取 Ground Truth Phi: {gt_phi}°")

    # ==========================================
    # 2. 数据加载 (支持模拟)
    # ==========================================
    input_file = os.path.join(input_dir, 'music_input_data.npy')

    if os.path.exists(input_file):
        print(f"[Info] 读取本地文件: {input_file}")
        mimo_matrix = np.load(input_file)  # Shape: [Tx=4, Rx=4]
    else:
        print("[Warning] 本地文件不存在，生成模拟数据演示...")
        # 模拟一个 4x4 的 MIMO 矩阵
        # 假设目标在 Phi = 5 度
        mimo_matrix = np.zeros((4, 4), dtype=np.complex64)
        d_lambda = 0.5
        phi_rad = np.deg2rad(gt_phi)

        # 模拟信号模型: exp( j * 2pi * d/lambda * (tx + rx) * sin(phi) )
        # 注意：这里假设 tx 和 rx 都是按 d 步进排列
        for tx in range(4):
            for rx in range(4):
                # u = tx + rx 是虚拟阵元位置
                phase = 2 * np.pi * d_lambda * (tx + rx) * np.sin(phi_rad)
                # 加一点噪声和幅度扰动
                noise = 0.05 * (np.random.randn() + 1j * np.random.randn())
                mimo_matrix[tx, rx] = np.exp(1j * phase) + noise

    print(f"--- 步骤6: 虚拟孔径合成可视化 ---")
    print(f"输入矩阵维度: {mimo_matrix.shape}")

    # ==========================================
    # 3. 合成虚拟阵列 (核心算法)
    # ==========================================
    # 虚拟阵元索引 u = tx + rx
    # 范围: 0+0=0 到 3+3=6，共 7 个虚拟阵元
    num_virtual = 7
    virtual_array = np.zeros(num_virtual, dtype=np.complex64)
    redundancy_count = np.zeros(num_virtual, dtype=int)

    # 用于 Figure 3 的热力图数据
    contribution_map = np.full((4, 4), np.nan)  # Tx-Rx 贡献分布

    for tx in range(4):
        for rx in range(4):
            u = tx + rx
            val = mimo_matrix[tx, rx]

            # 核心步骤：相干叠加
            virtual_array[u] += val
            redundancy_count[u] += 1

            # 记录相位用于展示 (这是第 u 个虚拟阵元的第 k 个贡献者)
            contribution_map[tx, rx] = u

    # ==========================================
    # 4. 理论验证与拟合
    # ==========================================
    phases = np.angle(virtual_array)
    phases_unwrapped = np.unwrap(phases)

    indices = np.arange(num_virtual)

    # 线性拟合相位斜率
    coeffs = np.polyfit(indices, phases_unwrapped, 1)
    measured_slope = coeffs[0]

    # 理论计算
    d_lambda = 0.5
    theory_slope = 2 * np.pi * d_lambda * np.sin(np.deg2rad(gt_phi))

    # 反推测量角度
    measured_phi_rad = np.arcsin(measured_slope / (2 * np.pi * d_lambda))
    measured_phi_deg = np.rad2deg(measured_phi_rad)

    print(f"相位线性度检查:")
    print(f"  理论斜率: {theory_slope:.3f} (对应 {gt_phi}°)")
    print(f"  实测斜率: {measured_slope:.3f} (对应 {measured_phi_deg:.2f}°)")

    # ==========================================
    # 5. 可视化绘图 (分开画)
    # ==========================================

    # --- Figure 1: 虚拟阵列幅度分布 (Amplitude & Redundancy) ---
    plt.figure(num=1, figsize=(10, 6))

    # 绘制幅度
    amps = np.abs(virtual_array)
    plt.plot(indices, amps, 'b-o', linewidth=2, label='Signal Amplitude')

    # 绘制叠加次数 (右轴)
    ax2 = plt.gca().twinx()
    ax2.bar(indices, redundancy_count, color='gray', alpha=0.3, label='Redundancy Count')
    ax2.set_ylabel('Number of Overlaps')
    ax2.set_ylim(0, 5)

    plt.title('Figure 1: Virtual Array Amplitude & Redundancy\n(Center elements are stronger due to overlaps)')
    plt.xlabel('Virtual Element Index (u)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # 图例合并
    lines, labels = plt.gca().get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    plt.legend(lines + lines2, labels + labels2, loc='upper right')
    plt.tight_layout()

    # --- Figure 2: 相位线性度 (Phase Linearity) ---
    plt.figure(num=2, figsize=(10, 6))

    plt.plot(indices, phases_unwrapped, 's-', color='blue', linewidth=2, label='Measured Phase')

    # 画理论线
    theory_line = indices * theory_slope + phases_unwrapped[0]  # 对齐截距
    plt.plot(indices, theory_line, 'r--', label=f'Theoretical (Phi={gt_phi}°)')

    plt.title(f'Figure 2: Phase Linearity Check\nMeasured Angle: {measured_phi_deg:.2f}°')
    plt.xlabel('Virtual Element Index (u)')
    plt.ylabel('Unwrapped Phase (rad)')
    plt.legend()
    plt.grid(True)

    # 标注误差
    rmse = np.sqrt(np.mean((phases_unwrapped - theory_line) ** 2))
    plt.text(0.5, phases_unwrapped[-1], f'RMSE: {rmse:.3f} rad', color='red', fontweight='bold')
    plt.tight_layout()

    # --- Figure 3: 合成逻辑热力图 (Synthesis Logic) ---
    plt.figure(num=3, figsize=(8, 6))

    # 绘制 u = tx + rx 的分布
    plt.imshow(contribution_map, origin='lower', cmap='viridis')

    # 在格子里标出虚拟索引
    for tx in range(4):
        for rx in range(4):
            u_idx = int(contribution_map[tx, rx])
            plt.text(rx, tx, f'u={u_idx}', ha='center', va='center', color='white', fontweight='bold')

    plt.title('Figure 3: Virtual Element Mapping (u = Tx + Rx)\nColor indicates Virtual Index')
    plt.xlabel('Rx Index')
    plt.ylabel('Tx Index')
    plt.colorbar(label='Virtual Index (u)')
    plt.tight_layout()

    # --- Figure 4: 极坐标星座图 (Complex Constellation) ---
    plt.figure(num=4, figsize=(8, 8))

    # 画出复数平面上的点
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)

    # 使用颜色渐变表示索引
    colors = plt.cm.jet(np.linspace(0, 1, num_virtual))

    for i in range(num_virtual):
        z = virtual_array[i]
        plt.plot([0, z.real], [0, z.imag], '-', color=colors[i], alpha=0.5)  # 连线到原点
        plt.plot(z.real, z.imag, 'o', color=colors[i], markersize=10, label=f'Elm {i}')
        # 标注索引
        plt.text(z.real, z.imag, f' {i}', fontsize=12)

    # 画一个单位圆参考 (归一化幅度后)
    max_amp = np.max(np.abs(virtual_array))
    circle = plt.Circle((0, 0), max_amp, color='gray', fill=False, linestyle='--', alpha=0.3)
    plt.gca().add_patch(circle)

    plt.title('Figure 4: Complex Signal Constellation\n(Rotating vector indicates phase shift)')
    plt.xlabel('Real Part')
    plt.ylabel('Imaginary Part')
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()

    print("绘图完成，已生成 4 个独立窗口。")
    plt.show()


if __name__ == "__main__":
    process_and_plot_virtual_array_separate()