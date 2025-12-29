import numpy as np
import matplotlib.pyplot as plt
import json
import os
import scipy.signal


def verify_signals():
    # ==========================================
    # 1. 加载配置与数据
    # ==========================================
    data_dir = './radar_sim_data/tx_signals'
    config_path = os.path.join(data_dir, 'radar_config.json')

    if not os.path.exists(config_path):
        print("错误：找不到配置文件，请先运行生成代码。")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)

    print(f"--- 系统参数 ---")
    print(f"载频: {config['fc'] / 1e9} GHz, 带宽: {config['B'] / 1e6} MHz")
    print(f"采样率: {config['Fs'] / 1e6} MHz, 脉宽: {config['Tp'] * 1e6} us")

    # 随机选取一个 Burst 文件进行检查 (例如 Burst 8，通常角度非0)
    target_burst_idx = 8
    file_path = os.path.join(data_dir, f'burst_{target_burst_idx:02d}.npy')

    if not os.path.exists(file_path):
        print(f"找不到 {file_path}")
        return

    # 加载数据 [Channels=16, Chirps=4, Samples=3000]
    data = np.load(file_path)
    print(f"\n--- 正在检查 Burst {target_burst_idx} ---")
    print(f"数据维度: {data.shape}")

    # 计算预期的扫描角度
    # 注意：生成代码中 scan_angles 是 linspace(-45, 45, 16)
    scan_angles = np.linspace(-config['fov_deg'] / 2, config['fov_deg'] / 2, config['num_bursts'])
    expected_theta_deg = scan_angles[target_burst_idx]
    print(f"目标波位角度: {expected_theta_deg:.2f} 度")

    # ==========================================
    # 2. 验证 LFM 时频特性 (Time-Frequency Check)
    # ==========================================
    print(f"\n[验证 1] LFM 信号时频特性检查...")
    # 选取通道0, Chirp 0
    sig_sample = data[0, 0, :]

    # 计算瞬时频率
    # 相位解缠 -> 微分 -> 缩放
    phase = np.unwrap(np.angle(sig_sample))
    inst_freq = np.diff(phase) / (2 * np.pi) * config['Fs']

    # 理论斜率
    slope_theoretical = config['B'] / config['Tp']
    # 实际斜率 (线性拟合)
    t_axis = np.linspace(0, config['Tp'], len(inst_freq))
    poly_fit = np.polyfit(t_axis, inst_freq, 1)
    slope_actual = poly_fit[0]

    print(f"  理论调频斜率: {slope_theoretical / 1e12:.4f} MHz/us")
    print(f"  实际调频斜率: {slope_actual / 1e12:.4f} MHz/us")

    # 绘图：时频图
    plt.figure(figsize=(10, 8))

    plt.subplot(2, 2, 1)
    plt.specgram(sig_sample, NFFT=256, Fs=config['Fs'], noverlap=128)
    plt.title(f"Spectrogram (Chirp 0)")
    plt.ylabel("Frequency (Hz)")
    plt.xlabel("Time (s)")

    plt.subplot(2, 2, 2)
    plt.plot(t_axis * 1e6, inst_freq / 1e6)
    plt.title("Instantaneous Frequency")
    plt.xlabel("Time (us)")
    plt.ylabel("Frequency (MHz)")
    plt.grid(True)

    # ==========================================
    # 3. 验证 MIMO 慢时间正交性 (Hadamard Check)
    # ==========================================
    print(f"\n[验证 2] 纵向阵元 MIMO 正交性检查...")
    # 选取横向 mx=0 的这一列阵元 (对应通道 0, 1, 2, 3)
    # 检查它们发射的4个Chirp之间的相关性

    # 提取 mx=0 的 4个纵向阵元数据
    # data shape: (16, 4, 3000) -> 选取前4个channel
    # 仅需取每个Chirp的第一个采样点来验证编码即可 (因为LFM波形一样，只有幅度符号不同)
    codes_extracted = data[0:4, :, 0].real  # shape (4, 4) -> [my, chirp_idx]

    # 归一化 (取符号)
    codes_sign = np.sign(codes_extracted)

    print("  提取到的编码矩阵 (Sign):")
    print(codes_sign)

    # 计算相关性矩阵 R = H * H.T
    correlation_matrix = np.dot(codes_sign, codes_sign.T)
    print("  正交性检查 (相关矩阵, 非对角线应为0):")
    print(correlation_matrix)

    is_orthogonal = np.allclose(correlation_matrix, 4 * np.eye(4))
    if is_orthogonal:
        print("  >> 结果: PASS (完全正交)")
    else:
        print("  >> 结果: FAIL (不正交)")

    plt.subplot(2, 2, 3)
    plt.imshow(correlation_matrix, cmap='coolwarm', vmin=-4, vmax=4)
    plt.colorbar()
    plt.title("MIMO Orthogonality Matrix\n(Identity = Good)")
    plt.xlabel("Tx Element Index (my)")
    plt.ylabel("Tx Element Index (my)")

    # ==========================================
    # 4. 验证 横向 DBF 波束指向 (Phased Array Check)
    # ==========================================
    print(f"\n[验证 3] 横向 DBF 相位扫描检查...")
    # 选取 my=0, Chirp=0, 提取 mx=0,1,2,3 的信号
    # 通道索引: channel_idx = mx * 4 + my
    # 即索引 0, 4, 8, 12
    mx_indices = [0, 1, 2, 3]
    channel_indices = [mx * 4 for mx in mx_indices]

    # 提取每个阵元的第一个采样点相位
    phases = np.angle(data[channel_indices, 0, 0])
    phases_unwrapped = np.unwrap(phases)

    # 计算相位差
    phase_diffs = np.diff(phases_unwrapped)
    avg_phase_diff = np.mean(phase_diffs)

    # 理论相位差 d_phi = 2*pi * (d/lambda) * sin(theta)
    # d/lambda = 0.5
    expected_phase_diff = -1 * 2 * np.pi * 0.5 * np.sin(np.deg2rad(expected_theta_deg))

    # 修正周期性 (将相位差映射到 -pi 到 pi 间比较，或者直接比较值)
    # 这里直接比较数值，允许 2pi 的倍数差异
    print(f"  测量相位差 (mx 间): {avg_phase_diff:.4f} rad")
    print(f"  理论相位差 (theta={expected_theta_deg:.1f}): {expected_phase_diff:.4f} rad")

    error = np.abs(avg_phase_diff - expected_phase_diff)
    if error < 1e-3:
        print("  >> 结果: PASS (相位斜率正确)")
    else:
        print("  >> 结果: WARNING (相位偏差较大，请检查角度定义)")

    plt.subplot(2, 2, 4)
    plt.plot(mx_indices, phases_unwrapped, 'o-', label='Measured')

    # 绘制理论线
    theoretical_line = phases_unwrapped[0] + np.array(mx_indices) * expected_phase_diff
    plt.plot(mx_indices, theoretical_line, 'r--', label='Theoretical')

    plt.title(f"DBF Phase Shift (Theta={expected_theta_deg:.1f}°)")
    plt.xlabel("Horizontal Element (mx)")
    plt.ylabel("Phase (rad)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    verify_signals()