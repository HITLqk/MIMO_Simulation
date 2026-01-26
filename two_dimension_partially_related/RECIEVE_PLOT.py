import numpy as np
import matplotlib.pyplot as plt
import os
import json


def generate_and_plot_no_gate_modified():
    # ==========================================
    # 1. 初始化与配置
    # ==========================================
    tx_dir = './radar_sim_data/tx_signals'
    config_path = os.path.join(tx_dir, 'radar_config.json')

    if not os.path.exists(config_path):
        print("错误：找不到配置文件。")
        return

    with open(config_path, 'r') as f:
        sys_config = json.load(f)

    # 提取参数
    c = sys_config['c']
    lambda_val = sys_config['lambda']
    d = sys_config['d']
    Fs = sys_config['Fs']
    Ns = sys_config['Ns']  # 3000点 (5us)
    num_frames = sys_config['num_frames']
    num_rx_x = 4
    num_rx_y = 4
    Tp = sys_config['Tp']  # 5e-6
    B = sys_config['B']

    # ==========================================
    # 2. 目标场景设定 (无波门)
    # ==========================================
    target_R = 1000.0
    target_V = 20.0
    target_theta_deg = 30.0
    target_phi_deg = 5.0
    target_rcs = 10.0
    noise_ratio = 1e-4

    theta_rad = np.deg2rad(target_theta_deg)
    phi_rad = np.deg2rad(target_phi_deg)

    # 物理延迟计算 (绝对时间)
    tau_true = 2 * target_R / c  # ≈ 6.67 us

    # [关键修改] 不再减去波门起始时间，保留绝对延迟
    # 注意：因为 6.67us > 5us(Tp)，标准的逐脉冲处理会发生距离折叠(Aliasing)。
    # 为了画图演示，我们在 Figure 1 中会构造一个 10us 的长窗口来显示它。

    print(f"--- 目标参数 ---")
    print(f"Distance: {target_R}m")
    print(f"Absolute Delay: {tau_true * 1e6:.2f} us ( > Tp=5us )")
    print(f"Gate: DISABLED (Raw Delay)")

    # ==========================================
    # 3. 物理相位预计算
    # ==========================================
    rx_phase_grid = np.zeros((num_rx_x, num_rx_y), dtype=np.complex64)
    for nx in range(num_rx_x):
        for ny in range(num_rx_y):
            phase = 2 * np.pi * (d / lambda_val) * (nx * np.sin(theta_rad) + ny * np.sin(phi_rad))
            rx_phase_grid[nx, ny] = np.exp(1j * phase)

    tx_spatial_phase = np.zeros(16, dtype=np.complex64)
    for mx in range(4):
        for my in range(4):
            idx = mx * 4 + my
            phase = 2 * np.pi * (d / lambda_val) * (mx * np.sin(theta_rad) + my * np.sin(phi_rad))
            tx_spatial_phase[idx] = np.exp(1j * phase)

    # ==========================================
    # 4. 生成数据 (用于绘图)
    # ==========================================
    target_b_idx = 0
    tx_file = os.path.join(tx_dir, f'burst_{target_b_idx:02d}.npy')
    tx_data = np.load(tx_file)  # [16, 4, 3000]

    # --- 步骤 A: 发射波束合成 ---
    sig_at_target_short = np.zeros(Ns, dtype=np.complex64)
    # 取第0个 chirp
    for ch in range(16):
        sig_at_target_short += tx_data[ch, 0, :] * tx_spatial_phase[ch]

    # --- 步骤 B: 构造长窗口回波 (为了展示 6.67us 的延迟) ---
    # 我们创建一个 2倍 Tp 长度的窗口 (10us, 6000点)
    Ns_long = Ns * 2
    sig_long_input = np.zeros(Ns_long, dtype=np.complex64)
    sig_long_input[:Ns] = sig_at_target_short  # 信号在前 5us

    # 在频域施加延迟
    freqs_long = np.fft.fftfreq(Ns_long, d=1 / Fs)
    delay_phase_shift = np.exp(-1j * 2 * np.pi * freqs_long * tau_true)

    spec_long = np.fft.fft(sig_long_input)
    sig_delayed_long = np.fft.ifft(spec_long * delay_phase_shift)

    # 加幅度
    amp_factor = np.sqrt(target_rcs) / (target_R ** 2) * 1e6
    rx_echo_long = sig_delayed_long * amp_factor

    # 加噪声 (长窗口)
    noise_std = np.sqrt(np.mean(np.abs(rx_echo_long[:Ns]) ** 2) * noise_ratio / 2)  # 用前段估算噪声
    if noise_std == 0: noise_std = 1e-6
    rx_echo_long += noise_std * (np.random.randn(Ns_long) + 1j * np.random.randn(Ns_long))

    # --- 步骤 C: 生成 Rx 阵列快照 (用于 Figure 3) ---
    # 我们需要在回波到达的时刻取样。索引 = 6.67us * Fs
    peak_idx = int(tau_true * Fs)
    array_snapshot = np.zeros((num_rx_x, num_rx_y), dtype=np.complex64)

    # 简单的生成逻辑：取峰值时刻的基带值，乘上Rx相位
    base_val = rx_echo_long[peak_idx]

    for nx in range(num_rx_x):
        for ny in range(num_rx_y):
            # 添加相位和一点点独立噪声
            val = base_val * rx_phase_grid[nx, ny]
            n = noise_std * (np.random.randn() + 1j * np.random.randn())
            array_snapshot[nx, ny] = val + n

    # ==========================================
    # 5. 绘图 (Figure 1 & Figure 3)
    # ==========================================

    # ------------------------------------------
    # Figure 1: 时域信号 (显示真实延迟)
    # ------------------------------------------
    fig1 = plt.figure(num=1, figsize=(10, 6))
    fig1.suptitle(f'Figure 1: Raw Time Domain Echo (No Gate, Extended View)', fontsize=14)

    t_us_long = np.arange(Ns_long) / Fs * 1e6  # 0 ~ 10us

    plt.plot(t_us_long, rx_echo_long.real, label='Real Part')
    plt.plot(t_us_long, np.abs(rx_echo_long), 'k--', alpha=0.3, label='Envelope')

    # 标注区域
    plt.axvspan(0, 5, color='green', alpha=0.05, label='Tx Period (0-5us)')
    plt.axvspan(5, 10, color='orange', alpha=0.05, label='Next Period (5-10us)')
    plt.axvline(x=tau_true * 1e6, color='r', linestyle='--', label=f'Echo Arrival ({tau_true * 1e6:.2f}us)')

    plt.title(f'Target R={target_R}m -> Delay={tau_true * 1e6:.2f}us')
    plt.ylabel('Amplitude')
    plt.xlabel('Time (us)')
    plt.xlim(0, 10)  # 强制显示 0 到 10us
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()

    # ------------------------------------------
    # Figure 3: 空间分析 (仅保留 Rx Array Phase)
    # ------------------------------------------
    fig3 = plt.figure(num=3, figsize=(7, 6))  # 调整画布大小，因为只要一张图
    fig3.suptitle(f'Figure 3: Spatial Analysis (Theta={target_theta_deg}°, Phi={target_phi_deg}°)', fontsize=14)

    # 仅绘制 Rx Array Phase Pattern
    phases = np.angle(array_snapshot)
    plt.imshow(phases, cmap='hsv', origin='lower', vmin=-np.pi, vmax=np.pi)
    cbar = plt.colorbar(label='Phase (rad)')

    plt.title('Rx Array Phase Pattern')
    plt.xlabel('Ry Index')
    plt.ylabel('Rx Index')

    # 数值标注
    for x in range(num_rx_x):
        for y in range(num_rx_y):
            deg = np.rad2deg(phases[x, y])
            # 保持文本颜色对比度
            plt.text(y, x, f'{deg:.0f}°', ha='center', va='center', color='black', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    generate_and_plot_no_gate_modified()