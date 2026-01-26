import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
import scipy.signal


def generate_and_plot_tx_signals():
    # --- 1. 参数配置 ---
    config = {
        'fc': 35e9,
        'c': 3e8,
        'B': 150e6,
        'Tp': 5e-6,
        'Fs': 600e6,
        'num_tx_x': 4,
        'num_tx_y': 4,
        'num_bursts': 16,
        'num_frames': 256,
        'chirps_per_frame': 4,
        'fov_deg': 90,
    }

    # 导出参数计算
    lambda_val = config['c'] / config['fc']
    d = lambda_val / 2
    Ns = int(config['Tp'] * config['Fs'])

    # 基础波形生成 (LFM)
    t = np.linspace(0, config['Tp'], Ns, endpoint=False)
    gamma = config['B'] / config['Tp']
    # s(t) = exp(j * pi * gamma * t^2)
    s_t = np.exp(1j * np.pi * gamma * (t ** 2))
    H = scipy.linalg.hadamard(4)

    scan_angles = np.linspace(-config['fov_deg'] / 2, config['fov_deg'] / 2, config['num_bursts'])

    print(f"系统参数: Fs={config['Fs'] / 1e6} MHz, B={config['B'] / 1e6} MHz, Tp={config['Tp'] * 1e6} us")
    print("-" * 40)

    # --- 2. 循环生成 (仅选择一个典型的 Burst 进行绘图) ---

    # 为了演示，我们只观察第 12 个 Burst (角度非零，便于观察相位差)
    target_burst_idx = 12

    for b_idx, theta_deg in enumerate(scan_angles):
        # 仅处理我们要观察的那个 burst，模拟生成过程
        if b_idx != target_burst_idx:
            continue

        print(f"正在可视化 Burst {b_idx:02d}: 扫描角度 {theta_deg:.2f}°")

        theta_rad = np.deg2rad(theta_deg)
        # 维度: [通道数(16), Chirp数(4), 采样点数(Ns)]
        burst_data = np.zeros((16, config['chirps_per_frame'], Ns), dtype=np.complex64)

        # 记录用于相位验证的中间数据
        phase_check_array = np.zeros(config['num_tx_x'], dtype=np.complex64)

        for mx in range(config['num_tx_x']):
            # [CRITICAL FIX] 保持你的修正: -1j
            # 理论公式: phase = exp(-j * 2pi * (d/lambda) * mx * sin(theta))
            # d/lambda = 0.5
            phase_shift = np.exp(-1j * 2 * np.pi * 0.5 * mx * np.sin(theta_rad))

            # 保存第一个 chirp 的第一个样本点用于后续画图验证相位
            phase_check_array[mx] = phase_shift

            for my in range(config['num_tx_y']):
                channel_idx = mx * config['num_tx_y'] + my
                for l in range(config['chirps_per_frame']):
                    code_val = H[my, l]  # Hadamard 编码
                    tx_signal = code_val * phase_shift * s_t
                    burst_data[channel_idx, l, :] = tx_signal

        # --- 3. 绘图部分 ---
        plt.figure(figsize=(14, 10))
        plt.suptitle(f'Tx Waveform Analysis: Burst {b_idx} (Angle: {theta_deg:.2f}°)', fontsize=16)

        # 图 1: 时域波形 (取第0个通道，第0个Chirp)
        plt.subplot(2, 2, 1)
        # 取前 500 个点或全部点观察
        plot_len = min(Ns, 1000)
        t_us = t[:plot_len] * 1e6
        signal_to_plot = burst_data[0, 0, :plot_len]

        plt.plot(t_us, signal_to_plot.real, label='Real Part')
        plt.plot(t_us, signal_to_plot.imag, label='Imag Part', alpha=0.5)
        plt.title('Time Domain Signal (Channel 0, Chirp 0)')
        plt.xlabel('Time (us)')
        plt.ylabel('Amplitude')
        plt.legend()
        plt.grid(True)

        # [修改] 图 2: 时频图 (Spectrogram) - 优化为斜线显示
        plt.subplot(2, 2, 2)

        # 核心调整：减小 nperseg 以提高时间分辨率，适应短脉冲
        nperseg_val = 128  # 窗口缩小，捕捉快速变化的频率
        noverlap_val = 120  # 高重叠率 (Step = 8 points)，让时间轴平滑

        f_axis, t_axis, Sxx = scipy.signal.spectrogram(
            burst_data[0, 0, :],
            fs=config['Fs'],
            window='hann',
            nperseg=nperseg_val,
            noverlap=noverlap_val,
            nfft=2048,  # 补零到 2048 点，保证频率轴看起来平滑
            return_onesided=False,
            mode='complex',
            scaling='spectrum'
        )

        # FFT Shift: 将 0Hz 移到中心
        Sxx_shifted = np.fft.fftshift(Sxx, axes=0)
        f_axis_shifted = np.fft.fftshift(f_axis)

        # 转为 dB
        Sxx_db = 10 * np.log10(np.abs(Sxx_shifted) ** 2 + 1e-12)

        # [视觉优化] 使用 gouraud 渲染，使阶梯变成平滑渐变
        plt.pcolormesh(t_axis * 1e6, f_axis_shifted / 1e6, Sxx_db,
                       shading='gouraud', cmap='jet', vmin=-60, vmax=0)

        plt.title('Spectrogram (High Time Res)')
        plt.xlabel('Time (us)')
        plt.ylabel('Frequency (MHz)')
        plt.colorbar(label='Power (dB)')

        # 限制显示范围，聚焦有效区域
        plt.ylim(-50, 200)

        # 辅助线
        plt.axhline(y=0, color='w', linestyle='--', alpha=0.3)
        plt.axhline(y=config['B'] / 1e6, color='w', linestyle='--', alpha=0.8, label='Bandwidth')
        plt.legend(loc='upper right')
        # ... (后面的代码保持不变)
        # 图 3: 波束赋形相位验证 (Phase across Tx_x elements)
        # 验证相位是否随 mx 线性变化
        plt.subplot(2, 2, 3)
        phases = np.angle(phase_check_array)
        # 展开相位避免 wrap-around (从 -pi 跳变到 pi)
        phases_unwrapped = np.unwrap(phases)

        mx_indices = np.arange(config['num_tx_x'])
        plt.plot(mx_indices, np.degrees(phases), 'o-', label='Wrapped Phase')
        plt.plot(mx_indices, np.degrees(phases_unwrapped), 'x--', label='Unwrapped Phase')

        # 理论斜率验证
        theoretical_phase_diff = -2 * np.pi * 0.5 * np.sin(theta_rad)
        plt.title(
            f'Beamforming Phase Check (Target: {theta_deg:.1f}°)\nTheoretical Step: {np.degrees(theoretical_phase_diff):.2f}°')
        plt.xlabel('Tx Antenna Index (X-dim)')
        plt.ylabel('Phase (Degrees)')
        plt.grid(True)
        plt.legend()

        # 图 4: Hadamard 码验证 (同一天线 My, 不同 Chirp 之间的关系)
        plt.subplot(2, 2, 4)
        # 选取 Channel 0 (对应 mx=0, my=0)
        # 比较 Chirp 0 和 Chirp 1 (如果 Hadamard 是 [1, -1, 1, -1] 等)
        # 注意: Hadamard(4) 的行可能是 [1, 1, 1, 1] 或 [1, -1, 1, -1] 等
        c0 = burst_data[0, 0, :100].real
        c1 = burst_data[0, 1, :100].real

        plt.plot(t[:100] * 1e6, c0, label=f'Chirp 0 (Code {H[0, 0]})')
        plt.plot(t[:100] * 1e6, c1, linestyle='--', label=f'Chirp 1 (Code {H[0, 1]})')
        plt.title(f'Hadamard Coding Check (my=0)\nCode Sequence: {H[0, :]}')
        plt.xlabel('Time (us)')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()

        # 只要画了一张图就退出循环，避免弹出太多窗口
        break


if __name__ == "__main__":
    generate_and_plot_tx_signals()