import numpy as np
import matplotlib.pyplot as plt
import json
import os
import scipy.signal


def verify_rx_signals():
    # ==========================================
    # 1. 基础配置与数据加载
    # ==========================================
    rx_dir = './radar_sim_data/rx_signals'
    tx_dir = './radar_sim_data/tx_signals'

    # 读取配置
    if not os.path.exists(os.path.join(rx_dir, 'ground_truth.json')):
        print("错误: 找不到接收数据，请先运行生成脚本。")
        return

    with open(os.path.join(tx_dir, 'radar_config.json'), 'r') as f:
        sys_config = json.load(f)
    with open(os.path.join(rx_dir, 'ground_truth.json'), 'r') as f:
        gt = json.load(f)

    # 提取参数
    Fs = sys_config['Fs']
    B = sys_config['B']
    Tp = sys_config['Tp']
    c = sys_config['c']
    fc = sys_config['fc']
    lambda_val = c / fc
    Ns = sys_config['Ns']

    # 目标真值
    target_R = gt['R']
    target_V = gt['V']
    target_theta = gt['Theta']
    target_phi = gt['Phi']
    gate_start = gt['Gate_Start']

    print(f"--- 验证目标 ---")
    print(f"真值: 距离={target_R}m, 速度={target_V}m/s")
    print(f"真值: Theta={target_theta}°, Phi={target_phi}°")

    # ==========================================
    # 2. 自动选择最佳波位 (Burst)
    # ==========================================
    # 我们应该检查波束指向最接近目标角度(30度)的那个Burst
    scan_angles = np.linspace(-sys_config['fov_deg'] / 2, sys_config['fov_deg'] / 2, sys_config['num_bursts'])
    best_burst_idx = (np.abs(scan_angles - target_theta)).argmin()

    print(f"\n[Info] 选择 Burst {best_burst_idx} (指向 {scan_angles[best_burst_idx]:.1f}°) 进行验证...")

    file_path = os.path.join(rx_dir, f'burst_{best_burst_idx:02d}_rx.npy')
    if not os.path.exists(file_path):
        print(f"错误: 文件 {file_path} 不存在。")
        return

    # 加载数据: [Nx=4, Ny=4, Frame=256, Chirp=4, Sample=3000]
    rx_data = np.load(file_path)
    print(f"数据加载成功, 维度: {rx_data.shape}")

    # 准备绘图
    plt.figure(figsize=(12, 10))

    # ==========================================
    # 3. 距离验证 (Range Check) - 脉冲压缩
    # ==========================================
    print(f"\n[验证 1] 距离 (Range) 检查...")

    # 选取任意一个通道的数据 (例如 Nx=0, Ny=0, Frame=0, Chirp=0)
    rx_sample = rx_data[0, 0, 0, 0, :]

    # 生成参考信号 (LFM)
    t = np.linspace(0, Tp, Ns, endpoint=False)
    gamma = B / Tp
    ref_chirp = np.exp(1j * np.pi * gamma * (t ** 2))

    # 脉冲压缩 (Matched Filter)
    # 频域乘法: FFT(Rx) * conj(FFT(Ref))
    pc_spectrum = np.fft.fft(rx_sample) * np.conj(np.fft.fft(ref_chirp))
    pc_result = np.fft.ifft(pc_spectrum)

    # 寻找峰值
    peak_idx = np.argmax(np.abs(pc_result))

    # 计算测量距离
    # 总延迟 = 波门延迟 + 窗口内延迟
    time_in_window = peak_idx / Fs
    total_delay = gate_start + time_in_window
    measured_R = (c * total_delay) / 2

    print(f"  峰值索引: {peak_idx}")
    print(f"  测量距离: {measured_R:.2f} m (真值: {target_R} m)")
    print(f"  误差: {measured_R - target_R:.2f} m")

    # 绘图
    plt.subplot(2, 2, 1)
    # 将x轴转换为距离
    r_axis = (c * (gate_start + np.arange(Ns) / Fs)) / 2
    plt.plot(r_axis, 20 * np.log10(np.abs(pc_result) + 1e-9))
    plt.axvline(target_R, color='r', linestyle='--', label='Ground Truth')
    plt.title(f"Range Profile (Peak at {measured_R:.1f}m)")
    plt.xlabel("Range (m)")
    plt.ylabel("Amplitude (dB)")
    plt.legend()
    plt.grid(True)

    # ==========================================
    # 4. 速度验证 (Velocity Check) - Doppler FFT
    # ==========================================
    print(f"\n[验证 2] 速度 (Doppler) 检查...")

    # 提取慢时间数据: 在峰值距离门 peak_idx 处，沿 Frame 维度提取
    # [Frame=256]
    slow_time_data = rx_data[0, 0, :, 0, peak_idx]

    # Doppler FFT
    doppler_spec = np.fft.fftshift(np.fft.fft(slow_time_data))

    # 频率轴
    T_frame = sys_config['chirps_per_frame'] * Tp
    freq_axis = np.fft.fftshift(np.fft.fftfreq(sys_config['num_frames'], d=T_frame))

    # 转换为速度轴: v = f * lambda / 2
    vel_axis = freq_axis * lambda_val / 2

    # 找峰值
    v_peak_idx = np.argmax(np.abs(doppler_spec))
    measured_V = vel_axis[v_peak_idx]

    print(f"  测量速度: {measured_V:.2f} m/s (真值: {target_V} m/s)")

    plt.subplot(2, 2, 2)
    plt.plot(vel_axis, 20 * np.log10(np.abs(doppler_spec) + 1e-9))
    plt.axvline(target_V, color='r', linestyle='--', label='Ground Truth')
    plt.title(f"Doppler Spectrum (Peak at {measured_V:.2f}m/s)")
    plt.xlabel("Velocity (m/s)")
    plt.ylabel("Amplitude (dB)")
    plt.legend()
    plt.grid(True)

    # ==========================================
    # 5. 空间相位验证 (Spatial Check)
    # ==========================================
    print(f"\n[验证 3] 空间相位 (Angle) 检查...")

    # 5.1 验证 Nx (水平/方位角 Theta)
    # 固定 Ny=0, 取 Nx=0,1,2,3 在峰值距离和第一帧的数据
    nx_data = rx_data[:, 0, 0, 0, peak_idx]  # [4]
    nx_phase = np.unwrap(np.angle(nx_data))

    # 计算相位差斜率
    nx_indices = np.arange(4)
    slope_x = np.polyfit(nx_indices, nx_phase, 1)[0]

    # 理论值: 2*pi * (d/lambda) * sin(theta)
    # 注意：这里验证的是接收阵列的相位差，不包含发射的DBF(因为发射是标量叠加到目标)
    theory_slope_x = 2 * np.pi * 0.5 * np.sin(np.deg2rad(target_theta))

    print(f"  [Nx] 水平相位斜率: {slope_x:.3f} rad/element")
    print(f"  [Nx] 理论对应 Theta={target_theta}°: {theory_slope_x:.3f} rad/element")

    # 5.2 验证 Ny (俯仰角 Phi)
    # 固定 Nx=0, 取 Ny=0,1,2,3
    ny_data = rx_data[0, :, 0, 0, peak_idx]  # [4]
    ny_phase = np.unwrap(np.angle(ny_data))

    slope_y = np.polyfit(nx_indices, ny_phase, 1)[0]
    theory_slope_y = 2 * np.pi * 0.5 * np.sin(np.deg2rad(target_phi))

    print(f"  [Ny] 垂直相位斜率: {slope_y:.3f} rad/element")
    print(f"  [Ny] 理论对应 Phi={target_phi}°: {theory_slope_y:.3f} rad/element")

    # 绘图
    plt.subplot(2, 2, 3)
    plt.plot(nx_indices, nx_phase, 'o-', label='Measured Nx')
    plt.plot(nx_indices, nx_indices * theory_slope_x + nx_phase[0], 'r--', label='Theoretical')
    plt.title(f"Rx Azimuth Phase (Theta={target_theta}°)")
    plt.xlabel("Nx Index")
    plt.ylabel("Phase (rad)")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.plot(nx_indices, ny_phase, 's-', label='Measured Ny')
    plt.plot(nx_indices, nx_indices * theory_slope_y + ny_phase[0], 'r--', label='Theoretical')
    plt.title(f"Rx Elevation Phase (Phi={target_phi}°)")
    plt.xlabel("Ny Index")
    plt.ylabel("Phase (rad)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    verify_rx_signals()