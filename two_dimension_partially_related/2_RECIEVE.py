import numpy as np
import os
import json
import time


def generate_rx_signals_4x4():
    # ==========================================
    # 1. 初始化与配置加载
    # ==========================================
    tx_dir = './radar_sim_data/tx_signals'
    rx_dir = './radar_sim_data/rx_signals'
    config_path = os.path.join(tx_dir, 'radar_config.json')

    if not os.path.exists(config_path):
        print("错误：找不到配置文件，请先运行发射信号生成代码。")
        return

    os.makedirs(rx_dir, exist_ok=True)

    with open(config_path, 'r') as f:
        sys_config = json.load(f)

    # 提取参数
    fc = sys_config['fc']
    c = sys_config['c']
    lambda_val = sys_config['lambda']
    d = sys_config['d']
    Fs = sys_config['Fs']
    Ns = sys_config['Ns']
    num_bursts = sys_config['num_bursts']
    num_frames = sys_config['num_frames']  # 256
    num_chirps = sys_config['chirps_per_frame']  # 4
    num_rx_x = 4  # Nx
    num_rx_y = 4  # Ny
    Tp = sys_config['Tp']
    T_frame = num_chirps * Tp

    # ==========================================
    # 2. 目标场景设定 (Target Scenario)
    # ==========================================
    target_R = 1000.0  # 距离 1000m
    target_V = 20.0  # 速度 20m/s
    target_theta_deg = 30.0  # 水平角 (与x轴夹角)
    target_phi_deg = 5.0  # 俯仰角 (与y轴夹角)
    target_rcs = 1.0  # RCS
    noise_ratio = 1e-3  # 噪声水平

    theta_rad = np.deg2rad(target_theta_deg)
    phi_rad = np.deg2rad(target_phi_deg)

    print(f"--- 目标参数 ---")
    print(f"R={target_R}m, V={target_V}m/s, Theta={target_theta_deg}°, Phi={target_phi_deg}°")

    # ==========================================
    # 3. 预计算物理相位
    # ==========================================

    # 3.1 接收阵列相位矩阵 (4x4 Matrix)
    # rx_phase_grid[nx, ny]
    rx_phase_grid = np.zeros((num_rx_x, num_rx_y), dtype=np.complex64)
    for nx in range(num_rx_x):
        for ny in range(num_rx_y):
            # Rx阵元 (nx, ny) 相对于参考点的空间相位差
            phase = 2 * np.pi * (d / lambda_val) * (nx * np.sin(theta_rad) + ny * np.sin(phi_rad))
            rx_phase_grid[nx, ny] = np.exp(1j * phase)

    # 3.2 发射路径相位 (Flattened 16 is fine for summing)
    # 信号从Tx阵元传到目标的相位
    tx_spatial_phase = np.zeros(16, dtype=np.complex64)
    for mx in range(4):
        for my in range(4):
            idx = mx * 4 + my
            phase = 2 * np.pi * (d / lambda_val) * (mx * np.sin(theta_rad) + my * np.sin(phi_rad))
            tx_spatial_phase[idx] = np.exp(1j * phase)

    # 3.3 距离延迟与波门计算
    tau_true = 2 * target_R / c
    # 设置波门使得回波位于窗口中心 (Index 1500)
    t_gate_start = tau_true - (Ns / 2) / Fs
    if t_gate_start < 0: t_gate_start = 0
    tau_relative = tau_true - t_gate_start

    # 频域相移因子 (用于实现精确延迟)
    freqs = np.fft.fftfreq(Ns, d=1 / Fs)
    delay_phase_shift = np.exp(-1j * 2 * np.pi * freqs * tau_relative)

    # 3.4 多普勒频移
    fd = 2 * target_V / lambda_val
    print(f"Doppler Freq: {fd:.2f} Hz")

    # ==========================================
    # 4. 逐个 Burst 生成并保存
    # ==========================================
    for b in range(num_bursts):
        print(f"正在生成 Burst {b:02d} ... ", end="")
        t0 = time.time()

        # --- A. 合成到达目标的信号 (Tx Beamforming implicitly) ---
        # 读取发射数据: [16, 4, 3000]
        tx_file = os.path.join(tx_dir, f'burst_{b:02d}.npy')
        tx_data = np.load(tx_file)

        # 叠加所有发射通道 (Tx Coherent Sum at Target)
        # sum( Tx_signal * Tx_spatial_phase )
        sig_at_target = np.zeros((num_chirps, Ns), dtype=np.complex64)
        for ch in range(16):
            sig_at_target += tx_data[ch, :, :] * tx_spatial_phase[ch]

        # --- B. 施加距离延迟 (Range Delay) ---
        sig_delayed = np.zeros_like(sig_at_target)
        for l in range(num_chirps):
            spec = np.fft.fft(sig_at_target[l, :])
            sig_delayed[l, :] = np.fft.ifft(spec * delay_phase_shift)

        # 幅度缩放 (RCS + Path Loss)
        amp_factor = np.sqrt(target_rcs) / (target_R ** 2) * 1e5
        base_echo = sig_delayed * amp_factor  # [4, 3000]

        # --- C. 构造 4x4 接收阵列数据 ---
        # 目标维度: [Nx=4, Ny=4, Frame=256, Chirp=4, Sample=3000]
        rx_burst_data = np.zeros((num_rx_x, num_rx_y, num_frames, num_chirps, Ns), dtype=np.complex64)

        # 计算基准信号功率用于生成噪声
        ref_power = np.mean(np.abs(base_echo) ** 2)
        noise_std = np.sqrt(ref_power * noise_ratio / 2)

        # 预计算多普勒向量 [256]
        doppler_vec = np.exp(1j * 2 * np.pi * fd * np.arange(num_frames) * T_frame)
        # 扩展维度以便广播: [Frame, Chirp, Sample] -> [256, 4, 3000]
        # frame_echo_block = base_echo[None, :, :] * doppler_vec[:, None, None]
        # (由于内存限制，我们在循环中分块处理或利用广播)

        # 为了节省内存，我们逐个 Rx 阵元生成
        for nx in range(num_rx_x):
            for ny in range(num_rx_y):
                # 1. 获取当前 Rx 阵元的空间相位
                phase_rx = rx_phase_grid[nx, ny]

                # 2. 组合信号: Base * Doppler * Rx_Phase
                # 利用广播机制:
                # Base [4, 3000]
                # Doppler [256, 1, 1]
                # RxPhase Scalar

                # [256, 4, 3000]
                pure_signal = base_echo[None, :, :] * doppler_vec[:, None, None] * phase_rx

                # 3. 生成独立噪声 [256, 4, 3000]
                # 注意：噪声在每个Rx通道、每一帧都是独立的
                noise = noise_std * (np.random.randn(num_frames, num_chirps, Ns) +
                                     1j * np.random.randn(num_frames, num_chirps, Ns))

                # 4. 填入大数组
                rx_burst_data[nx, ny, :, :, :] = pure_signal + noise

        # --- D. 保存 ---
        save_path = os.path.join(rx_dir, f'burst_{b:02d}_rx.npy')
        np.save(save_path, rx_burst_data)

        elapsed = time.time() - t0
        print(f"耗时: {elapsed:.2f}s, 大小: {rx_burst_data.nbytes / 1e6:.1f}MB")

    # 保存 Ground Truth
    gt = {
        'R': target_R,
        'V': target_V,
        'Theta': target_theta_deg,
        'Phi': target_phi_deg,
        'RCS': target_rcs,
        'Gate_Start': t_gate_start,
        'Data_Shape': '(Nx=4, Ny=4, Frame=256, Chirp=4, Sample=3000)'
    }
    with open(os.path.join(rx_dir, 'ground_truth.json'), 'w') as f:
        json.dump(gt, f, indent=4)

    print(f"\n[完成] 数据已保存至 {rx_dir}")


if __name__ == "__main__":
    generate_rx_signals_4x4()