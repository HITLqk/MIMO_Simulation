import numpy as np
import os
import json
import scipy.linalg
import matplotlib.pyplot as plt


def process_step4_velocity():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step2_range_fft'
    output_dir = './radar_sim_data/step4_velocity'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    detection_path = './radar_sim_data/step3_detection/detection_summary.json'

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(detection_path):
        print("错误：找不到检测结果 (detection_summary.json)，请先运行步骤3。")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)
    with open(detection_path, 'r') as f:
        detection_info = json.load(f)

    # 提取参数
    Ns = config['Ns']
    Tp = config['Tp']
    lambda_val = config['lambda']
    num_frames = config['num_frames']
    chirps_per_frame = config['chirps_per_frame']  # 4

    # 获取目标信息
    target_bin = detection_info['target_range_bin']
    best_burst = detection_info['best_burst']
    selected_bursts = detection_info['selected_bursts']

    # PRI (Pulse Repetition Interval) 对应一帧的时间
    # 因为 Doppler 是基于 Frame 间的变化测量的
    T_frame = chirps_per_frame * Tp

    # 生成 Hadamard 矩阵 (必须与发射端一致)
    # H[my, l]
    H = scipy.linalg.hadamard(4)

    print(f"--- 开始步骤4: MIMO解码与测速 ---")
    print(f"锁定距离门: {target_bin}")
    print(f"处理波位列表: {selected_bursts}")

    velocity_results = {}

    # ==========================================
    # 2. 循环处理选定的 Bursts
    # ==========================================
    for b in selected_bursts:
        # 2.1 加载 Range FFT 数据
        # [Ny=4, Frame=256, Chirp=4, Sample=3000]
        file_path = os.path.join(input_dir, f'burst_{b:02d}_range_fft.npy')
        if not os.path.exists(file_path):
            continue

        data = np.load(file_path)

        # 2.2 提取目标距离门的数据
        # Shape: [Ny=4, Frame=256, Chirp=4]
        range_gate_data = data[:, :, :, target_bin]

        # 2.3 MIMO 慢时间解码 (Slow-time Decoding)
        # 目标 Shape: [My=4, Ny=4, Frame=256]
        # 公式: Z(my, ny, k) = sum_over_l( Data(ny, k, l) * H(my, l) )

        mimo_data = np.zeros((4, 4, num_frames), dtype=np.complex64)

        for my in range(4):  # 遍历发射通道
            code = H[my, :]  # [4]
            # 利用广播: Data [4, 256, 4] * Code [1, 1, 4] -> Sum axis 2
            decoded = np.sum(range_gate_data * code[None, None, :], axis=2)
            mimo_data[my, :, :] = decoded

        # 2.4 Doppler FFT
        # 对 Frame 维做 FFT
        # Shape: [My=4, Ny=4, Vel=256]
        doppler_data = np.fft.fftshift(np.fft.fft(mimo_data, axis=2), axes=2)

        # 2.5 非相干积累 (Non-Coherent Integration) 用于找峰值
        # Sum(|x|^2) over Tx and Rx channels
        power_spectrum = np.sum(np.abs(doppler_data) ** 2, axis=(0, 1))

        # 2.6 寻找速度峰值
        v_idx = np.argmax(power_spectrum)
        peak_power = power_spectrum[v_idx]

        # 计算物理速度
        # 频率轴: [-Fs/2, ..., Fs/2] where Fs = 1/T_frame
        freqs = np.fft.fftshift(np.fft.fftfreq(num_frames, d=T_frame))
        velocity_axis = freqs * lambda_val / 2
        measured_v = velocity_axis[v_idx]

        # 记录该 Burst 的结果
        velocity_results[b] = {
            'peak_idx': int(v_idx),
            'velocity_m_s': float(measured_v),
            'peak_power': float(peak_power),
            # 重要: 保存峰值处的复数数据用于 MUSIC [My=4, Ny=4]
            # 注意: 这里只保存 best_burst 的数据即可，但保存所有也无妨
            'complex_data_at_peak': doppler_data[:, :, v_idx]
        }

        if b == best_burst:
            print(f"最佳波位 (Burst {b}) 测量结果:")
            print(f"  速度索引: {v_idx}")
            print(f"  测量速度: {measured_v:.2f} m/s")
            print(f"  峰值功率: {peak_power:.2e}")

            # 绘制 Doppler 谱
            plt.figure(figsize=(8, 5))
            plt.plot(velocity_axis, 10 * np.log10(power_spectrum + 1e-9))
            plt.axvline(measured_v, color='r', linestyle='--', label=f'Peak: {measured_v:.2f}m/s')
            plt.title(f"Doppler Spectrum (Burst {b}) - 16 Channel Integration")
            plt.xlabel("Velocity (m/s)")
            plt.ylabel("Power (dB)")
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(output_dir, 'doppler_spectrum.png'))
            print(f"  速度谱图已保存: {os.path.join(output_dir, 'doppler_spectrum.png')}")

    # ==========================================
    # 3. 保存下一步(MUSIC & LS)所需的数据
    # ==========================================
    # 提取最佳波位用于 MUSIC 的复数矩阵 [My=4, Ny=4]
    music_input_data = velocity_results[best_burst]['complex_data_at_peak']

    # 提取所有选定波位的功率值用于 Theta 拟合
    theta_fit_powers = {k: v['peak_power'] for k, v in velocity_results.items()}

    # 保存复数数据 (numpy格式)
    np.save(os.path.join(output_dir, 'music_input_data.npy'), music_input_data)

    # 保存统计结果 (json格式)
    summary = {
        'best_burst': best_burst,
        'target_velocity': velocity_results[best_burst]['velocity_m_s'],
        'velocity_axis_resolution': float(velocity_axis[1] - velocity_axis[0]),
        'theta_fit_powers': theta_fit_powers
    }
    with open(os.path.join(output_dir, 'velocity_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\n[Success] 步骤4完成。")
    print(f"MUSIC输入数据已保存: music_input_data.npy (Shape: 4x4)")
    print(f"测角拟合数据已保存: velocity_summary.json")


if __name__ == "__main__":
    process_step4_velocity()