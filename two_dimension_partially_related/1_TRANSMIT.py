import numpy as np
import scipy.linalg
import os
import json


def generate_tx_signals():
    # ... (前面的配置部分保持不变) ...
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

    # ... (中间参数导出部分保持不变) ...
    lambda_val = config['c'] / config['fc']
    d = lambda_val / 2
    Ns = int(config['Tp'] * config['Fs'])
    config['lambda'] = lambda_val
    config['d'] = d
    config['Ns'] = Ns

    save_dir = './radar_sim_data/tx_signals'
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'radar_config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    # 波形生成
    t = np.linspace(0, config['Tp'], Ns, endpoint=False)
    gamma = config['B'] / config['Tp']
    s_t = np.exp(1j * np.pi * gamma * (t ** 2))
    H = scipy.linalg.hadamard(4)

    scan_angles = np.linspace(-config['fov_deg'] / 2, config['fov_deg'] / 2, config['num_bursts'])

    for b_idx, theta_deg in enumerate(scan_angles):
        theta_rad = np.deg2rad(theta_deg)
        burst_data = np.zeros((16, config['chirps_per_frame'], Ns), dtype=np.complex64)

        print(f"修正: 生成 Burst {b_idx:02d}: 扫描角度 {theta_deg:.2f}° (相位加权 -1j)")

        for mx in range(config['num_tx_x']):
            # [CRITICAL FIX] 修改为 -1j，与 Rx DBF 保持一致
            # 使得波束指向正的 theta 角
            phase_shift = np.exp(-1j * 2 * np.pi * 0.5 * mx * np.sin(theta_rad))

            for my in range(config['num_tx_y']):
                channel_idx = mx * config['num_tx_y'] + my
                for l in range(config['chirps_per_frame']):
                    code_val = H[my, l]
                    tx_signal = code_val * phase_shift * s_t
                    burst_data[channel_idx, l, :] = tx_signal

        file_path = os.path.join(save_dir, f'burst_{b_idx:02d}.npy')
        np.save(file_path, burst_data)

    print(f"[Success] 发射信号已修正并重新生成。")


if __name__ == "__main__":
    generate_tx_signals()