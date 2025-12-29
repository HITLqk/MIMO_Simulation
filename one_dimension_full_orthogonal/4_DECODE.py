import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import hadamard
import os
import pickle


# ==========================================
# 配置类定义 (保持一致)
# ==========================================
class RadarConfig:
    c = 3e8
    fc = 35e9
    lambda_val = c / fc
    B = 150e6
    Tc = 5e-6
    fs = 600e6
    # Frame time = 16 chirps * Tc
    # 这一步对于多普勒计算至关重要
    T_frame = 16 * Tc

    N_tx = 16
    N_rx = 16
    N_chirps = 16  # L
    N_frames = 64  # K
    save_dir = './radar_data'


# ==========================================
# 1. 加载上一阶段的数据
# ==========================================
load_dir = './radar_data'
range_bin_data_path = os.path.join(load_dir, 'range_bin_data.npy')
params_path = os.path.join(load_dir, 'radar_params.pkl')

print("Loading data from target range bin...")
if not os.path.exists(range_bin_data_path):
    raise FileNotFoundError("Range bin data not found. Please run the Range FFT step first.")

# 输入数据维度: [Rx(16), Frame(64), Chirp(16)]
# 这里的 Chirp 维其实承载了 MIMO 的编码信息
rx_data_at_bin = np.load(range_bin_data_path)

with open(params_path, 'rb') as f:
    config = pickle.load(f)

print(f"Data loaded. Shape: {rx_data_at_bin.shape} (Rx, Frame, Chirp)")

# ==========================================
# 2. 慢时间正交解码 (MIMO Decoding)
# ==========================================
print("\n--- Step 1: Slow-time MIMO Decoding ---")

# 2.1 生成解码矩阵 (Hadamard)
# H[m, l] 表示第 m 个 Tx 在第 l 个 Chirp 发送的码 (+1/-1)
H = hadamard(config.N_tx)

# 2.2 执行解码
# 公式: S_mimo(m, n, k) = Sum_over_l ( S_in(n, k, l) * H(m, l) )
# 输入 rx_data_at_bin: [n, k, l] -> [Rx, Frame, Chirp]
# 解码矩阵 H:          [m, l]    -> [Tx, Chirp]
# 目标输出:            [m, n, k] -> [Tx, Rx, Frame]

# 使用 np.einsum 进行爱因斯坦求和约定，高效完成张量乘法
# 'nkl, ml -> mnk' 的含义:
# n: Rx, k: Frame, l: Chirp, m: Tx
# 对 l (Chirp索引) 进行求和收缩
mimo_cube = np.einsum('nkl, ml -> mnk', rx_data_at_bin, H)

# 归一化: Hadamard 解码后幅度会放大 L 倍，除以 L 归一化
mimo_cube = mimo_cube / config.N_chirps

print(f"MIMO Decoding complete.")
print(f"MIMO Cube Shape: {mimo_cube.shape} [Tx, Rx, Frame]")

# ==========================================
# 3. Doppler FFT (速度解算)
# ==========================================
print("\n--- Step 2: Doppler FFT ---")

# 3.1 在 Frame (k) 维度上做 FFT
# 输入: [Tx, Rx, Frame]
# 沿 axis=2 (Frame维) 操作
doppler_cube_complex = np.fft.fft(mimo_cube, axis=2)

# 3.2 频谱移位 (Zero frequency to center)
doppler_cube_shifted = np.fft.fftshift(doppler_cube_complex, axes=2)

# 3.3 构建速度坐标轴
# 慢时间采样率 fs_slow = 1 / T_frame
fs_slow = 1.0 / config.T_frame
print(f"Slow-time Sampling Rate (PRF equivalent): {fs_slow:.1f} Hz")

# 多普勒频率轴 (-fs_slow/2 ~ +fs_slow/2)
freq_doppler = np.fft.fftshift(np.fft.fftfreq(config.N_frames, d=config.T_frame))

# 速度轴转换公式: v = f_D * lambda / 2
velocity_axis = freq_doppler * config.lambda_val / 2

# ==========================================
# 4. 速度检测与可视化
# ==========================================
print("\n--- Step 3: Velocity Detection ---")

# 4.1 非相干积累 (Non-Coherent Integration)
# 为了检测速度峰值，我们将所有 Tx-Rx 通道的能量加起来
# 得到一个纯粹的 "速度谱" (1D数组)
doppler_profile_abs = np.sum(np.abs(doppler_cube_shifted), axis=(0, 1))

# 4.2 寻找峰值
peak_idx = np.argmax(doppler_profile_abs)
detected_velocity = velocity_axis[peak_idx]
peak_amp = doppler_profile_abs[peak_idx]

print(f">> Detected Peak Velocity: {detected_velocity:.2f} m/s")
print(f">> (Ground Truth was 20.0 m/s)")

# 4.3 绘图
plt.figure(figsize=(10, 6))
plt.plot(velocity_axis, doppler_profile_abs, label='Integrated Doppler Profile')
plt.scatter(detected_velocity, peak_amp, color='red', s=100, zorder=5,
            label=f'Peak: {detected_velocity:.2f} m/s')

plt.title(f"Doppler FFT Result\nDetected Velocity: {detected_velocity:.2f} m/s")
plt.xlabel("Velocity (m/s) [+: Closing/Away depending on definition]")
plt.ylabel("Amplitude (Linear)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# 5. 保存数据 (为 MUSIC 准备)
# ==========================================
# 下一步 MUSIC 需要复数形式的 [Tx, Rx] 数据，取峰值速度点的数据即可
# Extract spatial data at the detected velocity bin
# Shape: [Tx, Rx]
spatial_data_at_peak = doppler_cube_shifted[:, :, peak_idx]

save_path_doppler = os.path.join(config.save_dir, 'doppler_peak_data.npy')
np.save(save_path_doppler, spatial_data_at_peak)

print(f"\nSpatial data at peak velocity saved to: {save_path_doppler}")
print(f"Shape: {spatial_data_at_peak.shape} (Tx, Rx)")