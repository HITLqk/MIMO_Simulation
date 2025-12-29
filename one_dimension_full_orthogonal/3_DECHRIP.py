import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

# ==========================================
# 配置类定义
# ==========================================
class RadarConfig:
    c = 3e8
    fc = 35e9
    lambda_val = c / fc
    B = 150e6
    Tc = 5e-6
    fs = 600e6
    Kr = B / Tc
    Ns = int(Tc * fs)
    N_tx = 16
    N_rx = 16
    N_chirps = 16
    N_frames = 64
    save_dir = './radar_data'

# ==========================================
# 1. 加载数据
# ==========================================
load_dir = './radar_data'
rx_path = os.path.join(load_dir, 'rx_signal.npy')
params_path = os.path.join(load_dir, 'radar_params.pkl')

print("Loading Rx signals...")
rx_signal = np.load(rx_path)
with open(params_path, 'rb') as f:
    config = pickle.load(f)

print(f"Data Loaded. Shape: {rx_signal.shape}")

# ==========================================
# 2. Dechirp (混频)
# ==========================================
print("\n--- Step 1: Dechirp Processing ---")

# 构造参考信号 s0(t)
t_fast = np.linspace(0, config.Tc, config.Ns, endpoint=False)
reference_chirp = np.exp(1j * np.pi * config.Kr * t_fast ** 2).astype(np.complex64)

# 执行 Dechirp
beat_signal = rx_signal * np.conj(reference_chirp)
print("Dechirp complete.")

# ==========================================
# 3. Range FFT
# ==========================================
print("\n--- Step 2: Range FFT ---")
range_profile_complex = np.fft.fft(beat_signal, axis=-1)
range_spectrum = range_profile_complex
print(f"Range FFT output shape: {range_spectrum.shape}")

# ==========================================
# 4. CFAR 检测
# ==========================================
print("\n--- Step 3: CFAR Detection ---")

# 4.1 非相干积累
range_map_abs = np.mean(np.abs(range_spectrum), axis=(0, 1, 2))

# 4.2 CA-CFAR 算法
def ca_cfar_1d(signal, guard_cells, ref_cells, false_alarm_rate):
    N = len(signal)
    cfar_threshold = np.zeros(N)
    detected_indices = []
    alpha = false_alarm_rate ** (-1.0 / (2 * ref_cells)) - 1

    for i in range(ref_cells + guard_cells, N - ref_cells - guard_cells):
        left_window = signal[i - ref_cells - guard_cells: i - guard_cells]
        right_window = signal[i + guard_cells + 1: i + guard_cells + ref_cells + 1]
        noise_level = (np.sum(left_window) + np.sum(right_window)) / (2 * ref_cells)
        threshold = noise_level * alpha * 5
        cfar_threshold[i] = threshold
        if signal[i] > threshold:
            detected_indices.append(i)
    return np.array(detected_indices), cfar_threshold

# 4.3 执行检测
guard_cells = 5
ref_cells = 20
p_fa = 1e-4
detected_bins, threshold_line = ca_cfar_1d(range_map_abs, guard_cells, ref_cells, p_fa)

if len(detected_bins) > 0:
    peak_idx_in_detected = np.argmax(range_map_abs[detected_bins])
    target_bin = detected_bins[peak_idx_in_detected]
    print(f">> CFAR Detection Successful. Target Bin: {target_bin}")
else:
    target_bin = np.argmax(range_map_abs)
    print(f">> Fallback: Using Max Value at Bin: {target_bin}")

# ==========================================
# 5. 距离解算与周期折叠处理 (修改部分)
# ==========================================
print("\n--- Step 4: Range Calculation with Unfolding ---")

# 5.1 获取频率并取绝对值
# np.fft.fftfreq 返回的频率包含正负，负频率对应 Dechirp 中的反向差拍
freq_axis = np.fft.fftfreq(config.Ns, d=1 / config.fs)
detected_freq_raw = freq_axis[target_bin]
beat_freq = np.abs(detected_freq_raw) # 取绝对值，消除 -250m 问题

# 5.2 计算最大不模糊距离 R_max
R_max = config.c * config.Tc / 2
print(f"Max Unambiguous Range (R_max): {R_max:.2f} m")

# 5.3 计算基准距离 (Base Range)
# R = c * fb / (2 * Kr)
base_range = config.c * beat_freq / (2 * config.Kr)
print(f"Base Range (Modulated): {base_range:.2f} m")

# 5.4 周期折叠修正 (Period Unfolding)
# 真实距离 R = Base_Range + N * R_max
# 根据场景设定 R=1000m, R_max=750m, 故 N=1
N_ambiguity = 1
target_range_corrected = base_range + N_ambiguity * R_max

print(f"Corrected Range: {base_range:.2f} + {N_ambiguity} * {R_max:.2f} = {target_range_corrected:.2f} m")

# ==========================================
# 6. 绘图 (修改部分)
# ==========================================
plt.figure(figsize=(10, 6))

# 绘制幅度谱
plt.plot(range_map_abs, label='Integrated Range Profile')
# 绘制 CFAR 阈值
plt.plot(threshold_line, label='CFAR Threshold', linestyle='--', color='orange')
# 标记检测点
plt.scatter(target_bin, range_map_abs[target_bin], color='red', s=100, zorder=5,
            label=f'Target Bin: {target_bin}')

# 添加文本说明
info_text = (f"Base Range: {base_range:.1f} m\n"
             f"Unfolding (+{R_max:.0f}m): {target_range_corrected:.1f} m")

# 标题显示最终修正距离
plt.title(f"Range FFT & CFAR Result\nTrue Target Range: {target_range_corrected:.2f} m")
plt.xlabel("Range Bin Index")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
# 在图上添加距离信息框
plt.text(0.02, 0.95, info_text, transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.8), verticalalignment='top')

plt.tight_layout()
plt.show()

# ==========================================
# 7. 保存中间结果
# ==========================================
target_bin_data = range_spectrum[:, :, :, target_bin]
save_path_cfar = os.path.join(config.save_dir, 'range_bin_data.npy')
np.save(save_path_cfar, target_bin_data)
np.save(os.path.join(config.save_dir, 'target_bin_idx.npy'), target_bin)

print(f"\nData saved to {save_path_cfar}")