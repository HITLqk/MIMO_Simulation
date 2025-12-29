import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 参数设置 (System Parameters)
# ==========================================
# 物理常数
c = 3e8
fc = 35e9  # 35 GHz
lambda_ = c / fc
d = lambda_ / 2  # 半波长间距

# 波形参数
B = 150e6  # 带宽 150 MHz
Tp = 10e-6  # 脉宽 10 us
fs = 4 * B  # 采样率 600 MHz (为了仿真波形平滑，取4倍带宽)
mu = B / Tp  # 调频斜率

# 阵列与扫描参数
N_elem = 64  # 64个阵元
N_beams = 64  # 64个波位
scan_fov = np.deg2rad(60)  # 扫描视场 +/- 60度

# ==========================================
# 2. 生成基带 LFM 波形 (Baseband Waveform)
# ==========================================
t = np.arange(0, Tp, 1 / fs)
# LFM 信号 s(t) = exp(j * pi * mu * t^2)
# 减去Tp/2是为了让频谱中心在0 (可选，视具体DDS实现而定，这里用0到Tp标准式)
s_baseband = np.exp(1j * np.pi * mu * (t - Tp / 2) ** 2)

print(f"--- 波形参数 ---")
print(f"采样点数: {len(t)}")
print(f"时宽带宽积 (TB): {Tp * B}")

# ==========================================
# 3. 生成相位字典 (Phase Dictionary Calculation)
# ==========================================
# 生成波位角度 (从 -60度 到 +60度)
theta_scan = np.linspace(-scan_fov, scan_fov, N_beams)

# 初始化字典矩阵 [波位 x 阵元]
phase_dict = np.zeros((N_beams, N_elem), dtype=complex)
phase_values_deg = np.zeros((N_beams, N_elem))  # 仅存储角度值用于调试

print(f"--- 生成相位字典 ---")
print(f"字典维度: {phase_dict.shape}")

# 计算每个波位对应的导向矢量权重
for k in range(N_beams):
    theta = theta_scan[k]
    for n in range(N_elem):
        # 理想导向矢量公式
        # phi = 2 * pi * d * sin(theta) / lambda
        # weight = exp(-j * n * phi)
        # 注意：这里生成的直接是用于“补偿”的权重
        phase_rad = -2 * np.pi * (d / lambda_) * n * np.sin(theta)

        phase_dict[k, n] = np.exp(1j * phase_rad)
        phase_values_deg[k, n] = np.rad2deg(phase_rad) % 360  # 归一化到 0-360

# ==========================================
# 4. 保存数据 (Save to Local)
# ==========================================
output_dir = './radar_data'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 保存为 NumPy 二进制文件 (工程中会将此转换为 .coe 或 .hex 文件烧录进 FPGA)
np.save(os.path.join(output_dir, 'phase_dictionary_complex.npy'), phase_dict)
np.save(os.path.join(output_dir, 'lfm_waveform.npy'), s_baseband)
np.save(os.path.join(output_dir, 'scan_angles.npy'), theta_scan)

print(f"数据已保存至 {output_dir}/")

# ==========================================
# 5. 画图展示 (Visualization)
# ==========================================
plt.figure(figsize=(14, 10))

# 图1: 基带 LFM 波形 (时域)
plt.subplot(2, 2, 1)
plt.plot(t * 1e6, np.real(s_baseband), label='Real')
plt.plot(t * 1e6, np.imag(s_baseband), label='Imag', alpha=0.5)
plt.title('Baseband LFM Waveform (Time Domain)')
plt.xlabel('Time (us)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)

# 图2: LFM 频谱 (频域)
plt.subplot(2, 2, 2)
spectrum = np.fft.fftshift(np.fft.fft(s_baseband))
freqs = np.linspace(-fs / 2, fs / 2, len(spectrum))
plt.plot(freqs / 1e6, 20 * np.log10(np.abs(spectrum) / np.max(np.abs(spectrum))))
plt.title('LFM Spectrum')
plt.xlabel('Frequency (MHz)')
plt.ylabel('Normalized Magnitude (dB)')
plt.grid(True)
plt.ylim([-40, 0])

# 图3: 相位字典展示 (某个特定波位)
beam_idx_to_show = 48  # 选择第48个波位
target_angle = np.rad2deg(theta_scan[beam_idx_to_show])

phases = np.angle(phase_dict[beam_idx_to_show, :], deg=True)
plt.subplot(2, 2, 3)
plt.plot(np.arange(N_elem), phases, 'o-')
plt.title(f'Phase Distribution for Beam #{beam_idx_to_show} ({target_angle:.1f} deg)')
plt.xlabel('Element Index')
plt.ylabel('Phase (Degrees)')
plt.grid(True)

# 图4: 模拟第 0 号阵元 和 第 63 号阵元发射的波形相位差
# 选取波位
weight_0 = phase_dict[beam_idx_to_show, 0]
weight_63 = phase_dict[beam_idx_to_show, 63]

# 加权后的信号
sig_elem_0 = s_baseband * weight_0
sig_elem_63 = s_baseband * weight_63

plt.subplot(2, 2, 4)
# 只画前 0.2 us 看相位差
limit_idx = int(0.2e-6 * fs)
plt.plot(t[:limit_idx] * 1e6, np.real(sig_elem_0[:limit_idx]), label='Elem 0')
plt.plot(t[:limit_idx] * 1e6, np.real(sig_elem_63[:limit_idx]), label='Elem 63')
plt.title(f'Waveform Phase Shift (Elem 0 vs 63) @ {target_angle:.1f} deg')
plt.xlabel('Time (us)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()