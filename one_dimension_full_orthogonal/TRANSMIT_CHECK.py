import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from scipy.linalg import hadamard
import os
import pickle


# ==========================================
# 必须重新定义配置类，否则 pickle 无法加载
# ==========================================
class RadarConfig:
    # 物理常数
    c = 3e8  # 光速 (m/s)

    # 波形参数
    fc = 35e9  # 载频 35 GHz
    lambda_val = c / fc  # 波长
    B = 150e6  # 带宽 150 MHz
    Tc = 5e-6  # Chirp 持续时间 5 us
    fs = 600e6  # 采样率 600 MHz

    # 调频斜率 Kr = B / Tc
    Kr = B / Tc  # 3e13 Hz/s

    # 结构参数
    Ns = int(Tc * fs)  # 每个Chirp的采样点数: 3000
    N_tx = 16  # 发射阵元数
    N_rx = 16  # 接收阵元数

    # 帧结构
    N_chirps = 16  # 每帧的Chirp数 (Hadamard编码长度)
    N_frames = 64  # 总帧数

    # 保存路径
    save_dir = './radar_data'


# ==========================================
# 0. 加载数据与配置
# ==========================================
load_dir = './radar_data'
tx_path = os.path.join(load_dir, 'tx_signal.npy')
params_path = os.path.join(load_dir, 'radar_params.pkl')

print("Loading data...")
if not os.path.exists(tx_path) or not os.path.exists(params_path):
    raise FileNotFoundError("Data not found. Please run the generation script first.")

tx_signal = np.load(tx_path)

# 现在类已经定义，pickle 可以正确加载了
with open(params_path, 'rb') as f:
    config = pickle.load(f)

print("Data loaded successfully.")

# ==========================================
# 1. 基础维度与幅度检查
# ==========================================
print("\n--- 1. Basic Dimension Check ---")
expected_shape = (config.N_tx, config.N_frames, config.N_chirps, config.Ns)
print(f"Expected Shape: {expected_shape}")
print(f"Actual Shape:   {tx_signal.shape}")

assert tx_signal.shape == expected_shape, "Shape mismatch!"
print(">> Shape Check PASSED.")

# 检查幅度（应该恒定为1）
amplitudes = np.abs(tx_signal)
is_constant_amp = np.allclose(amplitudes, 1.0, atol=1e-5)
print(f"Constant Amplitude (Mean={np.mean(amplitudes):.4f}): {is_constant_amp}")

# ==========================================
# 2. LFM 时频特性检查 (Spectrogram)
# ==========================================
print("\n--- 2. LFM Waveform Check ---")
# 选取 第0个Tx, 第0帧, 第0个Chirp
sample_chirp = tx_signal[0, 0, 0, :]

plt.figure(figsize=(12, 5))

# 子图1: 实部波形 (前100个点)
plt.subplot(1, 2, 1)
plt.plot(np.real(sample_chirp[:200]), label='Real Part')
plt.plot(np.imag(sample_chirp[:200]), label='Imag Part', alpha=0.7)
plt.title("Time Domain (First 200 samples)")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

# 子图2: 频谱图 (Spectrogram)
plt.subplot(1, 2, 2)
f, t, Sxx = spectrogram(sample_chirp, fs=config.fs, nperseg=256, noverlap=128, return_onesided=False)
# 将频谱移到中心 (fftshift)
Sxx_shifted = np.fft.fftshift(Sxx, axes=0)
f_shifted = np.fft.fftshift(f)

# 绘图
plt.pcolormesh(t * 1e6, f_shifted / 1e6, 10 * np.log10(np.abs(Sxx_shifted) + 1e-9), shading='gouraud')
plt.title(f"Spectrogram (Slope should be B/Tc)")
plt.ylabel("Frequency (MHz)")
plt.xlabel("Time (us)")
plt.colorbar(label='Power (dB)')
plt.ylim(0, config.B / 1e6 * 1.2)  # 限制Y轴看 0~150MHz 区域
plt.text(0.5, config.B / 1e6, f'Bandwidth {config.B / 1e6} MHz', color='white', fontweight='bold')

plt.tight_layout()
plt.show()

# ==========================================
# 3. MIMO 编码与正交性检查
# ==========================================
print("\n--- 3. MIMO Hadamard Coding Check ---")

# 重建标准的 Hadamard 矩阵
H_ref = hadamard(config.N_tx)

# 提取数据中的编码符号
ref_val = tx_signal[0, 0, 0, 1000]  # 基准值
extracted_codes_complex = tx_signal[:, 0, :, 1000]
extracted_codes = np.real(extracted_codes_complex / ref_val)
extracted_codes = np.round(extracted_codes)

# 3.1 逐个元素比对
mismatch_count = np.sum(np.abs(extracted_codes - H_ref))
print(f"Mismatch with standard Hadamard Matrix: {mismatch_count} elements")

# 3.2 正交性检查
ortho_check = extracted_codes @ extracted_codes.T

plt.figure(figsize=(6, 5))
plt.imshow(ortho_check, cmap='viridis')
plt.colorbar()
plt.title("Orthogonality Check (Tx Correlation)\nShould be Diagonal")
plt.xlabel("Tx Channel Index")
plt.ylabel("Tx Channel Index")
plt.show()

# 验证非对角线是否为0
off_diagonal = ortho_check - np.diag(np.diag(ortho_check))
if np.allclose(off_diagonal, 0):
    print(">> Orthogonality Check PASSED.")
else:
    print(">> Orthogonality Check FAILED.")

# ==========================================
# 4. 帧重复性检查
# ==========================================
print("\n--- 4. Frame Repetition Check ---")
diff_frame = np.sum(np.abs(tx_signal[:, 0, :, :] - tx_signal[:, 10, :, :]))
print(f"Difference between Frame 0 and Frame 10: {diff_frame}")

if diff_frame < 1e-9:
    print(">> Frame Repetition Check PASSED.")