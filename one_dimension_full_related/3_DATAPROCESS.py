import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 配置与初始化
# ==========================================
# 路径
input_dir = './radar_data_echo'
output_dir = './radar_data_processed'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 加载波形参考 (用于脉冲压缩)
# 注意：我们要用发射的 LFM 波形作为参考
# 重新生成发射波形 (必须与产生回波时的一致)
c = 3e8
B = 150e6
Tp = 40e-6
fs = 600e6
N_samples = int(Tp * fs)
t_fast = np.arange(0, Tp, 1 / fs)
mu = B / Tp
s_tx = np.exp(1j * np.pi * mu * (t_fast - Tp / 2) ** 2)

# 频域匹配滤波器 (Matched Filter in Freq Domain)
# H(f) = conj(S(f))
# 为了提高 FFT 效率，我们将 N_fft 设为 2 的幂次，且大于 N_samples
N_fft_pc = 32768  # Next power of 2 > 24000
S_TX_f = np.fft.fft(s_tx, N_fft_pc)
H_filter = np.conj(S_TX_f)  # 匹配滤波器

# 扫描参数
N_frames = 64
N_beams = 64
N_dwell = 16

print("--- 开始信号处理 ---")
print(f"处理流程: 读取 -> 脉冲压缩(FFT) -> 相干积累(MTD) -> 降维 -> 保存")

# ==========================================
# 2. 批量处理循环
# ==========================================
for frame_idx in range(N_frames):
    # 1. 读取原始回波: [64 Beams, 16 Pulses, 24000 Samples]
    filename = os.path.join(input_dir, f'frame_{frame_idx:03d}.npy')
    raw_data = np.load(filename)

    # 初始化输出容器: [64 Beams, N_samples] (压缩并积累后)
    # 我们保留复数信息，以便后续测角使用相位
    processed_frame = np.zeros((N_beams, N_samples), dtype=complex)

    print(f"正在处理第 {frame_idx + 1}/{N_frames} 帧...", end='\r')

    # 为了加速，我们利用 NumPy 的广播机制并行处理
    # raw_data 维度: (64, 16, 24000)

    # --- A. 脉冲压缩 (Pulse Compression) ---
    # 对最后一个维度 (快时间) 做 FFT
    data_f = np.fft.fft(raw_data, N_fft_pc, axis=-1)

    # 频域乘法 (广播机制: H_filter 自动应用到所有波位和脉冲)
    pc_f = data_f * H_filter

    # IFFT 回到时域
    data_pc_time = np.fft.ifft(pc_f, axis=-1)

    # 截取有效数据 (去除卷积带来的拖尾)
    data_pc = data_pc_time[:, :, :N_samples]

    # --- B. 相干积累 (Coherent Integration / MTD) ---
    # 由于目标有速度 (20m/s)，相位在脉冲间会旋转。
    # 我们对维度 1 (Pulses) 做 FFT，将能量聚焦到多普勒通道
    # MTD 维度: [64, 16, 24000]
    data_mtd = np.fft.fft(data_pc, axis=1)

    # --- C. 提取最佳多普勒通道 (降维) ---
    # 我们不知道目标在哪个速度通道，所以取多普勒维度的最大值
    # 注意：为了保持相位用于测角，我们找到幅值最大的索引，然后取该点的复数值

    # 1. 计算幅度谱
    mag_mtd = np.abs(data_mtd)

    # 2. 找到每个波位、每个距离点上，能量最大的多普勒通道索引
    # 这是一个简化做法。通常会在整个 Range-Doppler 图上做 CFAR。
    # 但为了输出 "64波位 x 距离" 的格式，我们这里做 "最大值投影 (Max Projection)"

    # 简单方法：直接取最大幅度对应的复数值
    # 实际上，对于单目标环境，目标在所有距离单元上的多普勒是一样的。
    # 我们可以先对距离维求和，找到主多普勒通道，然后切片。
    # 但为了鲁棒性（防止多目标不同速度），我们在每个距离点单独取最大值。

    idx_max_doppler = np.argmax(mag_mtd, axis=1)  # Shape: (64, 24000)

    # 使用 fancy indexing 提取最大值
    # 这是一个稍微复杂的 NumPy 操作，为了高效提取
    # 我们需要构建坐标网格
    beam_indices = np.arange(N_beams)[:, None]  # Column vector
    range_indices = np.arange(N_samples)[None, :]  # Row vector

    # 提取结果: processed_frame[b, r] = data_mtd[b, idx_max_doppler[b,r], r]
    processed_frame = data_mtd[beam_indices, idx_max_doppler, range_indices]

    # 保存处理后的帧
    out_filename = os.path.join(output_dir, f'proc_frame_{frame_idx:03d}.npy')
    np.save(out_filename, processed_frame)

print(f"\n所有数据处理完毕，已保存至 {output_dir}")

# ==========================================
# 3. 结果可视化验证
# ==========================================
# 加载第 0 帧处理结果进行查看
demo_frame = np.load(os.path.join(output_dir, 'proc_frame_000.npy'))

# 计算坐标轴
r_axis = np.arange(N_samples) * c / (2 * fs)  # 距离轴 (m)

# 找出能量最强的波位
beam_energies = np.sum(np.abs(demo_frame), axis=1)
best_beam_idx = np.argmax(beam_energies)

plt.figure(figsize=(12, 10))

# 图1: Range-Beam Map (B-Scope)
# 展示所有波位的回波强度
plt.subplot(2, 1, 1)
# 转成 dB，注意加个小量防止 log(0)
img_db = 20 * np.log10(np.abs(demo_frame) + 1e-9)
# 归一化显示
img_db = img_db - np.max(img_db)
plt.imshow(img_db, aspect='auto', extent=[r_axis[0], r_axis[-1], 64, 0],
           cmap='jet', vmin=-60, vmax=0)
plt.colorbar(label='Amplitude (dB)')
plt.title(f'Frame 0: Beam vs Range Map (Processed)')
plt.xlabel('Range (m)')
plt.ylabel('Beam Index')
plt.axvline(x=1000, color='w', linestyle='--', alpha=0.5, label='Target Range')
plt.legend()

# 图2: 单个波位的距离像 (Range Profile)
plt.subplot(2, 1, 2)
profile = np.abs(demo_frame[best_beam_idx, :])
plt.plot(r_axis, 20 * np.log10(profile + 1e-9))
plt.title(f'Range Profile (Beam #{best_beam_idx})')
plt.xlabel('Range (m)')
plt.ylabel('Amplitude (dB)')
plt.grid(True)
plt.xlim([900, 1100])  # 放大看目标附近
plt.axvline(x=1000, color='r', linestyle='--', label='Ground Truth')

plt.tight_layout()
plt.show()