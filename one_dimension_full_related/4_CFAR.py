import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import convolve

# ==========================================
# 1. 参数与配置
# ==========================================
# 物理参数
c = 3e8
fc = 35e9
lambda_ = c / fc
B = 150e6
fs = 600e6
Tp = 40e-6
PRI = Tp  # 连续波或紧凑脉冲
N_dwell = 16  # 积累脉冲数

# CFAR 参数
P_fa = 1e-6  # 虚警概率
guard_cells = (2, 4)  # (Doppler方向, Range方向) 保护单元数量
ref_cells = (4, 8)  # (Doppler方向, Range方向) 参考单元数量

# 路径
input_dir = './radar_data_echo'

# 重新生成匹配滤波器
N_samples = int(Tp * fs)
t_fast = np.arange(0, Tp, 1 / fs)
mu = B / Tp
s_tx = np.exp(1j * np.pi * mu * (t_fast - Tp / 2) ** 2)
N_fft_pc = 32768
H_filter = np.conj(np.fft.fft(s_tx, N_fft_pc))

# ==========================================
# 2. 生成 Range-Doppler (RD) 图
# ==========================================
# 加载第 0 帧原始回波 [64 Beams, 16 Pulses, 24000 Samples]
raw_data = np.load(os.path.join(input_dir, 'frame_000.npy'))

# 第一步：寻找最强波位 (为了演示，只处理能量最大的那个波位)
# 先做简单的脉冲压缩粗测能量
pc_rough = np.fft.ifft(np.fft.fft(raw_data, N_fft_pc, axis=-1) * H_filter, axis=-1)
beam_energy = np.sum(np.abs(pc_rough), axis=(1, 2))
target_beam_idx = np.argmax(beam_energy)

print(f"检测到最强回波位于波位: #{target_beam_idx}")

# 第二步：提取该波位数据进行 RD 处理
# Data Shape: [16 Pulses, 24000 Samples]
data_beam = raw_data[target_beam_idx, :, :]

# 1. 脉冲压缩 (Range Compression)
data_pc = np.fft.ifft(np.fft.fft(data_beam, N_fft_pc, axis=1) * H_filter, axis=1)
data_pc = data_pc[:, :N_samples]  # 截断

# 2. 多普勒 FFT (Doppler FFT)
# axis=0 是慢时间(脉冲)维
data_rd = np.fft.fftshift(np.fft.fft(data_pc, axis=0), axes=0)

# 取模平方得到功率谱 (Power Spectrum)
rd_map = np.abs(data_rd) ** 2

# ==========================================
# 3. 2D CA-CFAR 检测算法
# ==========================================
print("正在进行 CA-CFAR 检测...")

# 定义卷积核 (Kernel) 来快速计算参考单元平均值
# 整个窗口大小
win_doppler = 2 * (guard_cells[0] + ref_cells[0]) + 1
win_range = 2 * (guard_cells[1] + ref_cells[1]) + 1

# 保护窗口大小
guard_doppler = 2 * guard_cells[0] + 1
guard_range = 2 * guard_cells[1] + 1

# 生成全是1的核
kernel = np.ones((win_doppler, win_range))
# 把中间的保护单元挖空 (设为0)
center_d = win_doppler // 2
center_r = win_range // 2
kernel[center_d - guard_cells[0]: center_d + guard_cells[0] + 1,
center_r - guard_cells[1]: center_r + guard_cells[1] + 1] = 0

# 参考单元总数
N_ref = np.sum(kernel)

# 归一化核
kernel = kernel / N_ref

# 利用卷积计算每个点的背景噪声功率 (P_noise)
# mode='constant' 边界填充0，实际工程中需注意边界处理
background_noise = convolve(rd_map, kernel, mode='constant', cval=np.median(rd_map))

# 计算门限因子 alpha
# 对于平方律检波后的高斯噪声: alpha = N_ref * (P_fa^(-1/N_ref) - 1)
alpha = N_ref * (P_fa ** (-1 / N_ref) - 1)
# 修正：上述公式用于非相干积累后的，对于单次RD图，通常 P_fa = exp(-T/P_noise) => T = -ln(P_fa) * P_noise
# 但CA-CFAR的标准定义是乘性因子。我们使用 alpha * Mean_Noise
# 严谨的 CA-CFAR 因子: alpha = P_fa^(-1/N) - 1 (如果 P_noise 是 Sum)
# 这里 P_noise 是 Mean，所以 alpha = N * (P_fa^(-1/N) - 1)

threshold_map = alpha * background_noise

# 判决 (Detection)
detection_map = (rd_map > threshold_map)

# ==========================================
# 4. 结果解算与绘图
# ==========================================
# 提取检测点坐标
det_doppler_idx, det_range_idx = np.where(detection_map)

# 坐标转换
# A. 距离轴
r_axis = np.arange(N_samples) * c / (2 * fs)

# B. 速度轴
# 多普勒频率 f_d = index * (PRF / N_dwell)
# v = f_d * lambda / 2
# 注意 fftshift 后的索引: [-N/2, ..., N/2-1]
freq_axis = np.fft.fftshift(np.fft.fftfreq(N_dwell, d=PRI))
v_axis = freq_axis * lambda_ / 2

print("\n--- 检测结果报告 ---")
if len(det_range_idx) > 0:
    # 取最强的一个点作为目标汇报
    peak_idx = np.argmax(rd_map[detection_map])
    target_r_idx = det_range_idx[peak_idx]
    target_d_idx = det_doppler_idx[peak_idx]

    measured_range = r_axis[target_r_idx]
    measured_vel = v_axis[target_d_idx]

    print(f"检测到目标数: {len(det_range_idx)} (包含相邻单元)")
    print(f"主目标距离: {measured_range:.2f} m (真值: 1000m)")
    print(f"主目标速度: {measured_vel:.2f} m/s (真值: 20m/s)")
else:
    print("未检测到目标 (检查SNR或P_fa设置)")

# --- 绘图 ---
plt.figure(figsize=(14, 6))

# 图1: RD Map (Log Scale)
plt.subplot(1, 2, 1)
# 动态范围截取以便显示
rd_log = 10 * np.log10(rd_map + 1e-10)
v_max = np.max(img_extent := [r_axis[0], r_axis[-1], v_axis[0], v_axis[-1]])  # Python 3.8+ walrus
plt.imshow(rd_log, aspect='auto', cmap='jet', extent=[r_axis[0], r_axis[-1], v_axis[-1], v_axis[0]])
plt.colorbar(label='Power (dB)')
plt.title(f'Range-Doppler Map (Beam #{target_beam_idx})')
plt.xlabel('Range (m)')
plt.ylabel('Velocity (m/s)')
plt.xlim([900, 1100])  # 聚焦目标区域
# 标出真值
plt.scatter([1000], [20], s=100, facecolors='none', edgecolors='white', label='Ground Truth')
plt.legend()

# 图2: CFAR Detection Result
plt.subplot(1, 2, 2)
plt.imshow(detection_map, aspect='auto', cmap='gray', extent=[r_axis[0], r_axis[-1], v_axis[-1], v_axis[0]])
plt.title(f'CA-CFAR Detection (Pfa={P_fa})')
plt.xlabel('Range (m)')
plt.ylabel('Velocity (m/s)')
plt.xlim([900, 1100])
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()